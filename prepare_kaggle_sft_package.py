from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT_DIR = Path("data/kaggle_sft_strict_clean")
DEFAULT_OUTPUT_ZIP = Path("data/kaggle_sft_strict_clean_upload.zip")

INTERROGATIVE_RE = re.compile(
    r"\b(what|which|who|whom|whose|when|where|why|how)\b",
    re.IGNORECASE,
)
WH_START_RE = re.compile(
    r"^\s*(what|which|who|whom|whose|when|where|why|how|by whom|to whom)\b",
    re.IGNORECASE,
)
TOKEN_RE = re.compile(r"\w+", re.UNICODE)
SUSPICIOUS_MOJIBAKE = (
    "\u00c3",
    "\u00c2",
    "\u00c5",
    "\u00e2\u20ac",
    "\u00e2\u20ac\u2122",
    "\u00e2\u20ac\u0153",
    "\u00e2\u20ac\u009d",
    "\ufffd",
)
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "into",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "was",
    "were",
    "with",
}
QA_METADATA_KEYS = (
    "source",
    "dataset_source",
    "squad_index",
    "hotpotqa_id",
    "hotpotqa_index",
    "hotpotqa_level",
    "hotpotqa_type",
    "supporting_titles",
    "sampling_difficulty",
    "sampling_difficulty_source",
    "strict_input_quality_score",
    "answer_span_ner",
)
PACKAGE_FILES = (
    "build_squad_sft_seed_corpus.py",
    "run_question_alignment_smoke.py",
    "kaggle_run_strict_sft_shard.py",
    "report_graph_quality.py",
    "merge_question_alignment_shards.py",
    "build_relation_registry.py",
    "report_question_generation_eval.py",
    "sample_sft_subset.py",
)
PACKAGE_DIRS = ("trainmcq_pipeline", "configs")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Normalize QA seed data, split it into non-overlapping context shards, "
            "and build a strict-SFT Kaggle upload zip."
        )
    )
    parser.add_argument(
        "--contexts-jsonl",
        type=Path,
        required=True,
        help=(
            "Gold-QA contexts JSONL. The archived raw_graphs.jsonl files are output "
            "artefacts, not valid input; see GRAPH_SFT_15K_FLOW.md."
        ),
    )
    parser.add_argument(
        "--questions-jsonl",
        type=Path,
        default=None,
        help="Optional flat QA metadata JSONL. Defaults to questions.jsonl next to contexts-jsonl.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-zip", type=Path, default=DEFAULT_OUTPUT_ZIP)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--min-question-chars", type=int, default=12)
    parser.add_argument("--max-question-chars", type=int, default=180)
    parser.add_argument(
        "--merge-min-sft-rows",
        type=int,
        default=15000,
        help="Minimum SFT rows to use in generated merge/report instructions.",
    )
    parser.add_argument("--force", action="store_true", help="Replace output-dir/output-zip if they exist.")
    parser.add_argument(
        "--keep-answer-leaks",
        action="store_true",
        help="Diagnostics only. Do not use for SFT training data.",
    )
    parser.add_argument(
        "--disable-difficulty-control",
        action="store_true",
        help="Write run instructions that export no-difficulty graph-SFT prompts.",
    )
    return parser.parse_args()


def normalize_space(value: str) -> str:
    return " ".join(str(value or "").replace("\u00a0", " ").split())


def repair_mojibake_text(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    if not any(marker in value for marker in SUSPICIOUS_MOJIBAKE):
        return value
    try:
        repaired = value.encode("cp1252").decode("utf-8")
    except UnicodeError:
        return value
    if repaired.count("�") > value.count("�"):
        return value
    return repaired


def repair_mojibake_object(value: Any) -> Any:
    if isinstance(value, str):
        return repair_mojibake_text(value)
    if isinstance(value, list):
        return [repair_mojibake_object(item) for item in value]
    if isinstance(value, dict):
        return {key: repair_mojibake_object(item) for key, item in value.items()}
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object.")
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def answer_from_qa(qa: dict[str, Any]) -> tuple[str, int | None]:
    answer = normalize_space(str(qa.get("answer", "") or ""))
    start = qa.get("answer_start", None)
    if not answer:
        answers = qa.get("answers") or {}
        if isinstance(answers, dict):
            texts = answers.get("text") or []
            starts = answers.get("answer_start") or []
            if texts:
                answer = normalize_space(str(texts[0]))
            if starts:
                start = starts[0]
    try:
        parsed_start = int(start) if start is not None else None
    except (TypeError, ValueError):
        parsed_start = None
    return answer, parsed_start


def find_unique_span(text: str, answer: str) -> int | None:
    if not answer:
        return None
    hits = [match.start() for match in re.finditer(re.escape(answer), text)]
    if len(hits) == 1:
        return hits[0]
    text_fold = text.casefold()
    answer_fold = answer.casefold()
    start = 0
    folded_hits = []
    while True:
        index = text_fold.find(answer_fold, start)
        if index < 0:
            break
        folded_hits.append(index)
        start = index + max(len(answer_fold), 1)
    if len(folded_hits) == 1:
        return folded_hits[0]
    return None


def normalized_lookup(value: str) -> str:
    return normalize_space(value).casefold()


def content_tokens(value: str) -> list[str]:
    tokens = []
    for token in TOKEN_RE.findall(value.casefold()):
        if len(token) >= 3 and token not in STOPWORDS:
            tokens.append(token)
    return tokens


def answer_leaks_into_question(question: str, answer: str) -> bool:
    question_norm = normalized_lookup(question)
    answer_norm = normalized_lookup(answer)
    if len(answer_norm) >= 3 and answer_norm in question_norm:
        return True
    answer_tokens = set(content_tokens(answer))
    if len(answer_tokens) < 3:
        return False
    question_tokens = set(content_tokens(question))
    overlap = answer_tokens & question_tokens
    return len(overlap) >= 3 and len(overlap) / max(len(answer_tokens), 1) >= 0.8


def qa_lookup_key(text: str, question: str, answer: str) -> str:
    digest = hashlib.sha1(
        json.dumps(
            [normalized_lookup(text), normalized_lookup(question), normalized_lookup(answer)],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return digest


def qa_id_fallback(context_id: str, question: str, answer: str) -> str:
    digest = hashlib.sha1(
        json.dumps(
            [context_id, normalized_lookup(question), normalized_lookup(answer)],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:16]
    return f"qa_{digest}"


def build_question_metadata(questions_jsonl: Path | None) -> dict[str, dict[str, Any]]:
    if not questions_jsonl or not questions_jsonl.is_file():
        return {}
    metadata: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(questions_jsonl):
        row = repair_mojibake_object(row)
        row_id = str(row.get("id", "") or "")
        if row_id:
            metadata[row_id] = row
    return metadata


def clean_qa(
    *,
    qa: dict[str, Any],
    context_id: str,
    text: str,
    metadata_by_id: dict[str, dict[str, Any]],
    seen_ids: set[str],
    seen_content: set[str],
    args: argparse.Namespace,
) -> tuple[dict[str, Any] | None, str, bool]:
    qa = repair_mojibake_object(dict(qa))
    qa_id = str(qa.get("id", "") or "")
    if qa_id and qa_id in metadata_by_id:
        merged = dict(metadata_by_id[qa_id])
        merged.update({key: value for key, value in qa.items() if value not in (None, "", [])})
        qa = merged

    question = normalize_space(str(qa.get("question", "") or ""))
    if not question:
        return None, "empty_question", False
    if len(question) < args.min_question_chars:
        return None, "question_too_short", False
    if len(question) > args.max_question_chars:
        return None, "question_too_long", False
    if not question.endswith("?"):
        return None, "question_not_interrogative_punctuation", False
    if not (WH_START_RE.search(question) or INTERROGATIVE_RE.search(question)):
        return None, "question_not_wh_form", False

    answer, answer_start = answer_from_qa(qa)
    answer = normalize_space(repair_mojibake_text(answer))
    if not answer:
        return None, "empty_answer", False
    if not args.keep_answer_leaks and answer_leaks_into_question(question, answer):
        return None, "answer_leak_in_question", False

    span_repaired = False
    if answer_start is None or answer_start < 0 or text[answer_start : answer_start + len(answer)] != answer:
        repaired_start = find_unique_span(text, answer)
        if repaired_start is None:
            return None, "answer_span_not_found_or_ambiguous", False
        answer_start = repaired_start
        span_repaired = True

    if not qa_id:
        qa_id = qa_id_fallback(context_id, question, answer)
    if qa_id in seen_ids:
        return None, "duplicate_qa_id", False
    content_key = qa_lookup_key(text, question, answer)
    if content_key in seen_content:
        return None, "duplicate_qa_content", False

    source = str(qa.get("source") or qa.get("dataset_source") or "unknown").strip() or "unknown"
    difficulty = str(qa.get("sampling_difficulty") or "UNKNOWN").upper()
    if difficulty not in {"EASY", "MEDIUM", "HARD"}:
        difficulty = "UNKNOWN"
    sampling_source = str(qa.get("sampling_difficulty_source") or "prepared_seed_default")

    clean = {
        "id": qa_id,
        "question": question,
        "answer": answer,
        "answer_start": int(answer_start),
        "answers": {"text": [answer], "answer_start": [int(answer_start)]},
        "source": source,
        "dataset_source": str(qa.get("dataset_source") or source),
        "sampling_difficulty": difficulty,
        "sampling_difficulty_source": sampling_source,
    }
    for key in QA_METADATA_KEYS:
        if key in clean:
            continue
        value = qa.get(key)
        if value not in (None, "", []):
            clean[key] = value
    seen_ids.add(qa_id)
    seen_content.add(content_key)
    return clean, "kept", span_repaired


def clean_contexts(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    contexts_path = args.contexts_jsonl
    questions_path = args.questions_jsonl or contexts_path.with_name("questions.jsonl")
    metadata_by_id = build_question_metadata(questions_path)
    raw_contexts = read_jsonl(contexts_path)
    cleaned: list[dict[str, Any]] = []
    drop_reasons: collections.Counter[str] = collections.Counter()
    repair_counts: collections.Counter[str] = collections.Counter()
    source_counts: collections.Counter[str] = collections.Counter()
    difficulty_counts: collections.Counter[str] = collections.Counter()
    seen_ids: set[str] = set()
    seen_content: set[str] = set()
    input_qas = 0

    for position, raw_context in enumerate(raw_contexts):
        raw_context_dump = json.dumps(raw_context, ensure_ascii=False, sort_keys=True)
        raw_context = repair_mojibake_object(raw_context)
        if json.dumps(raw_context, ensure_ascii=False, sort_keys=True) != raw_context_dump:
            repair_counts["mojibake_strings"] += 1
        text_before_space = str(raw_context.get("text", "") or "")
        text = normalize_space(text_before_space)
        if text != text_before_space:
            repair_counts["context_whitespace"] += 1
        qas = raw_context.get("qas") or []
        if not text:
            drop_reasons["empty_context_text"] += 1
            continue
        if not isinstance(qas, list) or not qas:
            drop_reasons["context_without_qas"] += 1
            continue

        context_id = str(raw_context.get("context_id") or f"context_{position}")
        clean_qas: list[dict[str, Any]] = []
        for qa in qas:
            input_qas += 1
            if not isinstance(qa, dict):
                drop_reasons["qa_not_object"] += 1
                continue
            clean, reason, span_repaired = clean_qa(
                qa=qa,
                context_id=context_id,
                text=text,
                metadata_by_id=metadata_by_id,
                seen_ids=seen_ids,
                seen_content=seen_content,
                args=args,
            )
            if clean is None:
                drop_reasons[reason] += 1
                continue
            if span_repaired:
                repair_counts["answer_start_repaired"] += 1
            clean_qas.append(clean)
            source_counts[clean["source"]] += 1
            difficulty_counts[clean["sampling_difficulty"]] += 1

        if not clean_qas:
            drop_reasons["context_all_qas_dropped"] += 1
            continue

        clean_context = {
            "context_id": context_id,
            "text_id": len(cleaned),
            "source": raw_context.get("source") or clean_qas[0].get("source") or "unknown",
            "title": normalize_space(str(raw_context.get("title") or context_id)),
            "text": text,
            "qas": clean_qas,
            "qa_count": len(clean_qas),
        }
        for key in ("squad_index", "squad_indices", "hotpotqa_id", "supporting_titles"):
            value = raw_context.get(key)
            if value not in (None, "", []):
                clean_context[key] = value
        cleaned.append(clean_context)

    summary = {
        "input_contexts": len(raw_contexts),
        "output_contexts": len(cleaned),
        "input_qas": input_qas,
        "kept_qas": sum(len(context["qas"]) for context in cleaned),
        "dropped_qas": input_qas - sum(len(context["qas"]) for context in cleaned),
        "drop_reason_counts": dict(drop_reasons.most_common()),
        "repair_counts": dict(repair_counts.most_common()),
        "source_counts": dict(source_counts.most_common()),
        "difficulty_counts": dict(difficulty_counts.most_common()),
        "questions_metadata_rows": len(metadata_by_id),
    }
    if not cleaned:
        raise RuntimeError(f"No clean contexts survived. Summary: {json.dumps(summary, indent=2)}")
    return cleaned, summary


def shard_contexts(contexts: list[dict[str, Any]], shard_count: int) -> list[list[dict[str, Any]]]:
    if shard_count < 1:
        raise ValueError("--shards must be at least 1.")
    shards: list[list[dict[str, Any]]] = [[] for _ in range(shard_count)]
    loads = [0 for _ in range(shard_count)]
    ordered = sorted(
        contexts,
        key=lambda item: (-len(item.get("qas", []) or []), int(item.get("text_id", 0))),
    )
    for context in ordered:
        index = min(range(shard_count), key=lambda idx: (loads[idx], idx))
        shards[index].append(context)
        loads[index] += len(context.get("qas", []) or [])
    for shard in shards:
        shard.sort(key=lambda item: int(item.get("text_id", 0)))
    return shards


def write_run_instructions(
    path: Path,
    shard_count: int,
    *,
    disable_difficulty_control: bool = False,
    merge_min_sft_rows: int = 15000,
) -> None:
    lines = [
        "SQuAD-only graph-SFT Kaggle run",
        "",
        "Upload the generated zip as a Kaggle Dataset, then run:",
        "",
    ]
    difficulty_arg = " --disable-difficulty-control" if disable_difficulty_control else ""
    merge_difficulty_arg = " --disable-difficulty-control" if disable_difficulty_control else ""
    for index in range(shard_count):
        lines.append(
            "python /kaggle/input/<dataset>/kaggle_run_strict_sft_shard.py "
            f"--shard-index {index} --disable-fastcoref --fail-if-incomplete{difficulty_arg}"
        )
    lines.extend(
        [
            "",
            "The run writes /kaggle/working/question_alignment_strict_shard00."
            if shard_count == 1
            else "Each run writes /kaggle/working/question_alignment_strict_shardXX.",
            "",
            "For long runs, stop gracefully before Kaggle's time limit and save a checkpoint:",
            "",
            "python /kaggle/input/<dataset>/kaggle_run_strict_sft_shard.py "
            f"--shard-index 0 --disable-fastcoref --resume-checkpoint "
            f"--stop-after-seconds 39600{difficulty_arg}",
            "",
            "To continue from a checkpoint uploaded as a separate Kaggle Dataset:",
            "",
            "python /kaggle/input/<dataset>/kaggle_run_strict_sft_shard.py "
            f"--shard-index 0 --disable-fastcoref "
            f"--checkpoint-input /kaggle/input/<checkpoint-dataset>/question_alignment_checkpoint.json "
            f"--resume-checkpoint{difficulty_arg}",
            "",
            "If the checkpoint already contains every context, use --reuse-checkpoint instead of --resume-checkpoint "
            "to rebuild artifacts without rerunning graph extraction.",
            "",
            "Download every shard output, then run:",
            "",
            "python merge_question_alignment_shards.py "
            "--shard-dirs <downloaded_shard_dir> "
            "--output-dir data/squad_graph_sft_merged "
            f"--min-sft-rows {merge_min_sft_rows}{merge_difficulty_arg}",
            "",
            "python report_graph_quality.py "
            f"data/squad_graph_sft_merged --min-sft-rows {merge_min_sft_rows}",
            "",
            "The merge fails rather than padding the corpus with oracle repairs or duplicate questions.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_outputs(
    output_dir: Path,
    contexts: list[dict[str, Any]],
    summary: dict[str, Any],
    shard_count: int,
    *,
    disable_difficulty_control: bool = False,
    merge_min_sft_rows: int = 15000,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    shards = shard_contexts(contexts, shard_count)
    shard_summaries = []
    all_questions: list[dict[str, Any]] = []

    for index, shard in enumerate(shards):
        shard_dir = output_dir / f"kaggle_sft_shard_{index:02d}"
        shard_dir.mkdir(parents=True, exist_ok=True)
        questions = [qa for context in shard for qa in context.get("qas", [])]
        manifest = {
            "shard_index": index,
            "shard_count": shard_count,
            "context_count": len(shard),
            "qa_count": len(questions),
            "context_ids": [context.get("context_id") for context in shard],
            "sft_export_policy": "strict",
            "dataset_policy": "squad_only" if set(summary.get("source_counts", {})) <= {"squad"} else "provided_gold_qa",
            "difficulty_control": "disabled" if disable_difficulty_control else "enabled",
        }
        write_jsonl(shard_dir / "contexts.jsonl", shard)
        write_jsonl(shard_dir / "questions.jsonl", questions)
        (shard_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        write_run_instructions(
            shard_dir / "RUN_INSTRUCTIONS.txt",
            shard_count,
            disable_difficulty_control=disable_difficulty_control,
            merge_min_sft_rows=merge_min_sft_rows,
        )
        shard_summaries.append(
            {
                "shard_index": index,
                "context_count": len(shard),
                "qa_count": len(questions),
                "dir": shard_dir.name,
            }
        )
        all_questions.extend(questions)

    write_jsonl(output_dir / "contexts.jsonl", contexts)
    write_jsonl(output_dir / "questions.jsonl", all_questions)
    write_run_instructions(
        output_dir / "RUN_INSTRUCTIONS.txt",
        shard_count,
        disable_difficulty_control=disable_difficulty_control,
        merge_min_sft_rows=merge_min_sft_rows,
    )

    final_summary = {
        **summary,
        "shard_count": shard_count,
        "shards": shard_summaries,
        "sft_export_policy": "strict",
        "sft_contract": "graph_grounded_gold_question_v1",
        "difficulty_control": "disabled" if disable_difficulty_control else "enabled",
        "merge_min_sft_rows": merge_min_sft_rows,
        "kaggle_runner": "kaggle_run_strict_sft_shard.py",
        "quality_gate": "report_graph_quality.py",
    }
    (output_dir / "summary.json").write_text(
        json.dumps(final_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return final_summary


def safe_replace_path(path: Path, force: bool) -> None:
    if not path.exists():
        return
    if not force:
        raise FileExistsError(f"{path} already exists. Pass --force to replace it.")
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def should_skip_package_file(path: Path) -> bool:
    parts = set(path.parts)
    if "__pycache__" in parts or ".pytest_cache" in parts or ".git" in parts:
        return True
    if path.suffix in {".pyc", ".pyo"}:
        return True
    return False


def iter_package_paths(root: Path, output_dir: Path) -> list[Path]:
    paths: list[Path] = []
    for file_name in PACKAGE_FILES:
        path = root / file_name
        if not path.is_file():
            raise FileNotFoundError(f"Required Kaggle package file is missing: {path}")
        paths.append(path)
    for dir_name in PACKAGE_DIRS:
        directory = root / dir_name
        if directory.is_dir():
            for path in directory.rglob("*"):
                if path.is_file() and not should_skip_package_file(path):
                    paths.append(path)
    for path in output_dir.rglob("*"):
        if path.is_file() and not should_skip_package_file(path):
            paths.append(path)
    return sorted(set(paths), key=lambda item: item.relative_to(root).as_posix())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_package_zip(root: Path, output_dir: Path, output_zip: Path) -> dict[str, Any]:
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    files = iter_package_paths(root, output_dir)
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(root).as_posix())
    return {
        "output_zip": str(output_zip),
        "package_file_count": len(files),
        "package_sha256": sha256_file(output_zip),
    }


def main() -> int:
    args = parse_args()
    root = Path(__file__).resolve().parent
    contexts_path = args.contexts_jsonl
    if not contexts_path.is_absolute():
        contexts_path = root / contexts_path
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_zip = args.output_zip
    if not output_zip.is_absolute():
        output_zip = root / output_zip
    if args.questions_jsonl is not None and not args.questions_jsonl.is_absolute():
        args.questions_jsonl = root / args.questions_jsonl
    args.contexts_jsonl = contexts_path

    safe_replace_path(output_dir, args.force)
    safe_replace_path(output_zip, args.force)

    contexts, summary = clean_contexts(args)
    final_summary = write_outputs(
        output_dir,
        contexts,
        summary,
        args.shards,
        disable_difficulty_control=args.disable_difficulty_control,
        merge_min_sft_rows=args.merge_min_sft_rows,
    )
    package_info = write_package_zip(root, output_dir, output_zip)
    final_summary.update(package_info)
    (output_dir / "summary.json").write_text(
        json.dumps(final_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_zip.with_suffix(output_zip.suffix + ".sha256")).write_text(
        f"{package_info['package_sha256']}  {output_zip.name}\n",
        encoding="utf-8",
    )

    print("Prepared strict SFT Kaggle package:")
    print(f"  contexts: {final_summary['output_contexts']} / {final_summary['input_contexts']}")
    print(f"  qas:      {final_summary['kept_qas']} / {final_summary['input_qas']}")
    print(f"  shards:   {final_summary['shard_count']}")
    print(f"  zip:      {output_zip}")
    print(f"  sha256:   {package_info['package_sha256']}")
    if final_summary["dropped_qas"]:
        print(f"  dropped:  {final_summary['dropped_qas']} {final_summary['drop_reason_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
