from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import zipfile


DEFAULT_INPUT = Path("data/traindataset/questions.jsonl")
DEFAULT_SUPPLEMENTAL_INPUT = Path(
    "data/train_qwen_squad7500_hotpotqa7500_balanced_strict_15k/questions.jsonl"
)
DEFAULT_OUTPUT = Path("data/kaggle_qa_50k_10x5k_full_context_dedup")
QA_METADATA_KEYS = (
    "source",
    "dataset_source",
    "hotpotqa_id",
    "hotpotqa_index",
    "hotpotqa_level",
    "hotpotqa_type",
    "supporting_titles",
    "sampling_difficulty",
    "sampling_difficulty_source",
    "strict_input_quality_score",
)
CONTEXT_MODES = ("restore_source", "preserve_input", "adaptive_short")
SHORT_CONTEXT_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "had", "has", "have", "how", "if", "in", "into", "is",
    "it", "its", "of", "on", "or", "the", "their", "this", "these", "to",
    "was", "were", "what", "when", "where", "which", "who", "why", "with",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Restore source contexts in the 50k QA seed and create ten "
            "context-safe Kaggle packages with exactly 5,000 QA rows each."
        )
    )
    parser.add_argument("--input-questions", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--supplemental-questions",
        type=Path,
        default=DEFAULT_SUPPLEMENTAL_INPUT,
        help="Secondary QA pool used only to replace duplicate primary records.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--shards", type=int, default=10)
    parser.add_argument("--questions-per-shard", type=int, default=5000)
    parser.add_argument(
        "--context-mode",
        choices=CONTEXT_MODES,
        default="restore_source",
        help=(
            "restore_source uses full source_context, preserve_input keeps the "
            "already-cropped context, and adaptive_short keeps the answer sentence "
            "plus question-linked support sentences."
        ),
    )
    parser.add_argument(
        "--adaptive-short-max-sentences",
        type=int,
        default=4,
        help="Maximum sentences kept by --context-mode adaptive_short.",
    )
    return parser.parse_args()


def normalize_space(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def canonical_text(value: object) -> str:
    return normalize_space(value).casefold()


def stable_hash(value: str, *, prefix: str = "") -> str:
    digest = hashlib.sha1(value.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}" if prefix else digest


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def answer_text(row: dict) -> str:
    answer = str(row.get("answer", "") or "")
    if answer:
        return answer
    answers = row.get("answers") or {}
    texts = answers.get("text") or []
    return str(texts[0]) if texts else ""


def content_words(value: object) -> set[str]:
    return {
        token
        for token in re.findall(r"[A-Za-z0-9]+", normalize_space(value).casefold())
        if len(token) >= 3 and token not in SHORT_CONTEXT_STOPWORDS
    }


def sentence_spans(text: str) -> list[tuple[int, int]]:
    text = str(text or "")
    spans = []
    start = 0
    for match in re.finditer(r"(?<=[.!?])\s+", text):
        end = match.start()
        if normalize_space(text[start:end]):
            spans.append((start, end))
        start = match.end()
    if normalize_space(text[start:]):
        spans.append((start, len(text)))
    return spans or [(0, len(text))]


def find_answer_start(context: str, answer: str) -> int | None:
    context = str(context or "")
    answer = str(answer or "")
    if not context or not answer:
        return None
    start = context.find(answer)
    if start >= 0:
        return start
    match = re.search(re.escape(answer), context, flags=re.IGNORECASE)
    return match.start() if match else None


def answer_sentence_index(spans: list[tuple[int, int]], answer_start: int, answer: str) -> int | None:
    answer_end = answer_start + len(answer)
    for index, (start, end) in enumerate(spans):
        if start <= answer_start < end or start < answer_end <= end:
            return index
    return None


def adaptive_short_context(row: dict, answer: str) -> tuple[str, int, dict]:
    """Keep compact evidence: answer sentence plus question-linked support sentences."""
    cropped_context = str(row.get("context", "") or "")
    source_context = str(row.get("source_context", "") or cropped_context)
    source_start = row.get("source_answer_start")
    try:
        source_start = int(source_start)
    except (TypeError, ValueError):
        source_start = find_answer_start(source_context, answer)
    if source_start is None or source_start < 0:
        raise ValueError("missing answer span for adaptive short context")
    if source_context[source_start:source_start + len(answer)] != answer:
        repaired = find_answer_start(source_context, answer)
        if repaired is None:
            raise ValueError("answer not found in source context for adaptive short context")
        source_start = repaired

    spans = sentence_spans(source_context)
    answer_index = answer_sentence_index(spans, source_start, answer)
    if answer_index is None:
        raise ValueError("answer sentence not found for adaptive short context")

    question_tokens = content_words(row.get("question", "")) - content_words(answer)
    scored = []
    for index, (start, end) in enumerate(spans):
        if index == answer_index:
            continue
        sentence = source_context[start:end]
        tokens = content_words(sentence)
        overlap = len(tokens & question_tokens)
        if overlap <= 0:
            continue
        score = overlap / max(1, len(question_tokens))
        scored.append((score, overlap, -abs(index - answer_index), index))

    max_sentences = max(1, int(row.get("_adaptive_short_max_sentences", 4) or 4))
    extra_limit = max(0, max_sentences - 1)
    selected = {answer_index}
    for _, _, _, index in sorted(scored, reverse=True)[:extra_limit]:
        selected.add(index)

    pieces = []
    new_answer_start = None
    offset = 0
    for index in sorted(selected):
        start, end = spans[index]
        sentence = source_context[start:end].strip()
        if not sentence:
            continue
        if pieces:
            offset += 1
        if index == answer_index:
            new_answer_start = offset + max(0, source_start - start)
        pieces.append(sentence)
        offset += len(sentence)

    context = "\n".join(pieces)
    if new_answer_start is None or context[new_answer_start:new_answer_start + len(answer)] != answer:
        raise ValueError("invalid rebased answer span for adaptive short context")
    return context, new_answer_start, {
        "adaptive_short_context_sentence_count": len(pieces),
        "adaptive_short_context_selected_sentence_indices": sorted(selected),
        "source_context_length": len(source_context),
        "input_context_length": len(cropped_context),
    }


def select_context(row: dict, line_number: int, *, context_mode: str, max_sentences: int) -> tuple[str, int, dict]:
    answer = answer_text(row)
    if context_mode == "restore_source":
        context = str(row.get("source_context", "") or row.get("context", "") or "")
        answer_start = row.get("source_answer_start", row.get("answer_start"))
        mode_info = {"context_mode_for_graph": "source_context_restored"}
    elif context_mode == "preserve_input":
        context = str(row.get("context", "") or "")
        answer_start = row.get("answer_start")
        mode_info = {"context_mode_for_graph": "input_context_preserved"}
    elif context_mode == "adaptive_short":
        working = dict(row)
        working["_adaptive_short_max_sentences"] = max_sentences
        try:
            context, answer_start, mode_info = adaptive_short_context(working, answer)
            mode_info["context_mode_for_graph"] = "adaptive_short_context"
            return context, answer_start, mode_info
        except ValueError:
            context = str(row.get("context", "") or "")
            answer_start = row.get("answer_start")
            mode_info = {"context_mode_for_graph": "adaptive_short_context_fallback_input"}
    else:
        raise ValueError(f"Unknown context mode: {context_mode}")

    try:
        answer_start = int(answer_start)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Row {line_number} has an invalid answer start: {answer_start!r}"
        ) from exc
    if answer_start < 0 or context[answer_start:answer_start + len(answer)] != answer:
        repaired = find_answer_start(context, answer)
        if repaired is None:
            raise ValueError(f"Row {line_number} has an invalid answer span for {answer!r}.")
        answer_start = repaired
    mode_info.setdefault("source_context_length", len(str(row.get("source_context", "") or context)))
    mode_info.setdefault("input_context_length", len(str(row.get("context", "") or "")))
    return context, answer_start, mode_info


def restore_source_context(
    row: dict,
    line_number: int,
    *,
    context_mode: str = "restore_source",
    adaptive_short_max_sentences: int = 4,
) -> dict:
    item = dict(row)
    cropped_context = str(item.get("context", "") or "")
    answer = answer_text(item)
    context, source_start, mode_info = select_context(
        item,
        line_number,
        context_mode=context_mode,
        max_sentences=adaptive_short_max_sentences,
    )

    if not context or not item.get("question") or not answer:
        raise ValueError(f"Row {line_number} has an empty context/question/answer.")
    if source_start < 0 or context[source_start:source_start + len(answer)] != answer:
        raise ValueError(
            f"Row {line_number} has an invalid restored answer span for {answer!r}."
        )

    item["context"] = context
    item["answer"] = answer
    item["answer_start"] = source_start
    item["answers"] = {"text": [answer], "answer_start": [source_start]}
    item["dataset_source"] = str(item.get("source", "") or "")
    item.update(mode_info)
    item["seed_cropped_context_length"] = len(cropped_context)
    item["graph_context_length"] = len(context)
    # The selected context is now canonical; avoid storing it twice in every row.
    item.pop("source_context", None)
    item.pop("source_answer_start", None)
    return item


def load_questions(
    path: Path,
    *,
    context_mode: str = "restore_source",
    adaptive_short_max_sentences: int = 4,
) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Input questions JSONL not found: {path}")
    rows = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Row {line_number} is not a JSON object.")
            rows.append(restore_source_context(
                value,
                line_number,
                context_mode=context_mode,
                adaptive_short_max_sentences=adaptive_short_max_sentences,
            ))
    return rows


def context_group_key(row: dict) -> tuple[str, str]:
    return (
        canonical_text(row.get("source", "")),
        canonical_text(row.get("context", "")),
    )


def content_key(row: dict) -> tuple[str, str, str, str]:
    return (
        canonical_text(row.get("source", "")),
        canonical_text(row.get("context", "")),
        canonical_text(row.get("question", "")),
        canonical_text(row.get("answer", "")),
    )


def source_difficulty_key(row: dict) -> tuple[str, str]:
    return (
        str(row.get("source", "") or "unknown"),
        str(row.get("sampling_difficulty", "") or "UNKNOWN"),
    )


def deduplicate_and_refill(
    primary_rows: list[dict],
    supplemental_rows: list[dict],
    *,
    expected_count: int,
) -> tuple[list[dict], dict]:
    selected = []
    seen_ids = set()
    seen_content = set()
    removed_by_bucket = Counter()
    duplicate_examples = []

    for row in primary_rows:
        row_id = str(row.get("id", "") or "")
        key = content_key(row)
        if row_id in seen_ids or key in seen_content:
            removed_by_bucket[source_difficulty_key(row)] += 1
            if len(duplicate_examples) < 10:
                duplicate_examples.append({
                    "id": row_id,
                    "source": row.get("source", ""),
                    "sampling_difficulty": row.get("sampling_difficulty", ""),
                    "question": row.get("question", ""),
                })
            continue
        selected.append(row)
        seen_ids.add(row_id)
        seen_content.add(key)

    replacement_counts = Counter()
    replacement_actual_counts = Counter()
    for row in supplemental_rows:
        bucket = source_difficulty_key(row)
        if replacement_counts[bucket] >= removed_by_bucket[bucket]:
            continue
        row_id = str(row.get("id", "") or "")
        key = content_key(row)
        if row_id in seen_ids or key in seen_content:
            continue
        selected.append(row)
        seen_ids.add(row_id)
        seen_content.add(key)
        replacement_counts[bucket] += 1
        replacement_actual_counts[bucket] += 1
        if len(selected) == expected_count:
            break

    fallback_replacements = []
    missing_slots = [
        bucket
        for bucket, required in removed_by_bucket.items()
        for _ in range(required - replacement_counts[bucket])
    ]
    for missing_source, missing_difficulty in missing_slots:
        candidates = []
        for row in supplemental_rows:
            row_id = str(row.get("id", "") or "")
            key = content_key(row)
            if row_id in seen_ids or key in seen_content:
                continue
            source, difficulty = source_difficulty_key(row)
            if difficulty == missing_difficulty:
                priority = 0
            elif source == missing_source:
                priority = 1
            else:
                priority = 2
            candidates.append((priority, row_id, row))
        if not candidates:
            break
        _, _, row = min(candidates, key=lambda item: (item[0], item[1]))
        row_id = str(row.get("id", "") or "")
        key = content_key(row)
        actual_bucket = source_difficulty_key(row)
        selected.append(row)
        seen_ids.add(row_id)
        seen_content.add(key)
        replacement_counts[(missing_source, missing_difficulty)] += 1
        replacement_actual_counts[actual_bucket] += 1
        fallback_replacements.append({
            "missing_bucket": f"{missing_source}/{missing_difficulty}",
            "actual_bucket": f"{actual_bucket[0]}/{actual_bucket[1]}",
            "replacement_id": row_id,
        })

    missing = {
        f"{source}/{difficulty}": removed_by_bucket[(source, difficulty)] - replacement_counts[(source, difficulty)]
        for source, difficulty in removed_by_bucket
        if removed_by_bucket[(source, difficulty)] != replacement_counts[(source, difficulty)]
    }
    if missing or len(selected) != expected_count:
        raise ValueError(
            f"Could not refill duplicate buckets exactly: missing={missing}, "
            f"selected={len(selected)}, expected={expected_count}."
        )
    return selected, {
        "primary_count": len(primary_rows),
        "primary_duplicates_removed": sum(removed_by_bucket.values()),
        "removed_by_source_difficulty": {
            f"{source}/{difficulty}": count
            for (source, difficulty), count in sorted(removed_by_bucket.items())
        },
        "supplemental_count": len(supplemental_rows),
        "supplemental_replacements_used": sum(replacement_counts.values()),
        "replacement_counts": {
            f"{source}/{difficulty}": count
            for (source, difficulty), count in sorted(replacement_counts.items())
        },
        "replacement_actual_counts": {
            f"{source}/{difficulty}": count
            for (source, difficulty), count in sorted(replacement_actual_counts.items())
        },
        "fallback_replacements": fallback_replacements,
        "duplicate_examples": duplicate_examples,
        "final_count": len(selected),
    }


def qa_record(row: dict) -> dict:
    qa = {
        "id": str(row.get("id", "") or ""),
        "question": str(row.get("question", "") or ""),
        "answer": str(row.get("answer", "") or ""),
        "answer_start": int(row.get("answer_start", -1)),
        "answers": row.get("answers") or {},
        "answer_span_ner": str(row.get("answer_span_ner", "") or ""),
        "squad_index": int(row.get("squad_index", -1)),
    }
    for key in QA_METADATA_KEYS:
        value = row.get(key)
        if value not in (None, "", []):
            qa[key] = value
    return qa


def build_context_groups(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str], dict] = {}
    order: list[tuple[str, str]] = []
    for row in rows:
        key = context_group_key(row)
        if key not in grouped:
            source = str(row.get("source", "") or "")
            context = str(row.get("context", "") or "")
            grouped[key] = {
                "context_id": stable_hash(
                    f"{source.casefold()}\n{canonical_text(context)}",
                    prefix="context",
                ),
                "text_id": len(order),
                "source": source,
                "squad_index": int(row.get("squad_index", -1)),
                "squad_indices": [],
                "title": str(row.get("title", "") or ""),
                "text": context,
                "qas": [],
            }
            order.append(key)
        grouped[key]["qas"].append(qa_record(row))
        grouped[key]["squad_indices"].append(int(row.get("squad_index", -1)))

    contexts = []
    for key in order:
        context = grouped[key]
        context["squad_indices"] = list(dict.fromkeys(context["squad_indices"]))
        context["qa_count"] = len(context["qas"])
        contexts.append(context)
    return contexts


def group_tie_key(context: dict) -> str:
    return hashlib.sha1(
        f"{context.get('source', '')}\n{context.get('context_id', '')}".encode("utf-8")
    ).hexdigest()


def partition_contexts(
    contexts: list[dict],
    *,
    shard_count: int,
    questions_per_shard: int,
) -> list[list[dict]]:
    expected_questions = shard_count * questions_per_shard
    actual_questions = sum(len(context["qas"]) for context in contexts)
    if actual_questions != expected_questions:
        raise ValueError(
            f"Expected {expected_questions} QA rows, found {actual_questions}."
        )

    bins: list[list[dict]] = [[] for _ in range(shard_count)]
    loads = [0] * shard_count
    multi = sorted(
        (context for context in contexts if len(context["qas"]) > 1),
        key=lambda context: (-len(context["qas"]), group_tie_key(context)),
    )
    singles = sorted(
        (context for context in contexts if len(context["qas"]) == 1),
        key=group_tie_key,
    )

    for context in multi:
        weight = len(context["qas"])
        candidates = [
            index
            for index, load in enumerate(loads)
            if load + weight <= questions_per_shard
        ]
        if not candidates:
            raise ValueError(
                f"Could not place context {context['context_id']} with {weight} QA rows."
            )
        target = min(candidates, key=lambda index: (loads[index], index))
        bins[target].append(context)
        loads[target] += weight

    single_cursor = 0
    for index in range(shard_count):
        needed = questions_per_shard - loads[index]
        selected = singles[single_cursor:single_cursor + needed]
        if len(selected) != needed:
            raise ValueError("Not enough singleton contexts to fill all shards exactly.")
        bins[index].extend(selected)
        loads[index] += len(selected)
        single_cursor += len(selected)

    if single_cursor != len(singles):
        raise ValueError(f"{len(singles) - single_cursor} singleton contexts were not assigned.")
    if any(load != questions_per_shard for load in loads):
        raise ValueError(f"Shard QA counts are not exact: {loads}")
    return bins


def write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def flattened_questions(contexts: list[dict], questions_by_id: dict[str, dict]):
    for context in contexts:
        for qa in context["qas"]:
            yield questions_by_id[qa["id"]]


def count_context_rows(contexts: list[dict]) -> dict:
    questions = [qa for context in contexts for qa in context["qas"]]
    lengths = [len(str(context.get("text", "") or "")) for context in contexts]
    qa_lengths = [int(context.get("qa_count", len(context.get("qas", [])))) for context in contexts]
    return {
        "question_count": len(questions),
        "context_count": len(contexts),
        "context_length_summary": {
            "avg": round(sum(lengths) / max(1, len(lengths)), 2),
            "min": min(lengths) if lengths else 0,
            "max": max(lengths) if lengths else 0,
            "p95": sorted(lengths)[int(len(lengths) * 0.95)] if lengths else 0,
        },
        "qa_per_context_summary": {
            "avg": round(sum(qa_lengths) / max(1, len(qa_lengths)), 2),
            "min": min(qa_lengths) if qa_lengths else 0,
            "max": max(qa_lengths) if qa_lengths else 0,
        },
        "source_question_counts": dict(sorted(Counter(
            str(qa.get("source", "") or "unknown") for qa in questions
        ).items())),
        "sampling_difficulty_counts": dict(sorted(Counter(
            str(qa.get("sampling_difficulty", "") or "UNKNOWN") for qa in questions
        ).items())),
        "source_difficulty_counts": {
            source: dict(sorted(counts.items()))
            for source, counts in sorted(_source_difficulty_counts(questions).items())
        },
    }


def _source_difficulty_counts(questions: list[dict]) -> dict[str, Counter]:
    output: dict[str, Counter] = {}
    for qa in questions:
        source = str(qa.get("source", "") or "unknown")
        difficulty = str(qa.get("sampling_difficulty", "") or "UNKNOWN")
        output.setdefault(source, Counter())[difficulty] += 1
    return output


def duplicate_counts(rows: list[dict]) -> dict:
    ids = Counter(str(row.get("id", "") or "") for row in rows)
    full_keys = Counter(
        (
            canonical_text(row.get("source", "")),
            canonical_text(row.get("context", "")),
            canonical_text(row.get("question", "")),
            canonical_text(row.get("answer", "")),
        )
        for row in rows
    )
    return {
        "duplicate_id_occurrences": sum(count - 1 for count in ids.values() if count > 1),
        "duplicate_content_occurrences": sum(
            count - 1 for count in full_keys.values() if count > 1
        ),
    }


def validate_no_context_overlap(shards: list[list[dict]]) -> dict:
    owners: dict[str, int] = {}
    overlaps = []
    for shard_index, contexts in enumerate(shards):
        for context in contexts:
            context_id = context["context_id"]
            previous = owners.setdefault(context_id, shard_index)
            if previous != shard_index:
                overlaps.append({
                    "context_id": context_id,
                    "first_shard": previous,
                    "second_shard": shard_index,
                })
    return {
        "passed": not overlaps,
        "overlap_count": len(overlaps),
        "examples": overlaps[:10],
    }


def write_package(
    output_root: Path,
    shard_index: int,
    shard_count: int,
    contexts: list[dict],
    questions_by_id: dict[str, dict],
    *,
    context_mode: str,
) -> tuple[dict, Path]:
    shard_name = f"kaggle_qa_shard_{shard_index:02d}"
    shard_dir = output_root / shard_name
    shard_dir.mkdir(parents=True, exist_ok=False)
    contexts_path = shard_dir / "contexts.jsonl"
    questions_path = shard_dir / "questions.jsonl"
    manifest_path = shard_dir / "manifest.json"
    instructions_path = shard_dir / "RUN_INSTRUCTIONS.txt"

    write_jsonl(contexts_path, contexts)
    write_jsonl(questions_path, flattened_questions(contexts, questions_by_id))
    counts = count_context_rows(contexts)
    manifest = {
        "shard_index": shard_index,
        "shard_count": shard_count,
        "dataset_stage": "qa_seed_for_context_graph_and_qa_subgraph_alignment",
        "context_mode": context_mode,
        **counts,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    instructions_path.write_text(
        "Place contexts.jsonl and questions.jsonl in the same Kaggle input directory.\n"
        "Run from the TrainMCQ code directory:\n\n"
        "python run_question_alignment_smoke.py "
        "--sample-source trial "
        "--contexts-jsonl /kaggle/input/YOUR_DATASET/contexts.jsonl "
        "--output-dir /kaggle/working/question_alignment_output\n\n"
        f"Expected QA rows: {counts['question_count']}\n"
        f"Expected context rows: {counts['context_count']}\n",
        encoding="utf-8",
    )

    package_dir = output_root / "packages"
    package_dir.mkdir(parents=True, exist_ok=True)
    zip_path = package_dir / f"{shard_name}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in (contexts_path, questions_path, manifest_path, instructions_path):
            archive.write(path, arcname=path.name)

    file_info = {
        **manifest,
        "directory": str(shard_dir),
        "package": str(zip_path),
        "contexts_bytes": contexts_path.stat().st_size,
        "questions_bytes": questions_path.stat().st_size,
        "package_bytes": zip_path.stat().st_size,
        "contexts_sha256": sha256_file(contexts_path),
        "questions_sha256": sha256_file(questions_path),
        "package_sha256": sha256_file(zip_path),
    }
    return file_info, zip_path


def main() -> None:
    args = parse_args()
    if args.shards <= 0 or args.questions_per_shard <= 0:
        raise ValueError("--shards and --questions-per-shard must be positive.")
    if args.output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists; choose a new path: {args.output_dir}"
        )

    expected = args.shards * args.questions_per_shard
    primary_rows = load_questions(
        args.input_questions,
        context_mode=args.context_mode,
        adaptive_short_max_sentences=args.adaptive_short_max_sentences,
    )
    supplemental_rows = load_questions(
        args.supplemental_questions,
        context_mode=args.context_mode,
        adaptive_short_max_sentences=args.adaptive_short_max_sentences,
    )
    rows, preparation = deduplicate_and_refill(
        primary_rows,
        supplemental_rows,
        expected_count=expected,
    )
    questions_by_id = {str(row.get("id", "") or ""): row for row in rows}
    if len(questions_by_id) != len(rows):
        raise ValueError("Question IDs are not unique.")

    contexts = build_context_groups(rows)
    shards = partition_contexts(
        contexts,
        shard_count=args.shards,
        questions_per_shard=args.questions_per_shard,
    )
    overlap_check = validate_no_context_overlap(shards)
    if not overlap_check["passed"]:
        raise ValueError(f"Context leakage across shards: {overlap_check}")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    shard_manifests = []
    for shard_index, shard_contexts in enumerate(shards):
        manifest, _ = write_package(
            args.output_dir,
            shard_index,
            args.shards,
            shard_contexts,
            questions_by_id,
            context_mode=args.context_mode,
        )
        shard_manifests.append(manifest)

    summary = {
        "input_questions": str(args.input_questions),
        "supplemental_questions": str(args.supplemental_questions),
        "output_dir": str(args.output_dir),
        "dataset_stage": "qa_seed_for_context_graph_and_qa_subgraph_alignment",
        "context_mode": args.context_mode,
        "adaptive_short_max_sentences": args.adaptive_short_max_sentences,
        "question_count": len(rows),
        "context_count": len(contexts),
        "context_length_summary": count_context_rows(contexts)["context_length_summary"],
        "qa_per_context_summary": count_context_rows(contexts)["qa_per_context_summary"],
        "shard_count": args.shards,
        "questions_per_shard": args.questions_per_shard,
        "preparation": preparation,
        "source_question_counts": dict(sorted(Counter(
            str(row.get("source", "") or "unknown") for row in rows
        ).items())),
        "sampling_difficulty_counts": dict(sorted(Counter(
            str(row.get("sampling_difficulty", "") or "UNKNOWN") for row in rows
        ).items())),
        "duplicates": duplicate_counts(rows),
        "context_overlap_check": overlap_check,
        "shards": shard_manifests,
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "summary": str(summary_path),
        "question_count": len(rows),
        "context_count": len(contexts),
        "packages": [manifest["package"] for manifest in shard_manifests],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
