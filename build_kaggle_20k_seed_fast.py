from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import subprocess
import sys

import pyarrow.ipc as arrow_ipc

from trainmcq_pipeline.trial_dataset import (
    DIFFICULTY_LABELS,
    _balanced_sample,
    _difficulty_counts,
    _find_answer_start,
    contexts_from_question_rows,
    hotpot_row_to_squad_row,
    infer_squad_sampling_difficulty,
    normalize_space,
    prepare_strict_sft_input_row,
    write_trial_question_set,
)


SOURCE_QUESTION_QUALITY_PRESETS = ("off", "strict", "high_precision")
QUESTION_QUALITY_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "had", "has", "have", "how", "if", "in", "into", "is",
    "it", "its", "of", "on", "or", "the", "their", "this", "these", "those",
    "to", "was", "were", "what", "when", "where", "which", "who", "whom",
    "why", "with",
}
QUESTION_START_BLACKLIST = ("and ", "or ", "but ", "because ")
AWKWARD_HOTPOT_PATTERNS = (
    re.compile(r",\s*(?:is|are|was|were)\s+(?:a|an|the)\b.*,\s*(?:is|are|was|were)\b", re.IGNORECASE),
    re.compile(r"\bwhich\s+(?:is|are|was|were)\s*\?$", re.IGNORECASE),
    re.compile(r"\bwho\s+(?:is|are|was|were)\s*\?$", re.IGNORECASE),
    re.compile(r"\bwhat\s+(?:is|are|was|were)\s*\?$", re.IGNORECASE),
)
INTERROGATIVE_RE = re.compile(
    r"\b(what|which|who|whom|whose|when|where|why|how|by whom|to whom)\b",
    flags=re.IGNORECASE,
)


DEFAULT_SQUAD_CACHE_ROOT = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "datasets"
    / "rajpurkar___squad"
    / "plain_text"
    / "0.0.0"
)
DEFAULT_HOTPOTQA_CACHE_ROOT = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "datasets"
    / "hotpotqa___hotpot_qa"
    / "distractor"
    / "0.0.0"
)


def parse_difficulty_targets(value: str) -> dict[str, int]:
    aliases = {
        "EASY": "EASY",
        "DE": "EASY",
        "MEDIUM": "MEDIUM",
        "TRUNG_BINH": "MEDIUM",
        "TB": "MEDIUM",
        "HARD": "HARD",
        "KHO": "HARD",
    }
    output: dict[str, int] = {}
    for raw_part in str(value or "").split(","):
        part = raw_part.strip()
        if not part:
            continue
        if "=" in part:
            label, count = part.split("=", 1)
        elif ":" in part:
            label, count = part.split(":", 1)
        else:
            raise argparse.ArgumentTypeError(
                "difficulty targets must look like easy=10,medium=10,hard=10"
            )
        key = aliases.get(label.strip().replace("-", "_").replace(" ", "_").upper())
        if key is None:
            raise argparse.ArgumentTypeError(f"unknown difficulty label: {label}")
        number = int(count)
        if number < 0:
            raise argparse.ArgumentTypeError("difficulty target counts must be non-negative")
        output[key] = output.get(key, 0) + number
    if not output:
        raise argparse.ArgumentTypeError("difficulty targets cannot be empty")
    return {label: int(output.get(label, 0)) for label in DIFFICULTY_LABELS}


def default_targets(total: int) -> dict[str, int]:
    base = int(total) // len(DIFFICULTY_LABELS)
    remainder = int(total) % len(DIFFICULTY_LABELS)
    return {
        label: base + (1 if index < remainder else 0)
        for index, label in enumerate(DIFFICULTY_LABELS)
    }


def validate_targets(name: str, targets: dict[str, int], expected_total: int) -> None:
    total = sum(int(value) for value in targets.values())
    if total != int(expected_total):
        raise ValueError(f"{name} difficulty targets sum to {total}, expected {expected_total}.")


def latest_cache_snapshot(root: Path, marker_glob: str) -> Path:
    root = Path(root)
    if root.is_dir() and list(root.glob(marker_glob)):
        return root
    candidates = []
    if root.is_dir():
        for child in root.iterdir():
            if child.is_dir() and list(child.glob(marker_glob)):
                candidates.append(child)
    if not candidates:
        raise FileNotFoundError(
            f"Could not find cached Arrow files under {root} matching {marker_glob!r}."
        )
    return max(candidates, key=lambda path: path.stat().st_mtime)


def iter_arrow_rows(paths: list[Path]):
    for path in paths:
        with Path(path).open("rb") as file:
            reader = arrow_ipc.open_stream(file)
            for batch in reader:
                for row in batch.to_pylist():
                    yield row


def print_progress(prefix: str, count: int, every: int) -> None:
    if every > 0 and count and count % every == 0:
        print(f"{prefix}: scanned {count:,} rows", flush=True)


def clean_source_question(question: object) -> tuple[str, list[str]]:
    text = normalize_space(question)
    fixes = []
    cleaned = re.sub(r"\s+([?!.,;:])", r"\1", text)
    if cleaned != text:
        fixes.append("punctuation_spacing")
    cleaned = re.sub(r"\?+", "?", cleaned)
    if cleaned != text and "punctuation_spacing" not in fixes:
        fixes.append("question_mark_normalized")
    if cleaned and cleaned[0].islower():
        cleaned = cleaned[0].upper() + cleaned[1:]
        fixes.append("initial_capitalized")
    return cleaned, fixes


def question_quality_tokens(value: object) -> list[str]:
    return [
        token
        for token in re.findall(r"[A-Za-z0-9]+", normalize_space(value).casefold())
        if len(token) >= 3 and token not in QUESTION_QUALITY_STOPWORDS
    ]


def phrase_leaks_answer(question: object, answer: object) -> bool:
    question = normalize_space(question).casefold()
    answer = normalize_space(answer).casefold()
    if not question or not answer or len(answer) < 3:
        return False
    return bool(re.search(rf"(?<![\w]){re.escape(answer)}(?![\w])", question))


def source_question_quality_issues(row: dict, *, max_question_chars: int) -> list[str]:
    question = normalize_space(row.get("question", ""))
    answer = normalize_space(row.get("answer", ""))
    issues = []
    if not question:
        issues.append("empty_question")
        return issues
    lowered = question.casefold()
    if not question.endswith("?"):
        issues.append("not_question_mark")
    if len(question) < 12:
        issues.append("too_short_question")
    if len(question) > max_question_chars:
        issues.append("too_long_question")
    if question.count(",") >= 5:
        issues.append("too_many_commas")
    if question.count("(") != question.count(")"):
        issues.append("unbalanced_parentheses")
    if any(pattern.search(question) for pattern in AWKWARD_HOTPOT_PATTERNS):
        issues.append("awkward_hotpot_composition")
    if re.search(r"\b(?:reciepent|sanskirt|famou|inerconnected|eigth|afircan)\b", lowered):
        issues.append("obvious_source_typo")
    if re.search(r"^where\s+\w+\s+(?:hosts?|hosted|features?|contains?)\b", lowered):
        issues.append("malformed_where_question")
    if lowered.startswith(QUESTION_START_BLACKLIST):
        issues.append("bad_question_prefix")
    if not INTERROGATIVE_RE.search(question):
        issues.append("missing_interrogative")
    if phrase_leaks_answer(question, answer):
        issues.append("answer_phrase_leak")
    answer_tokens = set(question_quality_tokens(answer))
    question_tokens = set(question_quality_tokens(question))
    if len(answer_tokens) >= 3 and answer_tokens <= question_tokens:
        issues.append("answer_content_tokens_leak")
    return issues


def passes_source_question_quality(
    row: dict,
    *,
    preset: str,
    max_question_chars: int,
) -> tuple[bool, list[str]]:
    if preset == "off":
        return True, []
    issues = source_question_quality_issues(row, max_question_chars=max_question_chars)
    if preset == "strict":
        issues = [
            issue
            for issue in issues
            if issue not in {
                "too_many_commas",
                "awkward_hotpot_composition",
                "obvious_source_typo",
            }
        ]
    return not issues, issues


def source_question_quality_score(row: dict) -> float:
    question = normalize_space(row.get("question", ""))
    answer = normalize_space(row.get("answer", ""))
    q_tokens = question_quality_tokens(question)
    answer_tokens = set(question_quality_tokens(answer))
    question_tokens = set(q_tokens)
    score = 1.0
    length = len(question)
    if length < 30:
        score -= (30 - length) / 120
    if length > 140:
        score -= min(0.35, (length - 140) / 220)
    if len(q_tokens) > 24:
        score -= min(0.20, (len(q_tokens) - 24) / 120)
    score -= min(0.20, max(0, question.count(",") - 2) * 0.045)
    if ";" in question:
        score -= 0.05
    if question.count("(") or question.count(")"):
        score -= 0.03
    if answer_tokens:
        score -= min(0.25, len(answer_tokens & question_tokens) / max(1, len(answer_tokens)) * 0.18)
    if row.get("source") == "hotpotqa":
        if len(question) > 170:
            score -= 0.10
        if question.count(",") >= 4:
            score -= 0.08
    if not question.endswith("?"):
        score -= 0.20
    if question.casefold().startswith(QUESTION_START_BLACKLIST):
        score -= 0.25
    if any(pattern.search(question) for pattern in AWKWARD_HOTPOT_PATTERNS):
        score -= 0.25
    return round(max(0.0, min(1.0, score)), 4)


def balanced_quality_sample(
    rows: list[dict],
    n_questions: int,
    *,
    seed: int,
    difficulty_targets: dict[str, int],
    allow_backfill: bool,
    source_name: str,
) -> list[dict]:
    if n_questions <= 0:
        return []
    rng = random.Random(seed)
    buckets = {label: [] for label in DIFFICULTY_LABELS}
    for row in rows:
        label = str(row.get("sampling_difficulty") or "MEDIUM").upper()
        if label not in buckets:
            label = "MEDIUM"
        row["source_question_quality_score"] = source_question_quality_score(row)
        buckets[label].append(row)
    for label, bucket in buckets.items():
        rng.shuffle(bucket)
        bucket.sort(
            key=lambda row: (
                -float(row.get("source_question_quality_score", 0.0)),
                len(normalize_space(row.get("question", ""))),
                str(row.get("id", "")),
            )
        )
    selected = []
    shortages = {}
    for label in DIFFICULTY_LABELS:
        requested = int(difficulty_targets.get(label, 0))
        available = len(buckets.get(label, []))
        selected.extend(buckets.get(label, [])[:min(requested, available)])
        if available < requested:
            shortages[label] = {"requested": requested, "available": available}
    if shortages and not allow_backfill:
        available_counts = {label: len(buckets.get(label, [])) for label in DIFFICULTY_LABELS}
        raise ValueError(
            f"Not enough {source_name} rows after quality ranking: "
            f"targets={difficulty_targets}, available={available_counts}."
        )
    if len(selected) < n_questions and allow_backfill:
        selected_ids = {id(row) for row in selected}
        surplus = [
            row
            for label in DIFFICULTY_LABELS
            for row in buckets.get(label, [])
            if id(row) not in selected_ids
        ]
        surplus.sort(
            key=lambda row: (
                -float(row.get("source_question_quality_score", 0.0)),
                len(normalize_space(row.get("question", ""))),
                str(row.get("id", "")),
            )
        )
        selected.extend(surplus[:n_questions - len(selected)])
    if len(selected) < n_questions:
        raise ValueError(f"Only {len(selected)} eligible {source_name} questions; requested {n_questions}.")
    rng.shuffle(selected)
    return selected[:n_questions]


def quality_score_summary(rows: list[dict]) -> dict:
    scores = [
        float(row.get("source_question_quality_score", source_question_quality_score(row)))
        for row in rows
    ]
    if not scores:
        return {"avg": 0.0, "min": 0.0, "p05": 0.0}
    scores = sorted(scores)
    return {
        "avg": round(sum(scores) / len(scores), 4),
        "min": round(scores[0], 4),
        "p05": round(scores[int(len(scores) * 0.05)], 4),
        "p50": round(scores[int(len(scores) * 0.50)], 4),
    }


def content_key(row: dict) -> tuple[str, str, str, str]:
    return (
        normalize_space(row.get("source", "")).casefold(),
        normalize_space(row.get("source_context", row.get("context", ""))).casefold(),
        normalize_space(row.get("question", "")).casefold(),
        normalize_space(row.get("answer", "")).casefold(),
    )


def deduplicate_rows(rows: list[dict]) -> tuple[list[dict], dict]:
    unique = []
    seen_ids = set()
    seen_content = set()
    duplicate_ids = 0
    duplicate_content = 0
    duplicate_examples = []
    for row in rows:
        row_id = str(row.get("id", "") or "")
        row_content_key = content_key(row)
        is_duplicate_id = row_id in seen_ids
        is_duplicate_content = row_content_key in seen_content
        if is_duplicate_id or is_duplicate_content:
            duplicate_ids += int(is_duplicate_id)
            duplicate_content += int(is_duplicate_content)
            if len(duplicate_examples) < 10:
                duplicate_examples.append({
                    "id": row_id,
                    "source": row.get("source", ""),
                    "sampling_difficulty": row.get("sampling_difficulty", ""),
                    "question": row.get("question", ""),
                    "answer": row.get("answer", ""),
                    "duplicate_id": is_duplicate_id,
                    "duplicate_content": is_duplicate_content,
                })
            continue
        unique.append(row)
        seen_ids.add(row_id)
        seen_content.add(row_content_key)
    return unique, {
        "input_rows": len(rows),
        "unique_rows": len(unique),
        "duplicate_id_occurrences": duplicate_ids,
        "duplicate_content_occurrences": duplicate_content,
        "examples": duplicate_examples,
    }


def build_squad_rows(
    *,
    cache_root: Path,
    n_questions: int,
    seed: int,
    min_chars: int,
    max_chars: int,
    difficulty_targets: dict[str, int],
    allow_difficulty_backfill: bool,
    strict_sft_inputs: bool,
    strict_window_sentences: int,
    strict_min_question_overlap: float,
    source_question_quality: str,
    max_question_chars: int,
    quality_ranked_sampling: bool,
    progress_every: int,
) -> tuple[list[dict], dict]:
    snapshot = latest_cache_snapshot(cache_root, "squad-train.arrow")
    paths = [snapshot / "squad-train.arrow"]
    eligible: list[dict] = []
    quality_rejections = Counter()
    question_normalizations = Counter()
    scanned = 0
    for index, row in enumerate(iter_arrow_rows(paths)):
        scanned += 1
        print_progress("SQuAD", scanned, progress_every)
        context = normalize_space(row.get("context", ""))
        question, question_fixes = clean_source_question(row.get("question", ""))
        answers = row.get("answers") or {}
        answer_texts = answers.get("text") or []
        answer = normalize_space(answer_texts[0] if answer_texts else "")
        answer_start = _find_answer_start(context, answer)
        if not (
            min_chars <= len(context) <= max_chars
            and question
            and answer
            and answer_start is not None
        ):
            continue
        item = dict(row)
        item["context"] = context
        item["question"] = question
        if question_fixes:
            item["source_question_normalizations"] = question_fixes
            question_normalizations.update(question_fixes)
        item["answer"] = answer
        item["answer_start"] = answer_start
        item["answers"] = {"text": [answer], "answer_start": [answer_start]}
        item["source"] = "squad"
        item["squad_index"] = index
        item["sampling_difficulty"] = infer_squad_sampling_difficulty(item)
        item["sampling_difficulty_source"] = "squad_pre_alignment_heuristic"
        if strict_sft_inputs:
            item = prepare_strict_sft_input_row(
                item,
                window_sentences=strict_window_sentences,
                min_question_overlap=strict_min_question_overlap,
            )
            if item is None:
                continue
        valid_quality, quality_issues = passes_source_question_quality(
            item,
            preset=source_question_quality,
            max_question_chars=max_question_chars,
        )
        if not valid_quality:
            quality_rejections.update(quality_issues)
            continue
        eligible.append(item)

    deduped_eligible, dedupe_info = deduplicate_rows(eligible)
    if quality_ranked_sampling:
        selected = balanced_quality_sample(
            deduped_eligible,
            n_questions,
            seed=seed,
            difficulty_targets=difficulty_targets,
            allow_backfill=allow_difficulty_backfill,
            source_name="SQuAD",
        )
    else:
        selected = _balanced_sample(
            deduped_eligible,
            n_questions,
            seed=seed,
            difficulty_targets=difficulty_targets,
            allow_backfill=allow_difficulty_backfill,
            source_name="SQuAD",
        )
    return selected, {
        "cache_snapshot": str(snapshot),
        "arrow_files": [str(path) for path in paths],
        "scanned_rows": scanned,
        "eligible_rows": len(eligible),
        "source_question_quality": source_question_quality,
        "quality_ranked_sampling": quality_ranked_sampling,
        "source_question_normalizations": dict(sorted(question_normalizations.items())),
        "source_question_quality_rejections": dict(sorted(quality_rejections.items())),
        "eligible_dedupe": dedupe_info,
        "eligible_difficulty_counts": _difficulty_counts(eligible),
        "eligible_unique_difficulty_counts": _difficulty_counts(deduped_eligible),
        "selected_difficulty_counts": _difficulty_counts(selected),
        "selected_quality_score_summary": quality_score_summary(selected),
    }


def build_hotpotqa_rows(
    *,
    cache_root: Path,
    n_questions: int,
    seed: int,
    min_chars: int,
    max_chars: int,
    context_mode: str,
    require_answer_in_context: bool,
    include_yes_no: bool,
    difficulty_targets: dict[str, int],
    allow_difficulty_backfill: bool,
    strict_sft_inputs: bool,
    strict_window_sentences: int,
    strict_min_question_overlap: float,
    source_question_quality: str,
    max_question_chars: int,
    quality_ranked_sampling: bool,
    progress_every: int,
) -> tuple[list[dict], dict]:
    snapshot = latest_cache_snapshot(cache_root, "hotpot_qa-train*.arrow")
    paths = sorted(snapshot.glob("hotpot_qa-train*.arrow"))
    eligible: list[dict] = []
    quality_rejections = Counter()
    question_normalizations = Counter()
    scanned = 0
    for index, row in enumerate(iter_arrow_rows(paths)):
        scanned += 1
        print_progress("HotpotQA", scanned, progress_every)
        item = hotpot_row_to_squad_row(
            row,
            index,
            context_mode=context_mode,
            require_answer_in_context=require_answer_in_context,
            include_yes_no=include_yes_no,
            min_chars=min_chars,
            max_chars=max_chars,
        )
        if item is None:
            continue
        question, question_fixes = clean_source_question(item.get("question", ""))
        item["question"] = question
        if question_fixes:
            item["source_question_normalizations"] = question_fixes
            question_normalizations.update(question_fixes)
        if strict_sft_inputs:
            item = prepare_strict_sft_input_row(
                item,
                window_sentences=strict_window_sentences,
                min_question_overlap=strict_min_question_overlap,
            )
            if item is None:
                continue
        valid_quality, quality_issues = passes_source_question_quality(
            item,
            preset=source_question_quality,
            max_question_chars=max_question_chars,
        )
        if not valid_quality:
            quality_rejections.update(quality_issues)
            continue
        eligible.append(item)

    deduped_eligible, dedupe_info = deduplicate_rows(eligible)
    if quality_ranked_sampling:
        selected = balanced_quality_sample(
            deduped_eligible,
            n_questions,
            seed=seed,
            difficulty_targets=difficulty_targets,
            allow_backfill=allow_difficulty_backfill,
            source_name="HotpotQA",
        )
    else:
        selected = _balanced_sample(
            deduped_eligible,
            n_questions,
            seed=seed,
            difficulty_targets=difficulty_targets,
            allow_backfill=allow_difficulty_backfill,
            source_name="HotpotQA",
        )
    return selected, {
        "cache_snapshot": str(snapshot),
        "arrow_files": [str(path) for path in paths],
        "scanned_rows": scanned,
        "eligible_rows": len(eligible),
        "source_question_quality": source_question_quality,
        "quality_ranked_sampling": quality_ranked_sampling,
        "source_question_normalizations": dict(sorted(question_normalizations.items())),
        "source_question_quality_rejections": dict(sorted(quality_rejections.items())),
        "eligible_dedupe": dedupe_info,
        "eligible_difficulty_counts": _difficulty_counts(eligible),
        "eligible_unique_difficulty_counts": _difficulty_counts(deduped_eligible),
        "selected_difficulty_counts": _difficulty_counts(selected),
        "selected_quality_score_summary": quality_score_summary(selected),
    }


def duplicate_counts(rows: list[dict]) -> dict:
    ids = Counter(str(row.get("id", "") or "") for row in rows)
    content = Counter(content_key(row) for row in rows)
    return {
        "duplicate_id_occurrences": sum(count - 1 for count in ids.values() if count > 1),
        "duplicate_content_occurrences": sum(count - 1 for count in content.values() if count > 1),
    }


def run_shard_packager(
    *,
    questions_path: Path,
    shard_output_dir: Path,
    shards: int,
    questions_per_shard: int,
    context_mode: str,
    adaptive_short_max_sentences: int,
) -> None:
    command = [
        sys.executable,
        str(Path(__file__).with_name("prepare_kaggle_qa_shards.py")),
        "--input-questions",
        str(questions_path),
        "--supplemental-questions",
        str(questions_path),
        "--output-dir",
        str(shard_output_dir),
        "--shards",
        str(shards),
        "--questions-per-shard",
        str(questions_per_shard),
        "--context-mode",
        context_mode,
        "--adaptive-short-max-sentences",
        str(adaptive_short_max_sentences),
    ]
    print("$ " + " ".join(command), flush=True)
    subprocess.run(command, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a fast offline 20k SQuAD + HotpotQA seed set from HuggingFace "
            "Arrow cache and split it into Kaggle shard packages."
        )
    )
    parser.add_argument("--squad-cache-root", type=Path, default=DEFAULT_SQUAD_CACHE_ROOT)
    parser.add_argument("--hotpotqa-cache-root", type=Path, default=DEFAULT_HOTPOTQA_CACHE_ROOT)
    parser.add_argument("--squad-questions", type=int, default=10000)
    parser.add_argument("--hotpotqa-questions", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--squad-min-chars", type=int, default=300)
    parser.add_argument("--squad-max-chars", type=int, default=1600)
    parser.add_argument("--hotpotqa-min-chars", type=int, default=120)
    parser.add_argument("--hotpotqa-max-chars", type=int, default=3000)
    parser.add_argument("--hotpotqa-context-mode", choices=("supporting", "full"), default="supporting")
    parser.add_argument("--allow-missing-hotpotqa-answer-span", action="store_true")
    parser.add_argument("--include-hotpotqa-yes-no", action="store_true")
    parser.add_argument("--allow-difficulty-backfill", action="store_true")
    parser.add_argument(
        "--squad-difficulty-targets",
        type=parse_difficulty_targets,
        default=None,
    )
    parser.add_argument(
        "--hotpotqa-difficulty-targets",
        type=parse_difficulty_targets,
        default=None,
    )
    parser.add_argument("--strict-sft-inputs", action="store_true", default=True)
    parser.add_argument("--no-strict-sft-inputs", dest="strict_sft_inputs", action="store_false")
    parser.add_argument("--strict-window-sentences", type=int, default=0)
    parser.add_argument("--strict-min-question-overlap", type=float, default=0.20)
    parser.add_argument(
        "--source-question-quality",
        choices=SOURCE_QUESTION_QUALITY_PRESETS,
        default="off",
        help="Prefilter noisy gold questions before balanced sampling.",
    )
    parser.add_argument("--max-question-chars", type=int, default=220)
    parser.add_argument(
        "--quality-ranked-sampling",
        action="store_true",
        help="Select the highest-scored questions inside each source/difficulty bucket.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/train_qwen_squad10k_hotpotqa10k_balanced_strict_20k_dynamic_graph_fast"),
    )
    parser.add_argument(
        "--shard-output-dir",
        type=Path,
        default=Path("data/kaggle_qa_20k_5x4k_dynamic_graph_fast"),
    )
    parser.add_argument("--shards", type=int, default=5)
    parser.add_argument("--questions-per-shard", type=int, default=4000)
    parser.add_argument(
        "--shard-context-mode",
        choices=("restore_source", "preserve_input", "adaptive_short"),
        default="adaptive_short",
    )
    parser.add_argument("--adaptive-short-max-sentences", type=int, default=2)
    parser.add_argument("--skip-shards", action="store_true")
    parser.add_argument("--progress-every", type=int, default=5000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    total_questions = args.squad_questions + args.hotpotqa_questions
    expected_shard_questions = args.shards * args.questions_per_shard
    if total_questions != expected_shard_questions and not args.skip_shards:
        raise ValueError(
            f"Total questions ({total_questions}) must equal shards * questions_per_shard "
            f"({expected_shard_questions}) unless --skip-shards is used."
        )
    if args.output_dir.exists():
        raise FileExistsError(f"Output dir already exists: {args.output_dir}")
    if not args.skip_shards and args.shard_output_dir.exists():
        raise FileExistsError(f"Shard output dir already exists: {args.shard_output_dir}")

    squad_targets = args.squad_difficulty_targets or default_targets(args.squad_questions)
    hotpotqa_targets = args.hotpotqa_difficulty_targets or default_targets(args.hotpotqa_questions)
    validate_targets("SQuAD", squad_targets, args.squad_questions)
    validate_targets("HotpotQA", hotpotqa_targets, args.hotpotqa_questions)

    print("Building SQuAD rows...", flush=True)
    squad_rows, squad_info = build_squad_rows(
        cache_root=args.squad_cache_root,
        n_questions=args.squad_questions,
        seed=args.seed,
        min_chars=args.squad_min_chars,
        max_chars=args.squad_max_chars,
        difficulty_targets=squad_targets,
        allow_difficulty_backfill=args.allow_difficulty_backfill,
        strict_sft_inputs=args.strict_sft_inputs,
        strict_window_sentences=args.strict_window_sentences,
        strict_min_question_overlap=args.strict_min_question_overlap,
        source_question_quality=args.source_question_quality,
        max_question_chars=args.max_question_chars,
        quality_ranked_sampling=args.quality_ranked_sampling,
        progress_every=args.progress_every,
    )
    print("Building HotpotQA rows...", flush=True)
    hotpotqa_rows, hotpotqa_info = build_hotpotqa_rows(
        cache_root=args.hotpotqa_cache_root,
        n_questions=args.hotpotqa_questions,
        seed=args.seed,
        min_chars=args.hotpotqa_min_chars,
        max_chars=args.hotpotqa_max_chars,
        context_mode=args.hotpotqa_context_mode,
        require_answer_in_context=not args.allow_missing_hotpotqa_answer_span,
        include_yes_no=args.include_hotpotqa_yes_no,
        difficulty_targets=hotpotqa_targets,
        allow_difficulty_backfill=args.allow_difficulty_backfill,
        strict_sft_inputs=args.strict_sft_inputs,
        strict_window_sentences=args.strict_window_sentences,
        strict_min_question_overlap=args.strict_min_question_overlap,
        source_question_quality=args.source_question_quality,
        max_question_chars=args.max_question_chars,
        quality_ranked_sampling=args.quality_ranked_sampling,
        progress_every=args.progress_every,
    )

    rows = squad_rows + hotpotqa_rows
    random.Random(args.seed).shuffle(rows)
    duplicates = duplicate_counts(rows)
    if duplicates["duplicate_id_occurrences"] or duplicates["duplicate_content_occurrences"]:
        raise ValueError(f"Duplicate QA rows found before writing: {duplicates}")

    contexts = contexts_from_question_rows(rows)
    bundle = {
        "questions": rows,
        "contexts": contexts,
        "summary": {
            "question_count": len(rows),
            "context_count": len(contexts),
            "source_question_counts": {
                "squad": len(squad_rows),
                "hotpotqa": len(hotpotqa_rows),
            },
            "source_sampling_difficulty_counts": {
                "squad": _difficulty_counts(squad_rows),
                "hotpotqa": _difficulty_counts(hotpotqa_rows),
            },
            "sampling_difficulty_counts": _difficulty_counts(rows),
            "difficulty_targets": {
                "squad": squad_targets,
                "hotpotqa": hotpotqa_targets,
            },
            "strict_sft_inputs": args.strict_sft_inputs,
            "strict_window_sentences": args.strict_window_sentences,
            "strict_min_question_overlap": args.strict_min_question_overlap,
            "source_question_quality": args.source_question_quality,
            "max_question_chars": args.max_question_chars,
            "quality_ranked_sampling": args.quality_ranked_sampling,
            "shard_context_mode": args.shard_context_mode,
            "adaptive_short_max_sentences": args.adaptive_short_max_sentences,
            "source_context_counts": {
                "squad": sum(1 for item in contexts if item.get("source") == "squad"),
                "hotpotqa": sum(1 for item in contexts if item.get("source") == "hotpotqa"),
            },
            "seed": args.seed,
            "hotpotqa_context_mode": args.hotpotqa_context_mode,
            "include_hotpotqa_yes_no": args.include_hotpotqa_yes_no,
            "require_hotpotqa_answer_in_context": not args.allow_missing_hotpotqa_answer_span,
            "duplicates": duplicates,
            "builder": {
                "script": Path(__file__).name,
                "squad": squad_info,
                "hotpotqa": hotpotqa_info,
            },
        },
    }
    info = write_trial_question_set(bundle, args.output_dir)
    print(json.dumps(info, indent=2, ensure_ascii=False), flush=True)

    if not args.skip_shards:
        run_shard_packager(
            questions_path=args.output_dir / "questions.jsonl",
            shard_output_dir=args.shard_output_dir,
            shards=args.shards,
            questions_per_shard=args.questions_per_shard,
            context_mode=args.shard_context_mode,
            adaptive_short_max_sentences=args.adaptive_short_max_sentences,
        )


if __name__ == "__main__":
    main()
