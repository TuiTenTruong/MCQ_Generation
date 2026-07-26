from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re


GENERIC_RELATIONS = {
    "", "attribute", "attribute_of", "be", "count", "date", "do", "has", "have",
    "location", "manual_required", "participant", "related_to", "relation", "value",
}
QUESTION_START_BLACKLIST = ("and ", "or ", "but ", "because ")
INTERROGATIVE_RE = re.compile(
    r"\b(what|which|who|whom|whose|when|where|why|how|by whom|to whom)\b",
    flags=re.IGNORECASE,
)
TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "had", "has", "have", "how", "if", "in", "into", "is",
    "it", "its", "of", "on", "or", "the", "their", "this", "these", "those",
    "to", "was", "were", "what", "when", "where", "which", "who", "whom",
    "why", "with",
}


def normalize_space(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def tokens(value: object) -> list[str]:
    return [
        token.casefold()
        for token in TOKEN_RE.findall(normalize_space(value))
        if len(token) >= 3 and token.casefold() not in STOPWORDS
    ]


def phrase_leaks_answer(question: object, answer: object) -> bool:
    question = normalize_space(question).casefold()
    answer = normalize_space(answer).casefold()
    if not question or not answer or len(answer) < 3:
        return False
    return bool(re.search(rf"(?<![\w]){re.escape(answer)}(?![\w])", question))


def answer_token_leak(question: object, answer: object) -> bool:
    answer_tokens = set(tokens(answer))
    question_tokens = set(tokens(question))
    return len(answer_tokens) >= 3 and answer_tokens <= question_tokens


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def load_rows(input_dirs: list[Path], filename: str) -> list[dict]:
    rows = []
    for directory in input_dirs:
        path = directory / filename
        if not path.is_file():
            continue
        for row in iter_jsonl(path):
            row["_input_dir"] = str(directory)
            rows.append(row)
    return rows


def row_source(row: dict) -> str:
    metadata = row.get("validator_metadata") or {}
    return str(metadata.get("source") or "unknown")


def row_difficulty(row: dict) -> str:
    metadata = row.get("validator_metadata") or {}
    return str(row.get("difficulty") or metadata.get("sampling_difficulty") or "UNKNOWN")


def raw_status(row: dict) -> str:
    metadata = row.get("validator_metadata") or {}
    provenance = metadata.get("provenance") or {}
    raw = provenance.get("raw") or {}
    return str(raw.get("status") or "")


def final_origin(row: dict) -> str:
    metadata = row.get("validator_metadata") or {}
    provenance = metadata.get("provenance") or {}
    final = provenance.get("final") or {}
    return str(final.get("graph_origin") or "")


def filter_reasons(row: dict, *, mode: str, max_question_chars: int) -> list[str]:
    metadata = row.get("validator_metadata") or {}
    question = normalize_space(row.get("target_question", ""))
    answer = normalize_space(metadata.get("target_answer", ""))
    relation = normalize_space(row.get("target_relation", ""))
    reasons = []

    if not question.endswith("?"):
        reasons.append("not_question_mark")
    if len(question) < 12:
        reasons.append("too_short_question")
    if len(question) > max_question_chars:
        reasons.append("too_long_question")
    if question.casefold().startswith(QUESTION_START_BLACKLIST):
        reasons.append("bad_question_prefix")
    if not INTERROGATIVE_RE.search(question):
        reasons.append("missing_interrogative")
    if phrase_leaks_answer(question, answer) or answer_token_leak(question, answer):
        reasons.append("answer_leak")
    if relation in GENERIC_RELATIONS or metadata.get("relation_quality") == "generic_fallback":
        reasons.append("generic_relation")
    if metadata.get("masking_valid") is False:
        reasons.append("invalid_masking")
    if mode in {"raw_clean", "raw_semantic"} and raw_status(row) != "aligned":
        reasons.append("raw_not_clean")
    if mode == "raw_semantic" and final_origin(row) != "qa_converged_subgraph":
        reasons.append("not_raw_converged")
    return reasons


def stable_key(row: dict) -> tuple[str, str, str]:
    return (
        normalize_space(row.get("id", "")),
        normalize_space(row.get("prompt", "")),
        normalize_space(row.get("target_question", "")),
    )


def dedupe_rows(rows: list[dict]) -> tuple[list[dict], int]:
    seen = set()
    output = []
    duplicates = 0
    for row in rows:
        key = stable_key(row)
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        output.append(row)
    return output, duplicates


def balanced_cap(rows: list[dict], cap_per_source_difficulty: int | None) -> list[dict]:
    if not cap_per_source_difficulty:
        return rows
    buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        buckets[(row_source(row), row_difficulty(row))].append(row)
    selected = []
    for key in sorted(buckets):
        selected.extend(buckets[key][:cap_per_source_difficulty])
    return selected


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            clean = {key: value for key, value in row.items() if not key.startswith("_")}
            file.write(json.dumps(clean, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filter merged Kaggle question SFT outputs for final training.")
    parser.add_argument("--input-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--input-filename", default="question_sft_training.jsonl")
    parser.add_argument(
        "--mode",
        choices=("balanced", "raw_clean", "raw_semantic"),
        default="balanced",
        help=(
            "balanced removes surface/noise/generic issues; raw_clean also requires raw graph alignment; "
            "raw_semantic keeps only converged raw graph support."
        ),
    )
    parser.add_argument("--max-question-chars", type=int, default=180)
    parser.add_argument("--cap-per-source-difficulty", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_rows(args.input_dirs, args.input_filename)
    kept = []
    skipped = []
    reason_counts = Counter()
    for row in rows:
        reasons = filter_reasons(row, mode=args.mode, max_question_chars=args.max_question_chars)
        if reasons:
            reason_counts.update(reasons)
            skipped.append({
                "id": row.get("id", ""),
                "source": row_source(row),
                "difficulty": row_difficulty(row),
                "target_question": row.get("target_question", ""),
                "reasons": reasons,
            })
            continue
        kept.append(row)
    kept, duplicate_count = dedupe_rows(kept)
    kept = balanced_cap(kept, args.cap_per_source_difficulty)

    output_path = args.output_dir / "question_sft_training_filtered.jsonl"
    skipped_path = args.output_dir / "question_sft_training_filter_skipped.jsonl"
    write_jsonl(output_path, kept)
    write_jsonl(skipped_path, skipped)

    summary = {
        "input_dirs": [str(path) for path in args.input_dirs],
        "input_rows": len(rows),
        "kept_rows": len(kept),
        "skipped_rows": len(skipped),
        "duplicate_rows_removed": duplicate_count,
        "mode": args.mode,
        "max_question_chars": args.max_question_chars,
        "cap_per_source_difficulty": args.cap_per_source_difficulty,
        "source_counts": dict(sorted(Counter(row_source(row) for row in kept).items())),
        "difficulty_counts": dict(sorted(Counter(row_difficulty(row) for row in kept).items())),
        "source_difficulty_counts": {
            f"{source}/{difficulty}": count
            for (source, difficulty), count in sorted(Counter((row_source(row), row_difficulty(row)) for row in kept).items())
        },
        "raw_status_counts": dict(sorted(Counter(raw_status(row) for row in kept).items())),
        "final_origin_counts": dict(sorted(Counter(final_origin(row) for row in kept).items())),
        "filter_reason_counts": dict(sorted(reason_counts.items())),
        "output_path": str(output_path),
        "skipped_path": str(skipped_path),
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
