from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def row_source(row: dict[str, Any]) -> str:
    metadata = row.get("validator_metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    difficulty_features = metadata.get("difficulty_features")
    if not isinstance(difficulty_features, dict):
        difficulty_features = {}
    for source in (row, metadata, difficulty_features):
        for key in ("source", "source_dataset", "dataset_source"):
            value = source.get(key)
            if value:
                return str(value).lower()
    return "unknown"


def row_difficulty(row: dict[str, Any]) -> str:
    return str(row.get("difficulty") or row.get("sampling_difficulty") or "UNKNOWN").upper()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not row.get("prompt") or not row.get("target_question"):
                raise ValueError(f"Missing prompt/target_question at line {line_number}: {path}")
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def quota(total: int, keys: list[tuple[str, str]]) -> dict[tuple[str, str], int]:
    base = total // len(keys)
    remainder = total % len(keys)
    quotas: dict[tuple[str, str], int] = {}
    for index, key in enumerate(keys):
        quotas[key] = base + (1 if index < remainder else 0)
    return quotas


def sample_balanced(rows: list[dict[str, Any]], total: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[(row_source(row), row_difficulty(row))].append(row)

    desired_keys = [
        ("squad", "UNCONTROLLED"),
        ("squad", "EASY"),
        ("squad", "MEDIUM"),
        ("squad", "HARD"),
        ("hotpotqa", "EASY"),
        ("hotpotqa", "MEDIUM"),
        ("hotpotqa", "HARD"),
    ]
    available_keys = [key for key in desired_keys if buckets.get(key)]
    if not available_keys:
        fallback = list(rows)
        rng.shuffle(fallback)
        return fallback[:total]

    selected: list[dict[str, Any]] = []
    remaining: list[dict[str, Any]] = []
    for key, key_quota in quota(total, available_keys).items():
        bucket = list(buckets[key])
        rng.shuffle(bucket)
        selected.extend(bucket[: min(key_quota, len(bucket))])
        remaining.extend(bucket[min(key_quota, len(bucket)) :])
    for key, bucket in buckets.items():
        if key not in available_keys:
            remaining.extend(bucket)

    if len(selected) < total:
        rng.shuffle(remaining)
        selected.extend(remaining[: total - len(selected)])
    selected = selected[:total]
    rng.shuffle(selected)
    return selected


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    source_counts = Counter(row_source(row) for row in rows)
    difficulty_counts = Counter(row_difficulty(row) for row in rows)
    pair_counts = Counter((row_source(row), row_difficulty(row)) for row in rows)
    return {
        "rows": len(rows),
        "source_counts": dict(sorted(source_counts.items())),
        "difficulty_counts": dict(sorted(difficulty_counts.items())),
        "source_difficulty_counts": {
            f"{source}:{difficulty}": count for (source, difficulty), count in sorted(pair_counts.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a balanced SFT JSONL subset.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--total", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = load_jsonl(Path(args.input))
    selected = sample_balanced(rows, total=args.total, seed=args.seed)
    output_path = Path(args.output)
    write_jsonl(output_path, selected)
    summary = summarize(selected)
    summary_path = output_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved: {output_path}")
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
