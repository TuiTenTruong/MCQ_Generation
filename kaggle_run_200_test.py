from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys


DEFAULT_DATASET_DIR = Path("data/kaggle_qa_20k_5x4k_quality_final2")
DIFFICULTIES = ("EASY", "MEDIUM", "HARD")
SOURCES = ("squad", "hotpotqa")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a balanced TrainMCQ Kaggle question-alignment smoke test."
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Root directory containing TrainMCQ code and the data/ shard folder.",
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--questions", type=int, default=200)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/kaggle/working/question_alignment_200_test")
        if Path("/kaggle/working").exists()
        else Path("local_run_outputs/question_alignment_200_test"),
    )
    parser.add_argument(
        "--subset-dir",
        type=Path,
        default=Path("/kaggle/working/question_alignment_200_test_input")
        if Path("/kaggle/working").exists()
        else Path("local_run_outputs/question_alignment_200_test_input"),
    )
    parser.add_argument("--review-sample-size", type=int, default=50)
    parser.add_argument("--sft-export-policy", choices=("strict", "oracle_assisted"), default="oracle_assisted")
    parser.add_argument("--disable-fastcoref", action="store_true")
    parser.add_argument("--stop-after-seconds", type=float, default=None)
    parser.add_argument("--fail-if-incomplete", action="store_true")
    return parser.parse_args()


def normalize_source(value: object) -> str:
    value = str(value or "").strip().casefold()
    return value if value in SOURCES else "unknown"


def normalize_difficulty(value: object) -> str:
    value = str(value or "").strip().upper()
    return value if value in DIFFICULTIES else "MEDIUM"


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def load_contexts(dataset_dir: Path) -> list[dict]:
    contexts = []
    for shard_dir in sorted(dataset_dir.glob("kaggle_qa_shard_*")):
        path = shard_dir / "contexts.jsonl"
        if not path.is_file():
            continue
        for context in iter_jsonl(path):
            contexts.append(context)
    if not contexts:
        raise FileNotFoundError(f"No shard contexts found under {dataset_dir}")
    return contexts


def bucket_targets(total: int) -> dict[tuple[str, str], int]:
    buckets = [(source, difficulty) for source in SOURCES for difficulty in DIFFICULTIES]
    base = total // len(buckets)
    remainder = total % len(buckets)
    return {
        bucket: base + (1 if index < remainder else 0)
        for index, bucket in enumerate(buckets)
    }


def flatten_qas(contexts: list[dict]) -> list[tuple[tuple[str, str], dict, dict]]:
    rows = []
    for context in contexts:
        for qa in context.get("qas", []) or []:
            source = normalize_source(qa.get("source") or context.get("source"))
            difficulty = normalize_difficulty(qa.get("sampling_difficulty"))
            rows.append(((source, difficulty), context, qa))
    return rows


def select_balanced_qas(contexts: list[dict], total: int) -> list[tuple[dict, dict]]:
    buckets: dict[tuple[str, str], list[tuple[dict, dict]]] = defaultdict(list)
    for bucket, context, qa in flatten_qas(contexts):
        buckets[bucket].append((context, qa))

    targets = bucket_targets(total)
    selected: list[tuple[dict, dict]] = []
    used_ids = set()
    shortages = {}
    for bucket, target in targets.items():
        rows = buckets.get(bucket, [])
        take = min(target, len(rows))
        selected.extend(rows[:take])
        used_ids.update(str(qa.get("id", "")) for _, qa in rows[:take])
        if take < target:
            shortages[bucket] = target - take

    if shortages:
        needed = sum(shortages.values())
        fallback = [
            (context, qa)
            for _, context, qa in flatten_qas(contexts)
            if str(qa.get("id", "")) not in used_ids
        ]
        selected.extend(fallback[:needed])

    if len(selected) < total:
        raise ValueError(f"Only selected {len(selected)} QA rows; requested {total}.")
    return selected[:total]


def build_subset_contexts(selected: list[tuple[dict, dict]]) -> list[dict]:
    grouped: dict[str, dict] = {}
    order = []
    for context, qa in selected:
        context_id = str(context.get("context_id") or f"context_{len(order)}")
        if context_id not in grouped:
            item = dict(context)
            item["qas"] = []
            item["qa_count"] = 0
            grouped[context_id] = item
            order.append(context_id)
        grouped[context_id]["qas"].append(dict(qa))
        grouped[context_id]["qa_count"] = len(grouped[context_id]["qas"])

    subset = []
    for text_id, context_id in enumerate(order):
        item = grouped[context_id]
        item["text_id"] = text_id
        subset.append(item)
    return subset


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_subset(subset_dir: Path, contexts: list[dict]) -> Path:
    subset_dir.mkdir(parents=True, exist_ok=True)
    contexts_path = subset_dir / "contexts.jsonl"
    questions = [qa for context in contexts for qa in context.get("qas", [])]
    write_jsonl(contexts_path, contexts)
    write_jsonl(subset_dir / "questions.jsonl", questions)
    summary = {
        "context_count": len(contexts),
        "question_count": len(questions),
        "source_counts": dict(sorted(Counter(normalize_source(qa.get("source")) for qa in questions).items())),
        "difficulty_counts": dict(sorted(Counter(normalize_difficulty(qa.get("sampling_difficulty")) for qa in questions).items())),
        "source_difficulty_counts": {
            f"{source}/{difficulty}": count
            for (source, difficulty), count in sorted(Counter(
                (normalize_source(qa.get("source")), normalize_difficulty(qa.get("sampling_difficulty")))
                for qa in questions
            ).items())
        },
    }
    (subset_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return contexts_path


def run_pipeline(args: argparse.Namespace, contexts_path: Path, expected_contexts: int) -> None:
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("TRAINMCQ_USE_REBEL", "0")
    env.setdefault("TRAINMCQ_ALLOW_MODEL_DOWNLOADS", "0")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRAINMCQ_RELEASE_FASTCOREF_AFTER_PREPROCESS", "1")
    env.setdefault("TRAINMCQ_RELEASE_REBEL_AFTER_TRIPLES", "1")
    if args.disable_fastcoref:
        env["TRAINMCQ_USE_FASTCOREF"] = "0"

    command = [
        sys.executable,
        str(args.input_root / "run_question_alignment_smoke.py"),
        "--sample-source",
        "trial",
        "--contexts-jsonl",
        str(contexts_path),
        "--output-dir",
        str(args.output_dir),
        "--review-sample-size",
        str(args.review_sample_size),
        "--sft-export-policy",
        args.sft_export_policy,
        "--continue-on-context-error",
        "--expected-contexts",
        str(expected_contexts),
    ]
    if args.stop_after_seconds is not None:
        command.extend(["--stop-after-seconds", str(args.stop_after_seconds)])
    if args.fail_if_incomplete:
        command.append("--fail-if-incomplete")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print("$ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=args.input_root, env=env, check=True)


def main() -> None:
    args = parse_args()
    args.input_root = args.input_root.resolve()
    dataset_dir = args.dataset_dir
    if not dataset_dir.is_absolute():
        dataset_dir = args.input_root / dataset_dir
    contexts = load_contexts(dataset_dir)
    selected = select_balanced_qas(contexts, args.questions)
    subset_contexts = build_subset_contexts(selected)
    contexts_path = write_subset(args.subset_dir, subset_contexts)
    run_pipeline(args, contexts_path, expected_contexts=len(subset_contexts))
    print(f"Done. Output: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
