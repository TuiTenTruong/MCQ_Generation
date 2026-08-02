from __future__ import annotations

import argparse
import collections
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export strict question-generation SFT data from raw graph artifacts."
    )
    parser.add_argument("--raw-graphs", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--policy", choices=("strict",), default="strict")
    parser.add_argument("--review-sample-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--write-splits", action="store_true")
    parser.add_argument("--validation-ratio", type=float, default=0.05)
    parser.add_argument("--test-ratio", type=float, default=0.05)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--max-per-relation", type=int, default=0)
    parser.add_argument("--run-quality-report", action="store_true")
    parser.add_argument(
        "--fail-on-quality-gate",
        action="store_true",
        help="Return a nonzero exit code when the quality report fails its acceptance targets.",
    )
    return parser.parse_args()


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8-sig") as handle:
        lines = [line.strip() for line in handle if line.strip()]
        for line_number, line in enumerate(lines, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if line_number == len(lines):
                    print(f"Warning: ignoring corrupt final JSONL line {line_number}: {path}", flush=True)
                    break
                raise
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object.")
            yield row


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")


def relation_for_row(row: dict[str, Any]) -> str:
    return str(row.get("target_relation") or "unknown")


def context_for_row(row: dict[str, Any]) -> str:
    metadata = row.get("validator_metadata") if isinstance(row.get("validator_metadata"), dict) else {}
    return str(metadata.get("context_id") or row.get("context_id") or row.get("id") or "")


def deterministic_bucket(value: str) -> float:
    import hashlib

    digest = hashlib.sha1(str(value or "").encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(0xFFFFFFFFFFFF)


def cap_rows(rows: list[dict[str, Any]], *, max_rows: int, max_per_relation: int) -> list[dict[str, Any]]:
    ordered = sorted(rows, key=lambda row: (relation_for_row(row), context_for_row(row), str(row.get("id", ""))))
    if max_per_relation > 0:
        counts: collections.Counter[str] = collections.Counter()
        capped = []
        for row in ordered:
            relation = relation_for_row(row)
            if counts[relation] >= max_per_relation:
                continue
            counts[relation] += 1
            capped.append(row)
        ordered = capped
    if max_rows > 0:
        ordered = sorted(ordered, key=lambda row: deterministic_bucket(context_for_row(row) + str(row.get("id", ""))))[:max_rows]
    return ordered


def write_context_splits(output_dir: Path, rows: list[dict[str, Any]], validation_ratio: float, test_ratio: float) -> dict[str, Any]:
    train_rows = []
    validation_rows = []
    test_rows = []
    for row in rows:
        bucket = deterministic_bucket(context_for_row(row))
        if bucket < test_ratio:
            test_rows.append(row)
        elif bucket < test_ratio + validation_ratio:
            validation_rows.append(row)
        else:
            train_rows.append(row)
    split_dir = output_dir / "splits"
    write_jsonl(split_dir / "train.jsonl", train_rows)
    write_jsonl(split_dir / "validation.jsonl", validation_rows)
    write_jsonl(split_dir / "test.jsonl", test_rows)
    return {
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "test_rows": len(test_rows),
        "split_by": "context_id",
    }


def summarize_sft(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "rows": len(rows),
        "relation_counts": dict(collections.Counter(relation_for_row(row) for row in rows).most_common()),
        "source_counts": dict(
            collections.Counter(
                ((row.get("validator_metadata") or {}).get("source") or "unknown")
                for row in rows
            ).most_common()
        ),
        "difficulty_counts": dict(collections.Counter(row.get("difficulty", "UNKNOWN") for row in rows).most_common()),
    }


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = read_jsonl(args.raw_graphs)
    raw_graph_copy = args.output_dir / "raw_graphs.jsonl"
    if args.raw_graphs.resolve() != raw_graph_copy.resolve():
        shutil.copyfile(args.raw_graphs, raw_graph_copy)

    from trainmcq_pipeline.question_training_data import save_question_training_bundle

    primary_sft = args.output_dir / "question_generation_strict.jsonl"
    info = save_question_training_bundle(
        results,
        sft_jsonl_path=primary_sft,
        auxiliary_jsonl_path=args.output_dir / "question_generation_auxiliary.jsonl",
        alignment_jsonl_path=args.output_dir / "qa_alignment.jsonl",
        plan_jsonl_path=args.output_dir / "question_plans.jsonl",
        metrics_json_path=args.output_dir / "question_training_metrics.json",
        skipped_jsonl_path=args.output_dir / "question_training_skipped.jsonl",
        review_csv_path=args.output_dir / "question_alignment_review.csv",
        review_sample_size=args.review_sample_size,
        review_seed=args.seed,
        sft_export_policy=args.policy,
    )
    compatibility_sft = args.output_dir / "question_sft_training.jsonl"
    shutil.copyfile(primary_sft, compatibility_sft)

    rows = read_jsonl(primary_sft)
    if args.max_rows > 0 or args.max_per_relation > 0:
        rows = cap_rows(rows, max_rows=args.max_rows, max_per_relation=args.max_per_relation)
        write_jsonl(primary_sft, rows)
        shutil.copyfile(primary_sft, compatibility_sft)
    summary = {
        "export_info": info,
        "raw_graphs_path": str(raw_graph_copy),
        "sft_summary": summarize_sft(rows),
    }
    if args.write_splits:
        summary["splits"] = write_context_splits(
            args.output_dir,
            rows,
            validation_ratio=max(0.0, args.validation_ratio),
            test_ratio=max(0.0, args.test_ratio),
        )
    quality_report_exit_code = 0
    if args.run_quality_report:
        report_path = args.output_dir / "graph_quality_report.json"
        report = subprocess.run(
            [
                sys.executable,
                "report_graph_quality.py",
                str(args.output_dir),
                "--json",
                str(report_path),
            ],
            check=False,
        )
        quality_report_exit_code = report.returncode
        summary["quality_report_path"] = str(report_path)
        summary["quality_gate_passed"] = quality_report_exit_code == 0
    (args.output_dir / "export_manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return quality_report_exit_code if args.fail_on_quality_gate else 0


if __name__ == "__main__":
    raise SystemExit(main())
