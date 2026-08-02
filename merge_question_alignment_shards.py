from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


RESULTS_FILENAME = "question_alignment_results.json"
CHECKPOINT_FILENAMES = ("raw_graphs.jsonl", "question_alignment_checkpoint.jsonl", "question_alignment_checkpoint.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge sharded question-alignment smoke outputs into one training bundle."
    )
    parser.add_argument(
        "--shard-dirs",
        nargs="+",
        type=Path,
        required=True,
        help="Shard output directories containing question_alignment_results.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where the merged bundle will be written.",
    )
    parser.add_argument(
        "--expected-total",
        type=int,
        default=None,
        help="Optional expected merged result count, for example 10000.",
    )
    parser.add_argument(
        "--review-sample-size",
        type=int,
        default=200,
        help="Number of clean alignments to sample into question_alignment_review.csv.",
    )
    parser.add_argument(
        "--sft-export-policy",
        choices=("strict",),
        default="strict",
        help="SFT filtering policy used when re-exporting the merged bundle.",
    )
    parser.add_argument("--seed", type=int, default=40)
    return parser.parse_args()


def _result_key(result):
    context_id = str(result.get("context_id", "") or "")
    if context_id:
        return "context_id", context_id
    text_id = result.get("text_id", None)
    if text_id is not None:
        return "text_id", str(text_id)
    text = str(result.get("text", "") or "")
    if text:
        return "text", text
    raise ValueError("Result is missing context_id, text_id, and text.")


def _sort_key(result):
    text_id = result.get("text_id", None)
    try:
        return 0, int(text_id)
    except (TypeError, ValueError):
        return 1, str(result.get("context_id", "") or result.get("title", ""))


def load_shard_results(shard_dir):
    shard_dir = Path(shard_dir)
    path = shard_dir / RESULTS_FILENAME
    if not path.is_file():
        checkpoint_path = next(
            (candidate for candidate in (shard_dir / name for name in CHECKPOINT_FILENAMES) if candidate.is_file()),
            None,
        )
        if checkpoint_path is None:
            raise FileNotFoundError(
                f"Shard results not found: {path} or {', '.join(CHECKPOINT_FILENAMES)}"
            )
        path = checkpoint_path
    if path.suffix.casefold() == ".jsonl":
        results = []
        with path.open(encoding="utf-8-sig") as file:
            lines = [line.strip() for line in file if line.strip()]
            for line_number, line in enumerate(lines, start=1):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if line_number == len(lines):
                        print(
                            f"Warning: ignoring corrupt final checkpoint JSONL line {line_number}: {path}",
                            flush=True,
                        )
                        break
                    raise
                if not isinstance(row, dict):
                    raise ValueError(f"Checkpoint JSONL line {line_number} is not an object: {path}")
                results.append(row)
        return results
    with path.open(encoding="utf-8") as file:
        results = json.load(file)
    if not isinstance(results, list):
        raise ValueError(f"Shard results must be a JSON list: {path}")
    return results


def write_jsonl(path, rows) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            file.write("\n")
    return path


def merge_shard_results(shard_dirs):
    merged_by_key = {}
    shard_counts = {}
    duplicate_keys = []
    for shard_dir in shard_dirs:
        shard_dir = Path(shard_dir)
        results = load_shard_results(shard_dir)
        shard_counts[str(shard_dir)] = len(results)
        for result in results:
            key = _result_key(result)
            if key in merged_by_key:
                duplicate_keys.append(key)
                continue
            merged_by_key[key] = result
    merged = sorted(merged_by_key.values(), key=_sort_key)
    return merged, shard_counts, duplicate_keys


def write_merge_manifest(output_dir, *, shard_dirs, shard_counts, duplicate_keys, merged_count, info):
    manifest = {
        "shard_dirs": [str(Path(path)) for path in shard_dirs],
        "shard_counts": shard_counts,
        "duplicate_count": len(duplicate_keys),
        "duplicate_keys": [f"{kind}:{value}" for kind, value in duplicate_keys[:100]],
        "merged_result_count": merged_count,
        "export_info": info,
    }
    path = Path(output_dir) / "merge_manifest.json"
    with path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, ensure_ascii=False)
    return path


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    merged, shard_counts, duplicate_keys = merge_shard_results(args.shard_dirs)
    if duplicate_keys:
        print(f"Warning: dropped {len(duplicate_keys)} duplicate results while merging shards.")
    if args.expected_total is not None and len(merged) != args.expected_total:
        raise ValueError(
            f"Merged result count {len(merged)} does not match --expected-total {args.expected_total}."
        )
    raw_graphs_path = write_jsonl(args.output_dir / "raw_graphs.jsonl", merged)

    from trainmcq_pipeline.pipeline import save_squad_baseline_outputs

    info = save_squad_baseline_outputs(
        merged,
        baseline_json_path=args.output_dir / RESULTS_FILENAME,
        baseline_csv_path=args.output_dir / "mcq_review.csv",
        question_sft_jsonl_path=args.output_dir / "question_sft_training.jsonl",
        question_auxiliary_jsonl_path=args.output_dir / "question_auxiliary_training.jsonl",
        qa_alignment_jsonl_path=args.output_dir / "qa_alignment.jsonl",
        question_plan_jsonl_path=args.output_dir / "question_plans.jsonl",
        question_training_metrics_path=args.output_dir / "question_training_metrics.json",
        question_training_skipped_jsonl_path=args.output_dir / "question_training_skipped.jsonl",
        question_alignment_review_csv_path=args.output_dir / "question_alignment_review.csv",
        question_alignment_review_sample_size=args.review_sample_size,
        question_alignment_review_seed=args.seed,
        sft_export_policy=args.sft_export_policy,
    )
    sft_alias_path = args.output_dir / "question_generation_strict.jsonl"
    shutil.copyfile(args.output_dir / "question_sft_training.jsonl", sft_alias_path)
    manifest_path = write_merge_manifest(
        args.output_dir,
        shard_dirs=args.shard_dirs,
        shard_counts=shard_counts,
        duplicate_keys=duplicate_keys,
        merged_count=len(merged),
        info={**info, "raw_graphs_jsonl_path": str(raw_graphs_path), "sft_alias_jsonl_path": str(sft_alias_path)},
    )

    print("Merged shard counts:")
    for shard_dir, count in shard_counts.items():
        print(f"  {shard_dir}: {count}")
    print(f"Merged results: {len(merged)}")
    print("Saved:", manifest_path)


if __name__ == "__main__":
    main()
