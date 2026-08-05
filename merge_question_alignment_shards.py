from __future__ import annotations

import argparse
import json
from pathlib import Path


RESULTS_FILENAME = "question_alignment_results.json"
CHECKPOINT_FILENAME = "question_alignment_checkpoint.json"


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
        "--min-sft-rows",
        type=int,
        default=15000,
        help=(
            "Minimum number of strict raw-graph SFT rows required for a training-ready "
            "corpus. The command fails below this value; use 0 only for diagnostics."
        ),
    )
    parser.add_argument(
        "--disable-difficulty-control",
        action="store_true",
        help="Omit difficulty from merged graph-SFT prompts and mark rows as UNCONTROLLED.",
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
        checkpoint_path = shard_dir / CHECKPOINT_FILENAME
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Shard results not found: {path} or {checkpoint_path}"
            )
        path = checkpoint_path
    with path.open(encoding="utf-8") as file:
        results = json.load(file)
    if not isinstance(results, list):
        raise ValueError(f"Shard results must be a JSON list: {path}")
    return results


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
        "difficulty_control": info.get("difficulty_control"),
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

    from trainmcq_pipeline.pipeline import save_squad_baseline_outputs
    from trainmcq_pipeline.graph_sft import save_graph_sft_bundle

    # Keep the historical result/MCQ diagnostics, but do not invoke the
    # QuestionPlan export.  Production question SFT is built directly from
    # raw extractor graph alignments and gold questions.
    info = save_squad_baseline_outputs(
        merged,
        baseline_json_path=args.output_dir / RESULTS_FILENAME,
        baseline_csv_path=args.output_dir / "mcq_review.csv",
        export_question_training=False,
    )
    info.update(save_graph_sft_bundle(
        merged,
        output_dir=args.output_dir,
        review_sample_size=args.review_sample_size,
        review_seed=args.seed,
        include_difficulty=not args.disable_difficulty_control,
    ))
    minimum_rows = max(0, int(args.min_sft_rows))
    info["minimum_sft_rows"] = minimum_rows
    split_counts = info.get("split_counts", {}) or {}
    missing_splits = [
        split for split in ("train", "validation", "test")
        if int(split_counts.get(split, 0) or 0) <= 0
    ]
    info["missing_splits"] = missing_splits
    info["training_ready"] = (
        info["sft_record_count"] >= minimum_rows
        and (minimum_rows == 0 or not missing_splits)
    )
    manifest_path = write_merge_manifest(
        args.output_dir,
        shard_dirs=args.shard_dirs,
        shard_counts=shard_counts,
        duplicate_keys=duplicate_keys,
        merged_count=len(merged),
        info=info,
    )

    print("Merged shard counts:")
    for shard_dir, count in shard_counts.items():
        print(f"  {shard_dir}: {count}")
    print(f"Merged results: {len(merged)}")
    print("Saved:", manifest_path)
    if not info["training_ready"]:
        raise RuntimeError(
            "Strict raw-graph corpus is not training-ready: "
            f"accepted {info['sft_record_count']} rows, requires {minimum_rows}; "
            f"missing splits: {missing_splits or 'none'}. "
            "Add more source QA contexts; do not backfill with oracle repairs or duplicated rows."
        )


if __name__ == "__main__":
    main()
