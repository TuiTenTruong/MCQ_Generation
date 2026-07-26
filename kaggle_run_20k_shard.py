from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


DEFAULT_DATASET_DIR = Path("data/kaggle_qa_20k_5x4k_quality_final2")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one 20k QA seed shard on Kaggle and keep resumable checkpoints."
    )
    parser.add_argument("--shard-index", type=int, required=True, choices=range(5))
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Root directory containing TrainMCQ code and the data/ shard folder.",
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("local_run_outputs"),
    )
    parser.add_argument("--review-sample-size", type=int, default=50)
    parser.add_argument("--sft-export-policy", choices=("strict", "oracle_assisted"), default="oracle_assisted")
    parser.add_argument("--stop-after-seconds", type=float, default=None)
    parser.add_argument("--resume-checkpoint", action="store_true")
    parser.add_argument("--retry-failed-contexts", action="store_true")
    parser.add_argument("--fail-if-incomplete", action="store_true")
    parser.add_argument(
        "--disable-fastcoref",
        action="store_true",
        help="Use the heuristic coreference fallback for maximum Kaggle stability.",
    )
    return parser.parse_args()


def read_manifest(shard_dir: Path) -> dict:
    path = shard_dir / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"Shard manifest not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    input_root = args.input_root.resolve()
    dataset_dir = args.dataset_dir
    if not dataset_dir.is_absolute():
        dataset_dir = input_root / dataset_dir
    shard_dir = dataset_dir / f"kaggle_qa_shard_{args.shard_index:02d}"
    contexts_path = shard_dir / "contexts.jsonl"
    if not contexts_path.is_file():
        raise FileNotFoundError(f"contexts.jsonl not found: {contexts_path}")
    manifest = read_manifest(shard_dir)
    output_dir = args.output_root / f"question_alignment_20k_shard{args.shard_index:02d}"
    output_dir.mkdir(parents=True, exist_ok=True)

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
        str(input_root / "run_question_alignment_smoke.py"),
        "--sample-source",
        "trial",
        "--contexts-jsonl",
        str(contexts_path),
        "--output-dir",
        str(output_dir),
        "--review-sample-size",
        str(args.review_sample_size),
        "--sft-export-policy",
        args.sft_export_policy,
        "--continue-on-context-error",
        "--expected-contexts",
        str(manifest.get("context_count", 0)),
    ]
    if args.stop_after_seconds is not None:
        command.extend(["--stop-after-seconds", str(args.stop_after_seconds)])
    if args.resume_checkpoint:
        command.append("--resume-checkpoint")
    if args.retry_failed_contexts:
        command.append("--retry-failed-contexts")
    if args.fail_if_incomplete:
        command.append("--fail-if-incomplete")

    print("$ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=input_root, env=env, check=True)
    print(f"Done. Output: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
