from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


DEFAULT_DATASET_DIR = Path("data/kaggle_sft_strict_clean")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one clean TrainMCQ strict SFT graph-alignment shard on Kaggle."
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Root directory containing TrainMCQ code and the packaged data folder.",
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument(
        "--shard-index",
        type=int,
        default=None,
        help="Zero-based shard index. Omit when dataset-dir directly contains contexts.jsonl.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("local_run_outputs"),
    )
    parser.add_argument("--review-sample-size", type=int, default=100)
    parser.add_argument("--stop-after-seconds", type=float, default=None)
    parser.add_argument("--resume-checkpoint", action="store_true")
    parser.add_argument("--retry-failed-contexts", action="store_true")
    parser.add_argument("--fail-if-incomplete", action="store_true")
    parser.add_argument(
        "--disable-fastcoref",
        action="store_true",
        help="Use the heuristic coreference fallback for stable Kaggle runs.",
    )
    parser.add_argument(
        "--with-rebel",
        action="store_true",
        help="Enable REBEL/OpenIE transformer triples during graph extraction.",
    )
    parser.add_argument(
        "--allow-model-downloads",
        action="store_true",
        help="Allow HuggingFace downloads for REBEL/FastCoref when Kaggle Internet is ON.",
    )
    parser.add_argument(
        "--skip-quality-report",
        action="store_true",
        help="Do not run report_graph_quality.py after extraction.",
    )
    return parser.parse_args()


def count_jsonl_rows(path: Path) -> int:
    count = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count


def load_manifest(directory: Path) -> dict:
    path = directory / "manifest.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def resolve_dataset_paths(input_root: Path, dataset_dir: Path, shard_index: int | None) -> tuple[Path, Path, dict]:
    if not dataset_dir.is_absolute():
        dataset_dir = input_root / dataset_dir
    if shard_index is None:
        shard_dir = dataset_dir
    else:
        shard_dir = dataset_dir / f"kaggle_sft_shard_{shard_index:02d}"
    contexts_path = shard_dir / "contexts.jsonl"
    if not contexts_path.is_file():
        raise FileNotFoundError(f"contexts.jsonl not found: {contexts_path}")
    return dataset_dir, contexts_path, load_manifest(shard_dir)


def configure_environment(args: argparse.Namespace) -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("TRAINMCQ_USE_REBEL", "0")
    env.setdefault("TRAINMCQ_RELEASE_FASTCOREF_AFTER_PREPROCESS", "1")
    env.setdefault("TRAINMCQ_RELEASE_REBEL_AFTER_TRIPLES", "1")
    if args.allow_model_downloads:
        env["TRAINMCQ_ALLOW_MODEL_DOWNLOADS"] = "1"
        env.pop("TRANSFORMERS_OFFLINE", None)
        env.pop("HF_HUB_OFFLINE", None)
    else:
        env.setdefault("TRAINMCQ_ALLOW_MODEL_DOWNLOADS", "0")
        env.setdefault("TRANSFORMERS_OFFLINE", "1")
        env.setdefault("HF_HUB_OFFLINE", "1")
    if args.disable_fastcoref:
        env["TRAINMCQ_USE_FASTCOREF"] = "0"
    if args.with_rebel:
        env["TRAINMCQ_USE_REBEL"] = "1"
        if not args.allow_model_downloads:
            print(
                "Warning: --with-rebel was set without --allow-model-downloads. "
                "REBEL will load only if cached in Kaggle.",
                flush=True,
            )
    return env


def main() -> None:
    args = parse_args()
    input_root = args.input_root.resolve()
    _dataset_dir, contexts_path, manifest = resolve_dataset_paths(
        input_root,
        args.dataset_dir,
        args.shard_index,
    )
    expected_contexts = int(manifest.get("context_count") or count_jsonl_rows(contexts_path))
    shard_label = (
        f"shard{args.shard_index:02d}"
        if args.shard_index is not None
        else contexts_path.parent.name
    )
    output_dir = args.output_root / f"question_alignment_strict_{shard_label}"
    output_dir.mkdir(parents=True, exist_ok=True)

    env = configure_environment(args)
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
        "strict",
        "--continue-on-context-error",
        "--expected-contexts",
        str(expected_contexts),
    ]
    if args.stop_after_seconds is not None:
        command.extend(["--stop-after-seconds", str(args.stop_after_seconds)])
    if args.resume_checkpoint:
        command.append("--resume-checkpoint")
    if args.retry_failed_contexts:
        command.append("--retry-failed-contexts")
    if args.with_rebel:
        command.append("--with-rebel")
    if args.fail_if_incomplete:
        command.append("--fail-if-incomplete")

    print("$ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=input_root, env=env, check=True)

    if not args.skip_quality_report:
        report_path = output_dir / "graph_quality_report.json"
        report_command = [
            sys.executable,
            str(input_root / "report_graph_quality.py"),
            str(output_dir),
            "--json",
            str(report_path),
        ]
        print("$ " + " ".join(report_command), flush=True)
        subprocess.run(report_command, cwd=input_root, env=env, check=True)

    print(f"Done. Output: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
