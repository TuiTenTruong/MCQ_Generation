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
        description="Run one TrainMCQ strict SFT shard on Kaggle."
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
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--coref-batch-contexts", type=int, default=32)
    parser.add_argument("--coref-max-tokens-in-batch", type=int, default=4096)
    parser.add_argument("--verbose-context-logs", action="store_true")
    parser.add_argument(
        "--artifact-level",
        choices=("compact", "full"),
        default="compact",
        help="compact keeps graph/SFT fields and drops heavy debug payloads from production artifacts.",
    )
    parser.add_argument("--stop-after-seconds", type=float, default=None)
    parser.add_argument("--resume-checkpoint", action="store_true")
    parser.add_argument("--retry-failed-contexts", action="store_true")
    parser.add_argument("--fail-if-incomplete", action="store_true")
    parser.add_argument("--max-sft-rows", type=int, default=0)
    parser.add_argument("--max-sft-per-relation", type=int, default=0)
    parser.add_argument(
        "--disable-fastcoref",
        action="store_true",
        help="Explicitly use heuristic coreference. Production runs enable FastCoref by default.",
    )
    parser.add_argument(
        "--allow-runtime-fallbacks",
        action="store_true",
        help="Allow hashing embeddings/simple keywords. Intended only for local smoke tests.",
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
    parser.add_argument(
        "--fail-on-quality-gate",
        action="store_true",
        help="Mark the run failed when the strict quality report misses an acceptance target.",
    )
    parser.add_argument(
        "--run-raw-alignment-report",
        action="store_true",
        help="Write the separate raw-alignment diagnostic report after strict export.",
    )
    parser.add_argument(
        "--run-oracle-diagnostic",
        action="store_true",
        help="Run the QA-aware oracle diagnostic. It never contributes SFT rows.",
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
    env.setdefault("TRAINMCQ_RELEASE_FASTCOREF_AFTER_PREPROCESS", "0")
    env.setdefault("TRAINMCQ_RELEASE_REBEL_AFTER_TRIPLES", "0" if args.with_rebel else "1")
    env["TRAINMCQ_STRICT_RUNTIME"] = "0" if args.allow_runtime_fallbacks else "1"
    env["TRAINMCQ_REQUIRE_FASTCOREF"] = (
        "0" if args.disable_fastcoref or args.allow_runtime_fallbacks else "1"
    )
    env["TRAINMCQ_FASTCOREF_MAX_TOKENS_IN_BATCH"] = str(
        args.coref_max_tokens_in_batch
    )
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
    else:
        env["TRAINMCQ_USE_FASTCOREF"] = "1"
    if args.with_rebel:
        env["TRAINMCQ_USE_REBEL"] = "1"
        if not args.allow_model_downloads:
            print(
                "Warning: --with-rebel was set without --allow-model-downloads. "
                "REBEL will load only if cached in Kaggle.",
                flush=True,
            )
    return env


def run_command(command: list[object], *, cwd: Path, env: dict[str, str]) -> None:
    printable = " ".join(str(part) for part in command)
    print("$ " + printable, flush=True)
    subprocess.run([str(part) for part in command], cwd=cwd, env=env, check=True)


def assert_production_accelerator(args: argparse.Namespace) -> None:
    if args.disable_fastcoref or args.allow_runtime_fallbacks:
        return
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Enable a Kaggle GPU accelerator before running "
            "production FastCoref extraction."
        )
    print(
        "Production accelerator: "
        f"{torch.cuda.get_device_name(0)} | "
        f"coref_context_batch={args.coref_batch_contexts} | "
        f"coref_max_tokens={args.coref_max_tokens_in_batch}",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    assert_production_accelerator(args)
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
    output_dir = args.output_root / f"question_sft_strict_{shard_label}"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Shard {shard_label}: expected_contexts={expected_contexts} output={output_dir}", flush=True)

    env = configure_environment(args)
    raw_graphs_path = output_dir / "raw_graphs.jsonl"
    raw_status_path = output_dir / "raw_graphs_status.json"

    extraction_command = [
        sys.executable,
        str(input_root / "run_graph_extraction.py"),
        "--contexts-jsonl",
        str(contexts_path),
        "--output-jsonl",
        str(raw_graphs_path),
        "--status-json",
        str(raw_status_path),
        "--checkpoint-every",
        str(args.checkpoint_every),
        "--coref-batch-contexts",
        str(args.coref_batch_contexts),
        "--coref-max-tokens-in-batch",
        str(args.coref_max_tokens_in_batch),
        "--artifact-level",
        args.artifact_level,
        "--continue-on-context-error",
    ]
    if args.stop_after_seconds is not None:
        extraction_command.extend(["--stop-after-seconds", str(args.stop_after_seconds)])
    if args.resume_checkpoint:
        extraction_command.append("--resume")
    if args.retry_failed_contexts:
        extraction_command.append("--retry-failed-contexts")
    if args.disable_fastcoref:
        extraction_command.append("--disable-fastcoref")
    if args.with_rebel:
        extraction_command.append("--with-rebel")
    if args.allow_model_downloads:
        extraction_command.append("--allow-model-downloads")
    if args.allow_runtime_fallbacks:
        extraction_command.append("--allow-runtime-fallbacks")
    if args.verbose_context_logs:
        extraction_command.append("--verbose-context-logs")
    if args.fail_if_incomplete:
        extraction_command.append("--fail-if-incomplete")

    run_command(extraction_command, cwd=input_root, env=env)

    export_command = [
        sys.executable,
        str(input_root / "export_question_sft.py"),
        "--raw-graphs",
        str(raw_graphs_path),
        "--output-dir",
        str(output_dir),
        "--policy",
        "strict",
        "--review-sample-size",
        str(args.review_sample_size),
        "--write-splits",
    ]
    if args.max_sft_rows > 0:
        export_command.extend(["--max-rows", str(args.max_sft_rows)])
    if args.max_sft_per_relation > 0:
        export_command.extend(["--max-per-relation", str(args.max_sft_per_relation)])
    if not args.skip_quality_report:
        export_command.append("--run-quality-report")
    if args.fail_on_quality_gate:
        export_command.append("--fail-on-quality-gate")

    run_command(export_command, cwd=input_root, env=env)

    # Strict export already writes ``qa_alignment.jsonl``.  Keep the older
    # reports opt-in so production Kaggle runs do not repeat alignment work.
    if args.run_raw_alignment_report:
        run_command(
            [
                sys.executable,
                str(input_root / "run_alignment.py"),
                "--raw-graphs",
                str(raw_graphs_path),
                "--output-dir",
                str(output_dir / "alignment_raw"),
                "--mode",
                "raw_graph_eval",
            ],
            cwd=input_root,
            env=env,
        )
    if args.run_oracle_diagnostic:
        run_command(
            [
                sys.executable,
                str(input_root / "run_alignment.py"),
                "--raw-graphs",
                str(raw_graphs_path),
                "--output-dir",
                str(output_dir / "oracle_diagnostics"),
                "--mode",
                "oracle_diagnostic",
                "--only-failed",
                "--include-warnings",
            ],
            cwd=input_root,
            env=env,
        )

    print(f"Done. Output: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
