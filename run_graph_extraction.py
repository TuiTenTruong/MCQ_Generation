from __future__ import annotations

import argparse
import collections
import contextlib
import hashlib
import io
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract raw TrainMCQ graph artifacts from contexts JSONL."
    )
    parser.add_argument("--contexts-jsonl", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--status-json", type=Path, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument(
        "--context-id",
        action="append",
        default=[],
        help="Process only this context_id; repeat the option to select multiple contexts.",
    )
    parser.add_argument("--max-contexts", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--stop-after-seconds", type=float, default=None)
    parser.add_argument("--artifact-level", choices=("compact", "full"), default="compact")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-failed-contexts", action="store_true")
    parser.add_argument("--continue-on-context-error", action="store_true")
    parser.add_argument("--fail-if-incomplete", action="store_true")
    parser.add_argument(
        "--verbose-context-logs",
        action="store_true",
        help="Print detailed candidate/triple logs for every context.",
    )
    parser.add_argument("--disable-fastcoref", action="store_true")
    parser.add_argument(
        "--coref-batch-contexts",
        type=int,
        default=32,
        help="Prefetch FastCoref for this many contexts per batched predict call. Use 0 to disable.",
    )
    parser.add_argument(
        "--coref-max-tokens-in-batch",
        type=int,
        default=4096,
    )
    parser.add_argument(
        "--allow-runtime-fallbacks",
        action="store_true",
        help="Allow hashing embeddings/simple keywords for smoke tests only.",
    )
    parser.add_argument("--with-rebel", action="store_true")
    parser.add_argument("--allow-model-downloads", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object.")
            rows.append(row)
    return rows


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> int:
    if not rows:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")
    return len(rows)


def load_completed(path: Path, retry_failed: bool) -> tuple[set[tuple[str, str]], list[dict[str, Any]]]:
    completed: set[tuple[str, str]] = set()
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return completed, rows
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
                continue
            if retry_failed and row.get("pipeline_error"):
                continue
            completed.add(context_key(row))
            rows.append(row)
    return completed, rows


def stable_bucket(value: str, num_shards: int) -> int:
    digest = hashlib.sha1(str(value or "").encode("utf-8")).hexdigest()
    return int(digest[:12], 16) % max(1, int(num_shards))


def context_key(row: dict[str, Any]) -> tuple[str, str]:
    context_id = str(row.get("context_id", "") or "")
    if context_id:
        return "context_id", context_id
    text_id = row.get("text_id", None)
    if text_id not in (None, ""):
        return "text_id", str(text_id)
    text = str(row.get("text", "") or "")
    return "text_hash", hashlib.sha1(text.encode("utf-8")).hexdigest()


def context_processing_order(row: dict[str, Any]) -> tuple[str, str, str]:
    """Interleave sources deterministically so an interrupted run stays representative."""
    key_type, key_value = context_key(row)
    digest = hashlib.sha1(f"{key_type}:{key_value}".encode("utf-8")).hexdigest()
    return digest, key_type, key_value


def select_contexts(contexts: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1.")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError("--shard-index must satisfy 0 <= index < --num-shards.")
    requested_context_ids = {
        str(value or "").strip()
        for value in getattr(args, "context_id", []) or []
        if str(value or "").strip()
    }
    available_context_ids = {
        str(context.get("context_id", "") or "")
        for context in contexts
    }
    missing_context_ids = requested_context_ids - available_context_ids
    if missing_context_ids:
        raise ValueError(
            "Unknown --context-id value(s): " + ", ".join(sorted(missing_context_ids))
        )
    selected = [
        context
        for context in contexts
        if (
            not requested_context_ids
            or str(context.get("context_id", "") or "") in requested_context_ids
        )
        if stable_bucket(context_key(context)[1], args.num_shards) == args.shard_index
    ]
    selected.sort(key=context_processing_order)
    if args.max_contexts is not None:
        selected = selected[: max(0, int(args.max_contexts))]
    return selected


def configure_environment(args: argparse.Namespace) -> None:
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ["TRAINMCQ_USE_REBEL"] = "1" if args.with_rebel else "0"
    os.environ["TRAINMCQ_STRICT_RUNTIME"] = "0" if args.allow_runtime_fallbacks else "1"
    os.environ["TRAINMCQ_REQUIRE_FASTCOREF"] = (
        "0" if args.disable_fastcoref or args.allow_runtime_fallbacks else "1"
    )
    os.environ["TRAINMCQ_FASTCOREF_MAX_TOKENS_IN_BATCH"] = str(
        args.coref_max_tokens_in_batch
    )
    if args.disable_fastcoref:
        os.environ["TRAINMCQ_USE_FASTCOREF"] = "0"
    else:
        os.environ["TRAINMCQ_USE_FASTCOREF"] = "1"
    os.environ.setdefault("TRAINMCQ_RELEASE_FASTCOREF_AFTER_PREPROCESS", "0")
    os.environ.setdefault("TRAINMCQ_RELEASE_REBEL_AFTER_TRIPLES", "0" if args.with_rebel else "1")
    if args.allow_model_downloads:
        os.environ["TRAINMCQ_ALLOW_MODEL_DOWNLOADS"] = "1"
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
        os.environ.pop("HF_HUB_OFFLINE", None)
    else:
        os.environ.setdefault("TRAINMCQ_ALLOW_MODEL_DOWNLOADS", "0")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")


def context_result_metadata(context: dict[str, Any]) -> dict[str, Any]:
    metadata = {
        "context_id": context.get("context_id", ""),
        "text_id": context.get("text_id", ""),
        "source": context.get("source", ""),
        "squad_index": context.get("squad_index", -1),
        "squad_indices": context.get("squad_indices", [context.get("squad_index", -1)]),
        "title": context.get("title", ""),
        "text": context.get("text", ""),
        "qas": context.get("qas", []),
        "qa_count": len(context.get("qas", []) or []),
        "split": context.get("split", ""),
        "documents": context.get("documents", []),
        "evidence_records": context.get("evidence_records", []),
    }
    for key in (
        "hotpotqa_id",
        "hotpotqa_context_mode",
        "supporting_titles",
        "supporting_facts",
    ):
        value = context.get(key)
        if value not in (None, "", []):
            metadata[key] = value
    return metadata


def error_result(context: dict[str, Any], error: Exception) -> dict[str, Any]:
    return {
        "segments": 0,
        "nodes_count": 0,
        "edges_count": 0,
        "focus_keyphrases": [],
        "graph": {"nodes": [], "edges": [], "literal_edges": []},
        "graph_quality": {},
        "mcqs": [],
        "skipped": [{"stage": "stage_a_graph_extraction", "reason": "context_pipeline_failed"}],
        "diagnostics": [],
        "graph_origin": "pipeline_error",
        "pipeline_error": {"type": type(error).__name__, "message": str(error)},
        **context_result_metadata(context),
    }


def summarize(rows: list[dict[str, Any]], selected_count: int, elapsed: float) -> dict[str, Any]:
    completed = len(rows)
    failed = sum(bool(row.get("pipeline_error")) for row in rows)
    timings = [
        float(row.get("pipeline_total_seconds", 0.0) or 0.0)
        for row in rows
        if not row.get("pipeline_error") and row.get("pipeline_total_seconds") is not None
    ]
    qa_total = sum(len(row.get("qas", []) or []) for row in rows)
    status = {
        "selected_contexts": selected_count,
        "result_contexts": completed,
        "failed_contexts": failed,
        "missing_contexts": max(0, selected_count - completed),
        "complete": completed >= selected_count,
        "elapsed_seconds": round(elapsed, 4),
        "contexts_per_hour": round(completed / max(elapsed / 3600.0, 1e-9), 4),
        "qa_rows_per_hour": round(qa_total / max(elapsed / 3600.0, 1e-9), 4),
    }
    if timings:
        status.update(
            {
                "seconds_per_context_mean": round(statistics.mean(timings), 4),
                "seconds_per_context_median": round(statistics.median(timings), 4),
                "seconds_per_context_p95": round(
                    sorted(timings)[min(len(timings) - 1, int(len(timings) * 0.95))],
                    4,
                ),
            }
        )
    return status


def write_status(path: Path | None, status: dict[str, Any]) -> None:
    if not path:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    args = parse_args()
    if args.coref_batch_contexts < 0:
        raise ValueError("--coref-batch-contexts must be non-negative.")
    if args.coref_max_tokens_in_batch < 512:
        raise ValueError("--coref-max-tokens-in-batch must be at least 512.")
    configure_environment(args)

    from trainmcq_pipeline.pipeline import compact_pipeline_result, run_pipeline_for_text
    from trainmcq_pipeline.pipeline_config import assert_config_loaded
    from trainmcq_pipeline.runtime import assert_required_backends
    from trainmcq_pipeline.preprocess import prefetch_coreferences_with_fastcoref

    manifest = assert_config_loaded()
    if not args.allow_runtime_fallbacks:
        runtime = assert_required_backends()
        print("Loaded production runtime:", json.dumps(runtime, ensure_ascii=False), flush=True)
    print("Loaded graph config:", json.dumps(manifest, ensure_ascii=False), flush=True)

    contexts = select_contexts(read_jsonl(args.contexts_jsonl), args)
    completed_keys, previous_rows = load_completed(args.output_jsonl, args.retry_failed_contexts) if args.resume else (set(), [])
    pending = [context for context in contexts if context_key(context) not in completed_keys]
    print(
        f"Graph extraction selected contexts: {len(contexts)} | already complete: {len(contexts) - len(pending)} | pending: {len(pending)}",
        flush=True,
    )

    buffer: list[dict[str, Any]] = []
    current_rows = list(previous_rows)
    start_time = time.time()
    for position, context in enumerate(pending, start=1):
        if (
            args.coref_batch_contexts
            and not args.disable_fastcoref
            and (position - 1) % args.coref_batch_contexts == 0
        ):
            coref_contexts = pending[
                position - 1 : position - 1 + args.coref_batch_contexts
            ]
            coref_texts = []
            for coref_context in coref_contexts:
                documents = coref_context.get("documents", []) or []
                if documents:
                    coref_texts.extend(
                        " ".join(
                            str(sentence.get("text", sentence.get("sentence", "")))
                            if isinstance(sentence, dict)
                            else str(sentence)
                            for sentence in document.get("sentences", []) or []
                        )
                        for document in documents
                    )
                else:
                    coref_texts.append(coref_context.get("text", ""))
            coref_stats = prefetch_coreferences_with_fastcoref(
                [text for text in coref_texts if str(text).strip()]
            )
            print(
                "Graph extraction FastCoref prefetch: "
                + json.dumps(coref_stats, ensure_ascii=False),
                flush=True,
            )
        label = f"{position}/{len(pending)}"
        print(f"[Graph extraction {label}] text_id={context.get('text_id')} title={context.get('title', '')}", flush=True)
        try:
            if args.verbose_context_logs:
                result = run_pipeline_for_text(
                    context.get("text", ""),
                    mcq_limit=0,
                    generate_mcq_questions=False,
                    context_title=context.get("title", ""),
                    context_id=context.get("context_id", ""),
                    documents=context.get("documents", []),
                    evidence_records=context.get("evidence_records", []),
                    context_source=context.get("source", ""),
                )
            else:
                with (
                    contextlib.redirect_stdout(io.StringIO()),
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    result = run_pipeline_for_text(
                        context.get("text", ""),
                        mcq_limit=0,
                        generate_mcq_questions=False,
                        context_title=context.get("title", ""),
                        context_id=context.get("context_id", ""),
                        documents=context.get("documents", []),
                        evidence_records=context.get("evidence_records", []),
                        context_source=context.get("source", ""),
                    )
            result.update(context_result_metadata(context))
            timings = result.get("stage_timings", {}) or {}
            print(
                "Graph extraction context done: "
                f"total={float(result.get('pipeline_total_seconds', 0.0)):.2f}s "
                f"preprocess={float(timings.get('preprocess_seconds', 0.0)):.2f}s "
                f"triples={float(timings.get('triple_extraction_seconds', 0.0)):.2f}s "
                f"graph={float(timings.get('graph_build_seconds', 0.0)):.2f}s",
                flush=True,
            )
        except Exception as error:
            if not args.continue_on_context_error:
                raise
            print(f"Context failed: {type(error).__name__}: {error}", flush=True)
            result = error_result(context, error)
        result = compact_pipeline_result(result, artifact_level=args.artifact_level)
        buffer.append(result)
        current_rows.append(result)
        if args.checkpoint_every and len(buffer) >= args.checkpoint_every:
            append_jsonl(args.output_jsonl, buffer)
            buffer = []
            status = summarize(current_rows, len(contexts), time.time() - start_time)
            write_status(args.status_json, status)
            print(f"Graph extraction checkpoint: {status}", flush=True)
        if args.stop_after_seconds is not None and time.time() - start_time >= args.stop_after_seconds:
            print(
                f"Graph extraction reached --stop-after-seconds={args.stop_after_seconds}; "
                "checkpointing and exiting.",
                flush=True,
            )
            break

    append_jsonl(args.output_jsonl, buffer)
    status = summarize(current_rows, len(contexts), time.time() - start_time)
    write_status(args.status_json, status)
    print("Graph extraction done:", json.dumps(status, ensure_ascii=False), flush=True)
    if args.fail_if_incomplete and not status["complete"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
