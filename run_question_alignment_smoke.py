from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path


# There is intentionally no bundled default source corpus: the historical
# trial path is not part of this repository and the 2k raw-graph artefact is
# not a valid gold-QA input.  Production callers must name their source file.
DEFAULT_TRIAL_CONTEXTS_PATH: Path | None = None
QA_METADATA_KEYS = (
    "source",
    "hotpotqa_id",
    "hotpotqa_index",
    "hotpotqa_level",
    "hotpotqa_type",
    "supporting_titles",
    "sampling_difficulty",
    "sampling_difficulty_source",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a raw-graph-to-gold-question SFT export smoke test."
    )
    parser.add_argument(
        "--sample-source",
        choices=("trial", "squad"),
        default="trial",
        help="Use the prebuilt mixed SQuAD+HotpotQA trial set, or sample SQuAD directly.",
    )
    parser.add_argument(
        "--contexts-jsonl",
        type=Path,
        default=DEFAULT_TRIAL_CONTEXTS_PATH,
        help=(
            "Gold-QA contexts JSONL used when --sample-source=trial. Required for "
            "the graph-SFT route; see GRAPH_SFT_15K_FLOW.md for its schema."
        ),
    )
    parser.add_argument("--n-questions", type=int, default=40, help="Number of random SQuAD QA pairs to run.")
    parser.add_argument("--split", default="train", help="SQuAD split to sample from.")
    parser.add_argument("--seed", type=int, default=40, help="Deterministic sampling seed.")
    parser.add_argument("--min-chars", type=int, default=300)
    parser.add_argument("--max-chars", type=int, default=1200)
    parser.add_argument(
        "--max-contexts",
        type=int,
        default=None,
        help="Optional cap on selected contexts before graph extraction; useful for quick trial-set checks.",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Split loaded contexts into this many deterministic shards.",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="Run only this zero-based shard index when --num-shards is greater than 1.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("local_run_outputs/question_alignment_smoke"))
    parser.add_argument(
        "--with-mcq",
        action="store_true",
        help="Also run old MCQ generation. This can load Qwen, so leave it off for graph/alignment checks.",
    )
    parser.add_argument(
        "--with-rebel",
        action="store_true",
        help="Enable REBEL explicitly. It is disabled by default for a stable alignment smoke test.",
    )
    parser.add_argument("--mcq-limit", type=int, default=3)
    parser.add_argument(
        "--review-sample-size",
        type=int,
        default=25,
        help="Number of otherwise-clean alignments to add to the mandatory review rows.",
    )
    parser.add_argument(
        "--disable-difficulty-control",
        action="store_true",
        help="Omit difficulty from graph-SFT prompts and mark exported rows as UNCONTROLLED.",
    )
    parser.add_argument(
        "--reuse-checkpoint",
        action="store_true",
        help="Rebuild alignment/training exports from the existing checkpoint without rerunning graph extraction.",
    )
    parser.add_argument(
        "--resume-checkpoint",
        action="store_true",
        help="Continue graph extraction from an existing checkpoint, skipping contexts already processed.",
    )
    parser.add_argument(
        "--stop-after-seconds",
        type=float,
        default=None,
        help="Gracefully stop before the next context after this many seconds and keep a checkpoint.",
    )
    parser.add_argument(
        "--expected-contexts",
        type=int,
        default=None,
        help="Expected completed context count. Writes status and can fail when incomplete.",
    )
    parser.add_argument(
        "--fail-if-incomplete",
        action="store_true",
        help="Exit non-zero when completed context count is below the expected/selected count.",
    )
    parser.add_argument(
        "--continue-on-context-error",
        action="store_true",
        help="Record a failed-context placeholder and continue when one context crashes.",
    )
    parser.add_argument(
        "--retry-failed-contexts",
        action="store_true",
        help="When resuming, drop failed-context placeholders from the checkpoint so they are retried.",
    )
    return parser.parse_args()


def validate_shard_args(num_shards, shard_index):
    if num_shards < 1:
        raise ValueError("--num-shards must be at least 1.")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError("--shard-index must satisfy 0 <= shard_index < --num-shards.")


def select_context_shard(contexts, num_shards=1, shard_index=0):
    validate_shard_args(num_shards, shard_index)
    if num_shards == 1:
        return list(contexts)
    return [
        context
        for position, context in enumerate(contexts)
        if position % num_shards == shard_index
    ]


def write_shard_manifest(output_dir, *, total_contexts, selected_contexts, args):
    source_counts = Counter(str(context.get("source") or "unknown") for context in selected_contexts)
    dataset_policy = "empty"
    if source_counts:
        dataset_policy = "squad_only" if set(source_counts) <= {"squad"} else "mixed_or_custom"
    manifest = {
        "num_shards": int(args.num_shards),
        "shard_index": int(args.shard_index),
        "total_loaded_contexts": int(total_contexts),
        "selected_contexts": int(len(selected_contexts)),
        "selected_text_id_min": min((context.get("text_id") for context in selected_contexts), default=None),
        "selected_text_id_max": max((context.get("text_id") for context in selected_contexts), default=None),
        "contexts_jsonl": str(args.contexts_jsonl),
        "sample_source": args.sample_source,
        "source_counts": dict(sorted(source_counts.items())),
        "dataset_policy": dataset_policy,
        "difficulty_control": "disabled" if args.disable_difficulty_control else "enabled",
    }
    path = Path(output_dir) / "shard_manifest.json"
    with path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, ensure_ascii=False)
    print("Saved:", path)
    return manifest


def write_run_status(
    output_dir,
    *,
    selected_count,
    result_count,
    expected_count=None,
    failed_result_count=0,
    args=None,
):
    expected = expected_count if expected_count is not None else selected_count
    status = {
        "selected_contexts": int(selected_count),
        "result_contexts": int(result_count),
        "expected_contexts": int(expected),
        "missing_contexts": max(0, int(expected) - int(result_count)),
        "failed_result_contexts": int(failed_result_count),
        "complete": int(result_count) >= int(expected),
        "resume_checkpoint": bool(getattr(args, "resume_checkpoint", False)) if args is not None else False,
        "reuse_checkpoint": bool(getattr(args, "reuse_checkpoint", False)) if args is not None else False,
        "continue_on_context_error": bool(getattr(args, "continue_on_context_error", False)) if args is not None else False,
        "retry_failed_contexts": bool(getattr(args, "retry_failed_contexts", False)) if args is not None else False,
        "stop_after_seconds": getattr(args, "stop_after_seconds", None) if args is not None else None,
    }
    path = Path(output_dir) / "run_status.json"
    with path.open("w", encoding="utf-8") as file:
        json.dump(status, file, indent=2, ensure_ascii=False)
    print("Saved:", path)
    print(
        "Run status: "
        f"{status['result_contexts']}/{status['expected_contexts']} contexts complete; "
        f"missing={status['missing_contexts']}."
    )
    return status


def load_checkpoint_results(checkpoint_path):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        return []
    with checkpoint_path.open(encoding="utf-8") as file:
        results = json.load(file)
    if not isinstance(results, list):
        raise ValueError(f"Checkpoint is not a JSON list: {checkpoint_path}")
    return results


def _normalize_context_item(item, position):
    if not isinstance(item, dict):
        raise ValueError(f"Context row {position} is not a JSON object.")
    text = str(item.get("text", "") or "")
    qas = item.get("qas") or []
    if not text:
        raise ValueError(f"Context row {position} has empty text.")
    if not isinstance(qas, list) or not qas:
        raise ValueError(f"Context row {position} has no QA rows.")

    normalized = dict(item)
    normalized.setdefault("context_id", f"context_{position}")
    normalized.setdefault("text_id", position)
    normalized.setdefault("source", "trial")
    normalized.setdefault("squad_index", -1)
    normalized.setdefault("squad_indices", [normalized.get("squad_index", -1)])
    normalized.setdefault("title", normalized.get("context_id", f"context_{position}"))
    normalized["qa_count"] = len(qas)

    for qa_position, qa in enumerate(qas):
        if not isinstance(qa, dict):
            raise ValueError(f"Context row {position} QA {qa_position} is not a JSON object.")
        question = str(qa.get("question", "") or "")
        answers = qa.get("answers") or {}
        answer_texts = answers.get("text") or []
        answer_starts = answers.get("answer_start") or []
        if not question or not answer_texts or not answer_starts:
            raise ValueError(f"Context row {position} QA {qa_position} is missing question/answer fields.")
        answer = str(answer_texts[0])
        start = int(answer_starts[0])
        if start < 0 or text[start:start + len(answer)] != answer:
            qa_id = qa.get("id", f"qa_{qa_position}")
            raise ValueError(
                "Invalid answer_start in trial contexts: "
                f"context row {position}, qa {qa_id!r}, answer {answer!r}, start {start}."
            )
    return normalized


def _normalize_lookup_text(value):
    return " ".join(str(value or "").split()).casefold()


def _answer_text_from_qa(qa):
    if not isinstance(qa, dict):
        return ""
    answer = qa.get("answer", "")
    if answer:
        return str(answer)
    answers = qa.get("answers") or {}
    if isinstance(answers, dict):
        texts = answers.get("text") or []
        if texts:
            return str(texts[0])
    return ""


def _qa_lookup_key(qa):
    return (
        _normalize_lookup_text(qa.get("question", "") if isinstance(qa, dict) else ""),
        _normalize_lookup_text(_answer_text_from_qa(qa)),
    )


def enrich_contexts_from_questions(contexts, questions_jsonl_path):
    questions_jsonl_path = Path(questions_jsonl_path)
    if not questions_jsonl_path.is_file():
        return contexts

    by_id = {}
    by_question_answer = {}
    with questions_jsonl_path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                continue
            row_id = str(row.get("id", "") or "")
            if row_id:
                by_id[row_id] = row
            key = _qa_lookup_key(row)
            if key != ("", ""):
                by_question_answer[key] = row

    enriched = []
    for context in contexts:
        context = dict(context)
        qas = []
        for qa in context.get("qas", []) or []:
            qa = dict(qa)
            match = by_id.get(str(qa.get("id", "") or "")) or by_question_answer.get(_qa_lookup_key(qa))
            if match:
                for key in QA_METADATA_KEYS:
                    value = match.get(key, None)
                    if value not in (None, "", []) and qa.get(key) in (None, "", []):
                        qa[key] = value
            qas.append(qa)
        context["qas"] = qas
        qa_sources = {
            str(qa.get("source", "") or "")
            for qa in qas
            if qa.get("source")
        }
        if len(qa_sources) == 1 and context.get("source") in ("", "trial", None):
            context["source"] = next(iter(qa_sources))
        enriched.append(context)
    return enriched


def _merge_qas_with_metadata(result_qas, context_qas):
    by_id = {str(qa.get("id", "") or ""): qa for qa in context_qas if isinstance(qa, dict)}
    by_question_answer = {
        _qa_lookup_key(qa): qa
        for qa in context_qas
        if isinstance(qa, dict) and _qa_lookup_key(qa) != ("", "")
    }
    merged = []
    for qa in result_qas or []:
        qa = dict(qa)
        match = by_id.get(str(qa.get("id", "") or "")) or by_question_answer.get(_qa_lookup_key(qa))
        if match:
            for key in QA_METADATA_KEYS:
                value = match.get(key, None)
                if value not in (None, "", []) and qa.get(key) in (None, "", []):
                    qa[key] = value
        merged.append(qa)
    return merged


def enrich_results_from_contexts(results, contexts):
    by_context_id = {
        str(context.get("context_id", "") or ""): context
        for context in contexts
        if isinstance(context, dict)
    }
    by_text = {
        str(context.get("text", "") or ""): context
        for context in contexts
        if isinstance(context, dict) and context.get("text")
    }
    enriched = []
    for result in results:
        result = dict(result)
        context = by_context_id.get(str(result.get("context_id", "") or "")) or by_text.get(str(result.get("text", "") or ""))
        if context:
            for key in ("source", "title", "squad_index", "squad_indices", "text_id", "qa_count"):
                value = context.get(key, None)
                if value not in (None, "", []) and result.get(key) in (None, "", [], "trial"):
                    result[key] = value
            result["qas"] = _merge_qas_with_metadata(result.get("qas", []), context.get("qas", []))
        enriched.append(result)
    return enriched


def load_contexts_jsonl(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Trial contexts JSONL not found: {path}")
    contexts = []
    with path.open(encoding="utf-8") as file:
        for position, line in enumerate(file):
            if not line.strip():
                continue
            contexts.append(_normalize_context_item(json.loads(line), position))
    if not contexts:
        raise ValueError(f"No contexts loaded from {path}")
    contexts = enrich_contexts_from_questions(contexts, path.with_name("questions.jsonl"))
    qa_total = sum(len(context.get("qas", [])) for context in contexts)
    source_counts = {}
    for context in contexts:
        source = context.get("source", "unknown")
        source_counts[source] = source_counts.get(source, 0) + len(context.get("qas", []))
    print(
        f"Loaded {qa_total} QA pairs across {len(contexts)} contexts "
        f"from {path} | sources={source_counts}"
    )
    return contexts


def main() -> None:
    args = parse_args()
    if args.sample_source == "trial" and args.contexts_jsonl is None:
        raise ValueError(
            "--contexts-jsonl is required with --sample-source=trial. "
            "Provide a gold-QA source as described in GRAPH_SFT_15K_FLOW.md."
        )
    validate_shard_args(args.num_shards, args.shard_index)
    os.environ["TRAINMCQ_USE_REBEL"] = "1" if args.with_rebel else "0"

    from trainmcq_pipeline.pipeline_config import assert_config_loaded
    from trainmcq_pipeline.pipeline import (
        load_squad_question_sample,
        run_squad_experiment,
        save_squad_baseline_outputs,
    )

    manifest = assert_config_loaded()
    print("Loaded graph config:", json.dumps(manifest, ensure_ascii=False), flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = args.output_dir / "question_alignment_checkpoint.json"
    if args.reuse_checkpoint:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        results = load_checkpoint_results(checkpoint_path)
        print(f"Reusing {len(results)} checkpoint results from {checkpoint_path}")
        if args.sample_source == "trial":
            contexts = load_contexts_jsonl(args.contexts_jsonl)
            results = enrich_results_from_contexts(results, contexts)
        expected_count = args.expected_contexts if args.expected_contexts is not None else len(results)
        write_shard_manifest(
            args.output_dir,
            total_contexts=len(results),
            selected_contexts=results,
            args=args,
        )
    else:
        if args.sample_source == "trial":
            contexts = load_contexts_jsonl(args.contexts_jsonl)
        else:
            contexts = load_squad_question_sample(
                n_questions=args.n_questions,
                min_chars=args.min_chars,
                max_chars=args.max_chars,
                seed=args.seed,
                split=args.split,
            )
        total_loaded_contexts = len(contexts)
        contexts = select_context_shard(contexts, args.num_shards, args.shard_index)
        if args.num_shards > 1:
            print(
                f"Selected shard {args.shard_index}/{args.num_shards}: "
                f"{len(contexts)} of {total_loaded_contexts} contexts."
            )
        if args.max_contexts is not None:
            contexts = contexts[:max(0, args.max_contexts)]
            print(f"Limited run to {len(contexts)} contexts via --max-contexts.")
        write_shard_manifest(
            args.output_dir,
            total_contexts=total_loaded_contexts,
            selected_contexts=contexts,
            args=args,
        )
        initial_results = []
        if args.resume_checkpoint:
            initial_results = load_checkpoint_results(checkpoint_path)
            if args.retry_failed_contexts:
                before_count = len(initial_results)
                initial_results = [
                    result
                    for result in initial_results
                    if not result.get("pipeline_error")
                ]
                print(
                    "Retrying failed contexts: "
                    f"removed {before_count - len(initial_results)} failed placeholders "
                    "from checkpoint results."
                )
            if initial_results:
                print(f"Loaded {len(initial_results)} existing checkpoint results from {checkpoint_path}")
            else:
                print(f"No existing checkpoint found at {checkpoint_path}; starting from scratch.")
        results = run_squad_experiment(
            contexts,
            mcq_limit_per_text=args.mcq_limit,
            max_texts=len(contexts),
            checkpoint_every=1,
            generate_mcq_questions=args.with_mcq,
            checkpoint_path=checkpoint_path,
            initial_results=initial_results,
            stop_after_seconds=args.stop_after_seconds,
            continue_on_error=args.continue_on_context_error,
        )
        expected_count = args.expected_contexts if args.expected_contexts is not None else len(contexts)
    failed_result_count = sum(bool(result.get("pipeline_error")) for result in results)
    status = write_run_status(
        args.output_dir,
        selected_count=expected_count,
        result_count=len(results),
        expected_count=expected_count,
        failed_result_count=failed_result_count,
        args=args,
    )
    # Save the baseline diagnostics, but export SFT with the direct raw-graph
    # builder below.  The old QuestionPlan-based export remains available for
    # backwards-compatible MCQ experiments and is not part of this route.
    info = save_squad_baseline_outputs(
        results,
        baseline_json_path=args.output_dir / "question_alignment_results.json",
        baseline_csv_path=args.output_dir / "mcq_review.csv",
        export_question_training=False,
    )
    from trainmcq_pipeline.graph_sft import save_graph_sft_bundle

    info.update(save_graph_sft_bundle(
        results,
        output_dir=args.output_dir,
        review_sample_size=args.review_sample_size,
        review_seed=args.seed,
        include_difficulty=not args.disable_difficulty_control,
    ))

    print("Smoke test artifacts:")
    for key, value in info.items():
        print(f"  {key}: {value}")
    if args.fail_if_incomplete and not status["complete"]:
        raise RuntimeError(
            "Run incomplete: "
            f"{status['result_contexts']}/{status['expected_contexts']} contexts. "
            "Use --resume-checkpoint with the same output directory to continue."
        )


if __name__ == "__main__":
    main()
