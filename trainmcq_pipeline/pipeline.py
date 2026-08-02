"""SQuAD context experiment and export orchestration helpers."""

import csv
import json
import os
import random
import time
from pathlib import Path

try:
    import pandas as pd
except ModuleNotFoundError:  # pandas is optional for graph/SFT export paths.
    pd = None

try:
    from datasets import load_dataset, load_from_disk
except ModuleNotFoundError:  # Optional when callers pass prebuilt contexts JSONL.
    load_dataset = None
    load_from_disk = None

from .qa_graph_alignment import group_squad_rows, normalize_space, stable_id


COMPACT_RESULT_DROP_KEYS = {
    "nodes",
    "candidate_nodes",
    "isolated_nodes",
    "triples",
    "candidate_triples",
    "claims",
    "events",
    "diagnostics",
}


class SimpleDataFrame:
    """Tiny DataFrame-compatible CSV writer used when pandas is unavailable."""

    def __init__(self, rows):
        self.rows = list(rows)

    def __len__(self):
        return len(self.rows)

    def to_csv(self, path, index=False, encoding="utf-8"):
        del index
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not self.rows:
            path.write_text("", encoding=encoding)
            return
        fieldnames = list(dict.fromkeys(key for row in self.rows for key in row.keys()))
        with path.open("w", encoding=encoding, newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self.rows)


def dataframe_from_rows(rows):
    if pd is not None:
        return pd.DataFrame(rows)
    return SimpleDataFrame(rows)


def require_datasets():
    if load_dataset is None or load_from_disk is None:
        raise ModuleNotFoundError(
            "The 'datasets' package is required when sampling SQuAD directly. "
            "Pass --sample-source trial with --contexts-jsonl to use prebuilt contexts."
        )


def safe_config_manifest():
    try:
        from .pipeline_config import config_manifest

        return config_manifest()
    except Exception as error:
        return {"config_error": f"{type(error).__name__}: {error}"}


def safe_runtime_manifest():
    try:
        from .runtime import runtime_manifest

        return runtime_manifest()
    except Exception as error:
        return {"runtime_error": f"{type(error).__name__}: {error}"}


def compact_pipeline_result(result, artifact_level="full"):
    level = str(artifact_level or "full").strip().casefold()
    if level == "full":
        return result
    if level != "compact":
        raise ValueError(f"Unsupported artifact level: {artifact_level!r}")
    compact = dict(result)
    removed = []
    for key in sorted(COMPACT_RESULT_DROP_KEYS):
        if key in compact:
            compact.pop(key, None)
            removed.append(key)
    compact["artifact_level"] = "compact"
    compact["compact_removed_keys"] = removed
    return compact


def write_json_checkpoint_atomic(path, payload, compact=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as file:
        if compact:
            json.dump(payload, file, ensure_ascii=False, separators=(",", ":"))
        else:
            json.dump(payload, file, indent=2, ensure_ascii=False)
    tmp_path.replace(path)


def append_jsonl_checkpoint(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    records = list(records or [])
    if not records:
        return 0
    with path.open("a", encoding="utf-8", newline="\n") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
            file.write("\n")
    return len(records)


def load_checkpoint_results(path):
    path = Path(path)
    if not path.is_file():
        return []
    if path.suffix.casefold() == ".jsonl":
        results = []
        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if line_number == sum(1 for _ in path.open("r", encoding="utf-8")):
                        print(
                            f"Warning: ignoring corrupt final checkpoint line in {path}: "
                            f"line {line_number}",
                            flush=True,
                        )
                        break
                    raise
                if not isinstance(row, dict):
                    raise ValueError(f"Checkpoint JSONL line {line_number} is not an object: {path}")
                results.append(row)
        return results
    with path.open(encoding="utf-8") as file:
        payload = json.load(file)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("results"), list):
        return payload["results"]
    raise ValueError(f"Checkpoint is not a result list: {path}")


def load_squad_contexts(n_texts=50, min_chars=300, max_chars=1200, seed=42, split="train"):
    require_datasets()
    dataset = load_dataset("rajpurkar/squad", split=split)
    grouped_contexts = group_squad_rows(dataset, source="squad")
    eligible = [
        context
        for context in grouped_contexts
        if min_chars <= len(context.get("text", "")) <= max_chars
    ]
    random.Random(seed).shuffle(eligible)
    contexts = []
    for text_id, context in enumerate(eligible[:n_texts]):
        item = dict(context)
        item["text_id"] = text_id
        item["qa_count"] = len(item.get("qas", []))
        contexts.append(item)

    qa_total = sum(len(context.get("qas", [])) for context in contexts)
    print(f"Loaded {len(contexts)} SQuAD contexts with {qa_total} QA pairs.")
    return contexts


def load_squad_question_sample(
    n_questions=50,
    min_chars=300,
    max_chars=1200,
    seed=42,
    split="train",
    dataset_path="data/squad_hf",
):
    """Randomly sample exactly ``n_questions`` rows, then group shared contexts."""
    require_datasets()
    dataset_path = Path(dataset_path)
    dataset = (
        load_from_disk(str(dataset_path))[split]
        if dataset_path.exists()
        else load_dataset("rajpurkar/squad", split=split)
    )
    eligible = []
    for squad_index, row in enumerate(dataset):
        context = normalize_space(row.get("context", ""))
        question = normalize_space(row.get("question", ""))
        answers = row.get("answers", {}) or {}
        if not (min_chars <= len(context) <= max_chars and question and answers.get("text")):
            continue
        item = dict(row)
        item["squad_index"] = squad_index
        eligible.append(item)

    if len(eligible) < n_questions:
        raise ValueError(
            f"Only {len(eligible)} eligible SQuAD questions; requested {n_questions}."
        )
    sampled_rows = random.Random(seed).sample(eligible, n_questions)
    contexts = group_squad_rows(sampled_rows, source="squad")
    for text_id, context in enumerate(contexts):
        context["text_id"] = text_id
        context["qa_count"] = len(context.get("qas", []))
        context["split"] = split

    qa_total = sum(context["qa_count"] for context in contexts)
    print(
        f"Randomly sampled {qa_total} SQuAD questions across "
        f"{len(contexts)} contexts (seed={seed})."
    )
    return contexts


def make_manual_context(text, title="manual_context"):
    text = normalize_space(text)
    if not text:
        raise ValueError("Manual context is empty.")
    return [{
        "context_id": stable_id(text, prefix="context"),
        "text_id": 0,
        "source": "manual",
        "squad_index": -1,
        "squad_indices": [],
        "title": title or "manual_context",
        "text": text,
        "qas": [],
        "qa_count": 0,
    }]


def run_pipeline(context, context_id=None, mode="inference", title="", qas=None, mcq_limit=5):
    """Unified context-to-graph/question entry point used by tests and scripts."""
    if isinstance(context, dict):
        context_text = context.get("text", context.get("context", ""))
        context_id = context_id or context.get("context_id")
        title = title or context.get("title", "")
        qas = qas if qas is not None else context.get("qas", [])
    else:
        context_text = str(context or "")
    generate_mcq_questions = mode != "graph_export"
    result = run_pipeline_for_text(
        context_text,
        mcq_limit=mcq_limit,
        generate_mcq_questions=generate_mcq_questions,
        context_title=title,
        context_id=context_id or (context.get("context_id", "") if isinstance(context, dict) else ""),
        documents=context.get("documents", []) if isinstance(context, dict) else None,
        evidence_records=context.get("evidence_records", []) if isinstance(context, dict) else None,
        context_source=context.get("source", "") if isinstance(context, dict) else "manual",
    )
    result.update({
        "context_id": context_id or stable_id(context_text, prefix="context"),
        "title": title or "manual_context",
        "text": normalize_space(context_text),
        "qas": qas or [],
        "qa_count": len(qas or []),
        "mode": mode,
        "graph_origin": "raw_extractor_graph",
        "config_manifest": safe_config_manifest(),
        "runtime_manifest": safe_runtime_manifest(),
    })
    result.setdefault("generated_questions", [mcq.get("question", "") for mcq in result.get("mcqs", []) if mcq.get("question")])
    return result


def run_pipeline_for_text(
    text,
    mcq_limit=5,
    generate_mcq_questions=True,
    context_title="",
    *,
    context_id="",
    documents=None,
    evidence_records=None,
    context_source="",
):
    from .claim_store import (
        build_claim_store,
        claim_store_stats,
        claims_to_dicts,
        graph_support_claim_triples,
    )
    from .event_extraction import (
        assemble_event_layer,
        event_graph_quality_metrics,
        event_to_dict,
        generate_event_candidates,
        generate_event_mcqs,
    )
    from .graph_builder import (
        build_graph,
        clear_text_analysis_cache,
        extract_focus_keyphrases,
        extract_nodes,
        extract_triples,
        get_last_candidate_pipeline_stats,
        get_last_triple_extraction_stats,
        graph_quality_metrics,
        graph_to_dict,
        release_transformer_openie,
        reset_candidate_pipeline_stats,
    )
    from .preprocess import (
        is_graphable_sentence,
        preprocess_documents,
        preprocess_text,
        release_coref_model,
    )
    from .provenance import (
        attach_provenance_to_triples,
        merge_evidence_records,
        normalize_documents,
    )

    clear_text_analysis_cache()
    start_time = time.time()
    stage_timings = {}
    print("Pipeline stage: preprocess start")
    stage_time = time.time()
    normalized_context_id = context_id or stable_id(text, prefix="context")
    preprocessing = preprocess_documents(
        documents,
        context_id=normalized_context_id,
    ) if documents else None
    if preprocessing is None:
        preprocessing = preprocess_text(text, deduplicate_segments=False)
        original_sentences = preprocessing.get("sentences", []) or []
        segment_records = []
        for sentence_index, resolved_sentence in enumerate(preprocessing.get("resolved_sentences", []) or []):
            resolved_sentence = normalize_space(resolved_sentence)
            if not resolved_sentence or not is_graphable_sentence(resolved_sentence):
                continue
            source_text = (
                original_sentences[sentence_index]
                if sentence_index < len(original_sentences)
                else resolved_sentence
            )
            segment_records.append({
                "evidence_id": f"{normalized_context_id}:doc_0:sent_{sentence_index}",
                "context_id": normalized_context_id,
                "document_id": f"{normalized_context_id}:doc_0",
                "title": normalize_space(context_title),
                "sentence_id": str(sentence_index),
                "text": normalize_space(source_text),
                "source_text": normalize_space(source_text),
                "resolved_text": resolved_sentence,
                "segment_text": resolved_sentence,
                "is_supporting": False,
            })
        preprocessing["segment_records"] = segment_records
        preprocessing["documents"] = normalize_documents([{
            "document_id": f"{normalized_context_id}:doc_0",
            "title": normalize_space(context_title),
            "sentences": [
                {
                    "sentence_id": record["sentence_id"],
                    "evidence_id": record["evidence_id"],
                    "text": record["text"],
                    "is_supporting": False,
                }
                for record in segment_records
            ],
        }], context_id=normalized_context_id)
        preprocessing["evidence_records"] = list(segment_records)
        preprocessing["provenance_enabled"] = True
    if evidence_records:
        preprocessing["evidence_records"] = merge_evidence_records(
            preprocessing.get("evidence_records", []),
            evidence_records,
        )
    stage_timings["preprocess_seconds"] = round(time.time() - stage_time, 4)
    if os.environ.get("TRAINMCQ_RELEASE_FASTCOREF_AFTER_PREPROCESS") == "1":
        release_coref_model()
    print(f"Pipeline stage: preprocess done in {stage_timings['preprocess_seconds']:.1f}s; segments={len(preprocessing['segments'])}")

    stage_time = time.time()
    print("Pipeline stage: event extraction start")
    events, event_extraction_stats = generate_event_candidates(preprocessing["segments"])
    stage_timings["event_extraction_seconds"] = round(time.time() - stage_time, 4)
    print(
        "Pipeline stage: event extraction done "
        f"in {stage_timings['event_extraction_seconds']:.1f}s; events={event_extraction_stats.get('validated_events', 0)}"
    )

    stage_time = time.time()
    print("Pipeline stage: triple extraction start")
    reset_candidate_pipeline_stats()
    extraction_title = context_title if len(preprocessing.get("documents", []) or []) <= 1 else ""
    triples = extract_triples(preprocessing["segments"], context_title=extraction_title)
    triples = attach_provenance_to_triples(
        triples,
        preprocessing.get("segment_records", []),
    )
    stage_timings["triple_extraction_seconds"] = round(time.time() - stage_time, 4)
    if os.environ.get("TRAINMCQ_RELEASE_REBEL_AFTER_TRIPLES") == "1":
        release_transformer_openie()
    print(f"Pipeline stage: triple extraction done in {stage_timings['triple_extraction_seconds']:.1f}s; triples={len(triples)}")

    stage_time = time.time()
    print("Pipeline stage: graph build start")
    triple_extraction_stats = get_last_triple_extraction_stats()
    focus_keyphrases = extract_focus_keyphrases(text, top_n=12)
    claims = build_claim_store(
        triples,
        focus_keyphrases=focus_keyphrases,
        doc_id=normalized_context_id,
    )
    graph_triples = graph_support_claim_triples(claims)
    claim_stats = claim_store_stats(claims)
    triple_extraction_stats = {**triple_extraction_stats, **claim_stats}
    candidate_nodes = extract_nodes(preprocessing["segments"], triples=graph_triples)
    graph = build_graph(candidate_nodes, graph_triples, topics=focus_keyphrases)
    graph.graph["context_id"] = normalized_context_id
    graph.graph["dataset_source"] = normalize_space(context_source)
    graph.graph["document_count"] = len(preprocessing.get("documents", []) or [])
    graph.graph["require_multidocument_hard"] = (
        normalize_space(context_source).casefold() == "hotpotqa"
    )
    event_layer_stats = assemble_event_layer(graph, events)
    candidate_pipeline_stats = get_last_candidate_pipeline_stats()
    graph_payload = graph_to_dict(graph)
    graph_quality = graph_quality_metrics(graph)
    event_graph_quality = event_graph_quality_metrics(events)
    isolated_nodes = candidate_pipeline_stats.get("isolated_candidate_nodes", [])
    stage_timings["graph_build_seconds"] = round(time.time() - stage_time, 4)
    print(
        "Pipeline stage: graph build done "
        f"in {stage_timings['graph_build_seconds']:.1f}s; nodes={graph.number_of_nodes()} "
        f"edges={graph.number_of_edges() + len(graph.graph.get('literal_edges', []))}"
    )

    mcqs = []
    skipped = []
    diagnostics = []
    mcq_quality = {}
    if generate_mcq_questions and mcq_limit > 0:
        from .mcq import generate_mcqs, mcq_quality_metrics

        stage_time = time.time()
        print("Pipeline stage: MCQ generation start")
        mcqs, skipped, diagnostics = generate_mcqs(
            graph,
            limit=mcq_limit,
            context_text=text,
            focus_keyphrases=focus_keyphrases,
            type_quota="auto",
        )
        event_mcqs, event_skipped = [], []
        if os.environ.get("TRAINMCQ_ENABLE_LEGACY_EVENT_MCQS") == "1":
            event_mcqs, event_skipped = generate_event_mcqs(
                events,
                limit=max(0, mcq_limit - len(mcqs)),
                graph=graph,
            )
        if event_mcqs:
            mcqs.extend(event_mcqs[:max(0, mcq_limit - len(mcqs))])
        if event_skipped:
            skipped.extend({"stage": "event_mcq", **item} for item in event_skipped)
        mcq_quality = mcq_quality_metrics(mcqs, skipped=skipped)
        stage_timings["mcq_generation_seconds"] = round(time.time() - stage_time, 4)
        print(f"Pipeline stage: MCQ generation done in {stage_timings['mcq_generation_seconds']:.1f}s; mcqs={len(mcqs)}")
    else:
        stage_timings["mcq_generation_seconds"] = 0.0
        print("Pipeline stage: MCQ generation skipped; graph/alignment export mode.")

    total_seconds = round(time.time() - start_time, 4)
    return {
        "stage_timings": stage_timings,
        "pipeline_total_seconds": total_seconds,
        "preprocess_manifest": {
            "coref_backend": preprocessing.get("coref_backend", ""),
            "coref_error": preprocessing.get("coref_error", ""),
            "coref_replacement_count": len(preprocessing.get("coref_replacements", []) or []),
            "provenance_enabled": bool(preprocessing.get("provenance_enabled")),
            "document_count": len(preprocessing.get("documents", []) or []),
            "evidence_record_count": len(preprocessing.get("evidence_records", []) or []),
        },
        "evidence_registry": preprocessing.get("evidence_records", []),
        "segments": len(preprocessing["segments"]),
        "nodes_count": graph.number_of_nodes(),
        "edges_count": graph.number_of_edges() + len(graph.graph.get("literal_edges", [])),
        "focus_keyphrases": focus_keyphrases,
        "nodes": graph_payload.get("nodes", []),
        "candidate_nodes": candidate_nodes,
        "isolated_nodes": isolated_nodes,
        "triples": graph_triples,
        "candidate_triples": triples,
        "claims": claims_to_dicts(claims),
        "claim_store_stats": claim_stats,
        "events": [event_to_dict(event) for event in events],
        "event_extraction_stats": event_extraction_stats,
        "event_layer_stats": event_layer_stats,
        "event_graph_quality": event_graph_quality,
        "triple_extraction_stats": triple_extraction_stats,
        "candidate_pipeline_stats": candidate_pipeline_stats,
        "graph": graph_payload,
        "graph_quality": graph_quality,
        "mcqs": mcqs,
        "mcq_quality": mcq_quality,
        "skipped": skipped,
        "diagnostics": diagnostics,
        "config_manifest": safe_config_manifest(),
        "runtime_manifest": safe_runtime_manifest(),
        "graph_origin": "raw_extractor_graph",
    }


def run_squad_experiment(
    contexts,
    mcq_limit_per_text=5,
    max_texts=50,
    checkpoint_every=5,
    generate_mcq_questions=True,
    checkpoint_path="squad50_baseline_checkpoint.json",
    initial_results=None,
    stop_after_seconds=None,
    continue_on_error=False,
    artifact_level="full",
    checkpoint_format="jsonl",
):
    checkpoint_format = str(checkpoint_format or "jsonl").strip().casefold()
    if checkpoint_format not in {"jsonl", "json"}:
        raise ValueError("checkpoint_format must be 'jsonl' or 'json'.")
    artifact_level = str(artifact_level or "full").strip().casefold()
    if artifact_level not in {"full", "compact"}:
        raise ValueError("artifact_level must be 'full' or 'compact'.")

    def context_key(item):
        context_id = str(item.get("context_id", "") or "")
        if context_id:
            return "context_id", context_id
        text_id = item.get("text_id", None)
        if text_id not in (None, ""):
            return "text_id", str(text_id)
        return "text", stable_id(item.get("text", ""), prefix="context")

    def result_key(item):
        context_id = str(item.get("context_id", "") or "")
        if context_id:
            return "context_id", context_id
        text_id = item.get("text_id", None)
        if text_id not in (None, ""):
            return "text_id", str(text_id)
        return "text", stable_id(item.get("text", ""), prefix="context")

    def make_error_result(item, error):
        error_type = type(error).__name__
        error_message = str(error)
        return {
            "segments": 0,
            "nodes_count": 0,
            "edges_count": 0,
            "focus_keyphrases": [],
            "nodes": [],
            "candidate_nodes": [],
            "isolated_nodes": [],
            "triples": [],
            "candidate_triples": [],
            "claims": [],
            "events": [],
            "event_extraction_stats": {},
            "event_layer_stats": {},
            "event_graph_quality": {},
            "triple_extraction_stats": {},
            "candidate_pipeline_stats": {},
            "graph": {"nodes": [], "edges": [], "literal_edges": []},
            "graph_quality": {},
            "mcqs": [],
            "skipped": [{"stage": "pipeline", "reason": "context_pipeline_failed", "error_type": error_type}],
            "diagnostics": [],
            "config_manifest": safe_config_manifest(),
            "runtime_manifest": safe_runtime_manifest(),
            "graph_origin": "pipeline_error",
            "pipeline_error": {
                "type": error_type,
                "message": error_message,
            },
            "context_id": item.get("context_id", stable_id(item.get("text", ""), prefix="context")),
            "text_id": item["text_id"],
            "source": item["source"],
            "squad_index": item["squad_index"],
            "squad_indices": item.get("squad_indices", [item.get("squad_index", -1)]),
            "title": item["title"],
            "text": item["text"],
            "qas": item.get("qas", []),
            "qa_count": len(item.get("qas", [])),
            "split": item.get("split", ""),
        }

    results = list(initial_results or [])
    selected_contexts = contexts[:max_texts]
    completed_keys = {result_key(result) for result in results}
    pending_contexts = [
        item
        for item in selected_contexts
        if context_key(item) not in completed_keys
    ]
    start_time = time.time()
    if results:
        print(
            f"Resuming from {len(results)} checkpoint results; "
            f"pending contexts: {len(pending_contexts)}/{len(selected_contexts)}."
        )

    checkpoint_buffer = []

    def flush_checkpoint(reason="periodic"):
        nonlocal checkpoint_buffer
        if not checkpoint_path:
            checkpoint_buffer = []
            return
        if checkpoint_format == "jsonl":
            written = append_jsonl_checkpoint(checkpoint_path, checkpoint_buffer)
            if written:
                print(f"    Appended {written} checkpoint rows ({reason}): {checkpoint_path}")
            checkpoint_buffer = []
        else:
            write_json_checkpoint_atomic(checkpoint_path, results, compact=artifact_level == "compact")
            print(f"    Saved checkpoint ({reason}): {checkpoint_path}")

    for pending_position, item in enumerate(pending_contexts, start=1):
        if stop_after_seconds is not None and time.time() - start_time >= float(stop_after_seconds):
            print(
                "Reached stop_after_seconds before next context; "
                f"saving checkpoint with {len(results)}/{len(selected_contexts)} results."
            )
            flush_checkpoint(reason="stop")
            break
        position = len(selected_contexts) - len(pending_contexts) + pending_position
        print(f"[{position}/{len(selected_contexts)}] Running text_id={item['text_id']} | title={item['title']}")
        try:
            result = run_pipeline_for_text(
                item["text"],
                mcq_limit=mcq_limit_per_text,
                generate_mcq_questions=generate_mcq_questions,
                context_title=item.get("title", ""),
                context_id=item.get("context_id", ""),
                documents=item.get("documents", []),
                evidence_records=item.get("evidence_records", []),
                context_source=item.get("source", ""),
            )
            result.update({
                "context_id": item.get("context_id", stable_id(item.get("text", ""), prefix="context")),
                "text_id": item["text_id"],
                "source": item["source"],
                "squad_index": item["squad_index"],
                "squad_indices": item.get("squad_indices", [item.get("squad_index", -1)]),
                "title": item["title"],
                "text": item["text"],
                "qas": item.get("qas", []),
                "qa_count": len(item.get("qas", [])),
                "split": item.get("split", ""),
            })
        except Exception as error:
            if not continue_on_error:
                raise
            print(
                "Context pipeline failed; saving error placeholder and continuing: "
                f"{type(error).__name__}: {error}"
            )
            result = make_error_result(item, error)
        result = compact_pipeline_result(result, artifact_level=artifact_level)
        results.append(result)
        checkpoint_buffer.append(result)
        print(f"MCQs: {len(result['mcqs'])} | Nodes: {result['nodes_count']} | Edges: {result['edges_count']}")

        if checkpoint_every and pending_position % checkpoint_every == 0:
            flush_checkpoint(reason="periodic")

    flush_checkpoint(reason="final")
    elapsed = time.time() - start_time
    print(f"Done. Texts: {len(results)} | Total MCQs: {sum(len(r['mcqs']) for r in results)} | Time: {elapsed/60:.2f} minutes")
    return results


def save_squad_baseline_outputs(
    results,
    baseline_json_path="squad50_baseline_mcq.json",
    baseline_csv_path="squad50_baseline_for_review.csv",
    export_question_training=True,
    question_sft_jsonl_path="question_sft_training.jsonl",
    question_auxiliary_jsonl_path=None,
    qa_alignment_jsonl_path="qa_alignment.jsonl",
    question_plan_jsonl_path="question_plans.jsonl",
    question_training_metrics_path="question_training_metrics.json",
    question_training_skipped_jsonl_path="question_training_skipped.jsonl",
    question_alignment_review_csv_path="question_alignment_review.csv",
    question_alignment_review_sample_size=25,
    question_alignment_review_seed=42,
    sft_export_policy="strict",
    compact_json=False,
):
    with open(baseline_json_path, "w", encoding="utf-8") as file:
        if compact_json:
            json.dump(results, file, ensure_ascii=False, separators=(",", ":"))
        else:
            json.dump(results, file, indent=2, ensure_ascii=False)

    review_df = flatten_mcq_results(results)
    review_df.to_csv(baseline_csv_path, index=False, encoding="utf-8")

    print("Saved:", baseline_json_path)
    print("Saved:", baseline_csv_path)
    print("Rows for review:", len(review_df))
    output = {
        "baseline_json_path": str(baseline_json_path),
        "baseline_csv_path": str(baseline_csv_path),
        "review_rows": int(len(review_df)),
    }
    if export_question_training:
        output.update(save_question_training_outputs(
            results,
            sft_jsonl_path=question_sft_jsonl_path,
            auxiliary_jsonl_path=question_auxiliary_jsonl_path,
            alignment_jsonl_path=qa_alignment_jsonl_path,
            plan_jsonl_path=question_plan_jsonl_path,
            metrics_json_path=question_training_metrics_path,
            skipped_jsonl_path=question_training_skipped_jsonl_path,
            review_csv_path=question_alignment_review_csv_path,
            review_sample_size=question_alignment_review_sample_size,
            review_seed=question_alignment_review_seed,
            sft_export_policy=sft_export_policy,
        ))
    return output


def save_question_training_outputs(
    results,
    sft_jsonl_path="question_sft_training.jsonl",
    auxiliary_jsonl_path=None,
    alignment_jsonl_path="qa_alignment.jsonl",
    plan_jsonl_path="question_plans.jsonl",
    metrics_json_path="question_training_metrics.json",
    skipped_jsonl_path="question_training_skipped.jsonl",
    review_csv_path="question_alignment_review.csv",
    review_sample_size=25,
    review_seed=42,
    sft_export_policy="strict",
):
    from .question_training_data import save_question_training_bundle

    output = save_question_training_bundle(
        results,
        sft_jsonl_path=sft_jsonl_path,
        auxiliary_jsonl_path=auxiliary_jsonl_path,
        alignment_jsonl_path=alignment_jsonl_path,
        plan_jsonl_path=plan_jsonl_path,
        metrics_json_path=metrics_json_path,
        skipped_jsonl_path=skipped_jsonl_path,
        review_csv_path=review_csv_path,
        review_sample_size=review_sample_size,
        review_seed=review_seed,
        sft_export_policy=sft_export_policy,
    )
    print("Saved:", output["sft_jsonl_path"])
    if output.get("auxiliary_jsonl_path"):
        print("Saved:", output["auxiliary_jsonl_path"])
    print("Saved:", output["alignment_jsonl_path"])
    print("Saved:", output["plan_jsonl_path"])
    print("Saved:", output["skipped_jsonl_path"])
    print("Saved:", output["review_csv_path"])
    print("Saved:", output["metrics_json_path"])
    print("Question SFT rows:", output["sft_record_count"])
    print("Question SFT skipped:", output["skipped_training_examples"])
    print("Question alignment review rows:", output["alignment_review_rows"])
    return output


def flatten_node_results(results):
    rows = []
    for result in results:
        for node in result.get("nodes", []):
            rows.append({
                "text_id": result.get("text_id", ""),
                "title": result.get("title", ""),
                "node_id": node.get("id", ""),
                "name": node.get("name", ""),
                "canonical_name": node.get("canonical_name", ""),
                "type": node.get("type", ""),
                "graph_level": node.get("graph_level", ""),
                "node_kind": node.get("node_kind", ""),
                "schema_role": node.get("schema_role", ""),
                "score": node.get("score", ""),
                "quality_score": node.get("quality_score", ""),
                "final_score": node.get("final_score", ""),
                "edge_support": node.get("edge_support", ""),
                "frequency": node.get("frequency", ""),
                "candidate_sources": " | ".join(node.get("candidate_sources", [])) if isinstance(node.get("candidate_sources", []), list) else node.get("candidate_sources", ""),
                "contexts": " | ".join(node.get("contexts", [])) if isinstance(node.get("contexts", []), list) else node.get("contexts", ""),
                "aliases": " | ".join(node.get("aliases", [])) if isinstance(node.get("aliases", []), list) else node.get("aliases", ""),
            })
    return dataframe_from_rows(rows)


def flatten_triple_results(results):
    rows = []
    for result in results:
        stats = result.get("triple_extraction_stats", {})
        for triple in result.get("triples", []):
            rows.append({
                "text_id": result.get("text_id", ""),
                "title": result.get("title", ""),
                "subject": triple.get("subject", ""),
                "predicate": triple.get("predicate", ""),
                "canonical_relation": triple.get("canonical_relation", ""),
                "relation_family": triple.get("relation_family", ""),
                "open_relation": triple.get("open_relation", ""),
                "object": triple.get("object", ""),
                "object_type": triple.get("object_type", ""),
                "literal": triple.get("literal", ""),
                "literal_value_type": triple.get("literal_value_type", ""),
                "source": triple.get("source", ""),
                "source_family": triple.get("source_family", triple.get("score_features", {}).get("source_family", "")),
                "pattern_id": triple.get("pattern_id", triple.get("score_features", {}).get("pattern_id", "")),
                "confidence": triple.get("confidence", ""),
                "score": triple.get("score", ""),
                "claim_id": triple.get("claim_id", ""),
                "claim_status": triple.get("claim_status", ""),
                "questionability_score": triple.get("questionability_score", ""),
                "claim_reasons": " | ".join(triple.get("claim_reasons", []) or []),
                "score_features": json.dumps(triple.get("score_features", {}), ensure_ascii=False),
                "negated": triple.get("negated", ""),
                "modal": triple.get("modal", ""),
                "modal_source": triple.get("modal_source", ""),
                "attributed": triple.get("attributed", triple.get("attribution", "")),
                "attribution_source": triple.get("attribution_source", ""),
                "predicate_surface": triple.get("predicate_surface", ""),
                "predicate_lemma": triple.get("predicate_lemma", ""),
                "relation_grounding": json.dumps(triple.get("relation_grounding", {}), ensure_ascii=False),
                "subject_span": json.dumps(triple.get("subject_span", None), ensure_ascii=False),
                "object_span": json.dumps(triple.get("object_span", None), ensure_ascii=False),
                "duplicate_count": triple.get("duplicate_count", 1),
                "evidence": triple.get("evidence", ""),
                "generated_triples_total": stats.get("generated_triples", ""),
                "validated_triples_total": stats.get("validated_triples", ""),
                "rejected_triples_total": stats.get("rejected_triples", ""),
                "triple_rejection_reasons": json.dumps(stats.get("triple_rejection_reasons", {}), ensure_ascii=False),
                "rule_accepted_total": stats.get("rule_accepted", ""),
                "rebel_enabled": stats.get("rebel_enabled", ""),
                "rebel_raw_total": stats.get("rebel_raw", ""),
                "rebel_skipped_cpu": stats.get("rebel_skipped_cpu", ""),
                "rebel_postprocess_errors": stats.get("rebel_postprocess_errors", ""),
                "surface_rule_errors": stats.get("surface_rule_errors", ""),
                "sentence_errors": stats.get("sentence_errors", ""),
                "rebel_accepted_total": stats.get("rebel_accepted", ""),
                "rebel_model": stats.get("rebel_model", ""),
                "rebel_device": stats.get("rebel_device", ""),
                "rebel_error": stats.get("rebel_error", ""),
                "deduplicated_triples": stats.get("deduplicated_triples", ""),
            })
    return dataframe_from_rows(rows)


def flatten_claim_results(results):
    rows = []
    for result in results:
        stats = result.get("claim_store_stats", {})
        for claim in result.get("claims", []):
            evidence = claim.get("evidence", {}) or {}
            triple = claim.get("triple", {}) or {}
            rows.append({
                "text_id": result.get("text_id", ""),
                "title": result.get("title", ""),
                "claim_id": claim.get("claim_id", ""),
                "status": claim.get("status", ""),
                "head_text": claim.get("head_text", ""),
                "predicate": claim.get("predicate", ""),
                "tail_text": claim.get("tail_text", ""),
                "score": claim.get("score", ""),
                "questionability_score": claim.get("questionability_score", ""),
                "confidence": claim.get("confidence", ""),
                "source": claim.get("source", ""),
                "extractor_agreement": " | ".join(claim.get("extractor_agreement", []) or []),
                "reasons": " | ".join(claim.get("reasons", []) or []),
                "evidence_text": evidence.get("text", ""),
                "evidence_char_start": evidence.get("char_start", ""),
                "evidence_char_end": evidence.get("char_end", ""),
                "subject_span": json.dumps(triple.get("subject_span", None), ensure_ascii=False),
                "object_span": json.dumps(triple.get("object_span", None), ensure_ascii=False),
                "claims_total": stats.get("claims_total", ""),
                "accepted_claims": stats.get("accepted_claims", ""),
                "uncertain_claims": stats.get("uncertain_claims", ""),
                "rejected_claims": stats.get("rejected_claims", ""),
                "claim_rejection_reasons": json.dumps(stats.get("claim_rejection_reasons", {}), ensure_ascii=False),
                "schema_version": stats.get("schema_version", ""),
            })
    return dataframe_from_rows(rows)


def flatten_event_results(results):
    rows = []
    for result in results:
        stats = result.get("event_extraction_stats", {})
        for event in result.get("events", []):
            rows.append({
                "text_id": result.get("text_id", ""),
                "title": result.get("title", ""),
                "event_id": event.get("event_id", ""),
                "trigger": event.get("trigger", ""),
                "predicate": event.get("predicate", ""),
                "source": event.get("source", ""),
                "confidence": event.get("confidence", ""),
                "score": event.get("score", ""),
                "valid": event.get("valid", ""),
                "reasons": " | ".join(event.get("reasons", [])),
                "trigger_span": json.dumps(event.get("trigger_span", None), ensure_ascii=False),
                "original_evidence": event.get("original_evidence", event.get("evidence", "")),
                "resolved_evidence": event.get("resolved_evidence", event.get("evidence", "")),
                "effect_span": json.dumps((event.get("role_spans", {}) or {}).get("effect", []), ensure_ascii=False),
                "cause_span": event.get("cause_span", ""),
                "cause_items_json": json.dumps(event.get("cause_items", []), ensure_ascii=False),
                "cue": event.get("cue", ""),
                "quote_balanced": event.get("quote_balanced", ""),
                "boundary_quality": (event.get("scores", {}) or {}).get("boundary_quality", ""),
                "coreference_quality": (event.get("scores", {}) or {}).get("coreference_quality", ""),
                "syntactic_role_support": (event.get("scores", {}) or {}).get("syntactic_role_support", ""),
                "roles_json": json.dumps(event.get("roles", {}), ensure_ascii=False),
                "scores_json": json.dumps(event.get("scores", {}), ensure_ascii=False),
                "evidence": event.get("evidence", ""),
                "marker_triggered_sentences": stats.get("marker_triggered_sentences", ""),
                "rule_event_candidates": stats.get("rule_event_candidates", ""),
                "validated_events": stats.get("validated_events", ""),
                "rejected_events": stats.get("rejected_events", ""),
                "rejection_reasons": json.dumps(stats.get("rejection_reasons", {}), ensure_ascii=False),
            })
    return dataframe_from_rows(rows)


def flatten_event_role_results(results):
    rows = []
    for result in results:
        for event in result.get("events", []):
            roles = event.get("roles", {}) or {}
            role_spans = event.get("role_spans", {}) or {}
            role_scores = event.get("role_scores", {}) or {}
            for role, values in roles.items():
                if role in {"cue", "cause_span"}:
                    continue
                for index, value in enumerate(values):
                    spans = role_spans.get(role, []) or []
                    scores = role_scores.get(role, []) or []
                    rows.append({
                        "text_id": result.get("text_id", ""),
                        "title": result.get("title", ""),
                        "event_id": event.get("event_id", ""),
                        "role_id": f"{event.get('event_id', '')}_{role}_{index}",
                        "role": role,
                        "value": value,
                        "value_original": value,
                        "value_resolved": value,
                        "original_span": json.dumps(spans[index] if index < len(spans) else None, ensure_ascii=False),
                        "resolved_span": json.dumps(spans[index] if index < len(spans) else None, ensure_ascii=False),
                        "linked_entity_id": "",
                        "span_grounding": 1.0 if index < len(spans) and spans[index] else 0.0,
                        "boundary_quality": (event.get("scores", {}) or {}).get("boundary_quality", ""),
                        "syntactic_support": (event.get("scores", {}) or {}).get("syntactic_role_support", ""),
                        "fluency": (event.get("scores", {}) or {}).get("role_fluency", ""),
                        "role_score": scores[index] if index < len(scores) else event.get("score", ""),
                        "reasons": " | ".join(event.get("reasons", [])),
                        "predicate": event.get("predicate", ""),
                        "score": event.get("score", ""),
                        "evidence": event.get("evidence", ""),
                    })
    return dataframe_from_rows(rows)


def save_single_context_debug_outputs(
    results,
    debug_json_path="single_context_debug.json",
    nodes_csv_path="single_context_nodes.csv",
    triples_csv_path="single_context_triples.csv",
    claims_csv_path="single_context_claims.csv",
    questions_csv_path="single_context_questions.csv",
    events_csv_path="single_context_events.csv",
    event_roles_csv_path="single_context_event_roles.csv",
):
    with open(debug_json_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)

    nodes_df = flatten_node_results(results)
    triples_df = flatten_triple_results(results)
    claims_df = flatten_claim_results(results)
    questions_df = flatten_mcq_results(results, config_name="single_context_debug")
    events_df = flatten_event_results(results)
    event_roles_df = flatten_event_role_results(results)
    nodes_df.to_csv(nodes_csv_path, index=False, encoding="utf-8")
    triples_df.to_csv(triples_csv_path, index=False, encoding="utf-8")
    claims_df.to_csv(claims_csv_path, index=False, encoding="utf-8")
    questions_df.to_csv(questions_csv_path, index=False, encoding="utf-8")
    events_df.to_csv(events_csv_path, index=False, encoding="utf-8")
    event_roles_df.to_csv(event_roles_csv_path, index=False, encoding="utf-8")

    print("Saved:", debug_json_path)
    print("Saved:", nodes_csv_path)
    print("Saved:", triples_csv_path)
    print("Saved:", claims_csv_path)
    print("Saved:", questions_csv_path)
    print("Saved:", events_csv_path)
    print("Saved:", event_roles_csv_path)
    return {
        "debug_json_path": str(debug_json_path),
        "nodes_csv_path": str(nodes_csv_path),
        "triples_csv_path": str(triples_csv_path),
        "claims_csv_path": str(claims_csv_path),
        "questions_csv_path": str(questions_csv_path),
        "events_csv_path": str(events_csv_path),
        "event_roles_csv_path": str(event_roles_csv_path),
        "debug_artifact_paths": [str(debug_json_path), str(nodes_csv_path), str(triples_csv_path), str(claims_csv_path), str(questions_csv_path), str(events_csv_path), str(event_roles_csv_path)],
        "node_rows": int(len(nodes_df)),
        "triple_rows": int(len(triples_df)),
        "claim_rows": int(len(claims_df)),
        "question_rows": int(len(questions_df)),
        "event_rows": int(len(events_df)),
        "event_role_rows": int(len(event_roles_df)),
    }


def flatten_mcq_results(results, config_name="baseline_full_pipeline"):
    rows = []

    for result in results:
        for mcq_id, mcq in enumerate(result["mcqs"]):
            options = mcq.get("options", {})
            correct_option = mcq.get("correct_option", "")
            rows.append({
                "config": config_name,
                "text_id": result["text_id"],
                "squad_index": result["squad_index"],
                "title": result["title"],
                "mcq_id": mcq_id,
                "question": mcq.get("question", ""),
                "A": options.get("A", ""),
                "B": options.get("B", ""),
                "C": options.get("C", ""),
                "D": options.get("D", ""),
                "correct_option": correct_option,
                "correct_answer": options.get(correct_option, ""),
                "anchor": mcq.get("anchor", ""),
                "anchor_ner": mcq.get("anchor_ner", ""),
                "anchor_fine_type": mcq.get("anchor_fine_type", ""),
                "expected_answer_type": mcq.get("expected_answer_type", ""),
                "effective_answer_type": mcq.get("effective_answer_type", ""),
                "domain": mcq.get("domain", ""),
                "evidence": mcq.get("evidence", ""),
                "subject": mcq.get("subject", ""),
                "predicate": mcq.get("predicate", ""),
                "object": mcq.get("object", ""),
                "edge_score": mcq.get("edge_score", ""),
                "claim_id": mcq.get("claim_id", ""),
                "claim_status": mcq.get("claim_status", ""),
                "questionability_score": mcq.get("questionability_score", ""),
                "claim_reasons": " | ".join(mcq.get("claim_reasons", []) or []),
                "focus_score": mcq.get("focus_score", ""),
                "centrality_score": mcq.get("centrality_score", ""),
                "keyword_overlap": mcq.get("keyword_overlap", ""),
                "focus_penalty": mcq.get("focus_penalty", ""),
                "focus_keyphrases": " | ".join(mcq.get("focus_keyphrases", [])) if isinstance(mcq.get("focus_keyphrases", []), list) else mcq.get("focus_keyphrases", ""),
                "question_source": mcq.get("question_source", ""),
                "qwen_failure_reason": mcq.get("qwen_failure_reason", ""),
                "event_id": mcq.get("event_id", ""),
                "event_role": mcq.get("event_role", ""),
                "question_type": mcq.get("question_type", ""),
                "distractor_sources": " | ".join(item.get("source", "") for item in mcq.get("distractor_metadata", [])),
                "distractor_scores": " | ".join(str(item.get("score", "")) for item in mcq.get("distractor_metadata", [])),
                "distractor_answer_similarity": " | ".join(str(item.get("answer_similarity", "")) for item in mcq.get("distractor_metadata", [])),
                "distractor_question_fit": " | ".join(str(item.get("question_fit_similarity", "")) for item in mcq.get("distractor_metadata", [])),
                "distractor_cross_encoder_score": " | ".join(str(item.get("cross_encoder_score", "")) for item in mcq.get("distractor_metadata", [])),
                "distractor_hardness": " | ".join(str(item.get("distractor_hardness", "")) for item in mcq.get("distractor_metadata", [])),
                "distractor_hard": " | ".join(str(item.get("hard_distractor", "")) for item in mcq.get("distractor_metadata", [])),
                "distractor_hard_reasons": " | ".join(str(item.get("hard_rejection_reason", "")) for item in mcq.get("distractor_metadata", [])),
                "distractor_role_types": " | ".join(str(item.get("role", "")) for item in mcq.get("distractor_metadata", [])),
                "distractor_role_type_scores": " | ".join(str(item.get("role_type_score", "")) for item in mcq.get("distractor_metadata", [])),
                "distractor_length_balance": " | ".join(str(item.get("length_balance", "")) for item in mcq.get("distractor_metadata", [])),
                "distractor_evidence_entailment": " | ".join(str(item.get("evidence_entailment", "")) for item in mcq.get("distractor_metadata", [])),
                "distractor_plausibility": " | ".join(str(item.get("plausibility", "")) for item in mcq.get("distractor_metadata", [])),
                "distractor_final_scores": " | ".join(str(item.get("final_score", item.get("score", ""))) for item in mcq.get("distractor_metadata", [])),
                "text": result["text"],
                "question_validity": mcq.get("question_validity", ""),
                "answer_correctness": mcq.get("answer_correctness", ""),
                "distractor_type_consistency": mcq.get("distractor_type_consistency", ""),
                "distractor_plausibility": "",
                "overall_quality": mcq.get("overall_quality", ""),
                "review_note": mcq.get("review_note", ""),
            })

    return dataframe_from_rows(rows)


