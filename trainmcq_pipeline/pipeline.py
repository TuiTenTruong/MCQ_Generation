"""SQuAD context experiment and export orchestration helpers."""

import json
import os
import random
import time

import pandas as pd
from datasets import load_dataset

from .preprocess import normalize_space, preprocess_text, release_coref_model
from .graph_builder import (
    build_graph,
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
from .event_extraction import (
    assemble_event_layer,
    event_graph_quality_metrics,
    event_to_dict,
    generate_event_candidates,
    generate_event_mcqs,
)
from .claim_store import (
    accepted_claim_triples,
    build_claim_store,
    claim_store_stats,
    claims_to_dicts,
)


def load_squad_contexts(n_texts=50, min_chars=300, max_chars=1200, seed=42, split="train"):
    dataset = load_dataset("rajpurkar/squad", split=split)
    indices = list(range(len(dataset)))
    random.Random(seed).shuffle(indices)

    contexts = []
    seen = set()

    for index in indices:
        item = dataset[index]
        context = normalize_space(item["context"])
        if context in seen:
            continue
        if min_chars <= len(context) <= max_chars:
            contexts.append({
                "text_id": len(contexts),
                "source": "squad",
                "squad_index": int(index),
                "title": item.get("title", ""),
                "text": context,
            })
            seen.add(context)
        if len(contexts) >= n_texts:
            break

    print(f"Loaded {len(contexts)} SQuAD contexts.")
    return contexts


def make_manual_context(text, title="manual_context"):
    text = normalize_space(text)
    if not text:
        raise ValueError("Manual context is empty.")
    return [{
        "text_id": 0,
        "source": "manual",
        "squad_index": -1,
        "title": title or "manual_context",
        "text": text,
    }]


def run_pipeline_for_text(text, mcq_limit=5):
    from .mcq import generate_mcqs

    start_time = time.time()
    print("Pipeline stage: preprocess start")
    preprocessing = preprocess_text(text)
    if os.environ.get("TRAINMCQ_RELEASE_FASTCOREF_AFTER_PREPROCESS") == "1":
        release_coref_model()
    print(f"Pipeline stage: preprocess done in {time.time() - start_time:.1f}s; segments={len(preprocessing['segments'])}")

    stage_time = time.time()
    print("Pipeline stage: event extraction start")
    events, event_extraction_stats = generate_event_candidates(preprocessing["segments"])
    print(
        "Pipeline stage: event extraction done "
        f"in {time.time() - stage_time:.1f}s; events={event_extraction_stats.get('validated_events', 0)}"
    )

    stage_time = time.time()
    print("Pipeline stage: triple extraction start")
    reset_candidate_pipeline_stats()
    triples = extract_triples(preprocessing["segments"])
    if os.environ.get("TRAINMCQ_RELEASE_REBEL_AFTER_TRIPLES") == "1":
        release_transformer_openie()
    print(f"Pipeline stage: triple extraction done in {time.time() - stage_time:.1f}s; triples={len(triples)}")

    stage_time = time.time()
    print("Pipeline stage: graph build start")
    triple_extraction_stats = get_last_triple_extraction_stats()
    focus_keyphrases = extract_focus_keyphrases(text, top_n=12)
    claims = build_claim_store(triples, focus_keyphrases=focus_keyphrases)
    accepted_triples = accepted_claim_triples(claims)
    claim_stats = claim_store_stats(claims)
    triple_extraction_stats = {**triple_extraction_stats, **claim_stats}
    candidate_nodes = extract_nodes(preprocessing["segments"], triples=accepted_triples)
    graph = build_graph(candidate_nodes, accepted_triples, topics=focus_keyphrases)
    event_layer_stats = assemble_event_layer(graph, events)
    candidate_pipeline_stats = get_last_candidate_pipeline_stats()
    graph_payload = graph_to_dict(graph)
    graph_quality = graph_quality_metrics(graph)
    event_graph_quality = event_graph_quality_metrics(events)
    isolated_nodes = candidate_pipeline_stats.get("isolated_candidate_nodes", [])
    print(
        "Pipeline stage: graph build done "
        f"in {time.time() - stage_time:.1f}s; nodes={graph.number_of_nodes()} "
        f"edges={graph.number_of_edges() + len(graph.graph.get('literal_edges', []))}"
    )

    stage_time = time.time()
    print("Pipeline stage: MCQ generation start")
    mcqs, skipped, diagnostics = generate_mcqs(
        graph,
        limit=mcq_limit,
        context_text=text,
        focus_keyphrases=focus_keyphrases,
        type_quota="auto",
    )
    event_mcqs, event_skipped = generate_event_mcqs(events, limit=max(0, mcq_limit - len(mcqs)), graph=graph)
    if event_mcqs:
        mcqs.extend(event_mcqs[:max(0, mcq_limit - len(mcqs))])
    if event_skipped:
        skipped.extend({"stage": "event_mcq", **item} for item in event_skipped)
    print(f"Pipeline stage: MCQ generation done in {time.time() - stage_time:.1f}s; mcqs={len(mcqs)}")

    return {
        "segments": len(preprocessing["segments"]),
        "nodes_count": graph.number_of_nodes(),
        "edges_count": graph.number_of_edges() + len(graph.graph.get("literal_edges", [])),
        "focus_keyphrases": focus_keyphrases,
        "nodes": graph_payload.get("nodes", []),
        "candidate_nodes": candidate_nodes,
        "isolated_nodes": isolated_nodes,
        "triples": accepted_triples,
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
        "skipped": skipped,
        "diagnostics": diagnostics,
    }


def run_squad_experiment(contexts, mcq_limit_per_text=5, max_texts=50, checkpoint_every=5):
    results = []
    selected_contexts = contexts[:max_texts]
    start_time = time.time()

    for position, item in enumerate(selected_contexts, start=1):
        print(f"[{position}/{len(selected_contexts)}] Running text_id={item['text_id']} | title={item['title']}")
        result = run_pipeline_for_text(item["text"], mcq_limit=mcq_limit_per_text)
        result.update({
            "text_id": item["text_id"],
            "source": item["source"],
            "squad_index": item["squad_index"],
            "title": item["title"],
            "text": item["text"],
        })
        results.append(result)
        print(f"MCQs: {len(result['mcqs'])} | Nodes: {result['nodes_count']} | Edges: {result['edges_count']}")

        if checkpoint_every and position % checkpoint_every == 0:
            checkpoint_path = "squad50_baseline_checkpoint.json"
            with open(checkpoint_path, "w", encoding="utf-8") as file:
                json.dump(results, file, indent=2, ensure_ascii=False)
            print(f"    Saved checkpoint: {checkpoint_path}")

    elapsed = time.time() - start_time
    print(f"Done. Texts: {len(results)} | Total MCQs: {sum(len(r['mcqs']) for r in results)} | Time: {elapsed/60:.2f} minutes")
    return results


def save_squad_baseline_outputs(
    results,
    baseline_json_path="squad50_baseline_mcq.json",
    baseline_csv_path="squad50_baseline_for_review.csv",
):
    with open(baseline_json_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)

    review_df = flatten_mcq_results(results)
    review_df.to_csv(baseline_csv_path, index=False, encoding="utf-8")

    print("Saved:", baseline_json_path)
    print("Saved:", baseline_csv_path)
    print("Rows for review:", len(review_df))
    return {
        "baseline_json_path": str(baseline_json_path),
        "baseline_csv_path": str(baseline_csv_path),
        "review_rows": int(len(review_df)),
    }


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
    return pd.DataFrame(rows)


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
                "object": triple.get("object", ""),
                "object_type": triple.get("object_type", ""),
                "literal": triple.get("literal", ""),
                "literal_value_type": triple.get("literal_value_type", ""),
                "source": triple.get("source", ""),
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
    return pd.DataFrame(rows)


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
    return pd.DataFrame(rows)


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
    return pd.DataFrame(rows)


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
    return pd.DataFrame(rows)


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
                "distractor_role_types": " | ".join(str(item.get("role", "")) for item in mcq.get("distractor_metadata", [])),
                "distractor_role_type_scores": " | ".join(str(item.get("role_type_score", "")) for item in mcq.get("distractor_metadata", [])),
                "distractor_length_balance": " | ".join(str(item.get("length_balance", "")) for item in mcq.get("distractor_metadata", [])),
                "distractor_evidence_entailment": " | ".join(str(item.get("evidence_entailment", "")) for item in mcq.get("distractor_metadata", [])),
                "distractor_plausibility": " | ".join(str(item.get("plausibility", "")) for item in mcq.get("distractor_metadata", [])),
                "distractor_final_scores": " | ".join(str(item.get("final_score", item.get("score", ""))) for item in mcq.get("distractor_metadata", [])),
                "text": result["text"],
                "question_validity": "",
                "answer_correctness": "",
                "distractor_type_consistency": "",
                "distractor_plausibility": "",
                "overall_quality": "",
                "review_note": "",
            })

    return pd.DataFrame(rows)


