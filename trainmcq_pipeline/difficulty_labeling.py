"""Structural difficulty labels for controlled question generation."""

from __future__ import annotations

import re

from .qa_graph_alignment import content_tokens, normalize_space


CAUSAL_RELATIONS = {"caused_by", "cause", "because_of", "purpose", "used_for"}
TEMPORAL_RELATIONS = {"completed_in", "time", "date", "inception", "founded_in", "ended_in", "publication_frequency"}
LOCATION_RELATIONS = {"location", "located_in", "near", "next_to", "proximity_to"}
COUNT_RELATIONS = {"count", "number", "household_count", "retreat_count", "flee_count", "certification_count"}
PURPOSE_RELATIONS = {"purpose", "used_for", "intended_for"}
METHOD_RELATIONS = {"method", "organized_as", "performed_by", "implemented_by"}
COMPARISON_RELATIONS = {"compared_with", "greater_than", "less_than", "wider_than", "narrower_than", "difference"}
COMPARISON_QUESTION_PATTERN = re.compile(
    r"\b(?:between|earlier|first|later|older|younger|larger|smaller|more|less|same|different)\b"
    r"|\bwhich\s+of\b|,\s*or\b|\bor\s+[A-Z][A-Za-z]",
    flags=re.IGNORECASE,
)
QUESTION_OVERLAP_GENERIC_TOKENS = {
    "answer", "called", "device", "form", "kind", "make", "made", "name",
    "present", "previously", "stand", "type",
}


def _token_variants(token):
    token = normalize_space(token).casefold()
    variants = {token} if token else set()
    if len(token) > 4 and token.endswith("ies"):
        variants.add(f"{token[:-3]}y")
    if len(token) > 4 and token.endswith("ing"):
        variants.add(token[:-3])
        if len(token) > 5:
            variants.add(token[:-3] + "e")
    if len(token) > 3 and token.endswith("ed"):
        variants.add(token[:-2])
        variants.add(token[:-1])
    if len(token) > 3 and token.endswith("es"):
        variants.add(token[:-2])
    if len(token) > 3 and token.endswith("s"):
        variants.add(token[:-1])
    if token.endswith("ce"):
        variants.add(token[:-2] + "se")
    if token.endswith("se"):
        variants.add(token[:-2] + "ce")
    return {variant for variant in variants if len(variant) > 1}


def _expanded_content_tokens(text):
    tokens = set()
    for token in content_tokens(text):
        tokens.update(_token_variants(token))
    return tokens


def _question_overlap_tokens(text):
    return {
        token
        for token in _expanded_content_tokens(text)
        if token not in QUESTION_OVERLAP_GENERIC_TOKENS
    }


def _token_overlap(left, right):
    left_tokens = _question_overlap_tokens(left)
    right_tokens = _expanded_content_tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / max(1, len(left_tokens))


def _supporting_paths_connected(paths):
    endpoint_sets = []
    for path in paths or []:
        if not isinstance(path, (list, tuple)) or len(path) < 3:
            continue
        endpoints = {
            normalize_space(path[0]).casefold(),
            normalize_space(path[2]).casefold(),
        }
        endpoints.discard("")
        if endpoints:
            endpoint_sets.append(endpoints)
    if not endpoint_sets:
        return False
    connected = set(endpoint_sets[0])
    remaining = endpoint_sets[1:]
    while remaining:
        newly_connected = [values for values in remaining if values & connected]
        if not newly_connected:
            return False
        for values in newly_connected:
            connected.update(values)
            remaining.remove(values)
    return True


def structural_features_from_alignment(alignment):
    supporting_edges = list(dict.fromkeys(alignment.get("supporting_edge_ids", []) or []))
    supporting_paths = alignment.get("supporting_path", []) or []
    relation = normalize_space(alignment.get("target_relation", "")).casefold().replace(" ", "_")
    evidence_value = alignment.get("supporting_evidence_sentences", []) or alignment.get("evidence_sentence", "")
    if isinstance(evidence_value, (list, tuple)):
        evidence_sentences = [normalize_space(value) for value in evidence_value if normalize_space(value)]
    else:
        evidence_sentences = [normalize_space(evidence_value)] if normalize_space(evidence_value) else []
    evidence_sentences = list(dict.fromkeys(evidence_sentences))
    evidence = " ".join(evidence_sentences)
    question = alignment.get("question", "")
    dataset_source = normalize_space(
        alignment.get("dataset_source", "") or alignment.get("source", "")
    ).casefold()
    hotpotqa_level = normalize_space(alignment.get("hotpotqa_level", "")).casefold()
    hotpotqa_type = normalize_space(alignment.get("hotpotqa_type", "")).casefold()
    node_ids = set()
    relations = set()
    relation_count = 0
    for path in supporting_paths:
        if isinstance(path, (list, tuple)) and len(path) >= 3:
            node_ids.add(normalize_space(path[0]))
            node_ids.add(normalize_space(path[2]))
            relations.add(normalize_space(path[1]).casefold().replace(" ", "_"))
            relation_count += 1
    supporting_sentence_count = len(evidence_sentences)
    supporting_evidence_ids = list(dict.fromkeys(
        normalize_space(value)
        for value in alignment.get("supporting_evidence_ids", []) or []
        if normalize_space(value)
    ))
    supporting_document_ids = list(dict.fromkeys(
        normalize_space(value)
        for value in alignment.get("supporting_document_ids", []) or []
        if normalize_space(value)
    ))
    subgraph_connected = alignment.get("supporting_subgraph_connected")
    if subgraph_connected is None:
        subgraph_connected = _supporting_paths_connected(supporting_paths)
    supporting_fact_count = max(len(supporting_edges), relation_count)
    hops = max(1, supporting_fact_count) if subgraph_connected else 1
    relation_total = max(1, len(relations), relation_count, len(supporting_edges))
    provenance_complete = bool(
        alignment.get("supporting_provenance_complete")
        or (supporting_evidence_ids and supporting_document_ids)
    )
    verified_multihop = bool(supporting_fact_count >= 2 and subgraph_connected)
    verified_multidocument = bool(
        provenance_complete and len(supporting_document_ids) >= 2
    )
    span_metadata = alignment.get("evidence_answer_span", {}) or {}
    direct_answer_span = bool(span_metadata.get("valid"))
    if not span_metadata and normalize_space(alignment.get("answer", "")):
        direct_answer_span = (
            normalize_space(alignment.get("answer", "")).casefold()
            in normalize_space(evidence).casefold()
        )
    overlap = round(_token_overlap(question, evidence), 4)
    has_causal = relation in CAUSAL_RELATIONS or relation.startswith("why")
    has_purpose = relation in PURPOSE_RELATIONS
    has_method = relation in METHOD_RELATIONS
    question_has_comparison = bool(COMPARISON_QUESTION_PATTERN.search(normalize_space(question)))
    has_comparison = (
        relation in COMPARISON_RELATIONS
        or hotpotqa_type == "comparison"
        or question_has_comparison
        or any(
        token in normalize_space(question).casefold()
        for token in (" compared ", " more than ", " less than ", " wider ", " narrower ", " difference ")
        )
    )
    specificity = alignment.get("relation_specificity_score", None)
    try:
        specificity = max(0.0, min(1.0, float(specificity)))
    except (TypeError, ValueError):
        specificity = 0.5
    return {
        "reasoning_hops": hops,
        "supporting_fact_count": supporting_fact_count,
        "supporting_subgraph_connected": bool(subgraph_connected),
        "supporting_sentence_count": supporting_sentence_count,
        "supporting_evidence_id_count": len(supporting_evidence_ids),
        "supporting_document_count": len(supporting_document_ids),
        "supporting_provenance_complete": provenance_complete,
        "supporting_node_count": len([node for node in node_ids if node]),
        "supporting_relation_count": relation_total,
        "has_inverse_relation": alignment.get("relation_direction") == "answer_is_subject",
        "has_causal_relation": has_causal,
        "has_purpose_relation": has_purpose,
        "has_method_relation": has_method,
        "has_comparison_relation": has_comparison,
        "has_temporal_constraint": relation in TEMPORAL_RELATIONS,
        "has_location_constraint": relation in LOCATION_RELATIONS,
        "has_count_constraint": relation in COUNT_RELATIONS,
        "requires_answer_synthesis": hops > 1 or has_comparison,
        "has_direct_answer_span": direct_answer_span,
        "has_ambiguous_supporting_path": "ambiguous_supporting_path" in (alignment.get("failure_reasons", []) or []),
        "relation_specificity_score": round(specificity, 4),
        "question_evidence_token_overlap": overlap,
        "dataset_source": dataset_source,
        "hotpotqa_level": hotpotqa_level,
        "hotpotqa_type": hotpotqa_type,
        "is_hotpotqa": dataset_source == "hotpotqa" or bool(hotpotqa_level or hotpotqa_type),
        "is_hotpotqa_hard": hotpotqa_level == "hard",
        "is_hotpotqa_medium": hotpotqa_level == "medium",
        "is_hotpotqa_comparison": hotpotqa_type == "comparison",
        "question_has_comparison_cue": question_has_comparison,
        "verified_multihop": verified_multihop,
        "verified_multidocument": verified_multidocument,
    }


def difficulty_score(features):
    hops = min(1.0, max(0.0, (float(features.get("reasoning_hops", 1)) - 1.0) / 2.0))
    sentence_count = min(1.0, max(0.0, (float(features.get("supporting_sentence_count", 1)) - 1.0) / 2.0))
    relation_complexity = min(1.0, max(0.0, (float(features.get("supporting_relation_count", 1)) - 1.0) / 2.0))
    inverse = 1.0 if features.get("has_inverse_relation") else 0.0
    constraint_count = sum(
        1
        for key in ["has_temporal_constraint", "has_location_constraint", "has_count_constraint"]
        if features.get(key)
    )
    constraints = min(1.0, constraint_count / 2.0)
    synthesis = 1.0 if features.get("requires_answer_synthesis") else 0.0
    causal_or_method = 1.0 if any(
        features.get(key)
        for key in ("has_causal_relation", "has_purpose_relation", "has_method_relation")
    ) else 0.0
    comparison = 1.0 if features.get("has_comparison_relation") else 0.0
    overlap = float(features.get("question_evidence_token_overlap", 0.0) or 0.0)
    paraphrase_distance = max(0.0, min(1.0, 1.0 - overlap))
    missing_direct_span = 0.0 if features.get("has_direct_answer_span") else 1.0
    score = (
        0.25 * hops
        + 0.15 * sentence_count
        + 0.10 * relation_complexity
        + 0.12 * inverse
        + 0.10 * constraints
        + 0.15 * synthesis
        + 0.18 * causal_or_method
        + 0.20 * comparison
        + 0.08 * paraphrase_distance
        + 0.05 * missing_direct_span
    )
    # Floors make labels interpretable without manufacturing HARD examples from
    # a single edge. Multi-fact paths are structurally hard; a direct causal,
    # method, purpose, comparison, or inverse fact is at most a medium step.
    if features.get("verified_multihop"):
        score = max(score, 0.70)
    elif causal_or_method or comparison:
        score = max(score, 0.40)
    elif inverse:
        score = max(score, 0.35)
    # Dataset labels are descriptive metadata, not a proof of structural
    # difficulty.  HotpotQA becomes HARD only when graph provenance verifies a
    # connected multi-hop, multi-document path.
    if features.get("is_hotpotqa"):
        if features.get("verified_multihop") and features.get("verified_multidocument"):
            score = max(score, 0.70)
        elif features.get("is_hotpotqa_medium") or features.get("is_hotpotqa_hard"):
            score = max(score, 0.40)
    return round(max(0.0, min(1.0, score)), 4)


def difficulty_label(score):
    score = float(score)
    if score <= 0.33:
        return "EASY"
    if score <= 0.66:
        return "MEDIUM"
    return "HARD"


def label_alignment_difficulty(alignment):
    features = structural_features_from_alignment(alignment)
    score = difficulty_score(features)
    label = difficulty_label(score)
    if label == "HARD" and not features.get("verified_multihop"):
        label = "MEDIUM"
    if (
        label == "HARD"
        and features.get("is_hotpotqa")
        and not features.get("verified_multidocument")
    ):
        label = "MEDIUM"
    return label, score, features


def calibrate_mcq_difficulty(question_data, distractors, graph_validation):
    """Confirm difficulty only after the complete option set exists."""

    requested = normalize_space(question_data.get("requested_difficulty", "EASY")).upper()
    plan = question_data.get("question_plan", {}) or {}
    proof = plan.get("difficulty_proof", {}) or {}
    analyses = graph_validation.get("option_analysis", []) or []
    graph_grounded_count = sum(bool(item.get("graph_type")) for item in analyses)
    near_miss_count = sum(bool(item.get("near_miss")) for item in analyses)
    near_scores = [float(item.get("near_miss_score", 0.0) or 0.0) for item in analyses]
    reasons = []
    if not graph_validation.get("unique_answer"):
        reasons.append("difficulty_unique_answer_not_verified")
    if graph_grounded_count != 3:
        reasons.append("difficulty_requires_three_graph_grounded_distractors")
    if requested == "HARD":
        if not proof.get("valid"):
            reasons.append("hard_structural_proof_invalid")
        if near_miss_count != 3:
            reasons.append("hard_requires_three_near_miss_distractors")
    elif requested == "MEDIUM":
        if near_miss_count < 2:
            reasons.append("medium_requires_two_near_miss_distractors")
    elif requested != "EASY":
        reasons.append("invalid_requested_difficulty")

    if requested == "HARD" and near_miss_count < 3:
        effective = "MEDIUM"
    elif requested == "MEDIUM" and near_miss_count < 2:
        effective = "EASY"
    else:
        effective = requested
    return {
        "valid": not reasons and effective == requested,
        "requested_difficulty": requested,
        "effective_difficulty": effective,
        "reasons": list(dict.fromkeys(reasons)),
        "features": {
            "graph_grounded_distractor_count": graph_grounded_count,
            "near_miss_distractor_count": near_miss_count,
            "mean_near_miss_score": round(sum(near_scores) / len(near_scores), 4) if near_scores else 0.0,
            "unique_answer": bool(graph_validation.get("unique_answer")),
            "structural_plan_valid": bool(proof.get("valid")),
        },
        "policy_version": "complete_item_difficulty_v1",
    }
