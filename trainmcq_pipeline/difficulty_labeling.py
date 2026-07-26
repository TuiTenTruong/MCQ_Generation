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
    hops = max(1, len(supporting_edges), relation_count)
    relation_total = max(1, len(relations), relation_count, len(supporting_edges))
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
        "supporting_sentence_count": supporting_sentence_count,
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
    if int(features.get("reasoning_hops", 1) or 1) >= 2:
        score = max(score, 0.70)
    elif causal_or_method or comparison:
        score = max(score, 0.40)
    elif inverse:
        score = max(score, 0.35)
    if features.get("is_hotpotqa_hard") or features.get("is_hotpotqa_comparison"):
        score = max(score, 0.70)
    elif features.get("is_hotpotqa_medium"):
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
    return difficulty_label(score), score, features
