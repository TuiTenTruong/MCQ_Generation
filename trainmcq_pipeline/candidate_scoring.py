"""Soft scoring phase for validated graph candidates."""

from .pipeline_config import source_metadata, source_reliability


def score_node(candidate):
    """Score a valid node candidate without deciding hard validity."""
    from . import graph_builder as gb

    quality = gb.node_quality_score(
        candidate.text,
        keybert_score=candidate.keybert_score,
        node_type=candidate.normalized_label,
    )
    configured_reliability, source_info = source_reliability(candidate.source, candidate.features)
    source_reliability_score = float(candidate.features.get("source_confidence", {
        "spacy_entity": 0.90,
        "noun_chunk": 0.70,
        "keybert": 0.40,
    }.get(candidate.source, configured_reliability)))
    keybert_component = float(candidate.keybert_score) if candidate.source == "keybert" else 0.0
    mention_support = 1.0 if candidate.span_start is not None and candidate.span_end is not None else 0.0
    edge_support = float(candidate.features.get("edge_support", 0.0))
    supporting_triple_score = float(candidate.features.get("supporting_triple_score", candidate.features.get("triple_score", edge_support)) or 0.0)
    if edge_support > 0.0:
        final_score = (
            0.35 * quality
            + 0.20 * source_reliability_score
            + 0.30 * supporting_triple_score
            + 0.15 * mention_support
        )
    else:
        final_score = (
            0.55 * quality
            + 0.25 * source_reliability_score
            + 0.20 * keybert_component
        )
    final_score = max(0.0, min(1.0, final_score))
    candidate.scores = {
        "node_quality": float(quality),
        "source_reliability": float(source_reliability_score),
        "source_family": source_info["source_family"],
        "pattern_id": source_info["pattern_id"],
        "keybert_score": float(candidate.keybert_score),
        "mention_support": float(mention_support),
        "edge_support": float(edge_support),
        "supporting_triple_score": float(supporting_triple_score),
        "final_score": float(final_score),
    }
    candidate.final_score = float(final_score)
    return candidate


def _predicate_grounding_score(candidate):
    from . import graph_builder as gb

    predicate = gb.normalize_space(candidate.predicate_text).casefold()
    if candidate.features.get("predicate_grounded"):
        return 1.0
    predicate_doc = gb.cached_nlp(predicate.replace("_", " "))
    content = [
        token
        for token in predicate_doc
        if not token.is_stop and not token.is_punct and not token.is_space
    ]
    if not content:
        return 0.0
    return 0.50 if any(token.pos_ in {"VERB", "AUX"} for token in content) else 0.35


def _argument_completeness(candidate):
    from . import graph_builder as gb

    if candidate.features.get("single_pass_dependency"):
        return float(candidate.features.get("argument_completeness", 0.90))

    values = [
        candidate.features.get("aligned_subject", candidate.subject_text),
        candidate.features.get("aligned_object", candidate.object_text),
    ]
    scores = []
    for value in values:
        text = gb.normalize_space(value)
        doc = gb.cached_nlp(text)
        content = gb.content_tokens(doc)
        if not text or not content:
            scores.append(0.0)
            continue
        score = 0.45
        if any(token.pos_ in {"NOUN", "PROPN", "NUM"} for token in content):
            score += 0.25
        if len(content) >= 2:
            score += 0.15
        if not gb.has_trailing_function_word(text):
            score += 0.10
        if not gb.has_clause_like_content_verb(text):
            score += 0.05
        scores.append(max(0.0, min(1.0, score)))
    return sum(scores) / max(1, len(scores))


def _argument_specificity(candidate):
    from . import graph_builder as gb

    if candidate.features.get("single_pass_dependency"):
        return float(candidate.features.get("argument_specificity", 0.65))

    values = [
        candidate.features.get("aligned_subject", candidate.subject_text),
        candidate.features.get("aligned_object", candidate.object_text),
    ]
    scores = []
    for value in values:
        doc = gb.cached_nlp(gb.normalize_space(value))
        content = gb.content_tokens(doc)
        noun_heads = [token for token in content if token.pos_ in {"NOUN", "PROPN"}]
        if noun_heads:
            scores.append(max(gb.noun_head_specificity(token) for token in noun_heads))
        elif content:
            scores.append(0.35)
        else:
            scores.append(0.0)
    return sum(scores) / max(1, len(scores))


def score_triple(candidate):
    """Score a valid triple using argument, predicate, source, and grounding quality."""
    from . import graph_builder as gb

    subject_quality = float(candidate.features.get("subject_quality", 0.0))
    object_quality = float(candidate.features.get("object_quality", 0.0))
    span_grounding = float(candidate.features.get("span_grounding", 0.0))
    if span_grounding <= 0.0:
        span_grounding = 0.5 * subject_quality + 0.5 * object_quality
    argument_quality = _argument_completeness(candidate)
    predicate_grounding = _predicate_grounding_score(candidate)
    relation_grounding = dict(candidate.features.get("relation_grounding", {}) or {})
    relation_grounding_score = float(candidate.features.get("relation_grounding_score", 0.0) or 0.0)
    relation_grounding_method = str(relation_grounding.get("method", ""))
    relation_pattern_grounded = (
        relation_grounding_score >= 0.80
        and (
            str(candidate.source or "").startswith("spacy_surface")
            or relation_grounding_method.startswith("surface_pattern")
        )
    )
    if relation_pattern_grounded:
        predicate_grounding = max(predicate_grounding, relation_grounding_score)
    source_reliability_score, source_info = source_reliability(candidate.source, candidate.features)
    specificity = _argument_specificity(candidate)
    source_agreement = float(candidate.features.get("source_agreement", 0.0))
    confidence = float(candidate.raw_confidence or 0.0)
    syntactic_confidence = confidence
    penalties = 0.0
    if candidate.features.get("generic_subject"):
        penalties += 0.30
    if candidate.features.get("generic_object"):
        penalties += 0.20
    if candidate.features.get("weak_predicate"):
        penalties += 0.25
    if candidate.features.get("unresolved_coreference"):
        penalties += 0.30
    if not candidate.features.get("predicate_grounded", True) and not relation_pattern_grounded:
        penalties += 0.20
    if relation_grounding_score < 0.50:
        penalties += 0.10
    if candidate.features.get("attribution"):
        penalties += 0.15
    if candidate.features.get("modal"):
        penalties += 0.20

    minimum = 0.0

    final_score = (
        0.25 * span_grounding
        + 0.20 * argument_quality
        + 0.15 * predicate_grounding
        + 0.15 * syntactic_confidence
        + 0.10 * source_agreement
        + 0.10 * specificity
        + 0.05 * source_reliability_score
        - penalties
    )
    final_score = max(0.0, min(1.0, final_score))
    candidate.scores = {
        "raw_confidence": confidence,
        "span_grounding": float(span_grounding),
        "argument_quality": float(argument_quality),
        "predicate_grounding": float(predicate_grounding),
        "relation_grounding": relation_grounding,
        "relation_grounding_score": float(relation_grounding_score),
        "predicate_grounding_from_relation_pattern": bool(relation_pattern_grounded),
        "syntactic_confidence": float(syntactic_confidence),
        "source_reliability": float(source_reliability_score),
        "source_family": source_info["source_family"],
        "pattern_id": source_info["pattern_id"],
        "specificity": float(specificity),
        "source_agreement": float(source_agreement),
        "modal": bool(candidate.features.get("modal")),
        "modal_source": candidate.features.get("modal_source", ""),
        "negated": bool(candidate.features.get("negated")),
        "attribution": bool(candidate.features.get("attribution")),
        "attribution_source": candidate.features.get("attribution_source", ""),
        "penalties": float(penalties),
        "minimum_required": float(minimum),
        "final_score": float(final_score),
    }
    candidate.final_score = float(final_score)
    return candidate


def score_link(candidate):
    """Score a valid node-link candidate."""
    lexical = float(candidate.features.get("lexical_score", 0.0))
    semantic = float(candidate.features.get("semantic_score", 0.0))
    source_floor = {
        "exact_surface": 1.0,
        "exact_canonical": 1.0,
        "article_or_possessive_alias": 0.96,
        "type_suffix_alias": 0.92,
        "numeric_descriptor_alias": 0.95,
        "acronym": 0.94,
        "embedding_similarity_90": max(0.90, float(candidate.raw_score)),
    }.get(candidate.source, candidate.raw_score)
    final_score = max(float(candidate.raw_score), float(source_floor), lexical * 0.65 + semantic * 0.35)
    final_score = max(0.0, min(1.0, final_score))
    source_info = source_metadata(candidate.source, candidate.features)
    candidate.scores = {
        "link_lexical_score": lexical,
        "link_semantic_score": semantic,
        "raw_score": float(candidate.raw_score),
        "source_family": source_info["source_family"],
        "pattern_id": source_info["pattern_id"],
        "final_score": float(final_score),
    }
    candidate.final_score = float(final_score)
    return candidate
