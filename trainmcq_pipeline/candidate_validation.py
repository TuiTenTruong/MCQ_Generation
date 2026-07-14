"""Hard validation phase for graph candidates."""

GENERIC_NODES = {
    "a number",
    "number",
    "one",
    "three",
    "nine",
    "the paper",
    "paper",
    "neither paper",
    "the other magazine",
    "other students",
    "both notre dame",
}

GENERIC_ARGUMENTS = GENERIC_NODES | {
    "the conservative paper",
    "it",
    "they",
    "this",
    "that",
    "these",
    "those",
}
AMBIGUOUS_RELATION_KEYS = {
    "be unlike",
    "unlike",
    "be similar to",
    "similar to",
    "different from",
    "be different from",
    "compare to",
    "begin",
    "start",
}
TAXONOMY_RELATIONS = {"subclass_of", "subclass of"}
TAXONOMY_EVIDENCE_PATTERNS = [
    r"\bsubclass(?:es)?\b",
    r"\bclass(?:es)?\s+of\b",
    r"\btype(?:s)?\s+of\b",
    r"\bkind(?:s)?\s+of\b",
    r"\bform(?:s)?\s+of\b",
    r"\bcategory(?:ies)?\s+of\b",
    r"\b(?:is|are|was|were)\s+(?:a|an)\b",
]
PHYSICAL_PART_OF_PATTERNS = [
    r"\b(?:the\s+)?(?:front|roof|side|back|rear|top|bottom|base|facade|entrance|interior|exterior|wall|walls|door|doors|window|windows|floor|floors|ceiling|corner|wing|section|part)\s+of\b",
]
CONJUNCTION_BOUND_PATTERNS = [
    r"\bdivided\s+between\b",
    r"\bcomposed\s+of\b",
    r"\bboth\b",
]

def _canonical_in(text, values):
    from . import graph_builder as gb

    text_key = gb.normalize_space(text).casefold()
    canonical = gb.canonical_phrase(text)
    return text_key in values or canonical in values


def _is_standalone_number(text, node_type=None):
    from . import graph_builder as gb

    doc = gb.nlp(gb.normalize_space(text))
    lexical = [t for t in doc if not t.is_punct and not t.is_space]
    if len(lexical) != 1:
        return False
    if node_type in {"DATE", "TIME", "DATE_TIME", "QUANTITY", "NUMBER"}:
        return False
    return bool(lexical[0].like_num or lexical[0].pos_ == "NUM")


def _looks_like_instance_object(text):
    from . import graph_builder as gb

    doc = gb.nlp(gb.normalize_space(text))
    content = gb.content_tokens(doc)
    return bool(content and any(t.pos_ in {"NOUN", "PROPN"} for t in content))


def _contains_physical_part_reference(text):
    from . import graph_builder as gb

    key = gb.normalize_space(text).casefold()
    return bool(key and any(gb.re.search(pattern, key) for pattern in PHYSICAL_PART_OF_PATTERNS))


def _conjunction_bound_object_phrase(evidence):
    from . import graph_builder as gb

    evidence = str(evidence or "")
    text = gb.normalize_space(evidence)
    if not text:
        return None

    for pattern in (r"\bdivided\s+between\b", r"\bcomposed\s+of\b"):
        match = gb.re.search(pattern, text, flags=gb.re.IGNORECASE)
        if not match:
            continue
        tail = text[match.end():].strip(" .,:;")
        if not tail:
            return None
        phrase = gb.re.split(r"\s*(?:[.;!?]|\s+-\s+)\s*", tail, maxsplit=1)[0].strip(" .,:;")
        if phrase and ("," in phrase or gb.re.search(r"\b(?:and|or)\b", phrase, flags=gb.re.IGNORECASE)):
            return phrase

    match = gb.re.search(r"\bboth\b.+?\band\b.+", text, flags=gb.re.IGNORECASE)
    if match:
        phrase = gb.re.split(r"\s*(?:[.;!?]|\s+-\s+)\s*", text[match.start():], maxsplit=1)[0].strip(" .,:;")
        if phrase and gb.re.search(r"\band\b", phrase, flags=gb.re.IGNORECASE):
            return phrase
    return None


def _is_conjunction_bound_context(evidence):
    from . import graph_builder as gb

    key = gb.normalize_space(evidence).casefold()
    return bool(key and any(gb.re.search(pattern, key) for pattern in CONJUNCTION_BOUND_PATTERNS))


def _is_clipped_conjunction_object(object_text, full_phrase):
    from . import graph_builder as gb

    object_key = gb.canonical_phrase(object_text)
    full_key = gb.canonical_phrase(full_phrase)
    if not object_key or not full_key or object_key == full_key:
        return False
    object_tokens = object_key.split()
    full_tokens = full_key.split()
    if len(object_tokens) > 4:
        return False
    if object_key not in full_key:
        return False
    return len(full_tokens) >= len(object_tokens) + 2


def _normalize_predicate(predicate, object_text=""):
    from . import graph_builder as gb

    return gb.normalize_predicate(predicate, object_text)


def _span_offsets(evidence, text):
    from . import graph_builder as gb

    evidence = str(evidence or "")
    text = gb.normalize_space(text)
    if not evidence or not text:
        return None
    match = gb.re.search(gb.re.escape(text), evidence, flags=gb.re.IGNORECASE)
    if not match:
        return None
    return [match.start(), match.end()]


def _span_is_valid(span, evidence):
    if span is None:
        return False
    try:
        start, end = int(span[0]), int(span[1])
    except (TypeError, ValueError, IndexError):
        return False
    return 0 <= start < end <= len(str(evidence or ""))


def _predicate_grounded(predicate, evidence):
    from . import graph_builder as gb

    predicate = gb.normalize_space(predicate).casefold()
    evidence_doc = gb.nlp(str(evidence or ""))
    evidence_lemmas = {
        token.lemma_.casefold()
        for token in evidence_doc
        if (not token.is_stop or token.pos_ in {"VERB", "AUX"})
        and not token.is_punct
        and not token.is_space
    }
    predicate_text = predicate.replace("does_not_", "").replace("attributed_", "").replace("_", " ")
    predicate_doc = gb.nlp(predicate_text)
    predicate_lemmas = [
        token.lemma_.casefold()
        for token in predicate_doc
        if not token.is_punct
        and not token.is_space
        and token.lemma_.casefold() not in {"do", "does", "did", "not", "never", "no"}
    ]
    return bool(predicate_lemmas and set(predicate_lemmas) & evidence_lemmas)


def _relation_grounding_score(candidate):
    grounding = candidate.features.get("relation_grounding", {}) or {}
    try:
        return float(grounding.get("confidence", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _relation_key(predicate):
    from . import graph_builder as gb

    return gb.canonical_phrase(str(predicate or "").replace("_", " "))


def _taxonomy_relation_supported(predicate, evidence):
    from . import graph_builder as gb

    if predicate not in TAXONOMY_RELATIONS:
        return True
    evidence_key = gb.normalize_space(evidence).casefold()
    return any(gb.re.search(pattern, evidence_key) for pattern in TAXONOMY_EVIDENCE_PATTERNS)


def _proper_noun_spans(doc):
    spans = []
    start = None
    for token in doc:
        if token.pos_ == "PROPN" or token.ent_type_ in {"ORG", "GPE", "PERSON", "WORK_OF_ART", "FAC"}:
            if start is None:
                start = token.i
        elif start is not None:
            spans.append(doc[start:token.i].text)
            start = None
    if start is not None:
        spans.append(doc[start:len(doc)].text)
    return spans


def _argument_repair_score(phrase, evidence, role):
    from . import graph_builder as gb

    phrase = gb.normalize_space(phrase).strip(" .,:;!?\"'")
    if not phrase:
        return -1.0
    doc = gb.nlp(phrase)
    content = gb.content_tokens(doc)
    if not content:
        return -1.0
    if not any(token.pos_ in {"NOUN", "PROPN", "NUM"} for token in content):
        return -1.0
    score = 0.0
    if any(token.pos_ == "PROPN" for token in content):
        score += 1.2
    if gb.publication_type_from_context(phrase, evidence):
        score += 0.9
    if not gb.has_clause_like_content_verb(phrase):
        score += 0.6
    if not gb.starts_with_unsupported_function_word(phrase):
        score += 0.25
    if role == "subject" and gb.is_suspicious_subject_span(phrase):
        score -= 0.8
    score += min(0.3, 0.04 * len(content))
    score -= max(0.0, len(content) - 5) * 0.12
    return score


def _repair_argument_span(text, evidence, role):
    from . import graph_builder as gb

    text = gb.normalize_space(text).strip(" .,:;!?\"'")
    if not text:
        return text
    needs_repair = (
        gb.has_clause_like_content_verb(text)
        or (role == "subject" and gb.is_suspicious_subject_span(text))
        or len(gb.content_tokens(gb.nlp(text))) > 6
    )
    if not needs_repair:
        return text

    doc = gb.nlp(text)
    candidates = [text]
    candidates.extend(ent.text for ent in doc.ents)
    candidates.extend(chunk.text for chunk in doc.noun_chunks)
    candidates.extend(_proper_noun_spans(doc))
    candidates.extend(part for part in text.split(",") if gb.normalize_space(part))

    with_match = gb.re.search(r"\bwith\s+([A-Z][^,.;:]{1,60})$", text)
    if with_match:
        candidates.append(with_match.group(1))
    unlike_match = gb.re.match(r"(?i)^unlike\s+[^,]{1,80},\s*(.+)$", text)
    if unlike_match:
        candidates.append(unlike_match.group(1))

    best = text
    best_score = _argument_repair_score(text, evidence, role)
    for candidate in candidates:
        candidate = gb.normalize_space(candidate).strip(" .,:;!?\"'")
        if not candidate:
            continue
        score = _argument_repair_score(candidate, evidence, role)
        if score > best_score + 0.05 or (abs(score - best_score) <= 0.05 and len(candidate) < len(best)):
            best = candidate
            best_score = score
    return best


def validate_node(candidate):
    """Apply hard node constraints and record rejection reasons."""
    from . import graph_builder as gb

    reasons = []
    text = gb.normalize_space(candidate.text)
    classification_context = candidate.sentence or text
    node_type = gb.normalize_spacy_entity_label(text, candidate.normalized_label, classification_context)
    candidate.normalized_label = node_type
    edge_support = float(candidate.features.get("edge_support", 0.0) or 0.0)

    if not text:
        reasons.append("empty_text")
    if candidate.source == "keybert":
        reasons.append("keybert_ranking_only")
    if candidate.source == "noun_chunk" and edge_support <= 0.0:
        reasons.append("noun_chunk_without_edge_support")
    if candidate.source == "triple_endpoint" and edge_support <= 0.0:
        reasons.append("triple_endpoint_without_edge_support")
    if gb.is_pronominal_or_deictic_phrase(text):
        reasons.append("deictic_or_pronominal")
    if gb.starts_with_unsupported_function_word(text):
        reasons.append("unsupported_function_start")
    if gb.has_trailing_function_word(text):
        reasons.append("trailing_function_word")
    if gb.has_clause_like_content_verb(text):
        reasons.append("clause_like_content")
    if _canonical_in(text, GENERIC_NODES) or gb.canonical_phrase(text) in getattr(gb, "GENERIC_CONCEPTS", set()):
        reasons.append("generic_or_unresolved_mention")
    if _is_standalone_number(text, node_type):
        reasons.append("standalone_number_node")
    if gb.has_content_verb(text) and candidate.source == "spacy_entity":
        reasons.append("entity_contains_content_verb")
    if gb.is_bad_node_candidate(text, node_type, candidate.sentence):
        reasons.append("bad_node_artifact")

    if candidate.source == "keybert":
        doc = gb.nlp(text)
        content = gb.content_tokens(doc)
        if candidate.keybert_score < 0.32:
            reasons.append("low_keybert_score")
        if candidate.span_start is None or candidate.span_end is None:
            reasons.append("keyword_not_grounded")
        if not candidate.features.get("supported_by_grounded_phrase"):
            reasons.append("keyword_not_supported_by_entity_or_chunk")
        if len(text.split()) == 1 and not candidate.features.get("in_noun_chunks"):
            if len(doc) and doc[0].pos_ not in {"NOUN", "PROPN"}:
                reasons.append("keyword_not_nominal")
        if not any(t.pos_ in {"NOUN", "PROPN"} for t in content):
            reasons.append("keyword_lacks_content_head")

    candidate.text = text
    candidate.valid = not reasons
    candidate.reasons = reasons
    return candidate


def validate_triple(candidate):
    """Apply hard triple constraints and keep aligned spans on the candidate."""
    from . import graph_builder as gb

    reasons = []
    predicate = gb.normalize_predicate(candidate.predicate_text, candidate.object_text, candidate.evidence)
    subject_raw = gb.normalize_space(candidate.subject_text)
    object_raw = gb.normalize_space(candidate.object_text)
    evidence = str(candidate.evidence or "")

    if not subject_raw:
        reasons.append("missing_subject")
    if not object_raw:
        reasons.append("missing_object")
    if not predicate:
        reasons.append("missing_predicate")

    subject = gb.align_span_to_evidence(subject_raw, evidence) if subject_raw else None
    object_text = gb.align_span_to_evidence(object_raw, evidence) if object_raw else None
    if subject_raw and not subject:
        reasons.append("subject_not_grounded")
    if object_raw and not object_text:
        reasons.append("object_not_grounded")
    subject_span = _span_offsets(evidence, subject) if subject else None
    object_span = _span_offsets(evidence, object_text) if object_text else None
    if subject and not _span_is_valid(subject_span, evidence):
        reasons.append("subject_span_invalid")
    if object_text and not _span_is_valid(object_span, evidence):
        reasons.append("object_span_invalid")

    weak_predicate = False
    attribution = bool(candidate.features.get("attribution") or predicate.startswith("attributed_"))
    predicate_grounded = _predicate_grounded(predicate, evidence)
    relation_grounding_score = _relation_grounding_score(candidate)

    if predicate and relation_grounding_score < 0.35:
        reasons.append("relation_not_grounded")
    if _relation_key(predicate) in AMBIGUOUS_RELATION_KEYS:
        reasons.append("ambiguous_relation_not_for_graph")
    if not _taxonomy_relation_supported(predicate, evidence):
        reasons.append("taxonomy_relation_not_supported_by_evidence")
    if predicate == "started_production" and object_text and gb.canonical_phrase(object_text) == "production":
        reasons.append("non_informative_production_object")
    if predicate == "instance_of" and object_raw and gb.re.search(
        r"\b(?:does|do|did|has|have|had|began|begin|started|went|show|shows|showed)\b",
        object_raw,
        flags=gb.re.IGNORECASE,
    ):
        reasons.append("object_embedded_relation")
    if predicate == "instance_of" and candidate.source == "spacy_surface_copula":
        if (
            _contains_physical_part_reference(subject_raw)
            or _contains_physical_part_reference(object_raw)
            or _contains_physical_part_reference(subject or "")
            or _contains_physical_part_reference(object_text or "")
        ):
            reasons.append("physical_part_instance_from_copula")

    original_subject = subject
    original_object = object_text
    if subject:
        subject = _repair_argument_span(subject, evidence, "subject")
        subject_span = _span_offsets(evidence, subject) if subject else None
    if object_text:
        object_text = _repair_argument_span(object_text, evidence, "object")
        object_span = _span_offsets(evidence, object_text) if object_text else None

    conjunction_full_object = _conjunction_bound_object_phrase(evidence) if _is_conjunction_bound_context(evidence) else None
    if conjunction_full_object and object_raw and not object_text and _is_clipped_conjunction_object(object_raw, conjunction_full_object):
        object_text = conjunction_full_object
        object_span = _span_offsets(evidence, object_text)
        reasons = [reason for reason in reasons if reason != "object_not_grounded"]
        candidate.features["repaired_object_from_conjunction_bound"] = object_raw
        candidate.features["conjunction_full_object"] = conjunction_full_object
    elif conjunction_full_object and object_text and _is_clipped_conjunction_object(object_text, conjunction_full_object):
        candidate.features["repaired_object_from_conjunction_bound"] = object_text
        candidate.features["conjunction_full_object"] = conjunction_full_object
        object_text = conjunction_full_object
        object_span = _span_offsets(evidence, object_text)
    elif _is_conjunction_bound_context(evidence) and object_text:
        object_key = gb.canonical_phrase(object_text)
        if len(object_key.split()) <= 4 and not gb.re.search(r"\b(?:and|or)\b|,", object_text, flags=gb.re.IGNORECASE):
            reasons.append("clipped_conjunction_object")

    generic_subject = bool(subject and (_canonical_in(subject, GENERIC_ARGUMENTS) or gb.is_pronominal_or_deictic_phrase(subject)))
    generic_object = bool(object_text and (_canonical_in(object_text, GENERIC_ARGUMENTS) or gb.is_pronominal_or_deictic_phrase(object_text)))
    unresolved_coreference = generic_subject or generic_object

    if generic_subject:
        reasons.append("generic_subject")
    if generic_object:
        reasons.append("generic_object")
    if unresolved_coreference:
        reasons.append("unresolved_coreference")

    if subject and object_text:
        subject_quality = gb.node_quality_score(subject)
        object_quality = gb.node_quality_score(object_text)
        subject_doc = gb.nlp(subject)
        object_doc = gb.nlp(object_text)
        subject_has_nominal = any(t.pos_ in {"NOUN", "PROPN", "NUM"} for t in gb.content_tokens(subject_doc))
        object_has_nominal = any(t.pos_ in {"NOUN", "PROPN", "NUM", "ADJ"} for t in gb.content_tokens(object_doc))

        if subject_quality < 0.25:
            reasons.append("low_subject_quality")
        if object_quality < 0.25:
            reasons.append("low_object_quality")
        if subject_quality < 0.35 and not subject_has_nominal:
            reasons.append("subject_not_nominal")
        if object_quality < 0.35 and not object_has_nominal:
            reasons.append("object_not_nominal")
        if gb.is_suspicious_subject_span(subject):
            reasons.append("suspicious_subject")
        if subject.casefold() == object_text.casefold():
            reasons.append("self_loop")
        if gb.canonical_phrase(subject) == gb.canonical_phrase(object_text):
            reasons.append("canonical_self_loop")
        if gb.has_clause_like_content_verb(subject):
            reasons.append("subject_clause_like")
        if gb.has_clause_like_content_verb(object_text):
            reasons.append("object_clause_like")

        candidate.features.update({
            "aligned_subject": subject,
            "aligned_object": object_text,
            "subject_span": subject_span,
            "object_span": object_span,
            "span_grounding": 0.5 * float(subject_span is not None) + 0.5 * float(object_span is not None),
            "subject_quality": float(subject_quality),
            "object_quality": float(object_quality),
            "generic_subject": bool(generic_subject),
            "generic_object": bool(generic_object),
            "weak_predicate": bool(weak_predicate),
            "attribution": bool(attribution),
            "attributed": bool(attribution),
            "attribution_source": candidate.features.get("attribution_source", ""),
            "modal": bool(candidate.features.get("modal")),
            "modal_source": candidate.features.get("modal_source", ""),
            "negated": bool(candidate.features.get("negated")),
            "predicate_lemma": candidate.features.get("predicate_lemma", predicate.replace("_", " ")),
            "unresolved_coreference": bool(unresolved_coreference),
            "predicate_grounded": bool(predicate_grounded),
            "relation_grounding": candidate.features.get("relation_grounding", {}),
            "relation_grounding_score": float(relation_grounding_score),
        })
        if original_subject and subject != original_subject:
            candidate.features["repaired_subject_from"] = original_subject
        if original_object and object_text != original_object:
            candidate.features["repaired_object_from"] = original_object

    candidate.predicate_text = predicate
    candidate.valid = not reasons
    candidate.reasons = reasons
    return candidate


def validate_link(candidate, left_node, right_node):
    """Validate whether a generated link is allowed to cluster two nodes."""
    from . import graph_builder as gb

    reasons = []
    allowed_sources = {
        "exact_surface",
        "exact_canonical",
        "article_or_possessive_alias",
        "type_suffix_alias",
        "acronym",
        "embedding_similarity_90",
    }
    left_type = gb.graph_type_bucket(left_node.get("type"))
    right_type = gb.graph_type_bucket(right_node.get("type"))
    strong_type_conflict = left_type != right_type and "CONCEPT" not in {left_type, right_type}
    lexical_score = float(candidate.features.get("lexical_score", 0.0) or 0.0)
    if candidate.source not in allowed_sources:
        reasons.append("unsupported_link_source")
    if strong_type_conflict:
        reasons.append("type_bucket_conflict")
    if candidate.source == "embedding_similarity_90":
        if left_type != right_type:
            reasons.append("embedding_type_mismatch")
        if "CONCEPT" in {left_type, right_type}:
            reasons.append("embedding_concept_merge_not_allowed")
        if lexical_score < 0.55:
            reasons.append("embedding_without_lexical_support")

    candidate.valid = not reasons
    candidate.reasons = reasons
    return candidate
