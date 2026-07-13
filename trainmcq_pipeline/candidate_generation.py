from dataclasses import dataclass, field


import time


@dataclass
class NodeCandidate:
    text: str
    source: str
    sentence: str
    raw_label: str = "CONCEPT"
    normalized_label: str = "CONCEPT"
    keybert_score: float = 0.0
    span_start: int | None = None
    span_end: int | None = None
    features: dict = field(default_factory=dict)
    valid: bool | None = None
    reasons: list[str] = field(default_factory=list)
    scores: dict = field(default_factory=dict)
    final_score: float = 0.0


@dataclass
class TripleCandidate:
    subject_text: str
    predicate_text: str
    object_text: str
    source: str
    evidence: str
    raw_confidence: float = 0.0
    features: dict = field(default_factory=dict)
    valid: bool | None = None
    reasons: list[str] = field(default_factory=list)
    scores: dict = field(default_factory=dict)
    final_score: float = 0.0


@dataclass
class LinkCandidate:
    left_index: int
    right_index: int
    left_id: str
    right_id: str
    source: str
    raw_score: float = 0.0
    features: dict = field(default_factory=dict)
    valid: bool | None = None
    reasons: list[str] = field(default_factory=list)
    scores: dict = field(default_factory=dict)
    final_score: float = 0.0


def _phrase_span(sentence: str, phrase: str):
    from . import graph_builder as gb
    import difflib

    sentence = str(sentence or "")
    phrase = gb.normalize_space(phrase)
    if not sentence or not phrase:
        return None, None

    # 1. Exact match trước
    match = gb.re.search(gb.re.escape(phrase), sentence, flags=gb.re.IGNORECASE)
    if match:
        return match.start(), match.end()

    # 2. Fuzzy match (dùng khi preprocess làm thay đổi nhẹ)
    words = phrase.split()
    if len(words) >= 2:
        pattern = r"\b" + r"\s+".join(gb.re.escape(w) for w in words) + r"\b"
        match = gb.re.search(pattern, sentence, flags=gb.re.IGNORECASE)
        if match:
            return match.start(), match.end()

    return None, None


def _raw_span_for_token(token):
    from . import graph_builder as gb

    span = gb.normalize_space(gb.entity_or_chunk_span(token)).strip(" .,:;!?\"'")
    return span or token.text


def _subject_span_for_token(token):
    from . import graph_builder as gb

    span = _raw_span_for_token(token)
    span_key = gb.canonical_phrase(span)
    generic_appos_heads = {
        "the other magazine",
        "other magazine",
        "the other paper",
        "other paper",
        "the magazine",
        "the paper",
    }
    if span_key in generic_appos_heads or span_key in {"magazine", "paper", "publication"}:
        for child in token.children:
            if child.dep_ == "appos":
                appos_span = _raw_span_for_token(child)
                appos_doc = gb.nlp(appos_span)
                if any(t.pos_ == "PROPN" for t in gb.content_tokens(appos_doc)):
                    return appos_span
    return span


def _phrase_is_verbatim_in_sentence(sentence: str, phrase: str):
    from . import graph_builder as gb

    sentence = str(sentence or "")
    phrase = gb.normalize_space(phrase)
    if not sentence or not phrase:
        return False
    return bool(gb.re.search(gb.re.escape(phrase), sentence, flags=gb.re.IGNORECASE))


def _phrase_supported_by_surface(phrase: str, surfaces):
    from . import graph_builder as gb

    phrase_key = gb.normalize_space(phrase).casefold()
    if not phrase_key:
        return False
    for surface in surfaces:
        surface_key = gb.normalize_space(surface).casefold()
        if not surface_key:
            continue
        if phrase_key == surface_key:
            return True
        if gb.re.search(r"\b" + gb.re.escape(phrase_key) + r"\b", surface_key):
            return True
    return False


def _relation_with_negation(predicate, verb):
    from . import graph_builder as gb

    return gb.normalize_space(predicate)


def _triple_features_for_verb(verb):
    from . import graph_builder as gb

    attribution_source = _scoped_attribution_source_for_verb(verb)
    modal_source = _modal_source_for_verb(verb)
    return {
        "negated": gb.verb_is_negated(verb),
        "attribution": bool(attribution_source),
        "attribution_source": attribution_source,
        "modal": bool(modal_source),
        "modal_source": modal_source,
        "relation_grounding": {
            "method": "dependency",
            "verb_index": int(getattr(verb, "i", -1)),
            "confidence": 1.0,
        },
    }


def _modal_source_for_verb(verb):
    modal_lemmas = {"may", "might", "can", "could", "would", "should", "must"}
    modal_adverbs = {"possibly", "probably", "likely", "apparently", "perhaps"}
    for child in verb.children:
        if child.dep_ == "aux" and (child.tag_ == "MD" or child.lemma_.casefold() in modal_lemmas):
            return child.lemma_.casefold()
        if child.dep_ in {"advmod", "amod", "acomp"} and child.lemma_.casefold() in modal_adverbs:
            return child.lemma_.casefold()
    return ""


def _frame_features(subject_text, predicate_text, object_text, evidence, base_features=None):
    from . import graph_builder as gb

    features = dict(base_features or {})
    subject_start, subject_end = _phrase_span(evidence, subject_text)
    object_start, object_end = _phrase_span(evidence, object_text)
    predicate_lemma = gb.normalize_space(str(predicate_text or "").replace("_", " "))
    features.update({
        "predicate_surface": gb.normalize_space(str(predicate_text or "")),
        "predicate_lemma": predicate_lemma,
        "subject_span": [subject_start, subject_end] if subject_start is not None else None,
        "object_span": [object_start, object_end] if object_start is not None else None,
        "span_grounding": 0.5 * float(subject_start is not None) + 0.5 * float(object_start is not None),
    })
    features.setdefault("relation_grounding", {
        "method": "span_alignment",
        "verb_index": -1,
        "confidence": features["span_grounding"],
    })
    if features.get("attribution"):
        features = _apply_scoped_attribution(features, evidence, subject_text, object_text)
    return features


def _token_indexes_for_span(doc, start, end):
    if start is None or end is None:
        return []
    return [
        token.i
        for token in doc
        if token.idx < end and token.idx + len(token.text) > start
    ]


def _predicate_focus_lemmas(predicate):
    from . import graph_builder as gb

    doc = gb.nlp(gb.normalize_space(str(predicate or "").replace("_", " ")))
    return {
        token.lemma_.casefold()
        for token in doc
        if not token.is_stop and not token.is_punct and not token.is_space
    }


def _scoped_attribution_source_for_verb(verb, subject_indexes=None, object_indexes=None):
    from . import graph_builder as gb

    subject_indexes = list(subject_indexes or [])
    object_indexes = list(object_indexes or [])
    anchor_indexes = subject_indexes + object_indexes
    current = verb
    while current.head is not current:
        head = current.head
        if head.lemma_.casefold() in gb.ATTRIBUTION_PREDICATES and current.dep_ in {"ccomp", "xcomp"}:
            scope = {token.i for token in current.subtree}
            if anchor_indexes and not all(index in scope for index in anchor_indexes):
                return ""
            return head.lemma_.casefold()
        current = head
    return ""


def _apply_scoped_attribution(features, evidence, subject_text, object_text):
    from . import graph_builder as gb

    output = dict(features or {})
    grounding = output.get("relation_grounding", {}) or {}
    verb_index = int(grounding.get("verb_index", -1) or -1)
    if verb_index < 0:
        output["attribution"] = False
        output["attribution_source"] = ""
        return output
    doc = gb.nlp(evidence)
    if verb_index >= len(doc):
        output["attribution"] = False
        output["attribution_source"] = ""
        return output
    subject_start, subject_end = _phrase_span(evidence, subject_text)
    object_start, object_end = _phrase_span(evidence, object_text)
    subject_indexes = _token_indexes_for_span(doc, subject_start, subject_end)
    object_indexes = _token_indexes_for_span(doc, object_start, object_end)
    attribution_source = _scoped_attribution_source_for_verb(doc[verb_index], subject_indexes, object_indexes)
    output["attribution"] = bool(attribution_source)
    output["attribution_source"] = attribution_source
    return output


def _infer_frame_metadata(sentence, subject_text, predicate_text, object_text, source="rule"):
    from . import graph_builder as gb

    doc = gb.nlp(sentence)
    subject_start, subject_end = _phrase_span(sentence, subject_text)
    object_start, object_end = _phrase_span(sentence, object_text)
    subject_indexes = _token_indexes_for_span(doc, subject_start, subject_end)
    object_indexes = _token_indexes_for_span(doc, object_start, object_end)
    anchor_indexes = subject_indexes + object_indexes
    predicate_lemmas = _predicate_focus_lemmas(predicate_text)

    best_verb = None
    best_score = -999.0
    for token in doc:
        if token.pos_ not in {"VERB", "AUX"}:
            continue
        overlap = 1.0 if token.lemma_.casefold() in predicate_lemmas else 0.0
        if anchor_indexes:
            distance = min(abs(token.i - index) for index in anchor_indexes)
        else:
            distance = 8
        between_bonus = 0.0
        if subject_indexes and object_indexes:
            lo = min(subject_indexes + object_indexes)
            hi = max(subject_indexes + object_indexes)
            if lo <= token.i <= hi:
                between_bonus = 0.5
        score = 2.0 * overlap + between_bonus - 0.05 * distance
        if score > best_score:
            best_verb = token
            best_score = score

    if best_verb is None:
        return {
            "negated": False,
            "attribution": False,
            "attribution_source": "",
            "modal": False,
            "modal_source": "",
            "relation_grounding": {
                "method": source,
                "verb_index": -1,
                "confidence": 0.45 if (subject_start is not None and object_start is not None) else 0.0,
            },
        }

    attribution_source = _scoped_attribution_source_for_verb(best_verb, subject_indexes, object_indexes)
    modal_source = _modal_source_for_verb(best_verb)
    confidence = 0.75 if best_score >= 1.0 else 0.60
    if subject_start is None or object_start is None:
        confidence = min(confidence, 0.45)
    return {
        "negated": gb.verb_is_negated(best_verb),
        "attribution": bool(attribution_source),
        "attribution_source": attribution_source,
        "modal": bool(modal_source),
        "modal_source": modal_source,
        "relation_grounding": {
            "method": source,
            "verb_index": int(best_verb.i),
            "confidence": confidence,
        },
    }


def _infer_endpoint_type(text, sentence):
    from . import graph_builder as gb

    text = gb.normalize_space(text)
    phrase_doc = gb.nlp(text)
    text_key = text.casefold()
    sentence_doc = gb.nlp(sentence)
    for ent in sentence_doc.ents:
        if gb.normalize_space(ent.text).casefold() == text_key:
            return gb.normalize_spacy_entity_label(ent.text, ent.label_, ent.text)
    return gb.detect_phrase_type(text, phrase_doc)


def _with_relation_grounding(features, method, confidence=1.0, verb=None):
    output = dict(features or {})
    output["relation_grounding"] = {
        "method": method,
        "verb_index": int(getattr(verb, "i", -1)) if verb is not None else int(output.get("relation_grounding", {}).get("verb_index", -1)),
        "confidence": float(confidence),
    }
    return output


def _combined_conjunct_span(token, max_words=8):
    from . import graph_builder as gb

    conjuncts = [token] + list(getattr(token, "conjuncts", []))
    if len(conjuncts) < 2:
        return ""
    if any(item.pos_ in {"VERB", "AUX"} for item in conjuncts):
        return ""
    start = min(item.left_edge.i for item in conjuncts)
    end = max(item.right_edge.i for item in conjuncts) + 1
    span = gb.normalize_space(token.doc[start:end].text).strip(" .,:;!?\"'")
    if not span or len(span.split()) > max_words:
        return ""
    if not any(cc.text.casefold() in {"and", "or"} and start <= cc.i < end for cc in token.doc):
        return ""
    return span


def _predicate_with_attribution(predicate, features):
    return predicate


def _frequency_text_for_verb(verb):
    from . import graph_builder as gb

    frequency_terms = {
        "annually", "yearly", "monthly", "weekly", "daily", "quarterly",
        "biweekly", "semiannually", "periodically",
    }
    window_tokens = [
        token.text
        for token in verb.doc
        if verb.i <= token.i <= min(len(verb.doc) - 1, verb.i + 7)
    ]
    window = gb.normalize_space(" ".join(window_tokens))
    patterns = [
        r"\b(?:once|twice|three times|four times)\s+(?:daily|weekly|monthly|quarterly|yearly|annually)\b",
        r"\b(?:once|twice|three times|four times)\s+(?:a|per)\s+(?:day|week|month|quarter|year)\b",
    ]
    for pattern in patterns:
        match = gb.re.search(pattern, window, flags=gb.re.IGNORECASE)
        if match:
            return gb.normalize_space(match.group(0))
    for token in verb.subtree:
        if token.lower_ in frequency_terms:
            return token.text
    return ""


def _should_emit_frequency(verb):
    lemma = verb.lemma_.casefold()
    if lemma in {"publish", "release", "print", "appear", "issue", "distribute"}:
        return True
    return any(child.lemma_.casefold() == "publish" for child in verb.children)


def _keyword_support_scores(sentence, keyword_limit=6, min_keybert_score=0.32):
    from . import graph_builder as gb

    scores = {}
    try:
        keywords = gb.keyword_model.extract_keywords(
            sentence,
            keyphrase_ngram_range=(1, 3),
            stop_words="english",
            use_mmr=True,
            diversity=0.6,
            top_n=keyword_limit,
        )
    except Exception:
        return scores
    for phrase, score in keywords:
        phrase = gb.normalize_space(phrase)
        if score < min_keybert_score:
            continue
        if not _phrase_is_verbatim_in_sentence(sentence, phrase):
            continue
        if not gb.is_good_keyword_phrase(phrase):
            continue
        scores[phrase.casefold()] = max(float(score), scores.get(phrase.casefold(), 0.0))
    return scores


def _keyword_score_for_phrase(phrase, scores):
    from . import graph_builder as gb

    phrase_key = gb.normalize_space(phrase).casefold()
    if not phrase_key:
        return 0.0
    best = 0.0
    for keyword, score in scores.items():
        if phrase_key == keyword or phrase_key in keyword or keyword in phrase_key:
            best = max(best, float(score))
    return best


def _endpoint_node_candidate(text, sentence, role, triple, keyword_scores):
    from . import graph_builder as gb

    text = gb.normalize_space(text)
    if not text:
        return None
    start, end = _phrase_span(sentence, text)
    sentence_doc = gb.nlp(sentence)
    phrase_doc = gb.nlp(text)
    node_type = _infer_endpoint_type(text, sentence)
    keybert_score = _keyword_score_for_phrase(text, keyword_scores)
    supporting_score = max(0.0, min(1.0, float(triple.get("score", triple.get("confidence", 0.0)) or 0.0)))
    return NodeCandidate(
        text=text,
        source="triple_endpoint",
        sentence=sentence,
        raw_label=node_type,
        normalized_label=node_type,
        keybert_score=keybert_score,
        span_start=start,
        span_end=end,
        features={
            "source_confidence": supporting_score,
            "content_len": len(gb.content_tokens(phrase_doc)),
            "edge_support": supporting_score,
            "endpoint_role": role,
            "triple_predicate": triple.get("predicate", ""),
            "triple_source": triple.get("source", ""),
            "triple_score": supporting_score,
            "supporting_triple_score": supporting_score,
            "triple_confidence": float(triple.get("confidence", 0.0) or 0.0),
            "keybert_support": bool(keybert_score > 0.0),
        },
    )


def _repeated_important_entity_candidates(segments):
    from . import graph_builder as gb

    important_types = {"PERSON", "ORG", "GROUP", "GPE", "LOCATION", "FACILITY", "EVENT", "PRODUCT", "PUBLICATION"}
    mentions = {}
    order = []
    for sentence in segments:
        doc = gb.nlp(sentence)
        for ent in doc.ents:
            text = gb.normalize_space(ent.text)
            if not text or gb.has_content_verb(text):
                continue
            node_type = gb.normalize_spacy_entity_label(text, ent.label_, sentence)
            if gb.graph_type_bucket(node_type) not in important_types:
                continue
            canonical = gb.canonical_phrase(text)
            if canonical not in mentions:
                mentions[canonical] = []
                order.append(canonical)
            mentions[canonical].append((text, node_type, ent.label_, sentence))

    candidates = []
    for canonical in order:
        values = mentions.get(canonical, [])
        contexts = {sentence for _, _, _, sentence in values}
        if len(contexts) < 2:
            continue
        for text, node_type, raw_label, sentence in values:
            start, end = _phrase_span(sentence, text)
            phrase_doc = gb.nlp(text)
            candidates.append(NodeCandidate(
                text=text,
                source="spacy_entity",
                sentence=sentence,
                raw_label=raw_label,
                normalized_label=node_type,
                keybert_score=0.0,
                span_start=start,
                span_end=end,
                features={
                    "source_confidence": 0.90,
                    "content_len": len(gb.content_tokens(phrase_doc)),
                    "repeated_important_entity": True,
                    "edge_support": 0.0,
                },
            ))
    return candidates


def generate_node_candidates(segments, triples=None, keyword_limit=6, min_keybert_score=0.32):
    """Generate raw node candidates from triple endpoints plus repeated entities."""
    from . import graph_builder as gb

    candidates = []
    triples = list(triples or [])
    keyword_cache = {}

    for triple in triples:
        sentence = str(triple.get("evidence", "") or "")
        if not sentence:
            continue
        if sentence not in keyword_cache:
            keyword_cache[sentence] = _keyword_support_scores(sentence, keyword_limit, min_keybert_score)
        keyword_scores = keyword_cache[sentence]
        for role, key in (("subject", "subject"), ("object", "object")):
            candidate = _endpoint_node_candidate(triple.get(key, ""), sentence, role, triple, keyword_scores)
            if candidate is not None:
                candidates.append(candidate)

    candidates.extend(_repeated_important_entity_candidates(segments))
    return candidates


def generate_triple_candidates(segments):
    """Generate raw relation candidates from spaCy dependency rules."""
    from . import graph_builder as gb

    candidates = []
    stats = {
        "sentences": 0,
        "rule_raw": 0,
        "rule_skipped_over_budget": 0,
        "rebel_enabled": bool(gb.USE_TRANSFORMER_OPENIE),
        "rebel_raw": 0,
        "rebel_skipped_cpu": 0,
        "rebel_skipped_over_budget": 0,
        "rebel_postprocess_errors": 0,
        "surface_rule_errors": 0,
        "sentence_errors": 0,
        "rebel_error": "",
        "rebel_model": "",
        "rebel_device": "",
    }
    max_candidates_per_sentence = 48

    def span_offsets(token_or_text, sentence):
        if hasattr(token_or_text, "idx"):
            return int(token_or_text.idx), int(token_or_text.idx + len(token_or_text.text))
        start, end = _phrase_span(sentence, str(token_or_text or ""))
        return start, end

    def features_for(subject_text, predicate_text, object_text, sentence, base_features, subject_token=None, object_token=None):
        subject_start, subject_end = span_offsets(subject_token or subject_text, sentence)
        object_start, object_end = span_offsets(object_token or object_text, sentence)
        features = dict(base_features or {})
        predicate_lemma = gb.normalize_space(str(predicate_text or "").replace("_", " "))
        features.update({
            "predicate_surface": gb.normalize_space(str(predicate_text or "")),
            "predicate_lemma": predicate_lemma,
            "subject_span": [subject_start, subject_end] if subject_start is not None else None,
            "object_span": [object_start, object_end] if object_start is not None else None,
            "span_grounding": 0.5 * float(subject_start is not None) + 0.5 * float(object_start is not None),
        })
        features.setdefault("relation_grounding", {
            "method": "dependency",
            "verb_index": -1,
            "confidence": 0.85,
        })
        return features

    def add_candidate(subject_text, predicate_text, object_text, source, sentence, confidence, features):
        if len(sentence_candidates) >= max_candidates_per_sentence:
            if str(source).startswith("rebel"):
                stats["rebel_skipped_over_budget"] += 1
            else:
                stats["rule_skipped_over_budget"] += 1
            return
        if not gb.normalize_space(subject_text) or not gb.normalize_space(object_text):
            return
        sentence_candidates.append(TripleCandidate(
            subject_text=subject_text,
            predicate_text=predicate_text,
            object_text=object_text,
            source=source,
            evidence=sentence,
            raw_confidence=confidence,
            features=features,
        ))
        if str(source).startswith("rebel"):
            stats["rebel_raw"] += 1
        else:
            stats["rule_raw"] += 1

    def clean_phrase(text):
        text = gb.normalize_space(text)
        text = gb.re.sub(r"^[,;:\-\s]+|[,;:\-\s]+$", "", text)
        text = gb.re.sub(r"^(?:and|or|but|however|finally|likewise|neither|both)\s+", "", text, flags=gb.re.IGNORECASE)
        text = gb.re.sub(r"^(?:in|as|at|on|for)\s+(?:[^,]{1,40}),\s*", "", text, flags=gb.re.IGNORECASE)
        return gb.normalize_space(text).strip(" .,:;!?\"'")

    def argument_span_score(phrase, sentence, role="argument"):
        phrase = clean_phrase(phrase)
        if not phrase:
            return -1.0
        doc = gb.nlp(phrase)
        content = gb.content_tokens(doc)
        if not content:
            return -1.0
        has_nominal = any(token.pos_ in {"NOUN", "PROPN", "NUM"} for token in content)
        if not has_nominal:
            return -1.0
        score = 0.0
        if gb.re.search(r",", phrase):
            score -= 0.45
        if role == "subject" and gb.re.match(r"(?i)^(?:begun|born|founded|established|released|published|written|located|based)\b", phrase):
            score -= 0.90
        if any(token.pos_ == "PROPN" for token in content):
            score += 1.20
        if gb.re.match(r"^(?:The\s+)?[A-Z][A-Za-z0-9'&-]*(?:\s+[A-Z][A-Za-z0-9'&-]*){0,3}$", phrase):
            score += 0.75
        if phrase.startswith("The "):
            score += 0.20
        if gb.publication_type_from_context(phrase, sentence):
            score += 1.30
        if set(gb.re.findall(r"[a-z]+", phrase.casefold())) & gb.PUBLICATION_CONTEXT_WORDS:
            score += 0.45
        if not gb.has_clause_like_content_verb(phrase):
            score += 0.60
        if not gb.starts_with_unsupported_function_word(phrase):
            score += 0.25
        if gb.is_suspicious_subject_span(phrase) and role == "subject":
            score -= 0.80
        score += min(0.30, 0.04 * len(content))
        score -= max(0.0, len(content) - 5) * 0.12
        return score

    def proper_noun_spans(doc):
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

    def best_argument_span(text, sentence, role="argument"):
        raw = clean_phrase(text)
        if not raw:
            return ""
        unlike_match = gb.re.match(r"(?i)^unlike\s+[^,]{1,80},\s*(.+)$", raw)
        if role == "subject" and unlike_match:
            raw = clean_phrase(unlike_match.group(1))
        leading_clause = gb.re.match(
            r"(?i)^(?:begun|born|founded|established|released|published|written|located|based)\b[^,]{1,120},\s*(.+)$",
            raw,
        )
        if role == "subject" and leading_clause:
            raw = clean_phrase(leading_clause.group(1))
        comma_parts = [clean_phrase(part) for part in raw.split(",") if clean_phrase(part)]
        if role == "subject" and len(comma_parts) > 1:
            tail = comma_parts[-1]
            if gb.re.match(r"^(?:The\s+)?[A-Z][A-Za-z0-9'&-]*(?:\s+[A-Z][A-Za-z0-9'&-]*){0,4}$", tail):
                raw = tail
            elif argument_span_score(tail, sentence, role) >= argument_span_score(raw, sentence, role) - 0.20:
                raw = tail
        with_match = gb.re.search(r"\bwith\s+([A-Z][^,.;:]{1,60})$", raw)
        if role == "subject" and with_match:
            raw = clean_phrase(with_match.group(1))

        raw_doc = gb.nlp(raw)
        raw_content = gb.content_tokens(raw_doc)
        title_prefix = gb.re.match(
            r"(?P<title>(?:The\s+)?[A-Z][A-Za-z0-9'&-]*(?:\s+[A-Z][A-Za-z0-9'&-]*){0,3})\s+"
            r"(?:is|are|was|were|has|have|had|does|do|did|began|went|made)\b",
            raw,
        )
        if role == "subject" and title_prefix and (
            len(raw_content) > 3
            or gb.re.search(r"\b(?:is|are|was|were|has|have|had|does|do|did|began|went|made)\b", raw)
        ):
            return clean_phrase(title_prefix.group("title"))
        if (
            role == "subject"
            and raw_content
            and len(raw_content) <= 6
            and not gb.has_clause_like_content_verb(raw)
            and (
                raw.startswith("The ")
                or gb.publication_type_from_context(raw, sentence)
                or bool(set(gb.re.findall(r"[a-z]+", raw.casefold())) & gb.PUBLICATION_CONTEXT_WORDS)
            )
        ):
            return raw
        if (
            role == "object"
            and raw_content
            and len(raw_content) <= 6
            and not gb.has_clause_like_content_verb(raw)
            and any(token.pos_ in {"NOUN", "PROPN", "NUM", "ADJ"} for token in raw_content)
        ):
            return raw

        doc = gb.nlp(raw)
        candidates = [(raw, "raw")]
        for ent in doc.ents:
            candidates.append((ent.text, "entity"))
        for chunk in doc.noun_chunks:
            candidates.append((chunk.text, "noun_chunk"))
        for span in proper_noun_spans(doc):
            candidates.append((span, "proper_span"))

        if title_prefix:
            candidates.append((title_prefix.group("title"), "title_prefix"))

        comma_parts = [clean_phrase(part) for part in raw.split(",") if clean_phrase(part)]
        if len(comma_parts) > 1:
            candidates.extend((part, "comma_part") for part in comma_parts)

        best = raw
        best_score = argument_span_score(raw, sentence, role)
        for phrase, reason in candidates:
            phrase = clean_phrase(phrase)
            if not phrase:
                continue
            score = argument_span_score(phrase, sentence, role)
            if reason in {"entity", "proper_span", "title_prefix"}:
                score += 0.30
            if reason == "comma_part" and any(token.pos_ == "PROPN" for token in gb.content_tokens(gb.nlp(phrase))):
                score += 0.25
            if score > best_score + 0.05 or (abs(score - best_score) <= 0.05 and len(phrase) < len(best)):
                best = phrase
                best_score = score
        return clean_phrase(best)

    def split_objects(text, predicate=""):
        text = clean_phrase(text)
        if predicate == "divided_between":
            return [text] if text else []
        if predicate == "instance_of":
            if gb.re.match(r"(?i)^(?:issued|released|published|printed|distributed|staffed|focused|begun|began|started|went|made)\b", text):
                return []
            text = gb.re.split(r"\s+\band\b\s+(?:does|do|did|has|have|had|is|are|was|were)\b", text, maxsplit=1, flags=gb.re.IGNORECASE)[0]
        text = gb.re.sub(r"\b(?:and|or)\b", ",", text, flags=gb.re.IGNORECASE)
        parts = [clean_phrase(part) for part in gb.re.split(r",|;", text)]
        return [part for part in parts if part and len(part.split()) <= 14]

    def light_features(subject_text, predicate_text, object_text, sentence, confidence=0.75):
        subject_start, subject_end = _phrase_span(sentence, subject_text)
        object_start, object_end = _phrase_span(sentence, object_text)
        features = {
            "predicate_surface": gb.normalize_space(predicate_text),
            "predicate_lemma": gb.normalize_space(predicate_text.replace("_", " ")),
            "subject_span": [subject_start, subject_end] if subject_start is not None else None,
            "object_span": [object_start, object_end] if object_start is not None else None,
            "span_grounding": 0.5 * float(subject_start is not None) + 0.5 * float(object_start is not None),
            "relation_grounding": {
                "method": "surface_pattern",
                "verb_index": -1,
                "confidence": float(confidence),
            },
        }
        if gb.re.search(r"\b(?:does|do|did|is|are|was|were|has|have|had)\s+not\b", sentence, flags=gb.re.IGNORECASE):
            features["negated"] = True
        return features

    def add_light_candidate(subject_text, predicate_text, object_text, source, sentence, confidence=0.78):
        original_subject = clean_phrase(subject_text)
        original_object = clean_phrase(object_text)
        subject_text = best_argument_span(original_subject, sentence, role="subject")
        if predicate_text == "publication_frequency":
            object_text = original_object
        else:
            object_text = best_argument_span(original_object, sentence, role="object")
        if not subject_text or not object_text:
            return
        features = light_features(subject_text, predicate_text, object_text, sentence, confidence)
        if subject_text != original_subject:
            features["repaired_subject_from"] = original_subject
        if object_text != original_object:
            features["repaired_object_from"] = original_object
        add_candidate(
            subject_text,
            predicate_text,
            object_text,
            source,
            sentence,
            confidence,
            features,
        )

    def add_rebel_candidates(sentence, rebel_openie, sentence_index=0, total_sentences=0):
        start = time.time()
        print(
            "Triple extraction: REBEL inference start "
            f"sentence {sentence_index}/{total_sentences} chars={len(sentence)} "
            f"device={rebel_openie.get('device', '')}",
            flush=True,
        )
        try:
            rebel_triples = gb.generate_transformer_openie(sentence, rebel_openie)
        except Exception as error:
            stats["rebel_error"] = str(error)
            print(
                "Triple extraction: REBEL inference failed "
                f"sentence {sentence_index}/{total_sentences}: {error}",
                flush=True,
            )
            return
        print(
            "Triple extraction: REBEL inference done "
            f"sentence {sentence_index}/{total_sentences} triples={len(rebel_triples)} "
            f"time={time.time() - start:.1f}s",
            flush=True,
        )
        print(
            "Triple extraction: REBEL postprocess start "
            f"sentence {sentence_index}/{total_sentences} triples={len(rebel_triples)}",
            flush=True,
        )
        before_count = len(sentence_candidates)
        for rebel_index, rebel_triple in enumerate(rebel_triples, start=1):
            try:
                subject_text = clean_phrase(rebel_triple.get("subject", ""))
                predicate_text = gb.normalize_space(rebel_triple.get("predicate", ""))
                object_text = clean_phrase(rebel_triple.get("object", ""))
                if not subject_text or not predicate_text or not object_text:
                    continue
                metadata = {
                    "negated": False,
                    "attribution": False,
                    "attribution_source": "",
                    "modal": False,
                    "modal_source": "",
                    "relation_grounding": {
                        "method": "rebel_openie",
                        "verb_index": -1,
                        "confidence": 0.78,
                    },
                }
                features = _frame_features(
                    subject_text,
                    predicate_text,
                    object_text,
                    sentence,
                    metadata,
                )
                features["source_model"] = stats.get("rebel_model", "")
                features["rebel_raw"] = dict(rebel_triple)
                add_candidate(
                    subject_text,
                    predicate_text,
                    object_text,
                    "rebel_openie",
                    sentence,
                    0.78,
                    features,
                )
            except Exception as error:
                stats["rebel_postprocess_errors"] += 1
                stats["rebel_error"] = str(error)
                print(
                    "Triple extraction: REBEL postprocess failed "
                    f"sentence {sentence_index}/{total_sentences} triple={rebel_index}: {error}",
                    flush=True,
                )
        print(
            "Triple extraction: REBEL postprocess done "
            f"sentence {sentence_index}/{total_sentences} accepted={len(sentence_candidates) - before_count}",
            flush=True,
        )

    surface_patterns = [
        (r"(?P<subj>[A-Z][^;:]{1,140}?)\s+(?:is|are|was|were)\s+completed\s+in\s+(?P<obj>(?:18|19|20)\d{2}|[A-Z][A-Za-z]+\s+(?:18|19|20)\d{2})", "completed_in", "spacy_surface_completed", 0.88),
        (r"(?P<subj>[A-Z][^;:]{1,140}?)\s+(?:is|are|was|were)\s+(?:designed|created)\s+by\s+(?P<obj>[A-Z][^.;:]{1,90})", "created_by", "spacy_surface_creator", 0.88),
        (r"(?P<subj>[A-Z][^;:]{1,140}?)\s+(?:is|are|was|were)\s+(?:also\s+)?known\s+as\s+(?P<obj>[^.;:]{2,90})", "known_as", "spacy_surface_known_as", 0.86),
        (r"(?P<subj>[A-Z][^;:]{1,140}?)\s+(?:is|are|was|were)\s+(?:near|close\s+to|adjacent\s+to|in\s+proximity\s+to)\s+(?P<obj>[A-Z][^.;:]{1,90})", "proximity_to", "spacy_surface_proximity", 0.84),
        (r"(?P<subj>[A-Z][^;:]{1,140}?)\s+(?:is|are|was|were)\s+divided\s+between\s+(?P<obj>[^.;:]{2,140})", "divided_between", "spacy_surface_divided_between", 0.82),
        (r"(?P<subj>[A-Z][^;:]{1,140}?)\s+(?:houses|house|housed)\s+(?P<obj>[^.;:]{2,120})", "houses", "spacy_surface_houses", 0.84),
        (r"(?P<subj>[A-Z][^;:]{1,140}?)\s+(?:is|are|was|were)\s+designed\s+to\s+house\s+(?P<obj>[^.;:]{2,120})", "houses", "spacy_surface_houses", 0.82),
        (r"(?P<subj>[A-Z][^.;:]{1,90}?)\s+(?:include|includes|included)\s+(?P<obj>[^.;:]{2,160})", "include", "spacy_surface_include", 0.82),
        (r"(?P<subj>[A-Z][^.;:]{1,90}?)\s+(?:run|runs|ran)\s+(?P<obj>[^.;:]{2,140})", "run", "spacy_surface_rule", 0.78),
        (r"(?P<subj>[A-Z][^.;:]{1,90}?)\s+(?:has|have|had)\s+(?P<obj>[^.;:]{2,140})", "have", "spacy_surface_rule", 0.76),
        (r"(?P<subj>[A-Z][^.;:]{1,90}?)\s+(?:made|makes)\s+(?:its|their|a|an)?\s*(?P<obj>debut[^.;:]{0,80})", "made_debut", "spacy_surface_idiom", 0.82),
    ]
    frequency_pattern = (
        r"(?P<subj>[A-Z][^.;:]{1,90}?)\s+(?:is|are|was|were)?\s*"
        r"(?:issued|released|published|printed|distributed)\s+"
        r"(?P<obj>twice monthly|twice a year|once a year|annually|daily|weekly|monthly|biweekly|quarterly)"
    )
    apposition_patterns = [
        (
            r"(?P<type>\b(?:an?|the|other)?\s*(?:liberal|conservative|undergraduate|student[- ]run)?\s*"
            r"(?:newspaper|paper|magazine|journal|yearbook|publication|outlet)"
            r"(?:\s+for\s+[^,.;]{1,60})?)\s*,\s*"
            r"(?P<title>[A-Z][A-Za-z0-9'&-]*(?:\s+[A-Z][A-Za-z0-9'&-]*){0,4})",
            "spacy_surface_apposition",
            0.86,
        ),
        (
            r"(?P<type>\b(?:liberal|conservative|undergraduate|student[- ]run)?\s*"
            r"(?:newspaper|paper|magazine|journal|yearbook|publication|outlet))\s+"
            r"(?P<title>[A-Z][A-Za-z0-9'&-]*(?:\s+[A-Z][A-Za-z0-9'&-]*){0,4})\s+"
            r"(?:was|were|is|are|began|went|made|published|released)",
            "spacy_surface_apposition",
            0.84,
        ),
    ]

    rebel_openie = None
    if gb.USE_TRANSFORMER_OPENIE:
        requested_rebel_device = gb.os.environ.get("TRAINMCQ_REBEL_DEVICE", "cuda:0")
        allow_cpu_rebel = str(gb.os.environ.get("TRAINMCQ_ALLOW_REBEL_CPU_INFERENCE", "")).strip().casefold() in {"1", "true", "yes", "on"}
        selected_for_gate = gb.select_torch_device(gb.torch, requested=requested_rebel_device, prefer_cuda=True)
        if selected_for_gate == "cpu" and not allow_cpu_rebel:
            stats["rebel_error"] = "cpu_inference_skipped"
            stats["rebel_device"] = "cpu"
            print(
                "Triple extraction: REBEL OpenIE skipped on cpu; "
                "set TRAINMCQ_ALLOW_REBEL_CPU_INFERENCE=1 to force slow CPU inference, "
                "or use --rebel-device cuda:0 on a GPU with enough free memory.",
                flush=True,
            )
        else:
            print("Triple extraction: REBEL OpenIE load begin", flush=True)
            rebel_openie = gb.load_transformer_openie(device=selected_for_gate)
            if rebel_openie is not None:
                stats["rebel_model"] = rebel_openie.get("model_id", "")
                stats["rebel_device"] = rebel_openie.get("device", "")
            else:
                stats["rebel_error"] = gb.OPENIE_ERROR or "pipeline_unavailable"
            print(
                "Triple extraction: REBEL OpenIE "
                + ("ready" if rebel_openie is not None else f"unavailable: {stats['rebel_error']}"),
                flush=True,
            )

    for sentence in segments:
        stats["sentences"] += 1
        print(f"Triple extraction: sentence {stats['sentences']}/{len(segments)}", flush=True)
        sentence_candidates = []
        text = gb.normalize_space(sentence)

        if rebel_openie is not None:
            add_rebel_candidates(text, rebel_openie, stats["sentences"], len(segments))
        elif gb.USE_TRANSFORMER_OPENIE and stats.get("rebel_error") == "cpu_inference_skipped":
            stats["rebel_skipped_cpu"] += 1

        try:
            for match in gb.re.finditer(frequency_pattern, text, flags=gb.re.IGNORECASE):
                add_light_candidate(
                    match.group("subj"),
                    "publication_frequency",
                    match.group("obj"),
                    "spacy_surface_frequency",
                    sentence,
                    0.84,
                )
        except Exception as error:
            stats["surface_rule_errors"] += 1
            print(
                f"Triple extraction: frequency rule failed sentence {stats['sentences']}/{len(segments)}: {error}",
                flush=True,
            )

        try:
            for pattern, predicate, source, confidence in surface_patterns:
                for match in gb.re.finditer(pattern, text, flags=gb.re.IGNORECASE):
                    subject_text = match.group("subj")
                    for object_text in split_objects(match.group("obj"), predicate):
                        add_light_candidate(subject_text, predicate, object_text, source, sentence, confidence)
        except Exception as error:
            stats["surface_rule_errors"] += 1
            print(
                f"Triple extraction: surface rule failed sentence {stats['sentences']}/{len(segments)}: {error}",
                flush=True,
            )

        try:
            for pattern, source, confidence in apposition_patterns:
                for match in gb.re.finditer(pattern, text, flags=gb.re.IGNORECASE):
                    title = clean_phrase(match.group("title"))
                    type_text = clean_phrase(match.group("type"))
                    if not title or not type_text:
                        continue
                    if gb.canonical_phrase(title) == gb.canonical_phrase(type_text):
                        continue
                    add_light_candidate(title, "instance_of", type_text, source, sentence, confidence)
        except Exception as error:
            stats["surface_rule_errors"] += 1
            print(
                f"Triple extraction: apposition rule failed sentence {stats['sentences']}/{len(segments)}: {error}",
                flush=True,
            )

        candidates.extend(sentence_candidates)
        print(
            f"Triple extraction: sentence {stats['sentences']}/{len(segments)} done; raw_candidates={len(sentence_candidates)}",
            flush=True,
        )
    return candidates, stats

def generate_link_candidates(nodes, threshold=0.86):
    """Generate candidate links between already scored node payloads."""
    from . import graph_builder as gb

    def acronym(text):
        words = [word for word in gb.re.findall(r"[A-Za-z0-9]+", gb.normalize_space(text)) if word]
        if len(words) < 2:
            return ""
        return "".join(word[0] for word in words).casefold()

    def alias_key(text):
        text = gb.normalize_space(text)
        text = gb.re.sub(r"(?i)\b(the|a|an)\b", " ", text)
        text = gb.re.sub(r"(?i)'s\b", "", text)
        return gb.compact_match_key(text)

    def type_suffix_alias(left, right):
        suffixes = gb.PUBLICATION_CONTEXT_WORDS | {
            "university", "college", "school", "institute", "team", "company",
            "organization", "institution",
        }
        articles = {"the", "a", "an"}
        left_tokens = [
            token
            for token in gb.re.findall(r"[A-Za-z0-9]+", gb.normalize_space(left).casefold())
            if token not in articles
        ]
        right_tokens = [
            token
            for token in gb.re.findall(r"[A-Za-z0-9]+", gb.normalize_space(right).casefold())
            if token not in articles
        ]
        if abs(len(left_tokens) - len(right_tokens)) != 1:
            return False
        short, long = (left_tokens, right_tokens) if len(left_tokens) < len(right_tokens) else (right_tokens, left_tokens)
        return long[:-1] == short and long[-1] in suffixes

    clean_nodes = [dict(node) for node in nodes if gb.normalize_space(node.get("name", ""))]
    candidates = []
    if len(clean_nodes) < 2:
        return clean_nodes, candidates

    texts = [gb.node_link_text(node) for node in clean_nodes]
    try:
        embeddings = gb.embedding_model.encode(texts, convert_to_tensor=True, normalize_embeddings=True)
        sims = gb.util.cos_sim(embeddings, embeddings).cpu().tolist()
    except Exception:
        sims = [[0.0 for _ in clean_nodes] for _ in clean_nodes]

    for i in range(len(clean_nodes)):
        for j in range(i + 1, len(clean_nodes)):
            left = clean_nodes[i]
            right = clean_nodes[j]
            left_name = gb.normalize_space(left.get("name", ""))
            right_name = gb.normalize_space(right.get("name", ""))
            left_can = gb.canonical_phrase(left.get("name", ""))
            right_can = gb.canonical_phrase(right.get("name", ""))
            lexical = gb.lexical_match_score(left_can, right)
            compact_left = gb.compact_match_key(left.get("name", ""))
            compact_right = gb.compact_match_key(right.get("name", ""))
            semantic = float(sims[i][j])
            alias_left = alias_key(left.get("name", ""))
            alias_right = alias_key(right.get("name", ""))

            sources = []
            if left_name.casefold() == right_name.casefold():
                sources.append(("exact_surface", 1.0))
            if left_can and left_can == right_can:
                sources.append(("exact_canonical", 1.0))
            if alias_left and alias_left == alias_right and compact_left != compact_right:
                sources.append(("article_or_possessive_alias", 0.96))
            if type_suffix_alias(left_name, right_name):
                sources.append(("type_suffix_alias", 0.92))
            left_acronym = acronym(left.get("name", ""))
            right_acronym = acronym(right.get("name", ""))
            if left_acronym and left_acronym == compact_right:
                sources.append(("acronym", 0.94))
            if right_acronym and right_acronym == compact_left:
                sources.append(("acronym", 0.94))
            if semantic >= threshold and not (left_can and right_can and left_can == right_can):
                sources.append(("embedding_similarity_90", semantic))

            for source, raw_score in sources:
                candidates.append(LinkCandidate(
                    left_index=i,
                    right_index=j,
                    left_id=left.get("id", str(i)),
                    right_id=right.get("id", str(j)),
                    source=source,
                    raw_score=float(raw_score),
                    features={
                        "lexical_score": float(lexical),
                        "semantic_score": semantic,
                        "left_type": gb.graph_type_bucket(left.get("type")),
                        "right_type": gb.graph_type_bucket(right.get("type")),
                    },
                ))
    return clean_nodes, candidates
