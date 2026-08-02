from dataclasses import dataclass, field


import time
import re

from .surface_rules import iter_surface_emissions, update_surface_context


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


SINGLE_PASS_ARGUMENT_DEPS = {
    "nsubj", "nsubjpass", "csubj", "dobj", "obj", "attr", "oprd",
    "dative", "acomp", "pobj", "obl", "npadvmod", "appos", "nmod",
    "prep", "agent", "xcomp", "ccomp", "relcl", "conj",
}
SINGLE_PASS_DIRECT_OBJECT_DEPS = {"dobj", "obj", "attr", "oprd", "dative", "acomp"}
SINGLE_PASS_PRONOUNS = {"it", "they", "this", "that", "these", "those", "which", "who"}
SPATIAL_PLACEMENT_PREPOSITIONS = {
    "above", "atop", "below", "beneath", "beside", "inside", "outside",
    "under", "underneath", "within",
}
PASSIVE_AGENT_RELATIONS = {
    "acquire": "owned_by",
    "create": "created_by",
    "defend": "defended_by",
    "design": "designed_by",
    "disband": "disbanded_by",
    "maintain": "maintained_by",
    "write": "written_by",
}
NOMINAL_EVENT_AGENT_RELATIONS = {
    "disbandment": ("disbandment_by", "disbanded_by"),
    "founding": ("founding_by", "founded_by"),
}
PRECISE_ENDPOINT_SPAN_SOURCES = {
    "spacy_capital_frame",
    "spacy_event_date_frame",
    "spacy_event_location_frame",
    "spacy_event_agent",
    "spacy_named_alias_frame",
    "spacy_parenthetical_alias",
    "spacy_passive_agent",
    "spacy_spatial_placement",
    "spacy_surface_apparatus_list",
    "spacy_surface_fire_cause",
    "spacy_surface_merger_components",
    "spacy_surface_policy_goal",
    "spacy_surface_named_reference",
}


def _single_pass_key(text):
    return " ".join(re.findall(r"[^\W_]+", str(text or "").casefold(), flags=re.UNICODE))


def _dependency_span(doc, token):
    """Return the longest grounded entity/chunk containing ``token``."""
    spans = [
        span
        for span in list(doc.ents) + list(doc.noun_chunks)
        if span.start <= token.i < span.end
    ]
    return max(spans, key=lambda span: span.end - span.start) if spans else doc[token.i:token.i + 1]


def _dependency_frame_features(subject_span, object_span, verb, confidence, method, **extra):
    subject_tokens = [token for token in subject_span if not token.is_punct and not token.is_space]
    object_tokens = [token for token in object_span if not token.is_punct and not token.is_space]
    subject_nominal = any(token.pos_ in {"NOUN", "PROPN", "NUM"} for token in subject_tokens)
    object_nominal = any(token.pos_ in {"NOUN", "PROPN", "NUM", "ADJ"} for token in object_tokens)
    return {
        "single_pass_dependency": True,
        "preserve_subject_span": True,
        "preserve_object_span": True,
        "predicate_surface": verb.text,
        "predicate_grounded": True,
        "subject_span": [subject_span.start_char, subject_span.end_char],
        "object_span": [object_span.start_char, object_span.end_char],
        "span_grounding": 1.0,
        "subject_quality": 0.90 if subject_nominal else 0.65,
        "object_quality": 0.90 if object_nominal else 0.65,
        "subject_has_nominal": subject_nominal,
        "object_has_nominal": object_nominal,
        "subject_clause_like": False,
        "object_clause_like": False,
        "subject_canonical": _single_pass_key(subject_span.text),
        "object_canonical": _single_pass_key(object_span.text),
        "argument_completeness": 0.94,
        "argument_specificity": 0.86,
        "relation_grounding": {
            "method": method,
            "verb_index": int(verb.i),
            "confidence": confidence,
        },
        "relation_grounding_score": confidence,
        "negated": any(child.dep_ == "neg" for child in verb.children),
        "modal": any(child.tag_ == "MD" for child in verb.children),
        **extra,
    }


def _span_pair_features(subject_span, object_span, confidence, method, predicate_surface="", **extra):
    subject_tokens = [token for token in subject_span if not token.is_punct and not token.is_space]
    object_tokens = [token for token in object_span if not token.is_punct and not token.is_space]
    subject_nominal = any(token.pos_ in {"NOUN", "PROPN", "NUM"} for token in subject_tokens)
    object_nominal = any(token.pos_ in {"NOUN", "PROPN", "NUM", "ADJ"} for token in object_tokens)
    return {
        "preserve_subject_span": True,
        "preserve_object_span": True,
        "predicate_surface": predicate_surface,
        "predicate_grounded": False,
        "subject_span": [subject_span.start_char, subject_span.end_char],
        "object_span": [object_span.start_char, object_span.end_char],
        "span_grounding": 1.0,
        "subject_quality": 0.90 if subject_nominal else 0.65,
        "object_quality": 0.90 if object_nominal else 0.65,
        "subject_has_nominal": subject_nominal,
        "object_has_nominal": object_nominal,
        "subject_clause_like": False,
        "object_clause_like": False,
        "subject_canonical": _single_pass_key(subject_span.text),
        "object_canonical": _single_pass_key(object_span.text),
        "argument_completeness": 0.92,
        "argument_specificity": 0.82,
        "relation_grounding": {
            "method": method,
            "verb_index": -1,
            "confidence": confidence,
        },
        "relation_grounding_score": confidence,
        "negated": False,
        "modal": False,
        **extra,
    }


def _compact_nominal_span(doc, token, max_tokens=12):
    spans = [
        span
        for span in list(doc.ents) + list(doc.noun_chunks)
        if span.start <= token.i < span.end
    ]
    if spans:
        return max(spans, key=lambda span: span.end - span.start)

    start = token.i
    end = token.i + 1
    allowed_left = {"det", "amod", "compound", "nummod", "quantmod", "advmod", "poss"}
    allowed_right = {"amod", "compound", "npadvmod", "quantmod"}
    for child in token.children:
        if child.dep_ in allowed_left and child.i < token.i:
            start = min(start, child.left_edge.i)
        elif child.dep_ in allowed_right and child.i > token.i:
            end = max(end, child.right_edge.i + 1)
    if end - start > max_tokens:
        return doc[token.i:token.i + 1]
    return doc[start:end]


def _local_nominal_span(doc, token, max_tokens=8):
    """Expand only contiguous modifiers owned by a nominal head.

    This avoids inheriting an earlier malformed conjunct in clauses such as
    ``an ebook and ..., publishing rights were acquired``.
    """
    allowed_left = {"det", "amod", "compound", "nummod", "quantmod", "advmod", "poss"}
    start = token.i
    for child in token.children:
        if child.i < token.i and child.dep_ in allowed_left:
            start = min(start, child.left_edge.i)
    if token.i + 1 - start > max_tokens:
        return doc[token.i:token.i + 1]
    span = doc[start:token.i + 1]
    if any(item.is_punct and item.text not in {"-", "'", "’"} for item in span):
        return doc[token.i:token.i + 1]
    return span


def _prep_object_span(prep, child, max_tokens=14, include_coordinated=True):
    doc = prep.doc
    related = [child] + list(getattr(child, "conjuncts", []))
    if include_coordinated and len(related) > 1:
        start = min(item.left_edge.i for item in related)
        end = max(item.right_edge.i for item in related) + 1
        if end - start <= max_tokens:
            return doc[start:end]
    return _compact_nominal_span(doc, child, max_tokens=max_tokens)


def _prep_object_tokens(prep):
    output = []
    for child in prep.children:
        if child.dep_ not in {"pobj", "pcomp", "dobj", "obj"}:
            continue
        output.extend([child] + list(getattr(child, "conjuncts", [])))
        output.extend(
            grandchild
            for grandchild in child.children
            if grandchild.dep_ == "appos"
        )
    deduped = []
    seen = set()
    for token in output:
        if token.i in seen:
            continue
        seen.add(token.i)
        deduped.append(token)
    return deduped


def _span_has_stable_content(span):
    lexical = [token for token in span if not token.is_punct and not token.is_space]
    if not lexical:
        return False
    if any(token.ent_type_ in {"DATE", "TIME", "MONEY", "CARDINAL", "QUANTITY", "PERCENT"} for token in lexical):
        return True
    if any(token.pos_ in {"VERB", "AUX", "PRON"} and token.dep_ not in {"amod", "compound", "acl"} for token in lexical):
        return False
    return any(token.pos_ in {"NOUN", "PROPN", "NUM", "ADJ"} for token in lexical)


def _span_looks_like_parser_artifact(span):
    lexical = [token for token in span if not token.is_punct and not token.is_space]
    if len(lexical) < 2:
        return False
    first = lexical[0]
    rest = lexical[1:]
    if first.pos_ == "DET" and first.lemma_.casefold() in {"each", "every"}:
        return not any(token.pos_ == "NOUN" or token.ent_type_ for token in rest)
    return False


def _endpoint_text_from_span(span):
    from . import graph_builder as gb

    text = gb.normalize_space(span.text).strip(" .,:;!?\"'")
    text = gb.re.sub(r"(?:[.,;:]?\s*)?\[[^\]]+\]", "", text)
    text = gb.re.sub(r"(?:[.,;:]?\s*)?\[\s*[^]]*$", "", text)
    text = gb.re.sub(r"(?:[.,;:]?\s*)?\(\s*[^)]*$", "", text)
    return gb.normalize_space(text).strip(" .,:;!?\"'")


def _answer_type_hint_for_span(span):
    labels = {token.ent_type_ for token in span if token.ent_type_}
    if labels & {"DATE", "TIME"}:
        return "DATE_TIME"
    if labels & {"MONEY", "CARDINAL", "QUANTITY"}:
        return "NUMBER"
    if labels & {"PERCENT"}:
        return "PERCENT"
    if labels & {"GPE", "LOC", "FAC"}:
        return "LOCATION"
    return ""


def _registered_subject_type_hint(predicate, object_text, evidence):
    """Return a unique non-generic domain type for a registered relation."""
    from .pipeline_config import contextual_relation_entry

    relation = contextual_relation_entry(
        predicate,
        object_text=object_text,
        evidence=evidence,
    )
    if relation.get("open_relation"):
        return {}
    domains = {
        str(value or "").upper()
        for value in relation.get("domain", []) or []
        if str(value or "").upper() not in {"", "CONCEPT", "ENTITY", "UNKNOWN"}
    }
    if len(domains) != 1:
        return {}
    return {"subject_type": next(iter(domains))}


def _span_bridge_crosses_coordinated_item(left_span, right_span):
    if left_span.doc is not right_span.doc:
        return False
    start = min(left_span.end_char, right_span.end_char)
    end = max(left_span.start_char, right_span.start_char)
    if start >= end:
        return False
    bridge = left_span.doc.text[start:end]
    return bool(re.search(r",\s+(?:and|or)\b", bridge, flags=re.IGNORECASE))


def generate_structural_modifier_frames(doc):
    """Recover grounded relation frames from modifiers around parsed predicates."""
    output = []

    def nominal_subject_spans_for_modifier(token):
        spans = []

        def add_span(span):
            if span is not None and _span_has_stable_content(span):
                key = (span.start, span.end)
                if key not in {(item.start, item.end) for item in spans}:
                    spans.append(span)

        heads = []
        if token.dep_ in {"acl", "relcl", "amod"} and token.head.pos_ in {"NOUN", "PROPN", "NUM"}:
            heads.append(token.head)
        ancestor = token
        visited = set()
        while ancestor.dep_ == "conj" and ancestor.i not in visited:
            visited.add(ancestor.i)
            ancestor = ancestor.head
        if (
            ancestor.dep_ in {"acl", "relcl", "amod"}
            and ancestor.head.pos_ in {"NOUN", "PROPN", "NUM"}
        ):
            heads.append(ancestor.head)

        for head in heads:
            governing = head.head
            if governing is not None and governing.lemma_.casefold() == "be":
                sentence_prefix = doc[governing.sent.start:governing.i]
                prefix_tokens = [
                    item for item in sentence_prefix
                    if not item.is_punct and not item.is_space
                ]
                if (
                    prefix_tokens
                    and len(prefix_tokens) <= 12
                    and not any(item.pos_ in {"VERB", "AUX"} for item in prefix_tokens)
                ):
                    add_span(sentence_prefix)
                for child in governing.children:
                    if child.dep_ in {"nsubj", "nsubjpass", "csubj", "csubjpass"}:
                        add_span(_compact_nominal_span(doc, child))
            add_span(_compact_nominal_span(doc, head))
        return spans

    for chunk in doc.noun_chunks:
        chunk_ents = [
            ent
            for ent in doc.ents
            if chunk.start <= ent.start and ent.end <= chunk.end
        ]
        if not chunk_ents:
            continue
        entity = max(chunk_ents, key=lambda ent: (ent.end, ent.end - ent.start))
        if entity.start <= chunk.start or entity.text.strip() == chunk.text.strip():
            continue
        descriptor_span = doc[chunk.start:entity.start]
        descriptor_text = _endpoint_text_from_span(descriptor_span)
        entity_text = _endpoint_text_from_span(entity)
        if not descriptor_text or not entity_text:
            continue
        if not _span_has_stable_content(descriptor_span):
            continue
        output.append({
            "subject": descriptor_text,
            "predicate": "apposition",
            "object": entity_text,
            "evidence": doc.text,
            "confidence": 0.88,
            "source": "spacy_nominal_apposition",
            "features": _span_pair_features(
                descriptor_span,
                entity,
                0.88,
                "spacy_nominal_apposition",
                predicate_surface="apposition",
                nominal_apposition=True,
                answer_type_hint=_answer_type_hint_for_span(entity),
            ),
        })

    for verb in doc:
        participial_like = (
            (
                verb.text.casefold().endswith("ed")
                or any(child.dep_ == "agent" for child in verb.children)
                or (verb.dep_ == "conj" and verb.head.pos_ in {"VERB", "AUX"})
            )
            and verb.dep_ in {"acl", "relcl", "amod", "conj"}
            and any(child.dep_ in {"prep", "agent"} for child in verb.children)
        )
        if verb.pos_ not in {"VERB", "AUX"} and not participial_like:
            continue
        direct_objects = [
            child
            for child in verb.children
            if child.dep_ in SINGLE_PASS_DIRECT_OBJECT_DEPS
        ]
        direct_objects = [
            item
            for child in direct_objects
            for item in [child] + list(getattr(child, "conjuncts", []))
        ]
        object_anchor_spans = [
            _compact_nominal_span(doc, child)
            for child in direct_objects
        ]
        object_anchor_spans = [
            span
            for span in object_anchor_spans
            if _span_has_stable_content(span)
        ]
        subject_spans = [
            _dependency_span(doc, child)
            for child in verb.children
            if child.dep_ in {"nsubj", "nsubjpass", "csubj", "csubjpass"}
        ]
        subject_spans = [
            span
            for span in subject_spans
            if _span_has_stable_content(span) and _single_pass_key(span.text) not in SINGLE_PASS_PRONOUNS
        ]
        subject_spans.extend(nominal_subject_spans_for_modifier(verb))

        for prep in [child for child in verb.children if child.dep_ in {"prep", "agent"}]:
            for prep_object in _prep_object_tokens(prep):
                object_span = _prep_object_span(
                    prep,
                    prep_object,
                    include_coordinated=prep.lemma_.casefold() == "between",
                )
                object_text = _endpoint_text_from_span(object_span)
                if (
                    not object_text
                    or not _span_has_stable_content(object_span)
                    or _span_looks_like_parser_artifact(object_span)
                ):
                    continue
                answer_type_hint = _answer_type_hint_for_span(object_span)
                anchors = object_anchor_spans if answer_type_hint in {"DATE_TIME", "NUMBER", "PERCENT"} and object_anchor_spans else subject_spans
                for anchor_span in anchors[:2]:
                    anchor_text = _endpoint_text_from_span(anchor_span)
                    if not anchor_text or _single_pass_key(anchor_text) == _single_pass_key(object_text):
                        continue
                    predicate = f"{verb.lemma_.casefold()} {prep.lemma_.casefold()}".strip()
                    subject_type_hint = _registered_subject_type_hint(
                        predicate,
                        object_text,
                        doc.text,
                    )
                    output.append({
                        "subject": anchor_text,
                        "predicate": predicate,
                        "object": object_text,
                        "evidence": doc.text,
                        "confidence": 0.86,
                        "source": "spacy_structural_modifier",
                        "features": _dependency_frame_features(
                            anchor_span,
                            object_span,
                            verb,
                            0.86,
                            "spacy_structural_modifier",
                            predicate_surface=f"{verb.text} {prep.text}",
                            predicate_lemma=predicate,
                            answer_type_hint=answer_type_hint,
                            structural_modifier=True,
                            **subject_type_hint,
                        ),
                    })

    for token in doc:
        if token.pos_ not in {"NOUN", "PROPN", "NUM"}:
            continue
        subject_span = _compact_nominal_span(doc, token)
        subject_text = _endpoint_text_from_span(subject_span)
        if not subject_text or not _span_has_stable_content(subject_span):
            continue
        for prep in [child for child in token.children if child.dep_ == "prep"]:
            for prep_object in _prep_object_tokens(prep):
                object_span = _prep_object_span(
                    prep,
                    prep_object,
                    include_coordinated=prep.lemma_.casefold() == "between",
                )
                object_text = _endpoint_text_from_span(object_span)
                if (
                    not object_text
                    or not _span_has_stable_content(object_span)
                    or _span_looks_like_parser_artifact(object_span)
                ):
                    continue
                answer_type_hint = _answer_type_hint_for_span(object_span)
                object_has_named_signal = any(token.ent_type_ for token in object_span)
                if prep.lemma_.casefold() == "of" and not (answer_type_hint or object_has_named_signal):
                    continue
                if _span_bridge_crosses_coordinated_item(subject_span, object_span):
                    continue
                if _single_pass_key(subject_text) == _single_pass_key(object_text):
                    continue
                predicate = prep.lemma_.casefold()
                output.append({
                    "subject": subject_text,
                    "predicate": predicate,
                    "object": object_text,
                    "evidence": doc.text,
                    "confidence": 0.83,
                    "source": "spacy_nominal_preposition",
                    "features": _span_pair_features(
                        subject_span,
                        object_span,
                        0.83,
                        "spacy_nominal_preposition",
                        predicate_surface=prep.text,
                        predicate_lemma=predicate,
                        answer_type_hint=answer_type_hint,
                        nominal_preposition=True,
                    ),
                })

    for token in doc:
        if token.pos_ not in {"ADJ", "VERB"}:
            continue
        if token.dep_ not in {"amod", "acl", "relcl", "acomp"}:
            continue
        if token.head.pos_ not in {"NOUN", "PROPN", "NUM"}:
            continue
        subject_span = _compact_nominal_span(doc, token.head)
        if not _span_has_stable_content(subject_span):
            continue
        object_tokens = [
            child
            for child in token.children
            if child.dep_ in {"dobj", "obj", "attr", "oprd", "acomp", "npadvmod", "pobj", "obl"}
        ]
        for child in [prep for prep in token.children if prep.dep_ == "prep"]:
            object_tokens.extend(
                grandchild
                for grandchild in child.children
                if grandchild.dep_ in {"pobj", "pcomp"}
            )
        for object_token in object_tokens:
            object_span = _compact_nominal_span(doc, object_token)
            object_text = _endpoint_text_from_span(object_span)
            subject_text = _endpoint_text_from_span(subject_span)
            if not object_text or not subject_text:
                continue
            if not _span_has_stable_content(object_span) or _span_looks_like_parser_artifact(object_span):
                continue
            if _single_pass_key(subject_text) == _single_pass_key(object_text):
                continue
            output.append({
                "subject": subject_text,
                "predicate": token.lemma_.casefold(),
                "object": object_text,
                "evidence": doc.text,
                "confidence": 0.84,
                "source": "spacy_attributive_modifier",
                "features": _dependency_frame_features(
                    subject_span,
                    object_span,
                    token,
                    0.84,
                    "spacy_attributive_modifier",
                    predicate_surface=token.text,
                    predicate_lemma=token.lemma_.casefold(),
                    answer_type_hint=_answer_type_hint_for_span(object_span),
                    attributive_modifier=True,
                ),
            })

    deduped = []
    seen = set()
    for frame in output:
        key = (
            _single_pass_key(frame.get("subject", "")),
            _single_pass_key(frame.get("predicate", "")),
            _single_pass_key(frame.get("object", "")),
            _single_pass_key(frame.get("evidence", "")),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(frame)
    return deduped


def _placement_subject_token(verb):
    """Find the passive subject of a placement xcomp without trusting a broken coref span."""
    current = verb
    for _ in range(5):
        subjects = [
            child for child in current.children
            if child.dep_ in {"nsubj", "nsubjpass", "csubj"}
        ]
        if subjects:
            return min(subjects, key=lambda token: token.i)

        # A malformed coreference replacement can turn the prior relative clause
        # into an ``advcl``. Its left-most explicit subject is still the stable
        # placement subject (for example, ``The television``).
        inherited = [
            child
            for clause in current.children
            if clause.dep_ in {"advcl", "relcl"}
            for child in clause.children
            if child.dep_ in {"nsubj", "nsubjpass", "csubj"}
        ]
        if inherited:
            return min(inherited, key=lambda token: token.i)
        if current.head.i == current.i:
            break
        current = current.head
    return None


def _passive_subject_token(verb):
    """Prefer the passive subject closest to its governing verb.

    Long coordinated sentences can leave an earlier appositive attached as a
    second ``nsubjpass``.  The nearest left-side subject is the one belonging
    to the passive clause (for example, ``the Umayyad regime`` rather than
    ``Uthman ibn Affan``).
    """
    subjects = [
        child
        for child in verb.children
        if child.dep_ in {"nsubjpass", "csubjpass"}
    ]
    left_subjects = [child for child in subjects if child.i < verb.i]
    if left_subjects:
        return max(left_subjects, key=lambda child: child.i)
    if subjects:
        return min(subjects, key=lambda child: child.i)

    # Parser recovery for ``..., publishing rights were acquired by ...``:
    # the nominal is sometimes attached as a conjunct of an earlier object,
    # leaving the passive verb without an nsubjpass child.
    if not any(child.dep_ == "auxpass" for child in verb.children):
        return None
    clause_start = verb.sent.start
    for token in verb.doc[verb.sent.start:verb.i]:
        if token.is_punct and token.text in {",", ";", ":"}:
            clause_start = token.i + 1
    candidates = [
        token for token in verb.doc[clause_start:verb.i]
        if token.pos_ in {"NOUN", "PROPN"}
    ]
    return max(candidates, key=lambda token: token.i) if candidates else None


def generate_targeted_dependency_frames(doc):
    """Recover compact, high-confidence frames missed by generic argument traversal."""
    output = []
    leadership_roles = {
        "captain", "chair", "coach", "director", "head", "leader", "president",
    }

    for verb in doc:
        lemma = verb.lemma_.casefold()

        if lemma == "know":
            # ``WORK is known as ALIAS`` is common in lead paragraphs, but the
            # generic traversal tends to keep the full ``as ... due to ...``
            # complement or drop the alias endpoint entirely.  Emit only the
            # dependency-grounded subject and the pobj of ``as``.
            subject_token = next(
                (
                    child for child in verb.children
                    if child.dep_ in {"nsubj", "nsubjpass", "csubj", "csubjpass"}
                ),
                None,
            )
            as_prep = next(
                (
                    child for child in verb.children
                    if child.dep_ == "prep" and child.lemma_.casefold() == "as"
                ),
                None,
            )
            alias_token = next(
                (
                    child for child in (as_prep.children if as_prep is not None else [])
                    if child.dep_ == "pobj"
                ),
                None,
            )
            if subject_token is not None and alias_token is not None:
                subject_span = _dependency_span(doc, subject_token)
                alias_span = _dependency_span(doc, alias_token)
                subject_text = _endpoint_text_from_span(subject_span)
                alias_text = _endpoint_text_from_span(alias_span)
                if (
                    subject_text
                    and alias_text
                    and _single_pass_key(subject_text) not in SINGLE_PASS_PRONOUNS
                    and _span_has_stable_content(subject_span)
                    and _span_has_stable_content(alias_span)
                ):
                    output.append({
                        "subject": subject_text,
                        "predicate": "alias_of",
                        "object": alias_text,
                        "evidence": doc.text,
                        "confidence": 0.95,
                        "source": "spacy_named_alias_frame",
                        "features": _dependency_frame_features(
                            subject_span,
                            alias_span,
                            verb,
                            0.95,
                            "spacy_named_alias_frame",
                            predicate_surface="known as",
                            predicate_lemma="alias_of",
                            subject_type="ENTITY",
                            object_type="ENTITY",
                            named_alias_frame=True,
                        ),
                    })

        if lemma == "hold" and any(child.dep_ == "auxpass" for child in verb.children):
            # Preposed dates (``On 15 December 1840, a state funeral was
            # held``) do not appear as a post-verbal object, so the generic
            # extractor never creates the date endpoint.
            event_token = _passive_subject_token(verb)
            date_spans = [
                span for span in verb.sent.ents
                if span.label_ in {"DATE", "TIME"}
            ]
            if event_token is not None and date_spans:
                event_span = _dependency_span(doc, event_token)
                date_span = min(date_spans, key=lambda span: abs(span.start - verb.i))
                if _span_has_stable_content(event_span) and _span_has_stable_content(date_span):
                    output.append({
                        "subject": _endpoint_text_from_span(event_span),
                        "predicate": "event_date",
                        "object": _endpoint_text_from_span(date_span),
                        "evidence": doc.text,
                        "confidence": 0.94,
                        "source": "spacy_event_date_frame",
                        "features": _dependency_frame_features(
                            event_span,
                            date_span,
                            verb,
                            0.94,
                            "spacy_event_date_frame",
                            predicate_surface="held",
                            predicate_lemma="event_date",
                            subject_type="EVENT",
                            object_type="DATE_TIME",
                            answer_type_hint="DATE_TIME",
                            preposed_temporal_argument=date_span.end <= event_span.start,
                        ),
                    })

            location_prep = next(
                (
                    child for child in verb.children
                    if child.dep_ == "prep" and child.lemma_.casefold() in {"at", "in"}
                ),
                None,
            )
            location_token = next(
                (
                    child for child in (location_prep.children if location_prep is not None else [])
                    if child.dep_ == "pobj"
                ),
                None,
            )
            if event_token is not None and location_token is not None:
                event_span = _dependency_span(doc, event_token)
                location_span = _dependency_span(doc, location_token)
                if _span_has_stable_content(event_span) and _span_has_stable_content(location_span):
                    output.append({
                        "subject": _endpoint_text_from_span(event_span),
                        "predicate": "event_location",
                        "object": _endpoint_text_from_span(location_span),
                        "evidence": doc.text,
                        "confidence": 0.94,
                        "source": "spacy_event_location_frame",
                        "features": _dependency_frame_features(
                            event_span,
                            location_span,
                            verb,
                            0.94,
                            "spacy_event_location_frame",
                            predicate_surface=f"held {location_prep.text}",
                            predicate_lemma="event_location",
                            subject_type="EVENT",
                            object_type="LOCATION",
                            answer_type_hint="LOCATION",
                            passive_event_location=True,
                        ),
                    })

        if lemma == "capital" and verb.pos_ in {"NOUN", "PROPN"}:
            # Possessive capital constructions are structurally nominal:
            # ``the Sultanate of Ifat's capital at Zeila``.  Recover the
            # owner and location without treating ``capital`` as an endpoint.
            owner_token = next(
                (child for child in verb.children if child.dep_ == "poss"),
                None,
            )
            location_prep = next(
                (
                    child for child in verb.children
                    if child.dep_ == "prep" and child.lemma_.casefold() in {"at", "in"}
                ),
                None,
            )
            location_token = next(
                (
                    child for child in (location_prep.children if location_prep is not None else [])
                    if child.dep_ == "pobj"
                ),
                None,
            )
            if owner_token is not None and location_token is not None:
                owner_span = doc[owner_token.left_edge.i:owner_token.right_edge.i + 1]
                location_span = _dependency_span(doc, location_token)
                owner_text = re.sub(
                    r"(?:['\u2019]s|')$",
                    "",
                    _endpoint_text_from_span(owner_span),
                    flags=re.IGNORECASE,
                ).strip()
                if (
                    owner_text
                    and _single_pass_key(owner_text) not in SINGLE_PASS_PRONOUNS
                    and _span_has_stable_content(owner_span)
                    and _span_has_stable_content(location_span)
                ):
                    output.append({
                        "subject": owner_text,
                        "predicate": "capital_at",
                        "object": _endpoint_text_from_span(location_span),
                        "evidence": doc.text,
                        "confidence": 0.94,
                        "source": "spacy_capital_frame",
                        "features": _dependency_frame_features(
                            owner_span,
                            location_span,
                            verb,
                            0.94,
                            "spacy_capital_frame",
                            predicate_surface="capital at",
                            predicate_lemma="capital_at",
                            subject_type="ENTITY",
                            object_type="LOCATION",
                            answer_type_hint="LOCATION",
                            possessive_capital_frame=True,
                        ),
                    })

        if lemma == "portray":
            # ``PERSON is known for portraying CHARACTER on SHOW`` places the
            # actor on the governing ``known`` verb, not on ``portraying``.
            # Recover that inherited subject and keep the direct character
            # object separate from the following show/location complement.
            subject_token = None
            current = verb
            for _ in range(5):
                subjects = [
                    child for child in current.children
                    if child.dep_ in {"nsubj", "nsubjpass", "csubj", "csubjpass"}
                ]
                if subjects:
                    subject_token = min(subjects, key=lambda child: abs(child.i - current.i))
                    break
                if current.head.i == current.i:
                    break
                current = current.head
            object_token = next(
                (
                    child for child in verb.children
                    if child.dep_ in {"dobj", "obj", "attr", "oprd"}
                ),
                None,
            )
            if subject_token is not None and object_token is not None:
                subject_span = _dependency_span(doc, subject_token)
                object_span = _dependency_span(doc, object_token)
                if (
                    _span_has_stable_content(subject_span)
                    and _span_has_stable_content(object_span)
                    and any(token.pos_ == "PROPN" for token in subject_span)
                ):
                    output.append({
                        "subject": _endpoint_text_from_span(subject_span),
                        "predicate": "portrays",
                        "object": _endpoint_text_from_span(object_span),
                        "evidence": doc.text,
                        "confidence": 0.94,
                        "source": "spacy_portrayal_frame",
                        "features": _dependency_frame_features(
                            subject_span,
                            object_span,
                            verb,
                            0.94,
                            "spacy_portrayal_frame",
                            predicate_surface=verb.text,
                            predicate_lemma="portrays",
                            subject_type="PERSON",
                            object_type="PERSON",
                            inherited_subject=True,
                        ),
                    })

        if lemma == "be":
            # Music leads commonly use ``WORK is an album by ARTIST``.  The
            # parser often tags the title-initial ``Live`` as an adverb and
            # therefore misses the copular subject entirely.
            album = next(
                (
                    child for child in verb.children
                    if child.dep_ == "attr" and child.lemma_.casefold() == "album"
                ),
                None,
            )
            by_prep = next(
                (
                    child for child in (album.children if album is not None else [])
                    if child.dep_ == "prep" and child.lemma_.casefold() == "by"
                ),
                None,
            )
            artist = next(
                (
                    child for child in (by_prep.children if by_prep is not None else [])
                    if child.dep_ == "pobj"
                ),
                None,
            )
            work_span = doc[verb.sent.start:verb.i]
            if (
                artist is not None
                and 2 <= len(work_span) <= 10
                and _span_has_stable_content(work_span)
                and not any(token.pos_ in {"VERB", "AUX"} for token in work_span)
            ):
                artist_span = _dependency_span(doc, artist)
                output.append({
                    "subject": _endpoint_text_from_span(work_span),
                    "predicate": "recorded_by",
                    "object": _endpoint_text_from_span(artist_span),
                    "evidence": doc.text,
                    "confidence": 0.94,
                    "source": "spacy_album_artist",
                    "features": _dependency_frame_features(
                        work_span,
                        artist_span,
                        verb,
                        0.94,
                        "spacy_album_artist",
                        predicate_surface="album by",
                        predicate_lemma="recorded_by",
                        subject_type="WORK_OF_ART",
                        album_artist_frame=True,
                    ),
                })

            # In compact biographies, a Hall-of-Fame membership year is often
            # expressed parenthetically before the person's finite clause:
            # ``A member of ... Hall of Fame (1988), Mike Ditka was ...``.
            person_token = next(
                (child for child in verb.children if child.dep_ == "nsubj"),
                None,
            )
            if person_token is not None:
                person_span = _dependency_span(doc, person_token)
                person_like = (
                    any(token.ent_type_ == "PERSON" for token in person_span)
                    or sum(token.pos_ == "PROPN" for token in person_span) >= 2
                )
                if person_like:
                    for date_span in verb.sent.ents:
                        if date_span.label_ != "DATE" or date_span.end > person_span.start:
                            continue
                        before_date = doc[verb.sent.start:date_span.start].text
                        after_date = doc[date_span.end:person_span.start].text
                        if not (
                            re.search(
                                r"\bmember\s+of\b[^.;]{0,180}\bHall\s+of\s+Fame\s*\(\s*$",
                                before_date,
                                flags=re.IGNORECASE,
                            )
                            and re.match(r"\s*\)\s*,", after_date)
                        ):
                            continue
                        output.append({
                            "subject": _endpoint_text_from_span(person_span),
                            "predicate": "inducted_in",
                            "object": _endpoint_text_from_span(date_span),
                            "evidence": doc.text,
                            "confidence": 0.93,
                            "source": "spacy_hall_membership_date",
                            "features": _dependency_frame_features(
                                person_span,
                                date_span,
                                verb,
                                0.93,
                                "spacy_hall_membership_date",
                                predicate_surface="member of Hall of Fame",
                                predicate_lemma="inducted_in",
                                subject_type="PERSON",
                                answer_type_hint="DATE_TIME",
                                hall_membership_date=True,
                            ),
                        })
                        break

        # Some names with diacritics are attached as a second ``pobj`` of the
        # role's ``of`` preposition instead of as an appositive. Recover only
        # the tightly punctuated shape ``the head of ORG, PERSON, ...``.
        if lemma in leadership_roles:
            of_prep = next(
                (
                    child for child in verb.children
                    if child.dep_ == "prep" and child.lemma_.casefold() == "of"
                ),
                None,
            )
            prep_objects = sorted(
                (
                    child for child in (of_prep.children if of_prep is not None else [])
                    if child.dep_ == "pobj"
                ),
                key=lambda token: token.i,
            )
            if len(prep_objects) >= 2:
                organization_span = _dependency_span(doc, prep_objects[0])
                for person_token in prep_objects[1:]:
                    person_span = _dependency_span(doc, person_token)
                    bridge = doc[organization_span.end:person_span.start].text
                    person_tokens = [token for token in person_span if not token.is_punct]
                    person_like = (
                        any(token.ent_type_ == "PERSON" for token in person_tokens)
                        or sum(token.pos_ == "PROPN" for token in person_tokens) >= 2
                    )
                    organization_like = (
                        any(token.ent_type_ == "ORG" for token in organization_span)
                        or sum(token.pos_ == "PROPN" for token in organization_span) >= 2
                    )
                    if not (
                        person_span.start > organization_span.end
                        and "," in bridge
                        and person_like
                        and organization_like
                        and len(organization_span) <= 12
                        and _span_has_stable_content(organization_span)
                    ):
                        continue
                    output.append({
                        "subject": _endpoint_text_from_span(organization_span),
                        "predicate": "led_by",
                        "object": _endpoint_text_from_span(person_span),
                        "evidence": doc.text,
                        "confidence": 0.94,
                        "source": "spacy_role_apposition",
                        "features": _dependency_frame_features(
                            organization_span,
                            person_span,
                            verb,
                            0.94,
                            "spacy_role_apposition",
                            predicate_surface=verb.text,
                            predicate_lemma="led_by",
                            subject_type="ORGANIZATION",
                            object_type="PERSON",
                            role_apposition=True,
                            recovered_parallel_pobj=True,
                        ),
                    })
                    break

        if lemma == "place":
            prep = next(
                (
                    child for child in verb.children
                    if child.dep_ == "prep" and child.lemma_.casefold() in SPATIAL_PLACEMENT_PREPOSITIONS
                ),
                None,
            )
            subject_token = _placement_subject_token(verb)
            if prep is not None and subject_token is not None:
                subject_span = _dependency_span(doc, subject_token)
                subject_text = subject_span.text.strip(" .,:;!?\"'")
                if subject_text and _single_pass_key(subject_text) not in SINGLE_PASS_PRONOUNS:
                    object_span = doc[prep.i:prep.i + 1]
                    output.append({
                        "subject": subject_text,
                        "predicate": "placed_at",
                        "object": prep.text,
                        "evidence": doc.text,
                        "confidence": 0.92,
                        "source": "spacy_spatial_placement",
                        "features": _dependency_frame_features(
                            subject_span,
                            object_span,
                            verb,
                            0.92,
                            "spacy_spatial_placement",
                            answer_type_hint="DIRECTION",
                            spatial_relation=True,
                            object_quality=0.94,
                            object_has_nominal=False,
                        ),
                    })

        relation = (
            "founded_by"
            if verb.text.casefold() == "founded"
            else PASSIVE_AGENT_RELATIONS.get(lemma)
        )
        if relation:
            subject_token = _passive_subject_token(verb)
            agent_prep = next(
                (
                    child for child in verb.children
                    if child.dep_ in {"agent", "prep"} and child.lemma_.casefold() == "by"
                ),
                None,
            )
            agent_token = next(
                (child for child in (agent_prep.children if agent_prep is not None else []) if child.dep_ == "pobj"),
                None,
            )
            if subject_token is not None and agent_token is not None:
                subject_span = (
                    _dependency_span(doc, subject_token)
                    if subject_token.dep_ in {"nsubjpass", "csubjpass"}
                    else _local_nominal_span(doc, subject_token)
                )
                object_span = _dependency_span(doc, agent_token)
                subject_text = subject_span.text.strip(" .,:;!?\"'")
                object_text = object_span.text.strip(" .,:;!?\"'")
                if subject_text and object_text:
                    output.append({
                        "subject": subject_text,
                        "predicate": relation,
                        "object": object_text,
                        "evidence": doc.text,
                        "confidence": 0.93,
                        "source": "spacy_passive_agent",
                        "features": _dependency_frame_features(
                            subject_span,
                            object_span,
                            verb,
                            0.93,
                            "spacy_passive_agent",
                        ),
                    })

        nominal_relation = NOMINAL_EVENT_AGENT_RELATIONS.get(lemma)
        if nominal_relation:
            of_prep = next(
                (child for child in verb.children if child.dep_ == "prep" and child.lemma_.casefold() == "of"),
                None,
            )
            by_prep = next(
                (child for child in verb.children if child.dep_ == "prep" and child.lemma_.casefold() == "by"),
                None,
            )
            subject_token = next(
                (child for child in (of_prep.children if of_prep is not None else []) if child.dep_ == "pobj"),
                None,
            )
            agent_token = next(
                (child for child in (by_prep.children if by_prep is not None else []) if child.dep_ == "pobj"),
                None,
            )
            if subject_token is not None and agent_token is not None:
                subject_span = _dependency_span(doc, subject_token)
                object_span = _dependency_span(doc, agent_token)
                subject_text = subject_span.text.strip(" .,:;!?\"'")
                object_text = object_span.text.strip(" .,:;!?\"'")
                if subject_text and object_text:
                    candidate_predicate, assembled_predicate = nominal_relation
                    output.append({
                        "subject": subject_text,
                        "predicate": candidate_predicate,
                        "object": object_text,
                        "evidence": doc.text,
                        "confidence": 0.92,
                        "source": "spacy_event_agent",
                        "features": _dependency_frame_features(
                            subject_span,
                            object_span,
                            verb,
                            0.92,
                            "spacy_event_agent",
                            assembled_predicate=assembled_predicate,
                        ),
                    })

        if verb.dep_ == "appos" and verb.head.lemma_.casefold() in leadership_roles:
            role = verb.head
            of_prep = next(
                (
                    child for child in role.children
                    if child.dep_ == "prep" and child.lemma_.casefold() == "of"
                ),
                None,
            )
            organization = next(
                (
                    child for child in (of_prep.children if of_prep is not None else [])
                    if child.dep_ == "pobj"
                ),
                None,
            )
            if organization is not None:
                subtree = sorted(organization.subtree, key=lambda token: token.i)
                organization_span = doc[subtree[0].i:subtree[-1].i + 1]
                person_span = _dependency_span(doc, verb)
                if (
                    len(organization_span) <= 12
                    and _span_has_stable_content(organization_span)
                    and any(token.pos_ == "PROPN" for token in person_span)
                ):
                    output.append({
                        "subject": _endpoint_text_from_span(organization_span),
                        "predicate": "led_by",
                        "object": _endpoint_text_from_span(person_span),
                        "evidence": doc.text,
                        "confidence": 0.94,
                        "source": "spacy_role_apposition",
                        "features": _dependency_frame_features(
                            organization_span,
                            person_span,
                            role,
                            0.94,
                            "spacy_role_apposition",
                            predicate_surface=role.text,
                            predicate_lemma="led_by",
                            subject_type="ORGANIZATION",
                            object_type="PERSON",
                            role_apposition=True,
                        ),
                    })

        if lemma == "acquire":
            rights_match = re.search(
                r"(?P<work>[A-Z][^.;,]{1,120}?)\s+publishing\s+rights\s+"
                r"(?:were|was)\s+acquired\s+by\s+"
                r"(?P<owner>[A-Z][^,.;]{1,80}?)(?=\s+in\b|[,.]|$)",
                doc.text,
                flags=re.IGNORECASE,
            )
            if rights_match:
                work_span = doc.char_span(
                    rights_match.start("work"),
                    rights_match.end("work"),
                    alignment_mode="expand",
                )
                owner_span = doc.char_span(
                    rights_match.start("owner"),
                    rights_match.end("owner"),
                    alignment_mode="expand",
                )
                if work_span is not None and owner_span is not None:
                    output.append({
                        "subject": _endpoint_text_from_span(work_span),
                        "predicate": "owned_by",
                        "object": _endpoint_text_from_span(owner_span),
                        "evidence": doc.text,
                        "confidence": 0.94,
                        "source": "spacy_title_rights_agent",
                        "features": _dependency_frame_features(
                            work_span,
                            owner_span,
                            verb,
                            0.94,
                            "spacy_title_rights_agent",
                            predicate_surface="publishing rights were acquired by",
                            predicate_lemma="owned_by",
                            subject_type="WORK_OF_ART",
                            object_type="ORGANIZATION",
                            title_rights_agent=True,
                        ),
                    })

        if verb.dep_ != "appos":
            continue
        alias_start = verb.left_edge.i
        alias_end = verb.right_edge.i + 1
        if (
            alias_start <= 0
            or alias_end >= len(doc)
            or doc[alias_start - 1].text != "("
            or doc[alias_end].text != ")"
        ):
            continue
        subject_span = _dependency_span(doc, verb.head)
        object_span = doc[alias_start:alias_end]
        subject_text = subject_span.text.strip(" .,:;!?\"'")
        object_text = object_span.text.strip(" .,:;!?\"'")
        object_tokens = [token for token in object_span if not token.is_punct and not token.is_space]
        if (
            not subject_text
            or not object_text
            or any(token.like_num for token in object_tokens)
            or not any(token.pos_ == "PROPN" for token in object_tokens)
        ):
            continue
        output.append({
            "subject": subject_text,
            "predicate": "alias_of",
            "object": object_text,
            "evidence": doc.text,
            "confidence": 0.91,
            "source": "spacy_parenthetical_alias",
            "features": _dependency_frame_features(
                subject_span,
                object_span,
                verb,
                0.91,
                "spacy_parenthetical_alias",
            ),
        })

    return output


def generate_single_pass_dependency_frames(doc, max_frames_per_sentence=8):
    """Extract grounded frames from one spaCy parse without nested nlp calls."""
    output = []
    noun_chunks = list(doc.noun_chunks)

    for sentence in doc.sents:
        sentence_spans = [(span, "entity") for span in sentence.ents]
        sentence_spans.extend(
            (span, "noun_chunk")
            for span in noun_chunks
            if span.start >= sentence.start and span.end <= sentence.end
        )
        for token in sentence:
            if token.dep_ not in SINGLE_PASS_DIRECT_OBJECT_DEPS | {"pobj", "obl", "npadvmod"}:
                continue
            subtree = sorted(token.subtree, key=lambda item: item.i)
            if subtree and subtree[-1].i + 1 - subtree[0].i <= 20:
                sentence_spans.append((doc[subtree[0].i:subtree[-1].i + 1], "argument"))

        deduped_spans = {}
        for span, kind in sentence_spans:
            key = (span.start, span.end)
            current = deduped_spans.get(key)
            if current is None or (kind == "entity" and current[1] != "entity"):
                deduped_spans[key] = (span, kind)
        sentence_spans = list(deduped_spans.values())

        def containing_span(token, prefer_long=False):
            matches = [span for span, _ in sentence_spans if span.start <= token.i < span.end]
            if not matches:
                return doc[token.i:token.i + 1]
            if prefer_long:
                return max(matches, key=lambda span: span.end - span.start)
            return min(matches, key=lambda span: span.end - span.start)

        def expand_nominal_span(span):
            """Include stable ``of`` complements and artwork/facility suffixes."""
            start, end = span.start, span.end
            root = span.root
            for child in root.children:
                if child.dep_ == "prep" and child.lemma_.casefold() == "of":
                    subtree = sorted(child.subtree, key=lambda item: item.i)
                    if subtree and subtree[-1].i + 1 - start <= 12:
                        end = max(end, subtree[-1].i + 1)
            if end < sentence.end:
                suffix = doc[end]
                if suffix.pos_ in {"NOUN", "PROPN"} and suffix.lemma_.casefold() in {
                    "mural", "painting", "artwork", "album", "book", "novel", "film",
                    "song", "library", "stadium", "building",
                }:
                    end += 1
            return doc[start:end]

        def subject_token_for(verb):
            current = verb
            for _ in range(5):
                subjects = [
                    child for child in current.children
                    if child.dep_ in {"nsubj", "nsubjpass", "csubj"}
                ]
                if subjects:
                    return subjects[0]
                if current.dep_ == "relcl" and current.head.i != current.i:
                    return current.head
                if current.head.i == current.i or current.head.pos_ not in {"VERB", "AUX"}:
                    break
                current = current.head
            return None

        ranked = []
        for span, kind in sentence_spans:
            entity_label = getattr(span, "label_", "")
            if span.root.dep_ in SINGLE_PASS_DIRECT_OBJECT_DEPS:
                expanded = expand_nominal_span(span)
                if expanded.end > span.end:
                    span = expanded
            object_text = span.text.strip(" .,:;!?\"'")
            lexical = [token for token in span if not token.is_stop and not token.is_punct and not token.is_space]
            if not object_text or len(object_text) > 160 or not lexical:
                continue

            current = span.root
            dependency_path = []
            governing_verb = None
            preposition = ""
            while current.head.i != current.i:
                dependency_path.append(current.dep_)
                if current.head.pos_ == "ADP":
                    preposition = current.head.lemma_.casefold()
                if current.head.pos_ in {"VERB", "AUX"}:
                    governing_verb = current.head
                    break
                current = current.head
            if governing_verb is None or any(dep not in SINGLE_PASS_ARGUMENT_DEPS for dep in dependency_path):
                continue

            governing_lemma = governing_verb.lemma_.casefold()
            if governing_lemma in {"design", "create", "write"} and preposition and preposition != "by":
                continue

            if governing_lemma not in {"design", "create", "write", "locate"}:
                object_text = re.split(
                    r"\s+(?:designed|created|written|located)\s+by\b",
                    object_text,
                    maxsplit=1,
                    flags=re.IGNORECASE,
                )[0].strip(" .,:;!?\"'")
                if not object_text:
                    continue

            subject_token = subject_token_for(governing_verb)
            if (
                governing_lemma == "perform"
                and subject_token is not None
                and subject_token.lemma_.casefold() in {"career", "work"}
                and governing_verb.dep_ in {"xcomp", "ccomp", "acl", "relcl"}
                and governing_verb.head.pos_ in {"VERB", "AUX"}
            ):
                parent_subject = next(
                    (
                        child for child in governing_verb.head.children
                        if child.dep_ in {"nsubj", "csubj"}
                    ),
                    None,
                )
                if parent_subject is not None:
                    subject_token = parent_subject
            if subject_token is None:
                prior_nominals = [
                    candidate for candidate, _ in sentence_spans
                    if candidate.end <= governing_verb.i
                    and candidate.end <= span.start
                    and any(token.pos_ in {"NOUN", "PROPN"} for token in candidate)
                ]
                if not prior_nominals:
                    continue
                subject_span = max(prior_nominals, key=lambda candidate: candidate.end)
                subject_token = subject_span.root
            else:
                subject_span = containing_span(subject_token, prefer_long=True)
            if (
                any(child.dep_ == "auxpass" for child in governing_verb.children)
                and "," in subject_span.text
            ):
                recovered_subject = _passive_subject_token(governing_verb)
                if recovered_subject is not None:
                    subject_span = _local_nominal_span(doc, recovered_subject)
                    subject_token = recovered_subject
            subject_span = expand_nominal_span(subject_span)
            subject_text = subject_span.text.strip(" .,:;!?\"'")
            if not subject_text or _single_pass_key(subject_text) in SINGLE_PASS_PRONOUNS:
                prior = [
                    candidate for candidate, _ in sentence_spans
                    if candidate.end <= subject_token.i
                    and _single_pass_key(candidate.text) not in SINGLE_PASS_PRONOUNS
                ]
                if not prior:
                    continue
                subject_span = max(prior, key=lambda candidate: candidate.end)
                subject_text = subject_span.text.strip(" .,:;!?\"'")

            if span.start >= subject_span.start and span.end <= subject_span.end:
                continue
            if _single_pass_key(object_text) in SINGLE_PASS_PRONOUNS:
                continue

            predicate = governing_verb.lemma_.casefold()
            if preposition:
                predicate = f"{predicate} {preposition}"
            elif governing_lemma == "star":
                # Transitive ``WORK stars PERSON`` is the inverse direction of
                # ``PERSON stars in WORK``.
                predicate = "features"
            subject_key = _single_pass_key(subject_text)
            object_key = _single_pass_key(object_text)
            if not subject_key or not object_key or subject_key == object_key:
                continue

            subject_nominal = any(token.pos_ in {"NOUN", "PROPN", "NUM"} for token in subject_span)
            object_nominal = any(token.pos_ in {"NOUN", "PROPN", "NUM", "ADJ"} for token in span)
            entity_label = entity_label or getattr(span, "label_", "")
            direct_bonus = 5.0 if span.root.dep_ in {
                "dobj", "obj", "attr", "oprd", "dative", "acomp", "pobj", "obl", "npadvmod"
            } else 0.0
            answer_entity_bonus = 6.0 if entity_label in {
                "PERSON", "ORG", "GPE", "LOC", "FAC", "EVENT", "WORK_OF_ART",
                "DATE", "TIME", "CARDINAL", "ORDINAL", "MONEY", "PERCENT", "QUANTITY",
            } else (3.0 if kind == "entity" else 0.0)
            priority = direct_bonus + answer_entity_bonus + min(4.0, len(lexical)) - 0.5 * len(dependency_path)
            answer_type_hint = {
                "DATE": "DATE_TIME", "TIME": "DATE_TIME", "CARDINAL": "NUMBER",
                "ORDINAL": "NUMBER", "MONEY": "NUMBER", "PERCENT": "PERCENT",
                "QUANTITY": "NUMBER",
            }.get(entity_label, "")
            features = {
                "single_pass_dependency": True,
                "preserve_subject_span": True,
                "preserve_object_span": True,
                "predicate_surface": governing_verb.text,
                "predicate_lemma": predicate,
                "predicate_grounded": True,
                "subject_span": [subject_span.start_char - sentence.start_char, subject_span.end_char - sentence.start_char],
                "object_span": [span.start_char - sentence.start_char, span.end_char - sentence.start_char],
                "span_grounding": 1.0,
                "subject_quality": 0.90 if subject_nominal else 0.65,
                "object_quality": 0.90 if object_nominal else 0.65,
                "subject_has_nominal": subject_nominal,
                "object_has_nominal": object_nominal,
                "subject_clause_like": False,
                "object_clause_like": span.root.dep_ in {"ccomp", "xcomp"},
                "subject_canonical": subject_key,
                "object_canonical": object_key,
                "argument_completeness": 0.90,
                "argument_specificity": 0.75 if kind == "entity" else 0.60,
                "relation_grounding": {
                    "method": "spacy_single_pass",
                    "verb_index": int(governing_verb.i - sentence.start),
                    "confidence": 0.84,
                },
                "relation_grounding_score": 0.84,
                "negated": any(child.dep_ == "neg" for child in governing_verb.children),
                "modal": any(child.tag_ == "MD" for child in governing_verb.children),
            }
            if predicate == "features":
                features["subject_type"] = "WORK_OF_ART"
                if entity_label == "PERSON":
                    features["object_type"] = "PERSON"
            if answer_type_hint:
                features["answer_type_hint"] = answer_type_hint
            ranked.append((priority, {
                "subject": subject_text,
                "predicate": predicate,
                "object": object_text,
                "evidence": sentence.text,
                "confidence": 0.84,
                "source": "spacy_single_pass",
                "features": features,
            }))

        seen = set()
        kept = 0
        for _, frame in sorted(ranked, key=lambda item: item[0], reverse=True):
            key = (
                _single_pass_key(frame["subject"]),
                _single_pass_key(frame["predicate"]),
                _single_pass_key(frame["object"]),
            )
            if key in seen:
                continue
            seen.add(key)
            output.append(frame)
            kept += 1
            if kept >= max_frames_per_sentence:
                break
    return output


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

    # spaCy can split multi-part names such as ``Muawiya ibn Abi Sufyan`` into
    # separate PERSON entities. Recover only compact all-PROPN names whose
    # non-entity tokens are recognised name particles; broad CONCEPT bypasses
    # would let long extraction artifacts through node validation.
    phrase_tokens = [
        token
        for token in phrase_doc
        if not token.is_space and not token.is_punct
    ]
    span_start, span_end = _phrase_span(sentence, text)
    overlapping_entities = [
        ent
        for ent in sentence_doc.ents
        if span_start is not None
        and span_end is not None
        and ent.start_char < span_end
        and ent.end_char > span_start
    ]
    person_tokens = {
        token.text.casefold()
        for ent in overlapping_entities
        if ent.label_ == "PERSON"
        for token in ent
        if token.is_alpha
    }
    incompatible_labels = {"ORG", "GPE", "LOC", "FAC", "WORK_OF_ART"}
    name_particles = {"ibn", "bin", "bint", "al", "el", "da", "de", "del", "di", "du", "la", "le", "van", "von"}
    if (
        2 <= len(phrase_tokens) <= 5
        and all(token.pos_ == "PROPN" for token in phrase_tokens)
        and person_tokens
        and not any(ent.label_ in incompatible_labels for ent in overlapping_entities)
        and all(token.text.casefold() in person_tokens | name_particles for token in phrase_tokens)
    ):
        return gb.normalize_spacy_entity_label(text, "PERSON", sentence)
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
    triple_sources = {
        source
        for source in str(triple.get("source", "")).split("+")
        if source
    }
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
            "answer_type_hint": str(triple.get("answer_type_hint", "")),
            "keybert_support": bool(keybert_score > 0.0),
            "preserve_endpoint_span": bool(triple_sources & PRECISE_ENDPOINT_SPAN_SOURCES),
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


def generate_triple_candidates(segments, context_title=""):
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
        "single_pass_frames": 0,
        "single_pass_errors": 0,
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

    def clean_context_title(text):
        text = gb.normalize_space(str(text or "").replace("_", " "))
        text = gb.re.sub(r"\s*\([^)]*\)", "", text)
        return clean_phrase(text)

    contextual_subjects = {"album": "", "context": clean_context_title(context_title)}

    def contextual_subject(subject_text):
        key = gb.normalize_space(subject_text).casefold()
        if key in {"which", "it"} and contextual_subjects.get("album"):
            return contextual_subjects["album"]
        return subject_text

    def add_light_candidate(subject_text, predicate_text, object_text, source, sentence, confidence=0.78, extra_features=None):
        extra_features = dict(extra_features or {})
        subject_text = contextual_subject(subject_text)
        original_subject = clean_phrase(subject_text)
        preserve_subject_span = bool(extra_features.get("preserve_subject_span"))
        preserve_object_span = bool(extra_features.get("preserve_object_span"))
        original_object = gb.normalize_space(object_text).strip(" .,:;!?") if preserve_object_span else clean_phrase(object_text)
        subject_text = original_subject if preserve_subject_span else best_argument_span(original_subject, sentence, role="subject")
        if predicate_text == "publication_frequency" or preserve_object_span:
            object_text = original_object
        else:
            object_text = best_argument_span(original_object, sentence, role="object")
        if not subject_text or not object_text:
            return
        features = light_features(subject_text, predicate_text, object_text, sentence, confidence)
        if extra_features:
            features.update(extra_features)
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
        update_surface_context(text, contextual_subjects)

        try:
            print(
                f"Triple extraction: single-pass parse start sentence {stats['sentences']}/{len(segments)}",
                flush=True,
            )
            sentence_doc = gb.nlp(text)
            single_pass_frames = generate_single_pass_dependency_frames(
                sentence_doc,
                max_frames_per_sentence=12,
            )
            targeted_frames = generate_targeted_dependency_frames(sentence_doc)
            structural_modifier_frames = generate_structural_modifier_frames(sentence_doc)
            for frame in single_pass_frames + targeted_frames + structural_modifier_frames:
                add_candidate(
                    frame["subject"],
                    frame["predicate"],
                    frame["object"],
                    frame["source"],
                    frame["evidence"],
                    frame["confidence"],
                    frame["features"],
                )
            stats["single_pass_frames"] += len(single_pass_frames) + len(targeted_frames) + len(structural_modifier_frames)
            print(
                f"Triple extraction: single-pass parse done sentence {stats['sentences']}/{len(segments)}; "
                f"frames={len(single_pass_frames) + len(targeted_frames) + len(structural_modifier_frames)}",
                flush=True,
            )
        except Exception as error:
            stats["single_pass_errors"] += 1
            print(
                f"Triple extraction: single-pass parse failed sentence {stats['sentences']}/{len(segments)}: {error}",
                flush=True,
            )

        if rebel_openie is not None:
            add_rebel_candidates(text, rebel_openie, stats["sentences"], len(segments))
        elif gb.USE_TRANSFORMER_OPENIE and stats.get("rebel_error") == "cpu_inference_skipped":
            stats["rebel_skipped_cpu"] += 1

        # The legacy dependency extractor repeatedly invokes spaCy from nested
        # validation helpers and is a known hang point after REBEL inference.
        print(
            f"Triple extraction: lightweight surface rules start sentence {stats['sentences']}/{len(segments)}",
            flush=True,
        )

        try:
            for emission in iter_surface_emissions(text, contextual_subjects):
                objects = (
                    split_objects(emission["object"], emission["predicate"])
                    if emission.get("split")
                    else [emission["object"]]
                )
                for object_text in objects:
                    add_light_candidate(
                        emission["subject"],
                        emission["predicate"],
                        object_text,
                        emission["source"],
                        sentence,
                        emission["confidence"],
                        extra_features=emission.get("features"),
                    )
        except Exception as error:
            stats["surface_rule_errors"] += 1
            print(
                f"Triple extraction: surface rule failed sentence {stats['sentences']}/{len(segments)}: {error}",
                flush=True,
            )
        candidates.extend(sentence_candidates)
        print(
            f"Triple extraction: lightweight surface rules done sentence {stats['sentences']}/{len(segments)}; "
            f"raw_candidates={len(sentence_candidates)}",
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
            "organization", "institution", "mural", "painting", "artwork", "sculpture",
            "song", "album", "novel", "book", "film", "movie", "library", "stadium",
            "building",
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

    def descriptor_alias_key(text):
        text = gb.normalize_space(text)
        text = gb.re.sub(r"(?i)^\s*(?:the|a|an)\s+", "", text)
        text = gb.re.sub(r"(?i)^\s*\d+(?:\s*[- ]\s*)story\s+", "", text)
        text = gb.re.sub(r"(?i)^\s*(?:artist|architect|author|designer|creator)\s+", "", text)
        return gb.compact_match_key(text)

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
            descriptor_left = descriptor_alias_key(left.get("name", ""))
            descriptor_right = descriptor_alias_key(right.get("name", ""))

            sources = []
            if left_name.casefold() == right_name.casefold():
                sources.append(("exact_surface", 1.0))
            if left_can and left_can == right_can:
                sources.append(("exact_canonical", 1.0))
            if alias_left and alias_left == alias_right and compact_left != compact_right:
                sources.append(("article_or_possessive_alias", 0.96))
            if type_suffix_alias(left_name, right_name):
                sources.append(("type_suffix_alias", 0.92))
            if descriptor_left and descriptor_left == descriptor_right and compact_left != compact_right:
                sources.append(("numeric_descriptor_alias", 0.95))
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
