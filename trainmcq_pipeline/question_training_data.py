"""Build, validate, and export masked question-generation training data."""

from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
import random
import re
import unicodedata

from .difficulty_labeling import label_alignment_difficulty
from .qa_graph_alignment import (
    align_qas_to_graph_result,
    graph_coverage_metrics,
    make_converged_graph_payload,
    make_oracle_graph_payload,
    question_derived_relations_allowed,
    relation_provenance_for,
    stable_id,
)
from .question_plan import (
    build_question_plan,
    generator_input_contains_answer,
    generator_input_from_plan,
    serialize_generator_prompt,
)


ANSWER_MARKER = "[ANSWER]"
ALLOWED_RELATION_QUALITIES = {"exact", "semantic", "generic_fallback", "manual_required"}
GENERIC_ORACLE_RELATIONS = {"attribute", "participant", "count", "date", "location"}
SFT_EXPORT_POLICIES = {"strict", "oracle_assisted"}
LOW_OVERLAP_ALLOWED_RELATIONS = {"alias_of", "death_cause"}
MIN_SEMANTIC_RELATION_SPECIFICITY_FOR_SFT = 0.50
MIN_ORACLE_QUESTION_EVIDENCE_OVERLAP_FOR_SFT = 0.05
MIN_CONVERGED_QUESTION_EVIDENCE_OVERLAP_FOR_SFT = 0.08
MIN_STRICT_QUESTION_EVIDENCE_OVERLAP_FOR_SFT = 0.20
STRICT_SFT_GRAPH_ORIGINS = {"raw_extractor_graph", "qa_converged_subgraph"}
ORACLE_ASSISTED_SFT_GRAPH_ORIGINS = {"raw_extractor_graph", "qa_converged_subgraph", "qa_supervised_oracle"}
UNRESOLVED_ANSWER_TYPES = {"", "UNKNOWN", "CONCEPT"}
UNSUPPORTED_SFT_ANSWER_TYPES = {"SPATIAL_RELATION"}
ALLOWED_DIFFICULTIES = {"EASY", "MEDIUM", "HARD"}
ALLOWED_QUESTION_TYPES = {
    "BINARY_CHOICE",
    "COMPARATIVE",
    "HOW_LONG",
    "HOW_MANY",
    "HOW_MUCH",
    "HOW_METHOD",
    "HOW_OFTEN",
    "HOW_ORGANIZED",
    "TO_WHOM",
    "WHAT_DEFINITION",
    "WHAT_EFFECT",
    "WHAT_OBJECT",
    "WHAT_PURPOSE",
    "WHEN",
    "WHERE",
    "WHICH_OBJECT",
    "WHICH_LOCATION",
    "WHICH_ORGANIZATION",
    "WHICH_PERSON",
    "WHICH_STRUCTURE",
    "WHICH_WORK_OF_ART",
    "WHO",
    "WHY_CAUSE",
    "WHY_PURPOSE",
}
GENERIC_ANCHORS = {
    "the company",
    "the organization",
    "the group",
    "the album",
    "the band",
    "this tour",
    "the latter",
    "it",
    "they",
}
GENERIC_ANCHOR_WORDS = {
    "distinguishes",
    "reason",
    "reasons",
    "work",
}
QUESTION_FOCUS_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "by", "did", "do", "does", "for",
    "from", "had", "has", "have", "how", "if", "in", "into", "is", "of",
    "on", "or", "the", "this", "these", "to", "was", "were", "what", "when",
    "where", "which", "who", "why", "with",
}
QUESTION_FOCUS_CONNECTORS = {
    "and", "de", "del", "der", "di", "la", "le", "of", "the", "van", "von",
}
CLAUSE_LIKE_ANCHOR_PATTERN = re.compile(
    r"\b(?:created|distinguishes|meant|placed|split|superior\s+to|the\s+latter|see\s+above)\b",
    flags=re.IGNORECASE,
)
UNSAFE_MASK_ALIASES = {
    "a", "an", "the", "of", "to", "in", "on", "for", "and", "or", "with",
    "c", "f", "m", "a", "b", "x", "y", "kg", "g", "cm", "mm", "km",
    "city", "country", "form", "group", "match", "object", "person", "place",
    "reason", "reasons", "system", "thing", "value", "work",
    "the city", "the country", "the form", "the group", "the match",
    "the object", "the person", "the place", "the reason", "the reasons",
    "the system", "the value", "the work",
}
REVIEW_COLUMNS = [
    "context_id",
    "question_id",
    "source",
    "hotpotqa_level",
    "hotpotqa_type",
    "sampling_difficulty",
    "question",
    "answer",
    "answer_start",
    "raw_status",
    "final_status",
    "oracle_repaired",
    "answer_node",
    "anchor_node",
    "target_relation",
    "relation_quality",
    "supporting_edge_count",
    "supporting_subgraph_strategy",
    "supporting_path",
    "answer_type",
    "question_type",
    "difficulty",
    "masked_evidence",
    "masked_subgraph",
    "masking_valid",
    "eligible_for_sft",
    "skip_category",
    "warning_reasons",
    "sft_exclusion_reasons",
    "manual_review",
    "review_note",
]


def _normalize_text(value):
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _normalize_unicode_text(value):
    """Canonicalize Unicode without guessing a legacy source encoding."""
    return unicodedata.normalize("NFC", str(value if value is not None else ""))


def _normalize_export_value(value):
    """Return a JSON-compatible value with canonical Unicode text."""
    if isinstance(value, str):
        return _normalize_unicode_text(value)
    if isinstance(value, list):
        return [_normalize_export_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_normalize_export_value(item) for item in value)
    if isinstance(value, dict):
        return {key: _normalize_export_value(item) for key, item in value.items()}
    return value


def _canonical_text(value):
    return _normalize_text(value).casefold()


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _unique_reasons(values):
    return list(dict.fromkeys(str(value) for value in values if str(value)))


def normalize_sft_export_policy(value):
    policy = _normalize_text(value or "strict").casefold().replace("-", "_")
    if policy not in SFT_EXPORT_POLICIES:
        raise ValueError(
            f"Unsupported SFT export policy {value!r}; expected one of {sorted(SFT_EXPORT_POLICIES)}."
        )
    return policy


def _canonical_tokens(value):
    return re.findall(r"[^\W_]+", _canonical_text(value), flags=re.UNICODE)


def _question_evidence_overlap(alignment):
    features = alignment.get("difficulty_features", {}) or {}
    if "question_evidence_token_overlap" not in features:
        return None
    try:
        return float(features.get("question_evidence_token_overlap"))
    except (TypeError, ValueError):
        return None


def _clean_focus_token(value):
    value = _normalize_text(value).strip(" \t\r\n,;:?!()[]{}\"'`")
    value = re.sub(r"(?:'s|\u2019s)$", "", value, flags=re.IGNORECASE)
    return value


def _is_question_focus_token(token):
    token = _clean_focus_token(token)
    if not token:
        return False
    key = _canonical_text(token).strip(".")
    if key in QUESTION_FOCUS_STOPWORDS:
        return False
    alnum = "".join(char for char in token if char.isalnum())
    if len(alnum) < 3 and not token.isupper():
        return False
    letters = [char for char in token if char.isalpha()]
    if len(letters) >= 2 and all(char.isupper() for char in letters):
        return True
    if any(char.isdigit() for char in token) and len(alnum) >= 4:
        return True
    return bool(token[0].isupper() and any(char.islower() for char in token[1:]))


def _question_focus_spans(question):
    tokens = [
        _clean_focus_token(match.group(0))
        for match in re.finditer(r"[^\W_][^\s,;:?!()\[\]{}<>/\\|]*", str(question or ""), flags=re.UNICODE)
    ]
    spans = []
    current = []

    def flush():
        nonlocal current
        while current and _canonical_text(current[0]).strip(".") in QUESTION_FOCUS_CONNECTORS:
            current = current[1:]
        while current and _canonical_text(current[-1]).strip(".") in QUESTION_FOCUS_CONNECTORS:
            current = current[:-1]
        if current:
            span = _normalize_text(" ".join(current))
            if span and _canonical_text(span) not in QUESTION_FOCUS_STOPWORDS:
                spans.append(span)
        current = []

    for token in tokens:
        key = _canonical_text(token).strip(".")
        if _is_question_focus_token(token):
            current.append(token)
        elif current and key in QUESTION_FOCUS_CONNECTORS:
            current.append(token)
        else:
            flush()
    flush()
    return list(dict.fromkeys(spans))


def _support_text_for_question(alignment, generator_input=None):
    generator_input = generator_input or {}
    support_parts = [
        alignment.get("anchor_text", ""),
        alignment.get("target_relation", ""),
        alignment.get("evidence_sentence", ""),
    ]
    support_parts.extend(_as_list(alignment.get("supporting_evidence_sentences")))
    support_parts.extend(_as_list(alignment.get("masked_evidence")))
    support_parts.extend(_as_list(alignment.get("masked_subgraph")))
    support_parts.extend(_as_list(generator_input.get("masked_evidence")))
    support_parts.extend(_as_list(generator_input.get("masked_subgraph")))
    support_parts.append(generator_input.get("anchor", ""))
    for path in _as_list(alignment.get("supporting_path")):
        if isinstance(path, (list, tuple)):
            support_parts.extend(str(item) for item in path)
    return _normalize_text(" ".join(str(part) for part in support_parts if part))


def _support_contains_focus_span(support_text, span):
    support_key = _canonical_text(support_text)
    span_key = _canonical_text(span)
    if not span_key:
        return True
    if span_key in support_key:
        return True
    support_tokens = set(_canonical_tokens(support_text))
    span_tokens = [
        token
        for token in _canonical_tokens(span)
        if token not in QUESTION_FOCUS_CONNECTORS and token not in QUESTION_FOCUS_STOPWORDS
    ]
    if not span_tokens:
        return True
    return all(token in support_tokens for token in span_tokens)


def missing_question_focus_spans(alignment, generator_input=None):
    question = alignment.get("target_question", alignment.get("question", ""))
    answer = alignment.get("answer", "")
    answer_tokens = set(_canonical_tokens(answer))
    support_text = _support_text_for_question(alignment, generator_input=generator_input)
    missing = []
    for span in _question_focus_spans(question):
        span_tokens = set(_canonical_tokens(span))
        if span_tokens and span_tokens <= answer_tokens:
            continue
        if not _support_contains_focus_span(support_text, span):
            missing.append(span)
    return missing


def _rate(numerator, denominator):
    return round(numerator / denominator, 4) if denominator else 0.0


def _json_cell(value):
    return json.dumps(value if value is not None else [], ensure_ascii=False, separators=(",", ":"))


def _contains_phrase(text, phrase):
    text = str(text or "")
    phrase = _normalize_text(phrase)
    if not text or not phrase:
        return False
    return bool(re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text, flags=re.IGNORECASE))


def is_safe_mask_alias(alias):
    alias = _normalize_text(_normalize_unicode_text(alias))
    if len(alias) < 3 or not any(char.isalnum() for char in alias):
        return False
    if ANSWER_MARKER in alias or "\ufffd" in alias:
        return False
    if any(unicodedata.category(char) == "Cc" and not char.isspace() for char in alias):
        return False
    if alias.casefold() in UNSAFE_MASK_ALIASES:
        return False
    if len(alias.split()) == 1 and alias.casefold() in UNSAFE_MASK_ALIASES:
        return False
    return True


def _has_balanced_alias_delimiters(value):
    pairs = {"(": ")", "[": "]", "{": "}"}
    stack = []
    for char in value:
        if char in pairs:
            stack.append(pairs[char])
        elif char in pairs.values():
            if not stack or char != stack.pop():
                return False
    return not stack and value.count('"') % 2 == 0 and value.count("\u201c") == value.count("\u201d")


def _trim_alias_punctuation(value):
    return _normalize_text(value).strip(".,;:!?")


def _allowed_alias_expansion(alias, answer):
    """Allow only harmless article and parenthetical answer surface variants."""
    alias = _trim_alias_punctuation(alias)
    answer = _trim_alias_punctuation(answer)
    alias_without_article = re.sub(r"^(?:a|an|the)\s+", "", alias, flags=re.IGNORECASE)
    answer_without_article = re.sub(r"^(?:a|an|the)\s+", "", answer, flags=re.IGNORECASE)
    if _canonical_text(alias_without_article) == _canonical_text(answer_without_article):
        return True
    if _canonical_text(alias).startswith(_canonical_text(answer)):
        suffix = alias[len(answer):].strip()
        return bool(re.fullmatch(r"\([^()]{2,}\)", suffix))
    return False


def _filter_mask_aliases(aliases, answer):
    """Keep only complete, well-formed aliases that cannot partially mask an answer."""
    accepted = []
    rejected = []
    answer = _trim_alias_punctuation(_normalize_unicode_text(answer))
    seen = set()
    for raw_alias in _as_list(aliases):
        alias = _trim_alias_punctuation(_normalize_unicode_text(raw_alias))
        if not alias:
            continue
        key = _canonical_text(alias)
        if key in seen:
            rejected.append({"alias": alias, "reason": "duplicate_alias"})
            continue
        seen.add(key)
        if not is_safe_mask_alias(alias):
            reason = "unsafe_alias"
        elif not _has_balanced_alias_delimiters(alias):
            reason = "malformed_alias"
        elif _canonical_text(alias) == _canonical_text(answer):
            reason = "duplicate_answer_alias"
        elif _contains_phrase(answer, alias):
            reason = "partial_answer_alias"
        elif _contains_phrase(alias, answer) and not _allowed_alias_expansion(alias, answer):
            reason = "expanded_answer_alias"
        else:
            accepted.append(alias)
            continue
        rejected.append({"alias": alias, "reason": reason})
    return accepted, rejected


def _rebase_unicode_evidence_span(original, alignment):
    """Keep an explicit local answer span valid after Unicode normalization."""
    original_evidence = str(original.get("evidence_sentence") or "")
    normalized_evidence = str(alignment.get("evidence_sentence") or "")
    original_answer = str(original.get("answer") or "")
    start = original.get("evidence_answer_start")
    end = original.get("evidence_answer_end")
    try:
        start = int(start)
        end = int(end) if end is not None else start + len(original_answer)
    except (TypeError, ValueError):
        return
    if start < 0 or end <= start or end > len(original_evidence):
        return
    original_span = original_evidence[start:end]
    if _canonical_text(original_span) != _canonical_text(original_answer):
        return
    rebased_start = len(_normalize_unicode_text(original_evidence[:start]))
    rebased_end = rebased_start + len(_normalize_unicode_text(original_span))
    if normalized_evidence[rebased_start:rebased_end] != _normalize_unicode_text(original_span):
        return
    alignment["evidence_answer_start"] = rebased_start
    alignment["evidence_answer_end"] = rebased_end
    span = alignment.get("evidence_answer_span")
    if isinstance(span, dict):
        span["local_answer_start"] = rebased_start
        span["local_answer_end"] = rebased_end


def _prepare_alignment_for_export(alignment):
    """Normalize text and strip aliases that are unsafe before masking begins."""
    original = dict(alignment)
    item = _normalize_export_value(original)
    unicode_normalized = item != original
    _rebase_unicode_evidence_span(original, item)
    aliases, rejected_aliases = _filter_mask_aliases(item.get("answer_aliases"), item.get("answer"))
    item["answer_aliases"] = aliases
    item["rejected_mask_aliases"] = rejected_aliases
    item["unicode_normalized"] = unicode_normalized
    return item


def _number_word(value):
    return {
        "2": "two",
        "3": "three",
        "4": "four",
        "5": "five",
        "6": "six",
        "7": "seven",
        "8": "eight",
        "9": "nine",
        "10": "ten",
    }.get(str(value), str(value))


def _normalize_target_question(alignment, plan_dict):
    """Apply only deterministic grammar repairs that preserve the gold target."""
    source = _normalize_text(
        _normalize_unicode_text(alignment.get("target_question", alignment.get("question", "")))
    )
    question = source
    reasons = []
    answer_type = _normalize_text(plan_dict.get("answer_type", alignment.get("answer_type", ""))).upper()
    direction = _canonical_text(alignment.get("relation_direction", "")).replace(" ", "_")

    if (
        answer_type == "ACADEMIC_FIELD"
        and direction == "answer_is_subject"
        and re.match(r"^what\s+are\s+superior\s+to\b", question, flags=re.IGNORECASE)
    ):
        question = re.sub(r"^what\s+are\b", "What is", question, count=1, flags=re.IGNORECASE)
        reasons.append("singular_subject_agreement")

    group_match = re.fullmatch(
        r"what\s+(?P<count>\d+)\s+groups\s+were\s+(?P<subject>.+?)\s+(?:broken|divided)\s+into\?",
        question,
        flags=re.IGNORECASE,
    )
    if answer_type == "GROUP" and group_match:
        subject = group_match.group("subject").strip()
        question = (
            f"Into which {_number_word(group_match.group('count'))} groups were {subject} divided?"
        )
        reasons.append("group_partition_wording")

    alignment["target_question"] = question
    alignment["target_question_normalizations"] = reasons
    if reasons:
        alignment["source_target_question"] = source
    return question


def infer_relation_quality(alignment):
    for key in ("relation_quality", "repair_quality"):
        value = _canonical_text(alignment.get(key, "")).replace(" ", "_")
        if value in ALLOWED_RELATION_QUALITIES:
            return value
    relation = _canonical_text(alignment.get("target_relation", "")).replace(" ", "_")
    if not relation:
        return "manual_required"
    if alignment.get("oracle_repaired"):
        if relation in GENERIC_ORACLE_RELATIONS:
            return "generic_fallback"
        return "semantic"
    return "exact"


def is_specific_anchor(alignment):
    for key in ("anchor_is_specific", "anchor_specific"):
        if key in alignment and alignment.get(key) is not None:
            return bool(alignment.get(key))
    raw_anchor = _normalize_text(alignment.get("anchor_text", ""))
    anchor = raw_anchor.casefold()
    answer = _canonical_text(alignment.get("answer", ""))
    if not anchor or not alignment.get("anchor_node_id"):
        return False
    if anchor in GENERIC_ANCHORS or anchor == answer:
        return False
    words = re.findall(r"[^\W_]+", raw_anchor, flags=re.UNICODE)
    if len(words) == 1 and anchor in GENERIC_ANCHOR_WORDS:
        return False
    if len(words) > 12 or CLAUSE_LIKE_ANCHOR_PATTERN.search(raw_anchor):
        return False
    if re.match(
        r"^(?:a|an|any|some)\s+(?:shorter\s+form|year|girl|reason|work|thing|way|kind|context)\b",
        anchor,
    ):
        return False
    if re.match(r"^(?:less|more)\s+than\b|^tens?\s+of\b", anchor):
        return False
    return not bool(re.fullmatch(r"(?:it|they|he|she|this|that|these|those)", anchor))


def gold_question_contains_answer(alignment):
    if alignment.get("gold_question_contains_answer") is not None:
        return bool(alignment.get("gold_question_contains_answer"))
    question = alignment.get("target_question", alignment.get("question", ""))
    variants = [alignment.get("answer", "")]
    variants.extend(alias for alias in _as_list(alignment.get("answer_aliases")) if is_safe_mask_alias(alias))
    if any(_contains_phrase(question, variant) for variant in variants if _normalize_text(variant)):
        return True

    # Choice questions reveal a target even when the gold answer is a longer
    # sentence (for example, "steady or fluctuating" -> "... fluctuating heavily").
    answer = _normalize_text(alignment.get("answer", ""))
    for match in re.finditer(r"\b([\w'-]{3,})\s+or\s+([\w'-]{3,})\b", str(question or ""), flags=re.IGNORECASE):
        if any(_contains_phrase(answer, choice) for choice in match.groups()):
            return True
    return False


def semantic_relation_confidence_ok(alignment, confidence):
    """Accept semantic relations only when the surrounding alignment evidence is strong."""
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        return False
    if confidence >= 0.80:
        return True
    if alignment.get("ambiguous_supporting_path"):
        return False
    if not alignment.get("evidence_contains_answer_span", False):
        return False
    if not _as_list(alignment.get("supporting_edge_ids")) or not _as_list(alignment.get("supporting_path")):
        return False
    if not is_specific_anchor(alignment):
        return False
    try:
        alignment_score = float(alignment.get("alignment_score", 0.0))
        relation_specificity = float(alignment.get("relation_specificity_score", 0.0))
    except (TypeError, ValueError):
        return False
    components = alignment.get("path_score_components", {}) or {}
    try:
        evidence_grounding = float(components.get("evidence_grounding", 0.0))
        answer_alignment = float(components.get("answer_alignment", 0.0))
        relation_question_overlap = float(components.get("relation_question_overlap", 0.0))
        entity_specificity = float(components.get("entity_specificity", 0.0))
        generic_anchor_penalty = float(components.get("generic_anchor_penalty", 0.0))
        if (
            alignment.get("graph_origin") == "qa_converged_subgraph"
            and confidence >= 0.58
            and answer_alignment >= 0.95
            and evidence_grounding >= 0.70
            and entity_specificity >= 0.52
            and generic_anchor_penalty <= 0
        ):
            relation_specificity = float(alignment.get("relation_specificity_score", 0.0))
            alignment_score = float(alignment.get("alignment_score", 0.0))
            if relation_specificity >= 0.45 and alignment_score >= 0.85:
                return True
        if evidence_grounding < 0.95:
            return False
        if answer_alignment < 0.80:
            return False
    except (TypeError, ValueError):
        return False
    if relation_specificity < 0.45 or alignment_score < 0.60 or generic_anchor_penalty > 0:
        return False

    relation = _canonical_text(alignment.get("target_relation", "")).replace(" ", "_")
    if confidence >= 0.70:
        return True
    if (
        confidence >= 0.63
        and relation in {"instance_of", "classified_as"}
        and relation_specificity >= 0.60
        and alignment_score >= 0.75
        and entity_specificity >= 0.80
    ):
        return True
    if confidence >= 0.68 and relation_question_overlap >= 0.90 and alignment_score >= 0.70:
        return True
    if (
        confidence >= 0.62
        and relation in {"classified_as"}
        and answer_alignment >= 0.95
        and alignment_score >= 0.62
    ):
        return True
    return False


def semantic_relation_quality_gate_reasons(alignment):
    """Reject semantic rows that are aligned but too weak/noisy for SFT."""
    if infer_relation_quality(alignment) != "semantic":
        return []
    reasons = []
    try:
        relation_specificity = float(alignment.get("relation_specificity_score", 0.0))
    except (TypeError, ValueError):
        relation_specificity = 0.0
    if relation_specificity < MIN_SEMANTIC_RELATION_SPECIFICITY_FOR_SFT:
        reasons.append("low_relation_specificity")

    features = alignment.get("difficulty_features", {}) or {}
    try:
        overlap = float(features.get("question_evidence_token_overlap", 1.0))
    except (TypeError, ValueError):
        overlap = 1.0
    relation = _canonical_text(alignment.get("target_relation", "")).replace(" ", "_")
    if relation not in LOW_OVERLAP_ALLOWED_RELATIONS:
        graph_origin = _normalize_text(alignment.get("graph_origin", ""))
        if (
            graph_origin == "qa_converged_subgraph"
            and overlap < MIN_CONVERGED_QUESTION_EVIDENCE_OVERLAP_FOR_SFT
        ):
            reasons.append("low_question_evidence_overlap")
        elif (
            graph_origin == "qa_supervised_oracle"
            and overlap < MIN_ORACLE_QUESTION_EVIDENCE_OVERLAP_FOR_SFT
        ):
            reasons.append("low_question_evidence_overlap")
    return _unique_reasons(reasons)


def strict_sft_gate_reasons(alignment, generator_input=None, export_policy="strict"):
    """Keep production SFT rows tied to the requested graph-support policy."""
    export_policy = normalize_sft_export_policy(export_policy)
    reasons = []
    raw_status = _canonical_text(alignment.get("raw_status", alignment.get("status", ""))).replace(" ", "_")

    graph_origin = _normalize_text(alignment.get("graph_origin", ""))
    pre_convergence_origin = _normalize_text(alignment.get("pre_convergence_graph_origin", ""))
    if export_policy == "strict":
        if raw_status and raw_status != "aligned":
            reasons.append("raw_alignment_not_clean")
        if (
            bool(alignment.get("oracle_repaired"))
            or graph_origin == "qa_supervised_oracle"
            or pre_convergence_origin == "qa_supervised_oracle"
        ):
            reasons.append("oracle_repaired_graph")
        if graph_origin and graph_origin not in STRICT_SFT_GRAPH_ORIGINS:
            reasons.append("unsupported_graph_origin")
    elif graph_origin and graph_origin not in ORACLE_ASSISTED_SFT_GRAPH_ORIGINS:
        reasons.append("unsupported_graph_origin")

    overlap = _question_evidence_overlap(alignment)
    min_overlap = (
        MIN_STRICT_QUESTION_EVIDENCE_OVERLAP_FOR_SFT
        if export_policy == "strict"
        else MIN_ORACLE_QUESTION_EVIDENCE_OVERLAP_FOR_SFT
    )
    relation = _canonical_text(alignment.get("target_relation", "")).replace(" ", "_")
    if (
        overlap is not None
        and overlap < min_overlap
        and relation not in LOW_OVERLAP_ALLOWED_RELATIONS
    ):
        reasons.append("low_question_evidence_overlap")

    if export_policy == "strict":
        missing_focus = missing_question_focus_spans(alignment, generator_input=generator_input)
        if missing_focus:
            reasons.append("question_focus_missing_from_support")
    return _unique_reasons(reasons)


def _accepts_resolved_concept_answer(alignment, relation_quality):
    if relation_quality not in {"exact", "semantic"}:
        return False
    if alignment.get("graph_origin") not in {"qa_converged_subgraph", "qa_supervised_oracle", "raw_extractor_graph"}:
        return False
    answer = _normalize_text(alignment.get("answer", ""))
    if len(answer) < 3 or not any(char.isalnum() for char in answer):
        return False
    if _normalize_text(alignment.get("target_relation", "")).casefold() in GENERIC_ORACLE_RELATIONS:
        return False
    return True


def requested_training_difficulty(alignment, graph_difficulty):
    """Pick the difficulty label the generator is conditioned on.

    The graph-derived label wins by default.  Preferring the dataset sampling
    heuristic produced labels uncorrelated with the supporting subgraph -- HARD
    rows were 81.8% single-hop while EASY rows were 51.8% -- so the conditioning
    signal taught the model nothing about structural difficulty.  Set
    ``sft.difficulty_label_source: sampling`` to restore the old ordering.
    """
    from .pipeline_config import get_pipeline_config

    preference = str(
        (get_pipeline_config().get("sft", {}) or {}).get("difficulty_label_source", "graph")
    ).strip().casefold()

    sampling_difficulty = _normalize_text(alignment.get("sampling_difficulty", "")).upper()
    graph_difficulty = _normalize_text(graph_difficulty).upper()

    ordered = (
        [(sampling_difficulty, "sampling_difficulty"), (graph_difficulty, "graph_heuristic")]
        if preference == "sampling"
        else [(graph_difficulty, "graph_heuristic"), (sampling_difficulty, "sampling_difficulty")]
    )
    for value, source in ordered:
        if value in ALLOWED_DIFFICULTIES:
            return value, source
    return "EASY", "default"


def validate_generator_masking(alignment, generator_input):
    """Validate legacy masking conservatively without changing the masking implementation."""
    evidence_lines = [str(value) for value in _as_list(generator_input.get("masked_evidence"))]
    graph_lines = [str(value) for value in _as_list(generator_input.get("masked_subgraph"))]
    masked_evidence = "\n".join(evidence_lines)
    masked_subgraph = "\n".join(graph_lines)
    evidence_occurrences = masked_evidence.count(ANSWER_MARKER)
    graph_occurrences = masked_subgraph.count(ANSWER_MARKER)
    reasons = []

    if evidence_occurrences != 1 or graph_occurrences != 1:
        reasons.append("masked_answer_occurrence_invalid")
        if evidence_occurrences != 1:
            reasons.append("masked_evidence_occurrence_invalid")
        if graph_occurrences != 1:
            reasons.append("masked_subgraph_occurrence_invalid")

    masked_payload = "\n".join([
        str(generator_input.get("anchor", "")),
        masked_subgraph,
        masked_evidence,
    ])
    answer = _normalize_text(alignment.get("answer", ""))
    if answer and (_contains_phrase(masked_payload, answer) or generator_input_contains_answer(generator_input, answer)):
        reasons.append("answer_remains_visible")
    for alias in _as_list(alignment.get("answer_aliases")):
        if is_safe_mask_alias(alias) and _contains_phrase(masked_payload, alias):
            reasons.append("answer_alias_remains_visible")
            break
    if re.search(rf"\w{re.escape(ANSWER_MARKER)}|{re.escape(ANSWER_MARKER)}\w", masked_payload):
        reasons.append("partial_word_masking")

    original_evidence = _normalize_text(alignment.get("evidence_sentence", ""))
    explicit_span_valid = alignment.get("evidence_contains_answer_span")
    evidence_contains_answer = (
        bool(explicit_span_valid)
        if explicit_span_valid is not None
        else bool(original_evidence and answer and _contains_phrase(original_evidence, answer))
    )
    if not evidence_contains_answer:
        reasons.append("evidence_answer_span_missing")
    if evidence_occurrences == 1 and original_evidence and answer:
        restored = masked_evidence.replace(ANSWER_MARKER, answer, 1)
        if _canonical_text(restored) != _canonical_text(original_evidence):
            reasons.append("masked_evidence_span_mismatch")

    explicit_valid = alignment.get("masking_valid", generator_input.get("masking_valid"))
    if explicit_valid is False:
        explicit_reasons = alignment.get("masking_reasons", generator_input.get("masking_reasons", []))
        reasons.extend(_as_list(explicit_reasons) or ["upstream_masking_invalid"])

    reasons = _unique_reasons(reasons)
    return {
        "masking_method": alignment.get("masking_method", generator_input.get("masking_method", "legacy_phrase_fallback")),
        "masked_occurrences": evidence_occurrences,
        "masked_subgraph_occurrences": graph_occurrences,
        "masking_evaluated": True,
        "masking_valid": not reasons,
        "masking_reasons": reasons,
        "evidence_contains_answer_span": evidence_contains_answer,
    }


def relation_provenance_gate_reasons(alignment):
    """Reject SFT rows whose relation label leaks the gold question.

    Two independent gates:

    * ``question_derived_relation`` -- the relation was mined out of the gold
      question, so it is a function of the training label rather than of the
      graph.  Training on it teaches the generator to copy the relation back
      into its output, which cannot transfer to inference where relations come
      from the extractor.
    * ``unregistered_relation`` -- the relation is not in the closed vocabulary,
      so no downstream stage (WordNet/Wikidata distractors included) can key on
      it reliably.
    """
    from .pipeline_config import canonical_relation, get_pipeline_config

    reasons = []
    provenance = _normalize_text(alignment.get("relation_provenance", "")).casefold()
    if not provenance:
        provenance = relation_provenance_for(alignment.get("relation_source", ""))
    if provenance == "question_derived" and not question_derived_relations_allowed():
        reasons.append("question_derived_relation")

    sft_config = get_pipeline_config().get("sft", {}) or {}
    if sft_config.get("require_registered_relation", False):
        relation = _normalize_text(alignment.get("target_relation", ""))
        if relation and not canonical_relation(relation)["mcq_enabled"]:
            reasons.append("unregistered_relation")
    return reasons


def evaluate_sft_eligibility(
    alignment,
    plan_dict=None,
    generator_input=None,
    masking=None,
    export_policy="strict",
):
    export_policy = normalize_sft_export_policy(export_policy)
    plan_dict = dict(plan_dict or {})
    generator_input = dict(generator_input or {})
    masking = dict(masking or {})
    reasons = []
    status = _canonical_text(alignment.get("status", "")).replace(" ", "_")
    if status != "aligned":
        reasons.append("alignment_not_clean")
        if status == "partial":
            reasons.append("partial_alignment")
    if not alignment.get("answer_node_id"):
        reasons.append("answer_node_missing")
    if not alignment.get("anchor_node_id") or not _normalize_text(alignment.get("anchor_text", "")):
        reasons.append("anchor_node_missing")
    elif not is_specific_anchor(alignment):
        reasons.append("generic_anchor")
    if not _as_list(alignment.get("supporting_edge_ids")) or not _as_list(alignment.get("supporting_path")):
        reasons.append("supporting_path_missing")
    reasons.extend(
        strict_sft_gate_reasons(
            alignment,
            generator_input=generator_input,
            export_policy=export_policy,
        )
    )

    failure_reasons = _as_list(alignment.get("failure_reasons"))
    if (
        alignment.get("ambiguous_supporting_path")
        or "ambiguous_supporting_path" in failure_reasons
    ):
        reasons.append("ambiguous_supporting_path")

    reasons.extend(relation_provenance_gate_reasons(alignment))

    relation_quality = infer_relation_quality(alignment)
    if relation_quality == "generic_fallback" and export_policy == "strict":
        reasons.append("generic_oracle_relation")
    elif relation_quality == "manual_required":
        reasons.append("low_relation_quality")
    elif relation_quality == "semantic" and export_policy == "strict":
        confidence = alignment.get("relation_confidence", alignment.get("repair_confidence"))
        if not semantic_relation_confidence_ok(alignment, confidence):
            reasons.append("low_relation_confidence")
        reasons.extend(semantic_relation_quality_gate_reasons(alignment))

    answer_type = _normalize_text(plan_dict.get("answer_type", alignment.get("answer_type", ""))).upper()
    if answer_type in UNRESOLVED_ANSWER_TYPES:
        if export_policy == "strict":
            if not _accepts_resolved_concept_answer(alignment, relation_quality):
                reasons.append("invalid_answer_type")
        elif not _normalize_text(alignment.get("answer", "")):
            reasons.append("invalid_answer_type")
    elif answer_type in UNSUPPORTED_SFT_ANSWER_TYPES:
        reasons.append("unsupported_answer_type")
    question_type = _normalize_text(plan_dict.get("question_type", alignment.get("question_type", ""))).upper()
    if question_type not in ALLOWED_QUESTION_TYPES:
        reasons.append("unsupported_question_type")
    elif question_type == "BINARY_CHOICE":
        reasons.append("binary_choice_requires_separate_task")
    difficulty = _normalize_text(plan_dict.get("difficulty", alignment.get("difficulty", ""))).upper()
    if difficulty not in ALLOWED_DIFFICULTIES:
        reasons.append("invalid_difficulty_label")
    if gold_question_contains_answer(alignment):
        reasons.append("gold_question_contains_answer")
    if not masking.get("masking_valid"):
        reasons.append("answer_mask_failed")
        reasons.extend(_as_list(masking.get("masking_reasons")))

    if alignment.get("eligible_for_sft") is False:
        upstream_reasons = _as_list(alignment.get("sft_exclusion_reasons"))
        if export_policy == "oracle_assisted":
            upstream_reasons = [
                reason for reason in upstream_reasons
                if reason not in {"generic_oracle_relation"}
            ]
            reasons.extend(upstream_reasons)
        else:
            reasons.extend(upstream_reasons or ["upstream_sft_rejected"])
    reasons = _unique_reasons(reasons)
    return not reasons, reasons


MASKING_SKIP_REASONS = {
    "answer_mask_failed",
    "answer_alias_remains_visible",
    "answer_alias_visible_in_anchor",
    "answer_anchor_collision",
    "answer_remains_visible",
    "masked_answer_occurrence_invalid",
    "masked_evidence_occurrence_invalid",
    "partial_word_masking",
    "text_changed_outside_answer_span",
}
GRAPH_SKIP_REASONS = {
    "alignment_not_clean",
    "partial_alignment",
    "answer_node_missing",
    "anchor_node_missing",
    "generic_anchor",
    "supporting_path_missing",
    "ambiguous_supporting_path",
    "raw_alignment_not_clean",
    "oracle_repaired_graph",
    "unsupported_graph_origin",
}
CONTEXT_SKIP_REASONS = {
    "low_question_evidence_overlap",
    "question_focus_missing_from_support",
}
RELATION_SKIP_REASONS = {
    "generic_oracle_relation",
    "low_relation_quality",
    "low_relation_confidence",
    "low_relation_specificity",
    "low_question_evidence_overlap",
}
TYPE_TASK_SKIP_REASONS = {
    "invalid_answer_type",
    "unsupported_answer_type",
    "unsupported_question_type",
    "invalid_difficulty_label",
}


def skip_categories_from_reasons(reasons):
    reasons = _unique_reasons(reasons)
    reason_set = set(reasons)
    categories = []

    def add(category):
        if category not in categories:
            categories.append(category)

    if "gold_question_contains_answer" in reason_set:
        add("question_leak")
    if "binary_choice_requires_separate_task" in reason_set:
        add("binary_choice")
    if reason_set & MASKING_SKIP_REASONS or any(
        str(reason).startswith(("evidence:", "subgraph:")) or "mask" in str(reason)
        for reason in reasons
    ):
        add("masking_failed")
    if reason_set & TYPE_TASK_SKIP_REASONS:
        add("type_or_task")
    if reason_set & GRAPH_SKIP_REASONS:
        add("graph_quality")
    if reason_set & CONTEXT_SKIP_REASONS:
        add("context_mismatch")
    if reason_set & RELATION_SKIP_REASONS:
        add("relation_quality")
    return categories or ["other"]


QUESTION_OPTION_STOPWORDS = {
    "A", "An", "Are", "At", "Between", "By", "Did", "Do", "Does", "For",
    "From", "How", "If", "In", "Into", "Is", "On", "The", "These", "This",
    "Throughout", "To", "Was", "Were", "What", "When", "Where", "Which",
    "Who", "Whose", "Why",
}
BINARY_OPTION_WORDS = {
    "fluctuating", "steady", "stable", "unstable", "positive", "negative",
    "true", "false", "yes", "no",
}


def _clean_question_option(value):
    value = _normalize_text(value).strip(" \t\r\n,;:.?!-()[]{}\"'")
    value = re.sub(r"^(?:the|a|an)\s+", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\s+(?:genus\s+)?(?:plants?|people|authors?|films?|movies?|clubs?)$", "", value, flags=re.IGNORECASE)
    value = _normalize_text(value).strip(" \t\r\n,;:.?!-()[]{}\"'")
    if not value or value in QUESTION_OPTION_STOPWORDS:
        return ""
    if len(value) < 2:
        return ""
    return value


def _add_option(options, value):
    value = _clean_question_option(value)
    if not value:
        return
    key = _canonical_text(value)
    if key and key not in {_canonical_text(option) for option in options}:
        options.append(value)


def extract_question_answer_options(question):
    question = _normalize_text(question)
    options = []
    if not question:
        return options

    between = re.search(
        r"\bbetween\s+(?:the\s+)?(.+?)\s+and\s+(?:the\s+)?(.+?)(?:,|\bwhich\b|\bwho\b|\bwhat\b|\?)",
        question,
        flags=re.IGNORECASE,
    )
    if between:
        _add_option(options, between.group(1))
        _add_option(options, between.group(2))

    option_tails = []
    for separator in ("--", ":", ","):
        if separator in question and re.search(r"\bor\b", question.rsplit(separator, 1)[-1], flags=re.IGNORECASE):
            option_tails.append(question.rsplit(separator, 1)[-1])
    if re.search(r"\bor\b", question, flags=re.IGNORECASE) and not option_tails and not between:
        option_tails.append(question)
    for tail in option_tails:
        parts = re.split(r"\s+(?:or|and)\s+|,\s*", tail, flags=re.IGNORECASE)
        for part in parts:
            part = re.sub(r"^(?:between|which|who|what|was|were|is|are)\b", "", part, flags=re.IGNORECASE)
            proper_phrases = re.findall(
                r"\b[A-Z][A-Za-z0-9'.-]*(?:\s+(?:of|the|and|&)?\s*[A-Z][A-Za-z0-9'.-]*)*",
                part,
            )
            if proper_phrases:
                for phrase in proper_phrases:
                    _add_option(options, phrase)
            elif (
                len(part.split()) <= 4
                and any(token.casefold() in BINARY_OPTION_WORDS for token in part.split())
            ):
                _add_option(options, part)

    for match in re.finditer(r"\b([a-z][a-z-]{2,})\s+or\s+([a-z][a-z-]{2,})\b", question):
        left, right = match.groups()
        if left.casefold() in BINARY_OPTION_WORDS or right.casefold() in BINARY_OPTION_WORDS:
            _add_option(options, left)
            _add_option(options, right)

    binary_options = [
        option for option in options
        if _canonical_text(option) in BINARY_OPTION_WORDS
    ]
    if len(binary_options) >= 2:
        return binary_options
    return options


def _option_matches_answer(option, answer):
    option_tokens = _canonical_tokens(option)
    answer_tokens = _canonical_tokens(answer)
    if not option_tokens or not answer_tokens:
        return False
    option_set = set(option_tokens)
    answer_set = set(answer_tokens)
    if option_set == answer_set:
        return True
    if len(answer_tokens) == 1 and answer_set <= option_set:
        return True
    if len(option_tokens) >= 2 and option_set <= answer_set:
        return True
    return False


def _target_choice_from_options(options, answer):
    for option in options:
        if _option_matches_answer(option, answer):
            return option
    return ""


def _infer_binary_target_choice(question, answer, options):
    target = _target_choice_from_options(options, answer)
    if target:
        return target
    question_key = _canonical_text(question)
    answer_key = _canonical_text(answer)
    if answer_key in {"yes", "no", "true", "false"}:
        return "yes" if answer_key in {"yes", "true"} else "no"
    answer_tokens = set(_canonical_tokens(answer))
    for option in options:
        option_key = _canonical_text(option)
        if option_key in BINARY_OPTION_WORDS and option_key in answer_tokens:
            return option
    if {"yes", "no"} <= {_canonical_text(option) for option in options}:
        if "positive" in question_key and re.search(r"\b(?:good|positive|beneficial)\b", answer_key):
            return "yes"
        if "positive" in question_key and re.search(r"\b(?:bad|negative|harmful|not)\b", answer_key):
            return "no"
    return ""


def _auxiliary_prompt(record):
    lines = [
        f"Task: {record.get('task', '')}",
        f"Question: {record.get('question', '')}",
    ]
    candidates = record.get("candidate_answers", [])
    if candidates:
        lines.append("Options: " + " | ".join(str(item) for item in candidates))
    if record.get("supporting_path"):
        lines.append("Graph: " + _json_cell(record.get("supporting_path", [])))
    evidence = record.get("supporting_evidence", [])
    if evidence:
        lines.append("Evidence: " + " ".join(str(item) for item in evidence))
    return "\n".join(lines)


def build_auxiliary_record_for_skip(alignment, reasons):
    reasons = _unique_reasons(reasons)
    categories = skip_categories_from_reasons(reasons)
    if alignment.get("status") not in {"aligned", "aligned_with_warnings"}:
        return None

    question = alignment.get("target_question", alignment.get("question", ""))
    answer = alignment.get("answer", "")
    options = extract_question_answer_options(question)
    task = ""
    target_choice = ""
    if "binary_choice" in categories:
        if not options:
            options = ["yes", "no"]
        target_choice = _infer_binary_target_choice(question, answer, options)
        task = "ANSWER_BINARY_QUESTION" if target_choice else ""
    elif "question_leak" in categories:
        target_choice = _target_choice_from_options(options, answer)
        task = "ANSWER_CHOICE_QUESTION" if target_choice and len(options) >= 2 else ""
    if not task:
        return None

    record = {
        "id": f"aux_{alignment.get('id', stable_id(question + answer, prefix='qa'))}",
        "source_question_id": alignment.get("id", ""),
        "task": task,
        "source": alignment.get("dataset_source", alignment.get("source", "")),
        "hotpotqa_level": alignment.get("hotpotqa_level", ""),
        "hotpotqa_type": alignment.get("hotpotqa_type", ""),
        "difficulty": alignment.get("difficulty", ""),
        "question": question,
        "candidate_answers": options,
        "target_choice": target_choice,
        "target_answer": answer,
        "target_relation": alignment.get("target_relation", ""),
        "supporting_evidence": _as_list(
            alignment.get("supporting_evidence_sentences", alignment.get("evidence_sentence", ""))
        ),
        "supporting_path": alignment.get("supporting_path", []),
        "validator_metadata": {
            "allowed_answer_in_question": True,
            "skip_categories": categories,
            "sft_exclusion_reasons": reasons,
            "relation_quality": alignment.get("relation_quality", ""),
            "masking_valid": bool(alignment.get("masking_valid")),
            "graph_origin": alignment.get("graph_origin", ""),
            "provenance": _sft_provenance(alignment),
        },
    }
    record["prompt"] = _auxiliary_prompt(record)
    return record


def _sft_provenance(alignment):
    """Make raw and final graph support explicit in every exported SFT row."""
    raw_status = alignment.get("raw_status", alignment.get("status", ""))
    raw_score = alignment.get("raw_alignment_score", alignment.get("alignment_score", 0.0))
    return {
        "oracle_repaired": bool(alignment.get("oracle_repaired")),
        "raw": {
            "status": raw_status,
            "alignment_score": raw_score,
            "answer_node_id": alignment.get("raw_answer_node_id", alignment.get("answer_node_id", "")),
            "anchor_node_id": alignment.get("raw_anchor_node_id", alignment.get("anchor_node_id", "")),
            "supporting_edge_ids": _as_list(
                alignment.get("raw_supporting_edge_ids", alignment.get("supporting_edge_ids", []))
            ),
            "supporting_edge_count": len(
                _as_list(alignment.get("raw_supporting_edge_ids", alignment.get("supporting_edge_ids", [])))
            ),
        },
        "final": {
            "status": alignment.get("status", ""),
            "alignment_score": alignment.get("alignment_score", 0.0),
            "graph_origin": alignment.get("graph_origin", ""),
            "answer_node_id": alignment.get("answer_node_id", ""),
            "anchor_node_id": alignment.get("anchor_node_id", ""),
            "supporting_edge_ids": _as_list(alignment.get("supporting_edge_ids")),
            "supporting_edge_count": len(_as_list(alignment.get("supporting_edge_ids"))),
            "supporting_subgraph_strategy": alignment.get("supporting_subgraph_strategy", ""),
        },
    }


def build_sft_record(plan, alignment, generator_input, sft_export_policy="strict"):
    sft_export_policy = normalize_sft_export_policy(sft_export_policy)
    plan_dict = plan.to_dict() if hasattr(plan, "to_dict") else dict(plan)
    return {
        "id": plan_dict.get("question_id", ""),
        "task": "GENERATE_ENGLISH_QUESTION",
        "question_type": plan_dict.get("question_type", ""),
        "question_type_source": plan_dict.get("question_type_source", ""),
        "question_type_confidence": plan_dict.get("question_type_confidence", 0.0),
        "difficulty": plan_dict.get("difficulty", ""),
        "answer_type": plan_dict.get("answer_type", ""),
        "target_relation": plan_dict.get("target_relation", ""),
        "anchor": generator_input.get("anchor", ""),
        "masked_subgraph": generator_input.get("masked_subgraph", []),
        "masked_evidence": generator_input.get("masked_evidence", []),
        "constraints": generator_input.get("constraints", {}),
        "prompt": serialize_generator_prompt(generator_input),
        "target_question": alignment.get("target_question", alignment.get("question", "")),
        "validator_metadata": {
            "target_answer": alignment.get("answer", ""),
            "answer_node_id": alignment.get("answer_node_id", ""),
            "answer_aliases": alignment.get("answer_aliases", []),
            "rejected_mask_aliases": alignment.get("rejected_mask_aliases", []),
            "supporting_edge_ids": alignment.get("supporting_edge_ids", []),
            "supporting_edge_count": len(_as_list(alignment.get("supporting_edge_ids"))),
            "supporting_subgraph_strategy": alignment.get("supporting_subgraph_strategy", ""),
            "context_id": alignment.get("context_id", ""),
            "source": alignment.get("dataset_source", alignment.get("source", "")),
            "hotpotqa_level": alignment.get("hotpotqa_level", ""),
            "hotpotqa_type": alignment.get("hotpotqa_type", ""),
            "sampling_difficulty": alignment.get("sampling_difficulty", ""),
            "sampling_difficulty_source": alignment.get("sampling_difficulty_source", ""),
            "difficulty_source": alignment.get("difficulty_source", ""),
            "graph_difficulty": alignment.get("graph_difficulty", ""),
            "relation_quality": alignment.get("relation_quality", ""),
            "relation_source": alignment.get("relation_source", ""),
            "relation_provenance": (
                alignment.get("relation_provenance", "")
                or relation_provenance_for(alignment.get("relation_source", ""))
            ),
            "canonical_relation": alignment.get("canonical_relation", ""),
            "difficulty_score": alignment.get("difficulty_score", 0.0),
            "difficulty_features": alignment.get("difficulty_features", {}),
            "masking_method": alignment.get("masking_method", ""),
            "masking_valid": bool(alignment.get("masking_valid")),
            "eligible_for_sft": bool(alignment.get("eligible_for_sft")),
            "sft_export_policy": sft_export_policy,
            "unicode_normalized": bool(alignment.get("unicode_normalized")),
            "source_target_question": alignment.get("source_target_question", ""),
            "target_question_normalizations": alignment.get("target_question_normalizations", []),
            "provenance": _sft_provenance(alignment),
        },
    }


def _skipped_record(alignment, reasons):
    reasons = _unique_reasons(reasons) or ["sft_eligibility_failed"]
    skip_categories = skip_categories_from_reasons(reasons)
    return {
        "question_id": alignment.get("id", ""),
        "context_id": alignment.get("context_id", ""),
        "source": alignment.get("dataset_source", alignment.get("source", "")),
        "hotpotqa_level": alignment.get("hotpotqa_level", ""),
        "hotpotqa_type": alignment.get("hotpotqa_type", ""),
        "sampling_difficulty": alignment.get("sampling_difficulty", ""),
        "sampling_difficulty_source": alignment.get("sampling_difficulty_source", ""),
        "stage": "sft_export",
        "question": alignment.get("target_question", alignment.get("question", "")),
        "answer": alignment.get("answer", ""),
        "raw_status": alignment.get("raw_status", ""),
        "final_status": alignment.get("status", ""),
        "skip_category": skip_categories[0],
        "skip_categories": skip_categories,
        "reasons": reasons,
        "reason": reasons[0],
    }


def _mark_not_evaluated(alignment, reason="masking_not_evaluated"):
    alignment.update({
        "masking_method": "not_evaluated",
        "masked_occurrences": 0,
        "masked_subgraph_occurrences": 0,
        "masking_evaluated": False,
        "masking_valid": False,
        "masking_reasons": [reason],
        "masked_evidence": [],
        "masked_subgraph": [],
    })


def build_training_records_for_result(result, include_failed=False, sft_export_policy="strict"):
    """Build one SFT record or one explicit skipped record for every QA."""
    del include_failed  # Retained in the public signature for older callers.
    sft_export_policy = normalize_sft_export_policy(sft_export_policy)
    raw_alignments = align_qas_to_graph_result(result)
    oracle_graph = make_oracle_graph_payload(
        result.get("graph", {}),
        raw_alignments,
        context_text=result.get("text", ""),
    )
    repaired_alignments = align_qas_to_graph_result({**result, "graph": oracle_graph})
    converged_graph = make_converged_graph_payload(
        oracle_graph,
        repaired_alignments,
        context_text=result.get("text", ""),
    )
    converged_alignments = align_qas_to_graph_result({**result, "graph": converged_graph})
    alignments = []
    for index, raw_alignment in enumerate(raw_alignments):
        repaired = repaired_alignments[index] if index < len(repaired_alignments) else raw_alignment
        converged = converged_alignments[index] if index < len(converged_alignments) else repaired
        raw_item = _normalize_export_value(raw_alignment)
        repaired_item = _normalize_export_value(repaired)
        item = _prepare_alignment_for_export(converged)
        item["raw_status"] = raw_item.get("status", "")
        item["raw_alignment_score"] = raw_item.get("alignment_score", 0.0)
        item["raw_failure_reasons"] = list(raw_item.get("failure_reasons", []) or [])
        item["raw_answer_node_id"] = raw_item.get("answer_node_id", "")
        item["raw_anchor_node_id"] = raw_item.get("anchor_node_id", "")
        item["raw_anchor_text"] = raw_item.get("anchor_text", "")
        item["raw_supporting_edge_ids"] = list(raw_item.get("supporting_edge_ids", []) or [])
        item["raw_supporting_path"] = list(raw_item.get("supporting_path", []) or [])
        item["raw_supporting_path_candidates"] = list(
            raw_item.get("supporting_path_candidates", []) or []
        )
        item["pre_convergence_status"] = repaired_item.get("status", "")
        item["pre_convergence_graph_origin"] = repaired_item.get("graph_origin", "")
        item["pre_convergence_failure_reasons"] = list(repaired_item.get("failure_reasons", []) or [])
        item["pre_convergence_supporting_edge_ids"] = list(
            repaired_item.get("supporting_edge_ids", []) or []
        )
        item["converged_from_output_subgraph"] = item.get("graph_origin") == "qa_converged_subgraph"
        item["oracle_repaired"] = (
            bool(item.get("oracle_repaired"))
            or item.get("graph_origin") == "qa_supervised_oracle"
            or repaired_item.get("graph_origin") == "qa_supervised_oracle"
        )
        item["relation_quality"] = infer_relation_quality(item)
        item["anchor_specific"] = is_specific_anchor(item)
        item["gold_question_contains_answer"] = gold_question_contains_answer(item)
        alignments.append(item)

    records = []
    plans = []
    skipped = []
    auxiliary_records = []
    for alignment in alignments:
        if alignment.get("status") not in {"aligned", "aligned_with_warnings"}:
            _mark_not_evaluated(alignment)
            eligible, reasons = evaluate_sft_eligibility(
                alignment,
                export_policy=sft_export_policy,
            )
            alignment["eligible_for_sft"] = eligible
            alignment["sft_exclusion_reasons"] = reasons
            skipped_record = _skipped_record(alignment, reasons)
            skipped.append(skipped_record)
            auxiliary = build_auxiliary_record_for_skip(alignment, reasons)
            if auxiliary:
                auxiliary_records.append(auxiliary)
            continue

        try:
            graph_difficulty, difficulty_score, difficulty_features = label_alignment_difficulty(alignment)
            training_difficulty, difficulty_source = requested_training_difficulty(
                alignment,
                graph_difficulty,
            )
            alignment.update({
                "difficulty_score": difficulty_score,
                "difficulty_features": difficulty_features,
                "graph_difficulty": graph_difficulty,
                "difficulty_source": difficulty_source,
            })
            plan = build_question_plan(alignment, requested_difficulty=training_difficulty)
            plan_dict = plan.to_dict()
            _normalize_target_question(alignment, plan_dict)
            generator_input = generator_input_from_plan(plan, alignment)
            masking = validate_generator_masking(alignment, generator_input)
            alignment.update(masking)
            alignment.update({
                "question_type": plan_dict.get("question_type", ""),
                "question_type_source": plan_dict.get("question_type_source", ""),
                "question_type_confidence": plan_dict.get("question_type_confidence", 0.0),
                "difficulty": plan_dict.get("difficulty", ""),
                "masked_evidence": generator_input.get("masked_evidence", []),
                "masked_subgraph": generator_input.get("masked_subgraph", []),
            })
            eligible, reasons = evaluate_sft_eligibility(
                alignment,
                plan_dict=plan_dict,
                generator_input=generator_input,
                masking=masking,
                export_policy=sft_export_policy,
            )
            alignment["eligible_for_sft"] = eligible
            alignment["sft_exclusion_reasons"] = reasons
            if not eligible:
                skipped_record = _skipped_record(alignment, reasons)
                skipped.append(skipped_record)
                auxiliary = build_auxiliary_record_for_skip(alignment, reasons)
                if auxiliary:
                    auxiliary_records.append(auxiliary)
                continue

            plan_dict["generator_input"] = generator_input
            plan_dict["difficulty_score"] = difficulty_score
            plan_dict["difficulty_features"] = difficulty_features
            plan_dict["graph_difficulty"] = graph_difficulty
            plan_dict["difficulty_source"] = difficulty_source
            plans.append(plan_dict)
            records.append(
                build_sft_record(
                    plan,
                    alignment,
                    generator_input,
                    sft_export_policy=sft_export_policy,
                )
            )
        except Exception as exc:
            _mark_not_evaluated(alignment, reason="question_plan_failed")
            reasons = ["question_plan_failed", type(exc).__name__]
            alignment["eligible_for_sft"] = False
            alignment["sft_exclusion_reasons"] = reasons
            skipped.append(_skipped_record(alignment, reasons))

    return {
        "records": records,
        "alignments": alignments,
        "raw_alignments": raw_alignments,
        "plans": plans,
        "skipped": skipped,
        "auxiliary_records": auxiliary_records,
        "oracle_graph": converged_graph,
    }


def _training_metrics(
    alignments,
    raw_alignments,
    records,
    plans,
    skipped,
    auxiliary_records=None,
    sft_export_policy="strict",
):
    sft_export_policy = normalize_sft_export_policy(sft_export_policy)
    auxiliary_records = list(auxiliary_records or [])
    total = len(alignments)
    metrics = graph_coverage_metrics(alignments)
    raw_metrics = graph_coverage_metrics(raw_alignments)
    raw_statuses = Counter(item.get("status", "unknown") for item in raw_alignments)
    raw_clean = raw_statuses.get("aligned", 0)
    raw_warnings = raw_statuses.get("aligned_with_warnings", 0)
    raw_failures = total - raw_clean - raw_warnings
    final_statuses = Counter(item.get("status", "unknown") for item in alignments)
    final_clean = final_statuses.get("aligned", 0)
    final_warnings = final_statuses.get("aligned_with_warnings", 0)
    final_aligned = final_clean + final_warnings
    final_failures = total - final_aligned
    repairs = [item for item in alignments if item.get("oracle_repaired")]
    repair_quality_counts = Counter(item.get("relation_quality", "manual_required") for item in repairs)
    repair_relation_counts = Counter(item.get("target_relation", "") for item in repairs)
    masking_evaluated = [item for item in alignments if item.get("masking_evaluated")]
    masking_success = sum(bool(item.get("masking_valid")) for item in masking_evaluated)
    masking_invalid = len(masking_evaluated) - masking_success
    masking_not_evaluated = total - len(masking_evaluated)
    masking_acceptance_failures = masking_invalid + masking_not_evaluated
    corruption_reason_names = {
        "partial_word_masking",
        "masked_evidence_span_mismatch",
        "text_changed_outside_answer_span",
    }
    masking_corruptions = sum(
        any(
            any(str(reason).endswith(name) for name in corruption_reason_names)
            for reason in _as_list(item.get("masking_reasons"))
        )
        for item in alignments
    )
    unsafe_alias_masks = sum(
        (
            _canonical_text(item.get("masking_method", "")).replace(" ", "_") == "bounded_alias"
            and "partial_word_masking" in _as_list(item.get("masking_reasons"))
        )
        or any("unsafe_alias" in str(reason) for reason in _as_list(item.get("masking_reasons")))
        for item in alignments
    )
    anchor_evaluated = [item for item in alignments if item.get("anchor_node_id") or item.get("anchor_text")]
    specific_anchors = sum(bool(item.get("anchor_specific")) for item in anchor_evaluated)
    raw_ambiguous_paths = sum(
        "ambiguous_supporting_path" in _as_list(item.get("failure_reasons"))
        for item in raw_alignments
    )
    final_ambiguous_paths = sum(
        item.get("ambiguous_supporting_path")
        or "ambiguous_supporting_path" in _as_list(item.get("failure_reasons"))
        for item in alignments
    )
    unresolved_types = sum(
        _normalize_text(item.get("answer_type", "")).upper() in UNRESOLVED_ANSWER_TYPES
        for item in alignments
    )
    source_leak_count = sum(bool(item.get("gold_question_contains_answer")) for item in alignments)
    exported_leak_count = sum(
        bool(item.get("gold_question_contains_answer")) and bool(item.get("eligible_for_sft"))
        for item in alignments
    )
    sft_alignments = [item for item in alignments if item.get("eligible_for_sft")]
    sft_raw_statuses = Counter(item.get("raw_status", "unknown") for item in sft_alignments)
    sft_graph_origins = Counter(item.get("graph_origin", "unknown") for item in sft_alignments)
    sft_oracle_repairs = sum(bool(item.get("oracle_repaired")) for item in sft_alignments)
    converged_alignments = [
        item for item in alignments if item.get("converged_from_output_subgraph")
    ]
    sft_converged_alignments = [
        item for item in sft_alignments if item.get("converged_from_output_subgraph")
    ]
    rejected_mask_aliases = [
        entry
        for item in alignments
        for entry in _as_list(item.get("rejected_mask_aliases"))
        if isinstance(entry, dict)
    ]
    rejected_mask_alias_reasons = Counter(entry.get("reason", "unknown") for entry in rejected_mask_aliases)
    type_counts = Counter(item.get("question_type", "") for item in alignments if item.get("question_type"))
    difficulty_counts = Counter(item.get("difficulty", "") for item in alignments if item.get("difficulty"))
    graph_difficulty_counts = Counter(
        item.get("graph_difficulty", "")
        for item in alignments
        if item.get("graph_difficulty")
    )
    sampling_difficulty_counts = Counter(
        _normalize_text(item.get("sampling_difficulty", "")).upper()
        for item in alignments
        if _normalize_text(item.get("sampling_difficulty", ""))
    )
    sft_sampling_difficulty_counts = Counter(
        _normalize_text(item.get("sampling_difficulty", "")).upper()
        for item in sft_alignments
        if _normalize_text(item.get("sampling_difficulty", ""))
    )
    source_counts = Counter(
        (_normalize_text(item.get("dataset_source", item.get("source", ""))).casefold() or "unknown")
        for item in alignments
    )
    source_difficulty_counts = {}
    sft_source_difficulty_counts = {}
    source_sampling_difficulty_counts = {}
    sft_source_sampling_difficulty_counts = {}
    for item in alignments:
        source = _normalize_text(item.get("dataset_source", item.get("source", ""))).casefold() or "unknown"
        difficulty = item.get("difficulty", "") or "unknown"
        source_difficulty_counts.setdefault(source, Counter())[difficulty] += 1
        if item.get("eligible_for_sft"):
            sft_source_difficulty_counts.setdefault(source, Counter())[difficulty] += 1
        sampling_difficulty = _normalize_text(item.get("sampling_difficulty", "")).upper() or "unknown"
        source_sampling_difficulty_counts.setdefault(source, Counter())[sampling_difficulty] += 1
        if item.get("eligible_for_sft"):
            sft_source_sampling_difficulty_counts.setdefault(source, Counter())[sampling_difficulty] += 1
    hotpotqa_alignments = [
        item for item in alignments
        if (
            (_normalize_text(item.get("dataset_source", item.get("source", ""))).casefold() == "hotpotqa")
            or _normalize_text(item.get("hotpotqa_level", ""))
            or _normalize_text(item.get("hotpotqa_type", ""))
        )
    ]
    hotpotqa_level_counts = Counter(
        _normalize_text(item.get("hotpotqa_level", "")).casefold() or "unknown"
        for item in hotpotqa_alignments
    )
    hotpotqa_type_counts = Counter(
        _normalize_text(item.get("hotpotqa_type", "")).casefold() or "unknown"
        for item in hotpotqa_alignments
    )
    hotpotqa_level_difficulty_counts = {}
    hotpotqa_type_difficulty_counts = {}
    for item in hotpotqa_alignments:
        level = _normalize_text(item.get("hotpotqa_level", "")).casefold() or "unknown"
        htype = _normalize_text(item.get("hotpotqa_type", "")).casefold() or "unknown"
        difficulty = item.get("difficulty", "") or "unknown"
        hotpotqa_level_difficulty_counts.setdefault(level, Counter())[difficulty] += 1
        hotpotqa_type_difficulty_counts.setdefault(htype, Counter())[difficulty] += 1
    hotpotqa_hard_easy_count = sum(
        _normalize_text(item.get("hotpotqa_level", "")).casefold() == "hard"
        and item.get("difficulty") == "EASY"
        for item in hotpotqa_alignments
    )
    hotpotqa_medium_easy_count = sum(
        _normalize_text(item.get("hotpotqa_level", "")).casefold() == "medium"
        and item.get("difficulty") == "EASY"
        for item in hotpotqa_alignments
    )
    hotpotqa_comparison_easy_count = sum(
        _normalize_text(item.get("hotpotqa_type", "")).casefold() == "comparison"
        and item.get("difficulty") == "EASY"
        for item in hotpotqa_alignments
    )
    answer_type_counts = Counter(_normalize_text(item.get("answer_type", "")).upper() for item in alignments)
    relation_quality_counts = Counter(item.get("relation_quality", "") for item in alignments)
    masking_reason_counts = Counter(
        reason for item in alignments for reason in _as_list(item.get("masking_reasons"))
    )
    exclusion_reason_counts = Counter(
        reason for item in alignments for reason in _as_list(item.get("sft_exclusion_reasons"))
    )
    status_transition_counts = Counter(
        f"{item.get('raw_status', 'unknown')}->{item.get('status', 'unknown')}"
        for item in alignments
    )
    skip_category_counts = Counter(row.get("skip_category", "unknown") for row in skipped)
    skip_multi_category_counts = Counter(
        category
        for row in skipped
        for category in (_as_list(row.get("skip_categories")) or [row.get("skip_category", "unknown")])
    )
    auxiliary_task_counts = Counter(row.get("task", "unknown") for row in auxiliary_records)
    auxiliary_source_counts = Counter(row.get("source", "unknown") or "unknown" for row in auxiliary_records)
    auxiliary_skip_category_counts = Counter(
        category
        for row in auxiliary_records
        for category in _as_list((row.get("validator_metadata", {}) or {}).get("skip_categories"))
    )
    auxiliary_source_ids = {
        row.get("source_question_id", "")
        for row in auxiliary_records
        if row.get("source_question_id")
    }
    repair_total = len(repairs)

    metrics.update({
        "sft_export_policy": sft_export_policy,
        **{f"raw_{key}": value for key, value in raw_metrics.items()},
        "raw_clean_alignment_count": raw_clean,
        "raw_clean_alignment_rate": _rate(raw_clean, total),
        "raw_alignment_with_warnings_count": raw_warnings,
        "raw_alignment_with_warnings_rate": _rate(raw_warnings, total),
        "raw_failure_count": raw_failures,
        "raw_failure_rate": _rate(raw_failures, total),
        "final_clean_alignment_count": final_clean,
        "final_clean_alignment_rate": _rate(final_clean, total),
        "final_alignment_with_warnings_count": final_warnings,
        "final_alignment_with_warnings_rate": _rate(final_warnings, total),
        "final_failure_count": final_failures,
        "final_failure_rate": _rate(final_failures, total),
        "raw_to_final_status_counts": dict(sorted(status_transition_counts.items())),
        "oracle_assisted_alignment_count": final_aligned,
        "oracle_assisted_alignment_rate": _rate(final_aligned, total),
        "oracle_alignment_rate": _rate(final_aligned, total),
        "oracle_repair_count": repair_total,
        "oracle_repair_rate": _rate(repair_total, total),
        "repair_quality_counts": dict(sorted(repair_quality_counts.items())),
        "oracle_repair_relation_counts": dict(sorted(repair_relation_counts.items())),
        "exact_repair_count": repair_quality_counts.get("exact", 0),
        "semantic_repair_count": repair_quality_counts.get("semantic", 0),
        "generic_repair_count": repair_quality_counts.get("generic_fallback", 0),
        "repair_rate_denominator": repair_total,
        "exact_repair_rate": _rate(repair_quality_counts.get("exact", 0), repair_total),
        "semantic_repair_rate": _rate(repair_quality_counts.get("semantic", 0), repair_total),
        "generic_repair_rate": _rate(repair_quality_counts.get("generic_fallback", 0), repair_total),
        "generic_oracle_repair_rate": _rate(repair_quality_counts.get("generic_fallback", 0), repair_total),
        "generic_oracle_qa_rate": _rate(repair_quality_counts.get("generic_fallback", 0), total),
        "specific_anchor_count": specific_anchors,
        "specific_anchor_evaluated_count": len(anchor_evaluated),
        "specific_anchor_rate": _rate(specific_anchors, total),
        "supporting_path_ambiguity_count": raw_ambiguous_paths,
        "supporting_path_ambiguity_rate": _rate(raw_ambiguous_paths, total),
        "raw_supporting_path_ambiguity_count": raw_ambiguous_paths,
        "raw_supporting_path_ambiguity_rate": _rate(raw_ambiguous_paths, total),
        "final_supporting_path_ambiguity_count": final_ambiguous_paths,
        "final_supporting_path_ambiguity_rate": _rate(final_ambiguous_paths, total),
        "answer_type_unresolved_count": unresolved_types,
        "answer_type_unresolved_rate": _rate(unresolved_types, total),
        "answer_type_counts": dict(sorted(answer_type_counts.items())),
        "answer_type_accuracy": None,
        "answer_type_accuracy_evaluated_count": 0,
        "masking_evaluated_count": len(masking_evaluated),
        "masking_not_evaluated_count": masking_not_evaluated,
        "masking_evaluation_rate": _rate(len(masking_evaluated), total),
        "masking_success_count": masking_success,
        "masking_success_rate": _rate(masking_success, total),
        "masking_invalid_count": masking_invalid,
        "masking_invalid_among_evaluated_rate": _rate(masking_invalid, len(masking_evaluated)),
        # Unevaluated/invalid rows remain acceptance failures. Corruption is a
        # narrower safety metric: unrelated text changed or a partial word was masked.
        "masking_failure_count": masking_acceptance_failures,
        "masking_failure_rate": _rate(masking_acceptance_failures, total),
        "masking_corruption_count": masking_corruptions,
        "masking_corruption_rate": _rate(masking_corruptions, total),
        "unsafe_alias_masking_count": unsafe_alias_masks,
        "unsafe_alias_masking_rate": _rate(unsafe_alias_masks, total),
        "masking_reason_counts": dict(sorted(masking_reason_counts.items())),
        "source_answer_leakage_count": source_leak_count,
        "source_answer_leakage_rate": _rate(source_leak_count, total),
        "answer_leakage_count": exported_leak_count,
        "answer_leakage_rate": _rate(exported_leak_count, len(records)),
        "rejected_mask_alias_count": len(rejected_mask_aliases),
        "rejected_mask_alias_row_count": sum(
            bool(item.get("rejected_mask_aliases")) for item in alignments
        ),
        "rejected_mask_alias_reason_counts": dict(sorted(rejected_mask_alias_reasons.items())),
        "sft_eligible_count": len(records),
        "sft_eligibility_rate": _rate(len(records), total),
        "sft_record_count": len(records),
        "sft_raw_status_counts": dict(sorted(sft_raw_statuses.items())),
        "sft_raw_clean_record_count": sft_raw_statuses.get("aligned", 0),
        "sft_raw_clean_record_rate": _rate(sft_raw_statuses.get("aligned", 0), len(records)),
        "sft_oracle_repaired_record_count": sft_oracle_repairs,
        "sft_oracle_repaired_record_rate": _rate(sft_oracle_repairs, len(records)),
        "sft_final_graph_origin_counts": dict(sorted(sft_graph_origins.items())),
        "converged_subgraph_count": len(converged_alignments),
        "converged_subgraph_rate": _rate(len(converged_alignments), total),
        "sft_converged_subgraph_record_count": len(sft_converged_alignments),
        "sft_converged_subgraph_record_rate": _rate(len(sft_converged_alignments), len(records)),
        "plan_count": len(plans),
        "skipped_training_examples": len(skipped),
        "auxiliary_record_count": len(auxiliary_records),
        "auxiliary_task_counts": dict(sorted(auxiliary_task_counts.items())),
        "auxiliary_source_counts": dict(sorted(auxiliary_source_counts.items())),
        "auxiliary_skip_category_counts": dict(sorted(auxiliary_skip_category_counts.items())),
        "covered_skipped_by_auxiliary_count": len(auxiliary_source_ids),
        "remaining_uncovered_skipped_count": max(0, len(skipped) - len(auxiliary_source_ids)),
        "effective_training_record_count": len(records) + len(auxiliary_records),
        "effective_training_record_rate": _rate(len(records) + len(auxiliary_records), total),
        "question_type_counts": dict(sorted(type_counts.items())),
        "question_type_distribution": dict(sorted(type_counts.items())),
        "difficulty_counts": dict(sorted(difficulty_counts.items())),
        "difficulty_distribution": dict(sorted(difficulty_counts.items())),
        "graph_difficulty_counts": dict(sorted(graph_difficulty_counts.items())),
        "sampling_difficulty_counts": dict(sorted(sampling_difficulty_counts.items())),
        "sft_sampling_difficulty_counts": dict(sorted(sft_sampling_difficulty_counts.items())),
        "source_counts": dict(sorted(source_counts.items())),
        "source_difficulty_counts": {
            source: dict(sorted(counts.items()))
            for source, counts in sorted(source_difficulty_counts.items())
        },
        "sft_source_difficulty_counts": {
            source: dict(sorted(counts.items()))
            for source, counts in sorted(sft_source_difficulty_counts.items())
        },
        "source_sampling_difficulty_counts": {
            source: dict(sorted(counts.items()))
            for source, counts in sorted(source_sampling_difficulty_counts.items())
        },
        "sft_source_sampling_difficulty_counts": {
            source: dict(sorted(counts.items()))
            for source, counts in sorted(sft_source_sampling_difficulty_counts.items())
        },
        "hotpotqa_level_counts": dict(sorted(hotpotqa_level_counts.items())),
        "hotpotqa_type_counts": dict(sorted(hotpotqa_type_counts.items())),
        "hotpotqa_level_difficulty_counts": {
            level: dict(sorted(counts.items()))
            for level, counts in sorted(hotpotqa_level_difficulty_counts.items())
        },
        "hotpotqa_type_difficulty_counts": {
            htype: dict(sorted(counts.items()))
            for htype, counts in sorted(hotpotqa_type_difficulty_counts.items())
        },
        "hotpotqa_hard_easy_count": hotpotqa_hard_easy_count,
        "hotpotqa_medium_easy_count": hotpotqa_medium_easy_count,
        "hotpotqa_comparison_easy_count": hotpotqa_comparison_easy_count,
        "skip_category_counts": dict(sorted(skip_category_counts.items())),
        "skip_multi_category_counts": dict(sorted(skip_multi_category_counts.items())),
        "question_leak_skipped_count": skip_multi_category_counts.get("question_leak", 0),
        "binary_choice_skipped_count": skip_multi_category_counts.get("binary_choice", 0),
        "masking_failed_skipped_count": skip_multi_category_counts.get("masking_failed", 0),
        "relation_quality_counts": dict(sorted(relation_quality_counts.items())),
        "sft_exclusion_reason_counts": dict(sorted(exclusion_reason_counts.items())),
    })
    return metrics


def alignment_review_row(alignment):
    warning_reasons = _unique_reasons(
        _as_list(alignment.get("raw_failure_reasons")) + _as_list(alignment.get("failure_reasons"))
    )
    skip_categories = (
        skip_categories_from_reasons(alignment.get("sft_exclusion_reasons", []))
        if not alignment.get("eligible_for_sft")
        else []
    )
    return {
        "context_id": alignment.get("context_id", ""),
        "question_id": alignment.get("id", ""),
        "source": alignment.get("dataset_source", alignment.get("source", "")),
        "hotpotqa_level": alignment.get("hotpotqa_level", ""),
        "hotpotqa_type": alignment.get("hotpotqa_type", ""),
        "sampling_difficulty": alignment.get("sampling_difficulty", ""),
        "question": alignment.get("target_question", alignment.get("question", "")),
        "answer": alignment.get("answer", ""),
        "answer_start": alignment.get("answer_start", ""),
        "raw_status": alignment.get("raw_status", ""),
        "final_status": alignment.get("status", ""),
        "oracle_repaired": bool(alignment.get("oracle_repaired")),
        "answer_node": alignment.get("answer_node_name", alignment.get("answer_node_id", "")),
        "anchor_node": alignment.get("anchor_text", alignment.get("anchor_node_id", "")),
        "target_relation": alignment.get("target_relation", ""),
        "relation_quality": alignment.get("relation_quality", ""),
        "supporting_edge_count": len(_as_list(alignment.get("supporting_edge_ids"))),
        "supporting_subgraph_strategy": alignment.get("supporting_subgraph_strategy", ""),
        "supporting_path": _json_cell(alignment.get("supporting_path", [])),
        "answer_type": alignment.get("answer_type", ""),
        "question_type": alignment.get("question_type", ""),
        "difficulty": alignment.get("difficulty", ""),
        "masked_evidence": _json_cell(alignment.get("masked_evidence", [])),
        "masked_subgraph": _json_cell(alignment.get("masked_subgraph", [])),
        "masking_valid": bool(alignment.get("masking_valid")),
        "eligible_for_sft": bool(alignment.get("eligible_for_sft")),
        "skip_category": skip_categories[0] if skip_categories else "",
        "warning_reasons": _json_cell(warning_reasons),
        "sft_exclusion_reasons": _json_cell(alignment.get("sft_exclusion_reasons", [])),
        "manual_review": "",
        "review_note": "",
    }


def _always_review(row):
    return (
        row.get("raw_status") in {"failed", "partial", "aligned_with_warnings"}
        or bool(row.get("oracle_repaired"))
        or row.get("relation_quality") in {"generic_fallback", "manual_required"}
        or row.get("answer_type") in UNRESOLVED_ANSWER_TYPES
        or row.get("difficulty") in {"MEDIUM", "HARD"}
        or not bool(row.get("masking_valid"))
        or not bool(row.get("eligible_for_sft"))
    )


def select_review_rows(rows, clean_sample_size=25, seed=42):
    rows = [dict(row) for row in rows]
    always_ids = {row.get("question_id", "") for row in rows if _always_review(row)}
    clean = sorted(
        (row for row in rows if row.get("question_id", "") not in always_ids),
        key=lambda row: (str(row.get("context_id", "")), str(row.get("question_id", ""))),
    )
    sample_size = min(max(0, int(clean_sample_size)), len(clean))
    sampled_ids = {
        row.get("question_id", "")
        for row in random.Random(seed).sample(clean, sample_size)
    } if sample_size else set()
    selected_ids = always_ids | sampled_ids
    seen = set()
    selected = []
    for row in rows:
        question_id = row.get("question_id", "")
        if question_id in selected_ids and question_id not in seen:
            selected.append(row)
            seen.add(question_id)
    return selected


def build_question_training_bundle(
    results,
    include_failed=False,
    review_sample_size=25,
    review_seed=42,
    sft_export_policy="strict",
):
    sft_export_policy = normalize_sft_export_policy(sft_export_policy)
    all_records = []
    all_auxiliary_records = []
    all_alignments = []
    all_raw_alignments = []
    all_plans = []
    all_skipped = []
    oracle_graphs = []
    for result in results:
        if not result.get("context_id"):
            result = dict(result)
            result["context_id"] = stable_id(result.get("text", ""), prefix="context")
        bundle = build_training_records_for_result(
            result,
            include_failed=include_failed,
            sft_export_policy=sft_export_policy,
        )
        all_records.extend(bundle["records"])
        all_auxiliary_records.extend(bundle.get("auxiliary_records", []))
        all_alignments.extend(bundle["alignments"])
        all_raw_alignments.extend(bundle["raw_alignments"])
        all_plans.extend(bundle["plans"])
        all_skipped.extend(bundle["skipped"])
        oracle_graphs.append({
            "context_id": result.get("context_id", ""),
            "title": result.get("title", ""),
            "graph": bundle["oracle_graph"],
        })

    if len(all_records) + len(all_skipped) != len(all_alignments):
        raise RuntimeError("Every QA must be exported as either an SFT record or a skipped record.")
    review_rows = select_review_rows(
        [alignment_review_row(item) for item in all_alignments],
        clean_sample_size=review_sample_size,
        seed=review_seed,
    )
    return {
        "records": all_records,
        "auxiliary_records": all_auxiliary_records,
        "alignments": all_alignments,
        "raw_alignments": all_raw_alignments,
        "plans": all_plans,
        "skipped": all_skipped,
        "review_rows": review_rows,
        "oracle_graphs": oracle_graphs,
        "metrics": _training_metrics(
            all_alignments,
            all_raw_alignments,
            all_records,
            all_plans,
            all_skipped,
            all_auxiliary_records,
            sft_export_policy=sft_export_policy,
        ),
    }


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(_normalize_export_value(row), ensure_ascii=False) + "\n")
    return path


def write_review_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=REVIEW_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(_normalize_export_value(row) for row in rows)
    return path


def save_question_training_bundle(
    results,
    sft_jsonl_path="question_sft_training.jsonl",
    auxiliary_jsonl_path=None,
    alignment_jsonl_path="qa_alignment.jsonl",
    plan_jsonl_path="question_plans.jsonl",
    oracle_graph_jsonl_path="qa_oracle_graphs.jsonl",
    metrics_json_path="question_training_metrics.json",
    skipped_jsonl_path="question_training_skipped.jsonl",
    review_csv_path="question_alignment_review.csv",
    review_sample_size=25,
    review_seed=42,
    sft_export_policy="strict",
):
    from .pipeline_config import config_manifest

    bundle = build_question_training_bundle(
        results,
        review_sample_size=review_sample_size,
        review_seed=review_seed,
        sft_export_policy=sft_export_policy,
    )
    bundle["metrics"].update(config_manifest())
    runtime_manifests = [
        result.get("runtime_manifest")
        for result in results
        if isinstance(result, dict) and result.get("runtime_manifest")
    ]
    if runtime_manifests:
        bundle["metrics"]["runtime_manifests"] = runtime_manifests[:3]
    sft_path = write_jsonl(sft_jsonl_path, bundle["records"])
    auxiliary_path = write_jsonl(auxiliary_jsonl_path, bundle["auxiliary_records"]) if auxiliary_jsonl_path else None
    alignment_path = write_jsonl(alignment_jsonl_path, bundle["alignments"])
    plan_path = write_jsonl(plan_jsonl_path, bundle["plans"])
    oracle_graph_path = write_jsonl(oracle_graph_jsonl_path, bundle["oracle_graphs"])
    skipped_path = write_jsonl(skipped_jsonl_path, bundle["skipped"])
    review_path = write_review_csv(review_csv_path, bundle["review_rows"])
    metrics_path = Path(metrics_json_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(_normalize_export_value(bundle["metrics"]), file, indent=2, ensure_ascii=False)
    return {
        "sft_jsonl_path": str(sft_path),
        **({"auxiliary_jsonl_path": str(auxiliary_path)} if auxiliary_path else {}),
        "alignment_jsonl_path": str(alignment_path),
        "plan_jsonl_path": str(plan_path),
        "oracle_graph_jsonl_path": str(oracle_graph_path),
        "skipped_jsonl_path": str(skipped_path),
        "review_csv_path": str(review_path),
        "metrics_json_path": str(metrics_path),
        "sft_record_count": int(len(bundle["records"])),
        "auxiliary_record_count": int(len(bundle["auxiliary_records"])),
        "alignment_rows": int(len(bundle["alignments"])),
        "plan_rows": int(len(bundle["plans"])),
        "skipped_training_examples": int(len(bundle["skipped"])),
        "alignment_review_rows": int(len(bundle["review_rows"])),
    }


def load_results_json(path):
    with open(path, "r", encoding="utf-8") as file:
        payload = json.load(file)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("results"), list):
        return payload["results"]
    raise ValueError("Expected a result list or an object with a results list.")
