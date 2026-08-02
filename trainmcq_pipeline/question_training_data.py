"""Build, validate, and export masked question-generation training data."""

from __future__ import annotations

from collections import Counter
import csv
from difflib import SequenceMatcher
import json
from pathlib import Path
import random
import re
import unicodedata

from .difficulty_labeling import label_alignment_difficulty
from .qa_graph_alignment import (
    answer_type_compatible_with_question_cue,
    align_qas_to_graph_result,
    graph_coverage_metrics,
    question_derived_relations_allowed,
    question_answer_type_cue,
    relation_compatible_with_question,
    relation_provenance_for,
    stable_id,
)
from .question_plan import (
    QUESTION_GENERATION_SYSTEM_PROMPT,
    build_question_plan,
    generator_input_contains_answer,
    generator_input_from_plan,
    serialize_generator_prompt,
)


ANSWER_MARKER = "[ANSWER]"
SECONDARY_ANSWER_MARKER = "[MASKED]"
ALLOWED_RELATION_QUALITIES = {"exact", "semantic", "generic_fallback", "manual_required"}
GENERIC_RELATIONS = {"attribute", "participant", "count", "date", "location"}
LOW_OVERLAP_ALLOWED_RELATIONS = {"alias_of", "death_cause"}
MIN_SEMANTIC_RELATION_SPECIFICITY_FOR_SFT = 0.50
MIN_STRICT_QUESTION_EVIDENCE_OVERLAP_FOR_SFT = 0.20
STRICT_SFT_GRAPH_ORIGIN = "raw_extractor_graph"
STRICT_ARGUMENT_BINDING_RELATIONS = {
    "alias_of",
    "born_in",
    "created_by",
    "designed_by",
    "developed_by",
    "directed_by",
    "founded_by",
    "founded_in",
    "features",
    "has_occupation",
    "headquartered_in",
    "houses",
    "instance_of",
    "located_in",
    "named_after",
    "origin_location",
    "plays_for",
    "produced_by",
    "recorded_by",
    "stars_in",
    "written_by",
}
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
    "album",
    "both",
    "company",
    "dj",
    "founded",
    "second",
    "shortened",
    "the court",
    "the company",
    "the episode",
    "the organization",
    "the group",
    "the album",
    "the band",
    "the show",
    "this tour",
    "the latter",
    "it",
    "they",
}
GENERIC_ANCHOR_WORDS = {
    "album",
    "company",
    "college",
    "distinguishes",
    "dj",
    "film",
    "founded",
    "headquarters",
    "movement",
    "reason",
    "reasons",
    "second",
    "shortened",
    "show",
    "structure",
    "village",
    "work",
}
GENERIC_ANCHOR_HEAD_WORDS = {
    "album",
    "artist",
    "college",
    "company",
    "conference",
    "court",
    "film",
    "games",
    "group",
    "headquarters",
    "hospital",
    "movement",
    "organization",
    "physicist",
    "school",
    "show",
    "structure",
    "team",
    "village",
    "work",
}
GENERIC_DEMONYM_WORDS = {
    "american",
    "australian",
    "british",
    "canadian",
    "chinese",
    "english",
    "european",
    "french",
    "german",
    "indian",
    "italian",
    "japanese",
    "mexican",
    "south",
    "spanish",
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
    r"^(?:as\s+of|according\s+to)\b|"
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
    "missing_question_focus_spans",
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
    if policy != "strict":
        raise ValueError("Only the strict raw-graph SFT export policy is supported.")
    return "strict"


def _canonical_tokens(value):
    return re.findall(r"[^\W_]+", _canonical_text(value), flags=re.UNICODE)


def _strip_diacritics(value):
    normalized = unicodedata.normalize("NFKD", str(value or ""))
    return "".join(char for char in normalized if not unicodedata.combining(char))


def _focus_match_token(value):
    return _strip_diacritics(_normalize_text(value)).casefold()


def _focus_match_tokens(value):
    tokens = []
    seen = set()
    for token in _canonical_tokens(value):
        folded = _focus_match_token(token)
        if folded and folded not in seen:
            seen.add(folded)
            tokens.append(folded)
    return tokens


def _support_acronyms(value):
    acronyms = set()
    text = re.sub(r"[_/|]+", " ", str(value or ""))
    for segment in re.split(r"[\n\r,;:.()\\[\\]{}\"'`]+", text):
        words = [
            _focus_match_token(token)
            for token in re.findall(r"[^\W_]+", segment, flags=re.UNICODE)
        ]
        words = [
            token
            for token in words
            if token and token not in QUESTION_FOCUS_STOPWORDS and token not in QUESTION_FOCUS_CONNECTORS
        ]
        for start in range(len(words)):
            for end in range(start + 2, min(len(words), start + 8) + 1):
                acronym = "".join(word[:1] for word in words[start:end] if word)
                if len(acronym) >= 3:
                    acronyms.add(acronym)
    return acronyms


def _is_acronym_focus_token(raw_token):
    raw = _normalize_text(raw_token)
    folded = _focus_match_token(raw)
    if len(folded) < 3 or len(folded) > 10:
        return False
    letters = [char for char in raw if char.isalpha()]
    return bool(letters and all(char.isupper() for char in letters))


def _focus_token_stem(token):
    token = _focus_match_token(token)
    for suffix in ("ization", "isation", "ingly", "edly", "ing", "ied", "ies", "ed", "es", "s"):
        if len(token) >= len(suffix) + 4 and token.endswith(suffix):
            if suffix == "ies":
                return token[: -len(suffix)] + "y"
            if suffix == "ied":
                return token[: -len(suffix)] + "y"
            return token[: -len(suffix)]
    return token


def _focus_tokens_close(left, right):
    if not left or not right:
        return False
    if left == right:
        return True
    if _focus_token_stem(left) == _focus_token_stem(right):
        return True
    if min(len(left), len(right)) < 5:
        return False
    return SequenceMatcher(None, left, right).ratio() >= 0.82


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


def _support_text_for_question(alignment, generator_input=None, include_titles=True):
    generator_input = generator_input or {}
    support_parts = []
    if include_titles:
        support_parts.extend([
            alignment.get("context_title", ""),
            alignment.get("title", ""),
        ])
    support_parts.extend([
        alignment.get("anchor_text", ""),
        alignment.get("target_relation", ""),
        alignment.get("evidence_sentence", ""),
    ])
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
    support_tokens = set(_focus_match_tokens(support_text))
    support_acronyms = _support_acronyms(support_text)
    raw_span_tokens = re.findall(r"[^\W_]+", str(span or ""), flags=re.UNICODE)
    span_tokens = []
    for raw_token in raw_span_tokens:
        token = _focus_match_token(raw_token)
        if token and token not in QUESTION_FOCUS_CONNECTORS and token not in QUESTION_FOCUS_STOPWORDS:
            span_tokens.append((token, raw_token))
    if not span_tokens:
        return True
    support_stems = {_focus_token_stem(token) for token in support_tokens}
    hits = 0
    for token, raw_token in span_tokens:
        if token in support_tokens or _focus_token_stem(token) in support_stems:
            hits += 1
            continue
        if _is_acronym_focus_token(raw_token) and token in support_acronyms:
            hits += 1
            continue
        if any(_focus_tokens_close(token, support_token) for support_token in support_tokens):
            hits += 1
    if hits == len(span_tokens):
        return True
    if len(span_tokens) >= 3 and hits >= len(span_tokens) - 1 and hits / len(span_tokens) >= 0.75:
        return True
    return False


def _has_malformed_support_text(alignment, generator_input=None):
    generator_input = generator_input or {}
    values = [
        alignment.get("anchor_text", ""),
        alignment.get("evidence_sentence", ""),
        *_as_list(alignment.get("supporting_evidence_sentences")),
        *_as_list(generator_input.get("masked_evidence")),
        *_as_list(generator_input.get("masked_subgraph")),
    ]
    for value in values:
        text = str(value or "")
        if not text:
            continue
        if "\ufffd" in text or re.search(r"(?:Ã.|Â.|â€|â€™|â€œ|â€�)", text):
            return True
        if re.search(r"(?:^|\s)[{[]\s*['\"]?\d+['\"]?\s*:", text):
            return True
        if re.search(r"<[^>]+\s+object\s+at\s+0x[0-9a-f]+>", text, flags=re.IGNORECASE):
            return True
    return False


def _support_contains_all_focus_tokens(support_text, span):
    support_key = _canonical_text(support_text)
    span_key = _canonical_text(span)
    if not span_key:
        return True
    if span_key in support_key:
        return True
    support_tokens = set(_focus_match_tokens(support_text))
    support_acronyms = _support_acronyms(support_text)
    raw_span_tokens = re.findall(r"[^\W_]+", str(span or ""), flags=re.UNICODE)
    span_tokens = []
    for raw_token in raw_span_tokens:
        token = _focus_match_token(raw_token)
        if token and token not in QUESTION_FOCUS_CONNECTORS and token not in QUESTION_FOCUS_STOPWORDS:
            span_tokens.append((token, raw_token))
    if not span_tokens:
        return True
    support_stems = {_focus_token_stem(token) for token in support_tokens}
    for token, raw_token in span_tokens:
        if token in support_tokens or _focus_token_stem(token) in support_stems:
            continue
        if _is_acronym_focus_token(raw_token) and token in support_acronyms:
            continue
        if any(_focus_tokens_close(token, support_token) for support_token in support_tokens):
            continue
        return False
    return True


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


def comparison_focus_missing_from_support(alignment, generator_input=None):
    if _canonical_text(alignment.get("hotpotqa_type", "")) != "comparison":
        return []
    question = alignment.get("target_question", alignment.get("question", ""))
    answer = alignment.get("answer", "")
    answer_tokens = set(_canonical_tokens(answer))
    support_text = _support_text_for_question(
        alignment,
        generator_input=generator_input,
        include_titles=False,
    )
    missing = []
    for span in _question_focus_spans(question):
        span_tokens = set(_canonical_tokens(span))
        if span_tokens and span_tokens <= answer_tokens:
            continue
        if not _support_contains_all_focus_tokens(support_text, span):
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


def _canonicalize_registered_relation_fields(item):
    relation = _normalize_text(item.get("target_relation", ""))
    if not relation:
        return item
    from .pipeline_config import canonical_relation

    info = canonical_relation(relation)
    if not info.get("mcq_enabled"):
        return item
    canonical = _normalize_text(info.get("canonical_relation", "")) or relation
    observed = _normalize_text(item.get("observed_target_relation", "")) or relation
    item["observed_target_relation"] = observed
    item["target_relation"] = canonical
    item["canonical_relation"] = canonical

    def canonicalize_path(path):
        if not isinstance(path, (list, tuple)) or len(path) < 3:
            return path
        path = list(path)
        path_info = canonical_relation(path[1])
        if path_info.get("mcq_enabled") and path_info.get("canonical_relation") == canonical:
            path[1] = canonical
        return path

    item["supporting_path"] = [
        canonicalize_path(path) for path in _as_list(item.get("supporting_path"))
    ]
    for candidate in _as_list(item.get("supporting_path_candidates")):
        if isinstance(candidate, dict):
            candidate_info = canonical_relation(candidate.get("target_relation", ""))
            if candidate_info.get("mcq_enabled"):
                candidate["target_relation"] = candidate_info.get(
                    "canonical_relation",
                    candidate.get("target_relation", ""),
                )
    return item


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
    return _canonicalize_registered_relation_fields(item)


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

    repaired = re.sub(r"\bthe only that\b", "the only one that", question, flags=re.IGNORECASE)
    if repaired != question:
        question = repaired
        reasons.append("missing_only_one_head")
    repaired = re.sub(r"\bheadquarted\b", "headquartered", question, flags=re.IGNORECASE)
    if repaired != question:
        question = repaired
        reasons.append("headquartered_spelling")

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
    return "exact"


def is_specific_anchor(alignment):
    for key in ("anchor_is_specific", "anchor_specific"):
        if key in alignment and alignment.get(key) is False:
            return False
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
    if re.match(r"^(?:a|an|the)\b", anchor):
        identifying_words = [
            word
            for word in words[1:]
            if word[:1].isupper()
            and word.casefold() not in GENERIC_DEMONYM_WORDS
            and word.casefold() not in GENERIC_ANCHOR_HEAD_WORDS
        ]
        if (
            any(word.casefold() in GENERIC_ANCHOR_HEAD_WORDS for word in words)
            and not identifying_words
        ):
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
    return _unique_reasons(reasons)


def dynamic_evidence_frame_gate_reasons(alignment):
    """Additional grounding checks for open relations promoted from raw edges.

    Dynamic relations are useful coverage only when named question focus is
    present in the supporting evidence rather than only in a page title.  The
    relation particle itself is checked in ``relation_compatible_with_question``;
    this layer keeps the grounding provenance explicit without requiring a
    temporal/event anchor to duplicate every word in the question.
    """
    if not bool(alignment.get("dynamic_evidence_relation")):
        return []
    if _normalize_text(alignment.get("relation_source", "")) != "raw_evidence_frame_projection":
        return ["dynamic_evidence_relation_untrusted_source"]

    question = alignment.get("target_question", alignment.get("question", ""))
    reasons = []
    evidence_parts = [
        _normalize_text(value)
        for value in [
            *_as_list(alignment.get("supporting_evidence_sentences")),
            alignment.get("evidence_sentence", ""),
        ]
        if _normalize_text(value)
    ]
    evidence_text = " ".join(dict.fromkeys(evidence_parts))
    answer_tokens = set(_canonical_tokens(alignment.get("answer", "")))
    for span in _question_focus_spans(question):
        span_tokens = set(_canonical_tokens(span))
        if span_tokens and span_tokens <= answer_tokens:
            continue
        if not _support_contains_all_focus_tokens(evidence_text, span):
            reasons.append("dynamic_evidence_question_focus_missing")
            break
    return _unique_reasons(reasons)


def compositional_query_gate_reasons(alignment):
    """Validate a graph-derived relation composition without a synthetic label."""

    from .pipeline_config import canonical_relation

    paths = [
        list(path[:3])
        for path in _as_list(alignment.get("supporting_path"))
        if isinstance(path, (list, tuple)) and len(path) >= 3
    ]
    reasons = []
    if len(paths) < 2 or len(_as_list(alignment.get("supporting_edge_ids"))) < 2:
        reasons.append("compositional_query_requires_two_facts")
    if alignment.get("supporting_subgraph_connected") is False:
        reasons.append("compositional_query_disconnected")
    answer = alignment.get("answer", "")
    answer_incident_paths = [
        path for path in paths
        if _answer_matches_path_endpoint(answer, path[0], alignment)
        or _answer_matches_path_endpoint(answer, path[2], alignment)
    ]
    intersection_composition = len(answer_incident_paths) >= 2
    if (
        paths
        and not intersection_composition
        and not _answer_matches_path_endpoint(answer, paths[-1][2], alignment)
    ):
        reasons.append("compositional_answer_not_final_endpoint")
    anchor = _normalize_text(alignment.get("anchor_text", ""))
    if paths and anchor and _canonical_text(anchor) != _canonical_text(paths[0][0]):
        reasons.append("compositional_anchor_not_root_endpoint")

    relations = [_canonical_relation_id(path[1]) for path in paths]
    if any(not canonical_relation(relation).get("mcq_enabled") for relation in relations):
        reasons.append("compositional_path_has_unregistered_relation")
    declared_relations = [
        _canonical_relation_id(value)
        for value in _as_list(alignment.get("reasoning_relations"))
    ]
    if declared_relations and declared_relations != relations:
        reasons.append("compositional_relation_sequence_mismatch")

    question = alignment.get("target_question", alignment.get("question", ""))
    if relations and not any(
        relation_compatible_with_question(
            relation,
            question,
            relation_direction="answer_is_object",
            observed_predicate=relation,
        )
        for relation in relations
    ):
        reasons.append("compositional_question_intent_mismatch")
    if not alignment.get("supporting_provenance_complete"):
        reasons.append("compositional_provenance_incomplete")
    return _unique_reasons(reasons)


def strict_sft_gate_reasons(
    alignment,
    generator_input=None,
    export_policy="strict",
    *,
    require_raw_graph_origin=True,
):
    """Reject rows that do not satisfy the strict SFT evidence contract.

    ``require_raw_graph_origin`` is disabled only by seed preflight. That stage
    checks whether an answer-bearing sentence has an extractable relation; the
    final exported SFT row always keeps the default and must come from the raw
    inference graph.
    """
    normalize_sft_export_policy(export_policy)
    generator_input = generator_input or {}
    reasons = []
    compositional_query = bool(alignment.get("compositional_query"))
    raw_status = _canonical_text(alignment.get("raw_status", alignment.get("status", ""))).replace(" ", "_")

    graph_origin = _normalize_text(alignment.get("graph_origin", ""))
    if raw_status and raw_status != "aligned":
        reasons.append("raw_alignment_not_clean")
    if (
        require_raw_graph_origin
        and graph_origin
        and graph_origin != STRICT_SFT_GRAPH_ORIGIN
    ):
        reasons.append("unsupported_graph_origin")

    overlap = _question_evidence_overlap(alignment)
    relation = _canonical_text(alignment.get("target_relation", "")).replace(" ", "_")
    if (
        overlap is not None
        and overlap < MIN_STRICT_QUESTION_EVIDENCE_OVERLAP_FOR_SFT
        and relation not in LOW_OVERLAP_ALLOWED_RELATIONS
    ):
        reasons.append("low_question_evidence_overlap")

    if alignment.get("supporting_subgraph_connected") is False:
        reasons.append("supporting_subgraph_disconnected")
    if alignment.get("supporting_evidence_complete") is False:
        reasons.append("supporting_evidence_incomplete")
    if alignment.get("supporting_title_coverage_complete") is False:
        reasons.append("supporting_title_coverage_incomplete")
    if _has_malformed_support_text(alignment, generator_input=generator_input):
        reasons.append("malformed_support_text")
    if not compositional_query and not _relation_answer_slot_type_compatible(alignment):
        reasons.append("answer_type_relation_slot_mismatch")
    if not compositional_query and not _relation_anchor_slot_type_compatible(alignment):
        reasons.append("anchor_type_relation_slot_mismatch")
    if compositional_query:
        reasons.extend(compositional_query_gate_reasons(alignment))
    elif relation and not relation_compatible_with_question(
        relation,
        alignment.get("target_question", alignment.get("question", "")),
        relation_direction=alignment.get("relation_direction", ""),
        observed_predicate=alignment.get("observed_target_relation", relation),
        dynamic_evidence_relation=bool(alignment.get("dynamic_evidence_relation")),
    ):
        reasons.append("question_relation_intent_mismatch")
    reasons.extend(dynamic_evidence_frame_gate_reasons(alignment))
    cue_type, cue_confidence = question_answer_type_cue(
        alignment.get("target_question", alignment.get("question", ""))
    )
    if (
        cue_type
        and cue_confidence >= 0.88
        and not answer_type_compatible_with_question_cue(
            alignment.get("answer_type", ""),
            cue_type,
        )
    ):
        reasons.append("answer_type_question_cue_mismatch")
    if _target_relation_paths(alignment):
        if not _alignment_direction_matches_supporting_path(alignment):
            reasons.append("answer_direction_path_mismatch")
        elif not _alignment_relation_arguments_supported(alignment):
            reasons.append("relation_argument_evidence_mismatch")

    try:
        title_masked_occurrences = int(generator_input.get("context_title_masked_occurrences", 0) or 0)
    except (TypeError, ValueError):
        title_masked_occurrences = 0
    if title_masked_occurrences:
        if not _title_masked_relation_has_evidence_support(alignment):
            reasons.append("title_answer_collision_relation_unsupported")

    has_question_support = bool(
        _as_list(alignment.get("supporting_path"))
        or _normalize_text(alignment.get("anchor_text", ""))
        or _normalize_text(alignment.get("evidence_sentence", ""))
    )
    if has_question_support:
        missing_focus = missing_question_focus_spans(alignment, generator_input=generator_input)
        alignment["missing_question_focus_spans"] = missing_focus
        if missing_focus:
            reasons.append("question_focus_missing_from_support")
        comparison_missing_focus = comparison_focus_missing_from_support(
            alignment,
            generator_input=generator_input,
        )
        alignment["comparison_focus_missing_spans"] = comparison_missing_focus
        if comparison_missing_focus:
            reasons.append("comparison_focus_missing_from_support")
    else:
        alignment["missing_question_focus_spans"] = []
        alignment["comparison_focus_missing_spans"] = []
    return _unique_reasons(reasons)


def _accepts_resolved_concept_answer(alignment, relation_quality):
    if relation_quality not in {"exact", "semantic"}:
        return False
    if alignment.get("graph_origin") != STRICT_SFT_GRAPH_ORIGIN:
        return False
    answer = _normalize_text(alignment.get("answer", ""))
    if len(answer) < 3 or not any(char.isalnum() for char in answer):
        return False
    if _normalize_text(alignment.get("target_relation", "")).casefold() in GENERIC_RELATIONS:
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
    """Validate one gold marker plus safely scrubbed auxiliary evidence."""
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
    if (
        evidence_occurrences == 1
        and original_evidence
        and answer
        and evidence_lines
    ):
        restored = evidence_lines[0].replace(ANSWER_MARKER, answer, 1)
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


RELATION_EVIDENCE_TOKEN_STOPWORDS = {
    "about",
    "after",
    "and",
    "are",
    "before",
    "being",
    "been",
    "for",
    "from",
    "has",
    "have",
    "into",
    "that",
    "the",
    "this",
    "was",
    "were",
    "with",
}
INSTANCE_TYPE_WORDS = {
    "actor",
    "actress",
    "album",
    "artist",
    "author",
    "band",
    "book",
    "city",
    "club",
    "company",
    "composer",
    "country",
    "director",
    "film",
    "goaltender",
    "group",
    "league",
    "magazine",
    "musician",
    "novel",
    "organization",
    "organisation",
    "person",
    "player",
    "producer",
    "publication",
    "singer",
    "song",
    "team",
    "writer",
}
CREATION_RELATIONS = {
    "created_by",
    "written_by",
    "directed_by",
    "produced_by",
    "composed_by",
    "designed_by",
    "invented_by",
    "founded_by",
    "discovered_by",
}
RELATION_PASSIVE_BY_VERBS = {
    "created_by": ("created", "made", "painted", "drawn", "illustrated"),
    "written_by": ("written", "authored", "penned", "co-written"),
    "directed_by": ("directed", "co-directed"),
    "produced_by": ("produced", "co-produced"),
    "composed_by": ("composed",),
    "designed_by": ("designed",),
    "invented_by": ("invented", "patented"),
    "founded_by": ("founded", "established", "co-founded"),
    "discovered_by": ("discovered", "identified"),
    "developed_by": ("developed", "built", "constructed"),
}
RELATION_ACTIVE_VERBS = {
    "created_by": ("created", "made", "painted", "drew", "illustrated"),
    "written_by": ("wrote", "authored", "penned", "co-wrote"),
    "directed_by": ("directed", "co-directed"),
    "produced_by": ("produced", "co-produced"),
    "composed_by": ("composed",),
    "designed_by": ("designed",),
    "invented_by": ("invented", "patented"),
    "founded_by": ("founded", "established", "co-founded"),
    "discovered_by": ("discovered", "identified"),
    "developed_by": ("developed", "built", "constructed"),
}
CREATION_CREDIT_ROLES = (
    "animator",
    "artist",
    "author",
    "composer",
    "designer",
    "director",
    "filmmaker",
    "illustrator",
    "painter",
    "producer",
    "writer",
)
RELATION_TYPE_ALIASES = {
    "GPE": "LOCATION",
    "LOC": "LOCATION",
    "FAC": "FACILITY",
    "ORG": "ORGANIZATION",
    "DATE": "DATE_TIME",
    "TIME": "DATE_TIME",
    "CARDINAL": "NUMBER",
    "QUANTITY": "NUMBER",
    "PERCENT": "NUMBER",
    "MONEY": "NUMBER",
    "NORP": "LOCATION",
}
NAMED_ENTITY_ANSWER_TYPES = {
    "DATE_TIME",
    "FACILITY",
    "LOCATION",
    "ORGANIZATION",
    "PERSON",
    "WORK_OF_ART",
}


def _relation_evidence_text(alignment):
    return _normalize_text(alignment.get("evidence_sentence", ""))


def _relation_support_tokens(*values):
    tokens = set()
    for value in values:
        for token in _focus_match_tokens(str(value or "").replace("_", " ")):
            stem = _focus_token_stem(token)
            if len(stem) >= 3 and stem not in RELATION_EVIDENCE_TOKEN_STOPWORDS:
                tokens.add(stem)
    return tokens


def _relation_text_has_token_support(alignment, evidence):
    relation_tokens = _relation_support_tokens(
        alignment.get("observed_target_relation", ""),
        alignment.get("target_relation", ""),
        alignment.get("canonical_relation", ""),
    )
    evidence_tokens = _relation_support_tokens(evidence)
    return bool(relation_tokens & evidence_tokens)


def _regex_alt(values):
    return "|".join(re.escape(value).replace(r"\ ", r"\s+") for value in values)


def _phrase_spans(text, phrase):
    text = str(text or "")
    phrase = _normalize_text(phrase)
    if not text or not phrase:
        return []
    return [
        match.span()
        for match in re.finditer(rf"(?<!\w){re.escape(phrase)}(?!\w)", text, flags=re.IGNORECASE)
    ]


def _phrases_close(text, left, right, max_chars=180):
    if not left or not right:
        return False
    for left_start, left_end in _phrase_spans(text, left):
        for right_start, right_end in _phrase_spans(text, right):
            gap = max(right_start - left_end, left_start - right_end, 0)
            if gap <= max_chars:
                return True
    return False


def _normalized_relation_answer_type(value):
    value = _normalize_text(value).upper()
    return RELATION_TYPE_ALIASES.get(value, value)


def _type_matches_relation_slot(answer_type, expected_types):
    answer_type = _normalized_relation_answer_type(answer_type)
    expected = {_normalized_relation_answer_type(value) for value in expected_types or []}
    if not answer_type or answer_type in UNRESOLVED_ANSWER_TYPES or not expected:
        return True
    if answer_type in expected:
        return True
    if "ENTITY" in expected:
        return answer_type not in {"DATE_TIME", "NUMBER"}
    if "CONCEPT" in expected:
        return answer_type not in NAMED_ENTITY_ANSWER_TYPES
    if answer_type == "FACILITY" and "LOCATION" in expected:
        return True
    if answer_type == "BODY_OF_WATER" and "LOCATION" in expected:
        return True
    if answer_type == "PERCENT" and "NUMBER" in expected:
        return True
    return False


def _relation_answer_slot_type_compatible(alignment):
    from .pipeline_config import canonical_relation

    relation = _normalize_text(alignment.get("target_relation", ""))
    if not relation:
        return True
    info = canonical_relation(relation)
    if not info.get("mcq_enabled"):
        return True
    direction = _canonical_text(alignment.get("relation_direction", "")).replace(" ", "_")

    if direction == "answer_is_subject":
        expected = info.get("relation_domain", [])
    elif direction == "answer_is_object":
        expected = info.get("relation_range", [])
    else:
        return True
    return _type_matches_relation_slot(alignment.get("answer_type", ""), expected)


def _relation_anchor_slot_type_compatible(alignment):
    from .pipeline_config import canonical_relation

    relation = _normalize_text(alignment.get("target_relation", ""))
    if not relation:
        return True
    info = canonical_relation(relation)
    if not info.get("mcq_enabled"):
        return True
    direction = _canonical_text(alignment.get("relation_direction", "")).replace(" ", "_")
    if direction == "answer_is_subject":
        expected = info.get("relation_range", [])
    elif direction == "answer_is_object":
        expected = info.get("relation_domain", [])
    else:
        return True
    anchor_type = _normalized_relation_answer_type(alignment.get("anchor_type", ""))
    if anchor_type and anchor_type not in UNRESOLVED_ANSWER_TYPES:
        return _type_matches_relation_slot(anchor_type, expected)
    normalized_expected = {
        _normalized_relation_answer_type(value)
        for value in expected or []
    }
    if not normalized_expected or normalized_expected & {"CONCEPT", "ENTITY"}:
        return True

    anchor = _normalize_text(alignment.get("anchor_text", ""))
    anchor_key = anchor.casefold()
    lexical_patterns = {
        "WORK_OF_ART": (
            r"\b(?:album|book|episode|film|movie|novel|painting|play|poem|"
            r"series|show|song|work)\b"
        ),
        "ORGANIZATION": (
            r"\b(?:association|band|club|college|company|conference|council|"
            r"foundation|group|organization|school|team|university)\b"
        ),
        "PERSON": (
            r"\b(?:actor|actress|artist|author|composer|director|engineer|"
            r"founder|physicist|player|president|producer|singer|writer)\b"
        ),
        "LOCATION": (
            r"\b(?:borough|city|country|county|island|location|province|"
            r"region|state|town|village)\b"
        ),
        "FACILITY": r"\b(?:airport|arena|building|hospital|stadium|station|venue)\b",
    }
    if any(
        expected_type in normalized_expected
        and re.search(pattern, anchor_key, flags=re.IGNORECASE)
        for expected_type, pattern in lexical_patterns.items()
    ):
        return True
    content_words = [
        word for word in re.findall(r"[^\W_]+", anchor, flags=re.UNICODE)
        if word.casefold() not in {"a", "an", "the", "of", "and"}
    ]
    return bool(
        content_words
        and len(content_words) <= 8
        and all(word[:1].isupper() or word.isupper() or word.isdigit() for word in content_words)
    )


def _canonical_relation_id(value):
    from .pipeline_config import canonical_relation

    info = canonical_relation(value)
    if info.get("relation_registered"):
        return _normalize_text(info.get("canonical_relation", "")).casefold().replace(" ", "_")
    return _normalize_text(value).casefold().replace(" ", "_")


def _answer_matches_path_endpoint(answer, endpoint, alignment=None):
    answer = _normalize_text(answer)
    endpoint = _normalize_text(endpoint)
    if not answer or not endpoint:
        return False
    aliases = [
        _normalize_text(value)
        for value in _as_list((alignment or {}).get("answer_aliases"))
        if _normalize_text(value)
    ]
    if any(_canonical_text(alias) == _canonical_text(endpoint) for alias in aliases):
        return True
    if not _contains_phrase(endpoint, answer) and _canonical_text(answer) != _canonical_text(endpoint):
        return False
    if _canonical_text(answer) == _canonical_text(endpoint):
        return True

    answer_tokens = _canonical_tokens(answer)
    endpoint_tokens = _canonical_tokens(endpoint)
    if (
        len(endpoint_tokens) > len(answer_tokens) + 3
        or re.search(r"\b(?:and|or)\b", endpoint, flags=re.IGNORECASE)
    ):
        return False

    span = (alignment or {}).get("evidence_answer_span", {}) or {}
    if not span.get("valid"):
        return True
    evidence = _normalize_text(
        span.get("evidence_text", "")
        or span.get("processed_evidence", "")
        or (alignment or {}).get("evidence_sentence", "")
    )
    try:
        answer_start = int(span.get("local_answer_start"))
        answer_end = int(span.get("local_answer_end"))
    except (TypeError, ValueError):
        return False
    return any(
        start <= answer_start and answer_end <= end
        for start, end in _phrase_spans(evidence, endpoint)
    )


def _target_relation_paths(alignment):
    target_relation = _canonical_relation_id(alignment.get("target_relation", ""))
    paths = []
    for path in _as_list(alignment.get("supporting_path")):
        if not isinstance(path, (list, tuple)) or len(path) < 3:
            continue
        if _canonical_relation_id(path[1]) != target_relation:
            continue
        paths.append([_normalize_text(path[0]), target_relation, _normalize_text(path[2])])
    return paths


def _alignment_direction_matches_supporting_path(alignment):
    paths = _target_relation_paths(alignment)
    if not paths:
        return False
    answer = alignment.get("answer", "")
    direction = _canonical_text(alignment.get("relation_direction", "")).replace(" ", "_")
    if direction == "answer_is_subject":
        return any(_answer_matches_path_endpoint(answer, path[0], alignment) for path in paths)
    if direction == "answer_is_object":
        return any(_answer_matches_path_endpoint(answer, path[2], alignment) for path in paths)
    return False


def _alignment_relation_arguments_supported(alignment):
    relation = _canonical_relation_id(alignment.get("target_relation", ""))
    if relation not in STRICT_ARGUMENT_BINDING_RELATIONS:
        return True
    from .semantic_validation import relation_evidence_support

    answer = alignment.get("answer", "")
    answer_type = alignment.get("answer_type", "")
    direction = _canonical_text(alignment.get("relation_direction", "")).replace(" ", "_")
    evidence_values = [
        _normalize_text(value)
        for value in [
            alignment.get("evidence_sentence", ""),
            *_as_list(alignment.get("supporting_evidence_sentences")),
        ]
        if _normalize_text(value)
    ]
    for subject, predicate, obj in _target_relation_paths(alignment):
        endpoint = subject if direction == "answer_is_subject" else obj
        if not _answer_matches_path_endpoint(answer, endpoint, alignment):
            continue
        for evidence in evidence_values:
            triple = {
                "subject": subject,
                "predicate": predicate,
                "object": obj,
                "evidence": evidence,
            }
            if direction == "answer_is_subject":
                triple["subject_type"] = answer_type
                triple["object_type"] = alignment.get("anchor_type", "")
            elif direction == "answer_is_object":
                triple["object_type"] = answer_type
                triple["subject_type"] = alignment.get("anchor_type", "")
            supported, _, _ = relation_evidence_support(triple)
            if supported:
                return True
    return False


def _looks_like_instance_type(value):
    raw = _normalize_text(value)
    key_tokens = set(_focus_match_tokens(raw))
    if key_tokens & INSTANCE_TYPE_WORDS:
        return True
    if re.match(r"^(?:a|an|the|former|current|first|second|third|[a-z]+-[a-z]+)\b", raw):
        return True
    words = re.findall(r"[^\W_]+", raw, flags=re.UNICODE)
    if not words:
        return False
    properish = [
        word
        for word in words
        if word[:1].isupper()
        and _focus_match_token(word) not in QUESTION_FOCUS_CONNECTORS
    ]
    return len(properish) < len(words)


def _creation_relation_has_answer_support(relation, evidence, answer):
    if not answer:
        return False
    answer_pattern = re.escape(answer)
    role_alt = _regex_alt(CREATION_CREDIT_ROLES)
    passive_verbs = RELATION_PASSIVE_BY_VERBS.get(relation, ())
    if passive_verbs:
        passive_alt = _regex_alt(passive_verbs)
        if re.search(
            rf"\b(?:{passive_alt})\s+by\s+(?:(?:{role_alt})\s+)?{answer_pattern}\b",
            evidence,
            flags=re.IGNORECASE,
        ):
            return True

    active_verbs = RELATION_ACTIVE_VERBS.get(relation, ())
    if active_verbs:
        active_alt = _regex_alt(active_verbs)
        if re.search(
            rf"\b{answer_pattern}\b(?:\s*,\s*(?:a|an|the)\s+[^,.;]{{1,80}}\s*,)?\s+"
            rf"(?:{active_alt})\b",
            evidence,
            flags=re.IGNORECASE,
        ):
            return True

    if relation in {"created_by", "written_by"} and re.search(
        rf"\bby\s+(?:(?:writer|artist|author|illustrator|painter)\s+)?{answer_pattern}\b",
        evidence,
        flags=re.IGNORECASE,
    ):
        return True

    if relation == "created_by" and re.search(
        rf"\b{answer_pattern}(?:'|\u2019)s\s+"
        rf"(?:(?:first|second|third|fourth|debut|solo|studio|artist)\s+){{0,5}}"
        rf"(?:album|ep|single|book|novel|film|movie|play|song|work)\b",
        evidence,
        flags=re.IGNORECASE,
    ):
        return True

    if relation == "created_by" and re.search(
        rf"\b(?:artist|painter|illustrator)\s+{answer_pattern}\s+executed\b",
        evidence,
        flags=re.IGNORECASE,
    ):
        return True

    return False


def _alias_relation_has_support(evidence, answer, anchor):
    if not answer or not anchor:
        return False
    answer_pattern = re.escape(answer)
    anchor_pattern = re.escape(anchor)
    alias_cues = (
        r"known\s+as|commonly\s+known\s+as|also\s+known\s+as|called|meaning|means|"
        r"translated?\s+as|translates?\s+to|referred\s+to\s+as|nickname|"
        r"abbreviation|acronym|stand(?:s)?\s+for"
    )
    parenthetical_patterns = (
        rf"\b{answer_pattern}\b\s*\([^)]{{0,160}}\b{anchor_pattern}\b[^)]{{0,160}}\)",
        rf"\b{anchor_pattern}\b\s*\([^)]{{0,160}}\b{answer_pattern}\b[^)]{{0,160}}\)",
    )
    if any(re.search(pattern, evidence, flags=re.IGNORECASE) for pattern in parenthetical_patterns):
        return True
    cue_patterns = (
        rf"\b{answer_pattern}\b[^.;]{{0,140}}\b(?:{alias_cues})\b[^.;]{{0,140}}\b{anchor_pattern}\b",
        rf"\b{anchor_pattern}\b[^.;]{{0,140}}\b(?:{alias_cues})\b[^.;]{{0,140}}\b{answer_pattern}\b",
    )
    if any(re.search(pattern, evidence, flags=re.IGNORECASE) for pattern in cue_patterns):
        return True
    if _phrases_close(evidence, answer, anchor, max_chars=120) and re.search(
        rf"\b(?:{alias_cues})\b",
        evidence,
        flags=re.IGNORECASE,
    ):
        return True
    return False


def _generic_relation_has_answer_support(alignment, evidence, answer, anchor):
    if not answer or not _contains_phrase(evidence, answer):
        return False
    if anchor and not _phrases_close(evidence, answer, anchor, max_chars=260):
        return False
    return _relation_text_has_token_support(alignment, evidence)


def _title_masked_relation_has_evidence_support(alignment):
    """Extra guard for rows whose page title had to be masked to avoid leakage."""
    relation = _canonical_text(alignment.get("target_relation", "")).replace(" ", "_")
    evidence = _relation_evidence_text(alignment)
    if not relation or not evidence:
        return False

    evidence_key = _canonical_text(evidence)
    evidence_fold = _normalize_text(evidence).casefold()
    answer = _normalize_text(alignment.get("answer", ""))
    anchor = _normalize_text(alignment.get("anchor_text", ""))

    if alignment.get("compositional_query"):
        paths = [
            path for path in _as_list(alignment.get("supporting_path"))
            if isinstance(path, (list, tuple)) and len(path) >= 3
        ]
        return bool(
            len(paths) >= 2
            and alignment.get("supporting_subgraph_connected") is not False
            and answer
            and _contains_phrase(evidence, answer)
        )

    if relation in CREATION_RELATIONS:
        return _creation_relation_has_answer_support(relation, evidence, answer)

    if relation == "alias_of":
        return _alias_relation_has_support(evidence, answer, anchor)

    if relation == "instance_of" and answer and anchor:
        if (
            _contains_phrase(evidence, answer)
            and _contains_phrase(evidence, anchor)
            and _looks_like_instance_type(anchor)
            and re.search(r"\b(?:is|are|was|were|became|become|being)\b|[,()]", evidence_fold)
        ):
            return True

    if _generic_relation_has_answer_support(alignment, evidence, answer, anchor):
        return True

    if relation == "has_part" and re.search(
        r"\b(?:include|includes|included|comprise|comprised|comprises|"
        r"consist|consists|contains?|made up)\b",
        evidence_key,
    ):
        return True

    return False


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
      it reliably.  The sole exception is an explicitly marked dependency frame
      derived from the answer-bearing evidence sentence; that path has its own
      provenance and question-surface audit.
    """
    from .pipeline_config import canonical_relation, get_pipeline_config

    reasons = []
    provenance = _normalize_text(alignment.get("relation_provenance", "")).casefold()
    if not provenance:
        provenance = relation_provenance_for(alignment.get("relation_source", ""))
    if provenance == "question_derived" and not question_derived_relations_allowed():
        reasons.append("question_derived_relation")

    if alignment.get("compositional_query"):
        if _normalize_text(alignment.get("relation_source", "")) != "graph_path_composition":
            reasons.append("untrusted_compositional_relation_source")
        return reasons

    sft_config = get_pipeline_config().get("sft", {}) or {}
    if sft_config.get("require_registered_relation", False):
        relation = _normalize_text(alignment.get("target_relation", ""))
        dynamic_evidence_relation = bool(
            alignment.get("dynamic_evidence_relation")
            and provenance == "evidence_only"
            and sft_config.get("allow_dynamic_evidence_relations", False)
        )
        if relation and not canonical_relation(relation)["mcq_enabled"] and not dynamic_evidence_relation:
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
    if _as_list(alignment.get("missing_context_supporting_titles")):
        reasons.append("hotpot_supporting_context_incomplete")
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
    if relation_quality == "generic_fallback":
        reasons.append("generic_relation")
    elif relation_quality == "manual_required":
        reasons.append("low_relation_quality")
    elif relation_quality == "semantic":
        confidence = alignment.get("relation_confidence", alignment.get("repair_confidence"))
        if not semantic_relation_confidence_ok(alignment, confidence):
            reasons.append("low_relation_confidence")
        reasons.extend(semantic_relation_quality_gate_reasons(alignment))

    answer_type = _normalize_text(plan_dict.get("answer_type", alignment.get("answer_type", ""))).upper()
    if answer_type in UNRESOLVED_ANSWER_TYPES:
        if not _accepts_resolved_concept_answer(alignment, relation_quality):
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
    if plan_dict and not bool(plan_dict.get("plan_valid", False)):
        reasons.append("question_plan_invalid")
        reasons.extend(_as_list(plan_dict.get("rejection_reasons")))
    if gold_question_contains_answer(alignment):
        reasons.append("gold_question_contains_answer")
    if not masking.get("masking_valid"):
        masking_evaluated = masking.get("masking_evaluated", alignment.get("masking_evaluated"))
        if masking_evaluated is False:
            reasons.append("masking_not_evaluated")
        else:
            reasons.append("answer_mask_failed")
        reasons.extend(_as_list(masking.get("masking_reasons")))

    if alignment.get("eligible_for_sft") is False:
        upstream_reasons = _as_list(alignment.get("sft_exclusion_reasons"))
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
    "unsupported_graph_origin",
    "answer_direction_path_mismatch",
    "supporting_subgraph_disconnected",
    "supporting_evidence_incomplete",
}
CONTEXT_SKIP_REASONS = {
    "comparison_focus_missing_from_support",
    "hotpot_supporting_context_incomplete",
    "low_question_evidence_overlap",
    "question_focus_missing_from_support",
    "supporting_title_coverage_incomplete",
    "malformed_support_text",
    "title_answer_collision_relation_unsupported",
}
RELATION_SKIP_REASONS = {
    "dynamic_evidence_question_focus_missing",
    "dynamic_evidence_relation_untrusted_source",
    "generic_relation",
    "low_relation_quality",
    "low_relation_confidence",
    "low_relation_specificity",
    "low_question_evidence_overlap",
    "question_relation_intent_mismatch",
    "relation_argument_evidence_mismatch",
}
TYPE_TASK_SKIP_REASONS = {
    "answer_type_relation_slot_mismatch",
    "answer_type_question_cue_mismatch",
    "anchor_type_relation_slot_mismatch",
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
    """Record the raw extractor support used to create the SFT row."""
    raw_status = alignment.get("raw_status", alignment.get("status", ""))
    raw_score = alignment.get("raw_alignment_score", alignment.get("alignment_score", 0.0))
    return {
        "raw": {
            "status": raw_status,
            "status_source": alignment.get("raw_status_source", ""),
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
            "supporting_evidence_ids": alignment.get("supporting_evidence_ids", []),
            "supporting_document_ids": alignment.get("supporting_document_ids", []),
            "supporting_document_titles": alignment.get("supporting_document_titles", []),
            "supporting_document_count": alignment.get("supporting_document_count", 0),
            "supporting_provenance_complete": bool(alignment.get("supporting_provenance_complete")),
            "supporting_subgraph_strategy": alignment.get("supporting_subgraph_strategy", ""),
            "supporting_subgraph_connected": alignment.get("supporting_subgraph_connected"),
            "supporting_evidence_complete": alignment.get("supporting_evidence_complete"),
            "supporting_title_coverage_complete": alignment.get("supporting_title_coverage_complete"),
            "covered_supporting_titles": alignment.get("covered_supporting_titles", []),
            "missing_supporting_titles": alignment.get("missing_supporting_titles", []),
        },
    }


def _supporting_edge_provenance(alignment):
    edge_ids = _as_list(
        alignment.get("raw_supporting_edge_ids")
        or alignment.get("supporting_edge_ids")
        or []
    )
    relation_provenance = (
        alignment.get("relation_provenance", "")
        or relation_provenance_for(alignment.get("relation_source", ""))
    )
    return [
        {
            "edge_id": edge_id,
            "edge_origin": "raw_extractor",
            "source_family": alignment.get("relation_source", "") or "extractor_edge",
            "question_derived": relation_provenance == "question_derived",
        }
        for edge_id in edge_ids
    ]


def build_sft_record(plan, alignment, generator_input, sft_export_policy="strict"):
    sft_export_policy = normalize_sft_export_policy(sft_export_policy)
    plan_dict = plan.to_dict() if hasattr(plan, "to_dict") else dict(plan)
    target_question = alignment.get("target_question", alignment.get("question", ""))
    target_domain = _normalize_text(alignment.get("domain", ""))
    hidden_surfaces = [alignment.get("answer", ""), *(_as_list(alignment.get("answer_aliases")))]
    if any(surface and _contains_phrase(target_domain, surface) for surface in hidden_surfaces):
        target_domain = ""
    if not target_domain and plan_dict.get("compositional_query"):
        relations = [
            _normalize_text(value).replace("_", " ")
            for value in _as_list(plan_dict.get("reasoning_relations"))
            if _normalize_text(value)
        ]
        target_domain = " and ".join(relations)
    target_domain = target_domain or _normalize_text(
        plan_dict.get("target_relation", "").replace("_", " ")
    ) or "general knowledge"
    return {
        "id": plan_dict.get("question_id", ""),
        "task": "GENERATE_ENGLISH_QUESTION",
        "question_type": plan_dict.get("question_type", ""),
        "question_type_source": plan_dict.get("question_type_source", ""),
        "question_type_confidence": plan_dict.get("question_type_confidence", 0.0),
        "difficulty": plan_dict.get("difficulty", ""),
        "answer_type": plan_dict.get("answer_type", ""),
        "target_relation": plan_dict.get("target_relation", ""),
        "compositional_query": bool(plan_dict.get("compositional_query")),
        "reasoning_relations": list(plan_dict.get("reasoning_relations", []) or []),
        "anchor": generator_input.get("anchor", ""),
        "masked_subgraph": generator_input.get("masked_subgraph", []),
        "masked_evidence": generator_input.get("masked_evidence", []),
        "constraints": generator_input.get("constraints", {}),
        "system_prompt": QUESTION_GENERATION_SYSTEM_PROMPT,
        "prompt": serialize_generator_prompt(generator_input),
        "target_question": target_question,
        "target_text": json.dumps(
            {"question": target_question, "domain": target_domain},
            ensure_ascii=False,
            separators=(",", ":"),
        ),
        "output_contract": "question_json_v2",
        "validator_metadata": {
            "target_answer": alignment.get("answer", ""),
            "answer_node_id": alignment.get("answer_node_id", ""),
            "answer_aliases": alignment.get("answer_aliases", []),
            "rejected_mask_aliases": alignment.get("rejected_mask_aliases", []),
            "supporting_edge_ids": alignment.get("supporting_edge_ids", []),
            "supporting_edge_count": len(_as_list(alignment.get("supporting_edge_ids"))),
            "supporting_evidence_ids": alignment.get("supporting_evidence_ids", []),
            "supporting_document_ids": alignment.get("supporting_document_ids", []),
            "supporting_document_titles": alignment.get("supporting_document_titles", []),
            "supporting_document_count": alignment.get("supporting_document_count", 0),
            "supporting_provenance_complete": bool(alignment.get("supporting_provenance_complete")),
            "question_plan_valid": bool(plan_dict.get("plan_valid")),
            "question_plan_rejection_reasons": plan_dict.get("rejection_reasons", []),
            "difficulty_proof": plan_dict.get("difficulty_proof", {}),
            "distractor_policy": plan_dict.get("distractor_policy", ""),
            "supporting_subgraph_strategy": alignment.get("supporting_subgraph_strategy", ""),
            "context_id": alignment.get("context_id", ""),
            "context_title": alignment.get("context_title", alignment.get("title", "")),
            "prompt_context_title": generator_input.get("context_title", ""),
            "context_title_masked_occurrences": generator_input.get("context_title_masked_occurrences", 0),
            "source": alignment.get("dataset_source", alignment.get("source", "")),
            "hotpotqa_level": alignment.get("hotpotqa_level", ""),
            "hotpotqa_type": alignment.get("hotpotqa_type", ""),
            "sampling_difficulty": alignment.get("sampling_difficulty", ""),
            "sampling_difficulty_source": alignment.get("sampling_difficulty_source", ""),
            "difficulty_source": alignment.get("difficulty_source", ""),
            "graph_difficulty": alignment.get("graph_difficulty", ""),
            "relation_quality": alignment.get("relation_quality", ""),
            "raw_status": alignment.get("raw_status", alignment.get("status", "")),
            "raw_status_source": alignment.get("raw_status_source", ""),
            "observed_target_relation": alignment.get("observed_target_relation", alignment.get("target_relation", "")),
            "relation_source": alignment.get("relation_source", ""),
            "relation_provenance": (
                alignment.get("relation_provenance", "")
                or relation_provenance_for(alignment.get("relation_source", ""))
            ),
            "dynamic_evidence_relation": bool(alignment.get("dynamic_evidence_relation")),
            "relation_surface_contiguous": alignment.get("relation_surface_contiguous"),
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
            "supporting_edge_provenance": _supporting_edge_provenance(alignment),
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


def _raw_alignment_for_strict_export(raw_alignment):
    raw_item = _normalize_export_value(raw_alignment)
    item = _prepare_alignment_for_export(raw_alignment)
    item["raw_status"] = raw_item.get("status", "")
    item["raw_status_source"] = "raw_extractor_graph"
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
    item["observed_target_relation"] = raw_item.get(
        "observed_target_relation",
        raw_item.get("target_relation", ""),
    )
    item["graph_origin"] = item.get("graph_origin") or "raw_extractor_graph"
    item["relation_quality"] = infer_relation_quality(item)
    item["anchor_specific"] = is_specific_anchor(item)
    item["gold_question_contains_answer"] = gold_question_contains_answer(item)
    return item


def build_training_records_for_result(result, include_failed=False, sft_export_policy="strict"):
    """Build one SFT record or one explicit skipped record for every QA."""
    del include_failed  # Retained in the public signature for older callers.
    sft_export_policy = normalize_sft_export_policy(sft_export_policy)
    raw_alignments = align_qas_to_graph_result(result)
    alignments = [
        _raw_alignment_for_strict_export(alignment)
        for alignment in raw_alignments
    ]

    context_key = _canonical_text(result.get("text", ""))
    for alignment in [*raw_alignments, *alignments]:
        titles = [
            _normalize_text(title)
            for title in _as_list(alignment.get("supporting_titles"))
            if _normalize_text(title)
        ]
        if titles:
            alignment["missing_context_supporting_titles"] = [
                title
                for title in titles
                if _canonical_text(title) not in context_key
            ]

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
        "graph_contract": "graph_first_question_plan_v2",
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
    compositional_alignment_count = sum(bool(item.get("compositional_query")) for item in alignments)
    sft_compositional_count = sum(bool(item.get("compositional_query")) for item in sft_alignments)
    unverified_hard_count = sum(
        item.get("difficulty") == "HARD"
        and not bool((item.get("difficulty_features", {}) or {}).get("verified_multihop"))
        for item in alignments
    )
    sft_raw_statuses = Counter(item.get("raw_status", "unknown") for item in sft_alignments)
    sft_raw_status_sources = Counter(
        item.get("raw_status_source", "unknown") for item in sft_alignments
    )
    sft_graph_origins = Counter(item.get("graph_origin", "unknown") for item in sft_alignments)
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
        "strict_alignment_count": final_aligned,
        "strict_alignment_rate": _rate(final_aligned, total),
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
        "sft_output_contract": "question_json_v2",
        "question_generator_contract": "masked_question_plan_v3",
        "compositional_alignment_count": compositional_alignment_count,
        "sft_compositional_record_count": sft_compositional_count,
        "unverified_hard_count": unverified_hard_count,
        "sft_raw_status_counts": dict(sorted(sft_raw_statuses.items())),
        "sft_raw_status_source_counts": dict(sorted(sft_raw_status_sources.items())),
        "sft_raw_clean_record_count": sft_raw_statuses.get("aligned", 0),
        "sft_raw_clean_record_rate": _rate(sft_raw_statuses.get("aligned", 0), len(records)),
        "sft_final_graph_origin_counts": dict(sorted(sft_graph_origins.items())),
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
        "missing_question_focus_spans": _json_cell(alignment.get("missing_question_focus_spans", [])),
        "warning_reasons": _json_cell(warning_reasons),
        "sft_exclusion_reasons": _json_cell(alignment.get("sft_exclusion_reasons", [])),
        "manual_review": "",
        "review_note": "",
    }


def _always_review(row):
    return (
        row.get("raw_status") in {"failed", "partial", "aligned_with_warnings"}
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

    if len(all_records) + len(all_skipped) != len(all_alignments):
        raise RuntimeError("Every QA must be exported as either an SFT record or a skipped record.")
    review_rows = select_review_rows(
        [alignment_review_row(item) for item in all_alignments],
        clean_sample_size=review_sample_size,
        seed=review_seed,
    )
    metrics = _training_metrics(
        all_alignments,
        all_raw_alignments,
        all_records,
        all_plans,
        all_skipped,
        all_auxiliary_records,
        sft_export_policy=sft_export_policy,
    )
    metrics["training_graph_contracts"] = ["raw_inference_graph_v1"]
    metrics["gold_answer_graph_in_strict_input"] = False
    return {
        "records": all_records,
        "auxiliary_records": all_auxiliary_records,
        "alignments": all_alignments,
        "raw_alignments": all_raw_alignments,
        "plans": all_plans,
        "skipped": all_skipped,
        "review_rows": review_rows,
        "metrics": metrics,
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
    metrics_json_path="question_training_metrics.json",
    skipped_jsonl_path="question_training_skipped.jsonl",
    review_csv_path="question_alignment_review.csv",
    review_sample_size=25,
    review_seed=42,
    sft_export_policy="strict",
):
    from .pipeline_config import config_manifest

    results = list(results)
    bundle = build_question_training_bundle(
        results,
        review_sample_size=review_sample_size,
        review_seed=review_seed,
        sft_export_policy=sft_export_policy,
    )
    export_manifest = config_manifest()
    bundle["metrics"].update(export_manifest)
    bundle["metrics"]["export_config_manifest"] = export_manifest
    source_manifests = []
    source_config_missing_count = 0
    for result in results:
        manifest = dict(result.get("config_manifest", {}) or {})
        schema = dict((result.get("graph", {}) or {}).get("schema", {}) or {})
        if not manifest:
            manifest = {
                "config_version": schema.get("config_version", ""),
                "relation_registry_version": schema.get("relation_registry_version", ""),
            }
        manifest = {
            "config_version": _normalize_text(manifest.get("config_version", "")),
            "relation_registry_version": _normalize_text(
                manifest.get("relation_registry_version", "")
            ),
        }
        if not all(manifest.values()):
            source_config_missing_count += 1
        source_manifests.append(manifest)
    unique_source_manifests = [
        dict(values)
        for values in sorted({
            tuple(sorted(manifest.items()))
            for manifest in source_manifests
        })
    ]
    source_config_mismatch_count = sum(
        manifest.get("config_version") != export_manifest.get("config_version")
        or manifest.get("relation_registry_version")
        != export_manifest.get("relation_registry_version")
        for manifest in source_manifests
    )
    bundle["metrics"].update({
        "source_config_manifests": unique_source_manifests,
        "source_config_manifest_count": len(source_manifests),
        "source_config_missing_count": source_config_missing_count,
        "source_config_mismatch_count": source_config_mismatch_count,
        "source_config_matches_export": bool(
            source_manifests
            and source_config_missing_count == 0
            and source_config_mismatch_count == 0
        ),
    })
    runtime_manifests = [
        result.get("runtime_manifest")
        for result in results
        if isinstance(result, dict) and result.get("runtime_manifest")
    ]
    if runtime_manifests:
        bundle["metrics"]["runtime_manifests"] = runtime_manifests[:3]
    preprocess_manifests = [
        result.get("preprocess_manifest")
        for result in results
        if isinstance(result, dict) and result.get("preprocess_manifest")
    ]
    if preprocess_manifests:
        bundle["metrics"]["preprocess_manifests"] = preprocess_manifests[:20]
    sft_path = write_jsonl(sft_jsonl_path, bundle["records"])
    auxiliary_path = write_jsonl(auxiliary_jsonl_path, bundle["auxiliary_records"]) if auxiliary_jsonl_path else None
    alignment_path = write_jsonl(alignment_jsonl_path, bundle["alignments"])
    plan_path = write_jsonl(plan_jsonl_path, bundle["plans"])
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
