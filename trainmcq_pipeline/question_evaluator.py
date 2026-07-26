"""Independent validators for controlled English question generation."""

from __future__ import annotations

import re

from .difficulty_labeling import label_alignment_difficulty
from .qa_graph_alignment import canonical_text, content_tokens, normalize_space
from .question_plan import contains_bounded_phrase, is_safe_mask_alias


GENERIC_TYPE_WORDS = {
    "person", "artist", "writer", "structure", "building", "year", "date",
    "period", "location", "place", "statue", "organization", "company",
    "institution", "number", "group", "object", "thing", "reason", "method",
}


def _proper_name_tokens(text):
    tokens = []
    for raw in normalize_space(text).split():
        token = raw.strip(".,;:!?\"'()[]{}")
        if len(token) > 1 and token[:1].isupper() and token.casefold() not in {"the", "a", "an"}:
            tokens.append(canonical_text(token))
    return {token for token in tokens if token}


def validate_answer_leakage(question, target_answer, aliases=None):
    question_key = canonical_text(question)
    answer_key = canonical_text(target_answer)
    normalized_aliases = list(dict.fromkeys(normalize_space(alias) for alias in (aliases or []) if normalize_space(alias)))
    safe_aliases = [alias for alias in normalized_aliases if is_safe_mask_alias(alias)]
    ignored_unsafe_aliases = [alias for alias in normalized_aliases if not is_safe_mask_alias(alias)]
    matched_aliases = [alias for alias in safe_aliases if contains_bounded_phrase(question, alias)]
    exact_match = bool(answer_key and contains_bounded_phrase(question, target_answer))
    alias_match = bool(matched_aliases)
    answer_proper = _proper_name_tokens(target_answer)
    question_tokens = set(question_key.split())
    proper_overlap = answer_proper & question_tokens
    answer_content = content_tokens(target_answer) - GENERIC_TYPE_WORDS
    question_content = content_tokens(question)
    distinctive = answer_content & question_content
    distinctive_content_overlap = len(distinctive) / max(1, len(answer_content))
    generic_overlap = (content_tokens(target_answer) & question_content & GENERIC_TYPE_WORDS)
    leakage_score = 0.0
    if exact_match:
        leakage_score = 1.0
    elif alias_match:
        leakage_score = 0.95
    else:
        leakage_score = min(1.0, 0.75 * bool(proper_overlap) + 0.6 * distinctive_content_overlap)
    valid = not exact_match and not alias_match and not proper_overlap and distinctive_content_overlap <= 0.30
    return {
        "exact_match": exact_match,
        "alias_match": alias_match,
        "matched_aliases": matched_aliases,
        "ignored_unsafe_aliases": ignored_unsafe_aliases,
        "matching_method": "phrase_boundary",
        "proper_name_overlap": round(len(proper_overlap) / max(1, len(answer_proper)), 4),
        "distinctive_content_overlap": round(distinctive_content_overlap, 4),
        "generic_type_overlap": round(len(generic_overlap) / max(1, len(content_tokens(target_answer))), 4),
        "leakage_score": round(leakage_score, 4),
        "valid": valid,
        "leaked_terms": sorted(proper_overlap | distinctive),
    }


def validate_question_type(question, plan):
    question = normalize_space(question)
    qkey = question.casefold()
    qtype = normalize_space(plan.get("question_type", "")).upper()
    first = qkey.split()[0] if qkey else ""
    valid = True
    reason = "ok"
    if qtype.startswith("WHO") and not (first == "who" or qkey.startswith("which person")):
        valid, reason = False, "planned WHO question does not use who/which person"
    elif qtype == "TO_WHOM" and not (qkey.startswith("to whom") or " whom " in f" {qkey} "):
        valid, reason = False, "planned TO_WHOM question does not target whom"
    elif qtype == "WHEN" and not (first == "when" or qkey.startswith("in which year") or qkey.startswith("which year") or qkey.startswith("which date")):
        valid, reason = False, "planned WHEN question does not ask for time"
    elif qtype == "WHERE" and not (first == "where" or qkey.startswith("which place") or qkey.startswith("which location")):
        valid, reason = False, "planned WHERE question does not ask for place"
    elif qtype == "HOW_OFTEN" and not (qkey.startswith("how often") or qkey.startswith("how frequently")):
        valid, reason = False, "planned HOW_OFTEN question does not ask frequency"
    elif qtype == "HOW_MANY" and not (qkey.startswith("how many") or qkey.startswith("how much") or qkey.startswith("which number")):
        valid, reason = False, "planned HOW_MANY question does not ask quantity"
    elif qtype.startswith("WHY") and first != "why":
        valid, reason = False, "planned WHY question does not start with why"
    elif qtype.startswith("HOW") and qtype not in {"HOW_OFTEN", "HOW_MANY"} and first != "how":
        valid, reason = False, "planned HOW question does not start with how"
    elif qtype.startswith("WHAT") and first not in {"what", "which"}:
        valid, reason = False, "planned WHAT question does not use what/which"
    return {"valid": valid, "reason": reason, "planned_question_type": qtype}


def validate_grounding(question, alignment):
    allowed_text = " ".join([
        alignment.get("evidence_sentence", ""),
        alignment.get("anchor_text", ""),
        alignment.get("target_relation", "").replace("_", " "),
    ])
    question_terms = content_tokens(question) - GENERIC_TYPE_WORDS
    allowed_terms = content_tokens(allowed_text)
    unsupported_terms = sorted(term for term in question_terms if term not in allowed_terms)
    unsupported_fact_penalty = min(1.0, len(unsupported_terms) / max(1, len(question_terms)))
    return {
        "valid": unsupported_fact_penalty <= 0.55,
        "grounding_score": round(1.0 - unsupported_fact_penalty, 4),
        "unsupported_terms": unsupported_terms,
        "unsupported_fact_penalty": round(unsupported_fact_penalty, 4),
    }


def validate_difficulty(plan, alignment):
    actual_label, score, features = label_alignment_difficulty(alignment)
    requested = normalize_space(plan.get("difficulty", "EASY")).upper()
    valid = requested == actual_label
    return {
        "valid": valid,
        "requested_difficulty": requested,
        "structural_difficulty": actual_label,
        "structural_difficulty_score": score,
        "structural_features": features,
    }


def evaluate_question_candidate(question, plan, alignment, aliases=None):
    leakage = validate_answer_leakage(question, alignment.get("answer", ""), aliases=aliases)
    question_type = validate_question_type(question, plan)
    grounding = validate_grounding(question, alignment)
    difficulty = validate_difficulty(plan, alignment)
    rejection_reasons = []
    if not normalize_space(question).endswith("?"):
        rejection_reasons.append("invalid_english_question_form")
    if not leakage["valid"]:
        rejection_reasons.append("answer_leakage")
    if not question_type["valid"]:
        rejection_reasons.append("question_type_mismatch")
    if not grounding["valid"]:
        rejection_reasons.append("unsupported_question_terms")
    if not difficulty["valid"]:
        rejection_reasons.append("difficulty_mismatch")
    valid = not rejection_reasons
    return {
        "question": normalize_space(question),
        "valid": valid,
        "rejection_reasons": rejection_reasons,
        "leakage": leakage,
        "question_type": question_type,
        "grounding": grounding,
        "difficulty": difficulty,
        "round_trip_qa": {"status": "not_run", "round_trip_answer_score": None},
        "ambiguity": {"status": "not_run", "ambiguity_penalty": 0.0},
    }
