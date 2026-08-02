"""Validation contract for plan-conditioned question stems.

This module validates the text produced between QuestionPlan construction and
distractor generation.  It deliberately knows nothing about four-option MCQs.
"""

from __future__ import annotations

import re
from typing import Any

from .preprocess import normalize_space
from .question_generator import validate_question_answer
from .question_plan import contains_bounded_phrase, is_safe_mask_alias


PROHIBITED_MODEL_OUTPUT_KEYS = {
    "answer",
    "answer_text",
    "correct_answer",
    "choices",
    "distractors",
    "options",
}

GENERIC_STEM_PATTERNS = (
    r"\b(?:associated|linked)\s+with\b",
    r"\bdescribed\s+fact\b",
    r"\bmentioned\s+in\s+(?:the\s+)?evidence\b",
    r"\baccording\s+to\s+(?:the\s+)?evidence\b",
)

# These patterns describe how a relation may naturally appear in a question.
# They are intentionally stricter than simple token overlap: a question that
# only says "associated with" does not preserve the planned fact.
RELATION_QUESTION_PATTERNS = {
    "adapted_from": r"\b(?:adapt|adapted|adaptation|based\s+on)\b",
    "alias_of": r"\b(?:also\s+known|known\s+as|called|other\s+name|name|alias)\b",
    "awarded": r"\b(?:award|awarded|honou?r|prize)\b",
    "born_in": r"\b(?:born|birthplace|birth\s+place)\b",
    "caused_by": r"\b(?:cause|caused|due\s+to|resulted\s+from)\b",
    "condition_for": r"\b(?:condition|depend|require|required|necessary|provided\s+that)\w*\b",
    "consists_of": r"\b(?:consist|comprise|composed\s+of|made\s+up\s+of)\b",
    "created_by": r"\b(?:create|created|creator|made\s+by|built\s+by)\b",
    "creates": r"\b(?:create|created|make|made|produce|produced)\b",
    "defined_as": r"\b(?:define|defined|definition|refer\s+to)\b",
    "developed_by": r"\b(?:develop|developed|developer)\b",
    "directed_by": r"\b(?:direct|directed|director)\b",
    "educated_at": r"\b(?:educat|study|studied|attend|attended|graduate)\w*\b",
    "enables": r"\b(?:enable|allow|permit|make\s+it\s+possible)\w*\b",
    "event_date": r"\b(?:when|date|year|held|occur|take\s+place)\w*\b",
    "event_location": r"\b(?:where|venue|held|conducted|take\s+place)\w*\b",
    "features": r"\b(?:feature|featured|include|included|star|cast)\w*\b",
    "founded_by": r"\b(?:found|founded|founder|establish|established)\w*\b",
    "has_capital": r"\bcapital\b",
    "has_name": r"\b(?:name|named|called|title)\b",
    "has_part": r"\b(?:part|contain|include|component|section|member)\w*\b",
    "headquartered_in": r"\b(?:headquartered|based\s+in|base\s+of\s+operations)\b",
    "houses": r"\b(?:house|houses|housed|contain|contains)\b",
    "influenced_by": r"\b(?:influence|influenced|inspiration|inspired)\w*\b",
    "instance_of": r"\b(?:what\s+is|what\s+type|what\s+kind|which\s+type|described\s+as|classified\s+as)\b",
    "led_by": r"\b(?:lead|led|leader|head|president|chair|captain|coach)\w*\b",
    "located_in": r"\b(?:where|locat|situat|lie|lies|stood)\w*\b",
    "member_of": r"\b(?:member|belong|join|joined|affiliat)\w*\b",
    "named_after": r"\b(?:named\s+after|namesake|name\s+honou?r)\b",
    "operated_by": r"\b(?:operat|manage|maintain|run\s+by)\w*\b",
    "owned_by": r"\b(?:own|owner|acquir|publisher|publishing\s+rights)\w*\b",
    "owns": r"\b(?:own|owner|possess|hold)\w*\b",
    "participant": r"\b(?:participat|entrant|compet|take\s+part)\w*\b",
    "performs_in": r"\b(?:perform|performed|appear|appeared|act|acted)\w*\b",
    "plays_for": r"\b(?:play|played|signed)\s+(?:professionally\s+)?for\b",
    "portrays": r"\b(?:portray|portrayed|play|played|character)\w*\b",
    "produced_by": r"\b(?:produc|manufactur|producer|manufacturer)\w*\b",
    "published_by": r"\b(?:publish|published|publisher)\w*\b",
    "recorded_by": r"\b(?:record|recorded|perform|performed|artist)\w*\b",
    "released_by": r"\b(?:release|released|label|publisher|distributor)\w*\b",
    "replaced_by": r"\b(?:replace|replaced|successor|succeed)\w*\b",
    "results_in": r"\b(?:result|lead\s+to|produce|cause|outcome)\w*\b",
    "sells": r"\b(?:sell|sold|retail|market)\w*\b",
    "spouse_of": r"\b(?:spouse|married|wife|husband|partner)\b",
    "stars_in": r"\b(?:star|starred|appear|appeared|act|acted)\w*\b",
    "used_as": r"\b(?:use|used|serve|served|function|functioned)\w*\s+as\b",
    "used_for": r"\b(?:use|used|purpose|intended|designed)\w*\s+(?:for|to)\b",
    "used_in": r"\b(?:use|used|apply|applied|employ|employed)\w*\s+in\b",
    "won": r"\b(?:win|won|winner|award|title|champion)\w*\b",
    "writes": r"\b(?:write|writes|wrote|written|author|authored)\w*\b",
    "written_by": r"\b(?:write|wrote|written|author|authored)\w*\b",
}


def relation_key(value: Any) -> str:
    return normalize_space(value).casefold().replace(" ", "_")


def question_expresses_relation(question: Any, relation: Any) -> bool:
    question = normalize_space(question)
    key = relation_key(relation)
    if not question or not key or key == "composed_path":
        return False
    pattern = RELATION_QUESTION_PATTERNS.get(key)
    if pattern:
        return bool(re.search(pattern, question, flags=re.IGNORECASE))

    # Closed relations added later still receive a conservative lexical gate.
    # Very short/function tokens are ignored to avoid accepting on "by/in/of".
    tokens = [
        token
        for token in key.split("_")
        if len(token) >= 4 and token not in {"from", "with"}
    ]
    for token in tokens:
        root = token[:-2] if token.endswith("ed") and len(token) > 5 else token
        if re.search(rf"\b{re.escape(root)}\w*\b", question, flags=re.IGNORECASE):
            return True
    return False


def _answer_surfaces(plan: dict[str, Any]) -> list[str]:
    values = [
        plan.get("answer_text", ""),
        plan.get("locked_answer", ""),
        *(plan.get("locked_answer_aliases", []) or []),
        *(plan.get("answer_aliases", []) or []),
    ]
    output = []
    for value in values:
        value = normalize_space(value)
        if value and value not in output and (
            value == normalize_space(plan.get("answer_text", ""))
            or is_safe_mask_alias(value)
        ):
            output.append(value)
    return output


def _hard_intermediates(plan: dict[str, Any]) -> list[str]:
    paths = list(plan.get("reasoning_path", plan.get("supporting_path", [])) or [])
    values = []
    for path in paths[:-1]:
        if isinstance(path, (list, tuple)) and len(path) >= 3:
            value = normalize_space(path[2])
            if value and value not in values:
                values.append(value)
    return values


def _anchor_surfaces(plan: dict[str, Any]) -> list[str]:
    values = [
        plan.get("anchor_text", plan.get("locked_anchor", "")),
        *(plan.get("locked_anchor_aliases", []) or []),
        *(plan.get("subject_aliases", []) or []),
    ]
    output = []
    for raw_value in values:
        value = normalize_space(raw_value)
        variants = [
            value,
            re.sub(r"\s*\([^)]*\)\s*", " ", value).strip(),
            re.sub(r"^(?:the|a|an)\s+", "", value, flags=re.IGNORECASE),
        ]
        for variant in list(variants):
            variants.append(
                re.sub(r"^(?:the|a|an)\s+", "", variant, flags=re.IGNORECASE)
            )
        for variant in variants:
            variant = normalize_space(variant)
            if variant and variant not in output:
                output.append(variant)
    return output


def validate_question_stem(
    candidate: dict[str, Any],
    plan: dict[str, Any],
) -> dict[str, Any]:
    """Validate one generated stem against its locked graph plan."""

    question = normalize_space(candidate.get("question", ""))
    domain = normalize_space(candidate.get("domain", ""))
    evidence_sentences = list(
        plan.get("evidence_sentences", plan.get("supporting_evidence_sentences", [])) or []
    )
    evidence = normalize_space(" ".join(str(value) for value in evidence_sentences))
    answer = normalize_space(plan.get("answer_text", plan.get("locked_answer", "")))
    answer_type = normalize_space(
        plan.get("answer_type", plan.get("locked_answer_type", "CONCEPT"))
    ) or "CONCEPT"
    query_relation = normalize_space(
        plan.get("query_relation", plan.get("predicate", ""))
    )
    anchor = normalize_space(plan.get("anchor_text", plan.get("locked_anchor", "")))
    difficulty = normalize_space(
        plan.get("difficulty_target", plan.get("requested_difficulty", "EASY"))
    ).upper()

    reasons = []
    prohibited = sorted(PROHIBITED_MODEL_OUTPUT_KEYS.intersection(candidate))
    if prohibited:
        reasons.append("model_output_contains_prohibited_fields:" + ",".join(prohibited))
    if not domain:
        reasons.append("domain_missing")
    elif domain.casefold() in {
        "domain",
        "educational topic",
        "specific educational topic",
        "topic",
    }:
        reasons.append("domain_placeholder")
    if re.search(r"\[(?:ANSWER|BRIDGE|MASKED)\]", question, flags=re.IGNORECASE):
        reasons.append("mask_marker_visible_in_question")
    if re.search(r"\[(?:ANSWER|BRIDGE|MASKED)\]", domain, flags=re.IGNORECASE):
        reasons.append("mask_marker_visible_in_domain")
    if domain and anchor and domain.casefold() != anchor.casefold():
        reasons.append("domain_hint_mismatch")
    if any(re.search(pattern, question, flags=re.IGNORECASE) for pattern in GENERIC_STEM_PATTERNS):
        reasons.append("generic_relation_wording")

    base_payload = dict(candidate)
    base_payload.update({
        "question": question,
        "anchor": answer,
        "anchor_ner": answer_type,
        "evidence": evidence or normalize_space(candidate.get("evidence", "")),
        "predicate": query_relation,
        "subject": anchor,
        "object": answer,
    })
    base_valid, base_reason = validate_question_answer(base_payload)
    if not base_valid:
        reasons.append("base_validator:" + normalize_space(base_reason))

    anchor_surfaces = _anchor_surfaces(plan)
    anchor_present = any(
        contains_bounded_phrase(question, value) for value in anchor_surfaces
    )
    if not anchor or not anchor_present:
        reasons.append("anchor_missing_from_question")

    answer_surfaces = _answer_surfaces(plan)
    if any(contains_bounded_phrase(question, value) for value in answer_surfaces):
        reasons.append("answer_leakage_in_question")
    if any(contains_bounded_phrase(domain, value) for value in answer_surfaces):
        reasons.append("answer_leakage_in_domain")

    reasoning_relations = list(plan.get("reasoning_relation_sequence", []) or [])
    if not reasoning_relations:
        reasoning_relations = [
            path[1]
            for path in plan.get("reasoning_path", []) or []
            if isinstance(path, (list, tuple)) and len(path) >= 3
        ]
    required_relations = (
        reasoning_relations
        if difficulty == "HARD"
        else [query_relation]
    )
    missing_relations = [
        relation for relation in required_relations
        if relation and not question_expresses_relation(question, relation)
    ]
    if missing_relations:
        reasons.append("relations_missing_from_question:" + ",".join(missing_relations))

    leaked_intermediates = []
    if difficulty == "HARD":
        for intermediate in _hard_intermediates(plan):
            if contains_bounded_phrase(question, intermediate):
                leaked_intermediates.append(intermediate)
        if leaked_intermediates:
            reasons.append("hard_intermediate_leakage:" + ",".join(leaked_intermediates))

    reasons = list(dict.fromkeys(reason for reason in reasons if reason))
    return {
        "valid": not reasons,
        "reasons": reasons,
        "checks": {
            "base_validator_passed": bool(base_valid),
            "anchor_present": bool(anchor and anchor_present),
            "anchor_surfaces": anchor_surfaces,
            "required_relations": required_relations,
            "missing_relations": missing_relations,
            "hard_intermediates": _hard_intermediates(plan) if difficulty == "HARD" else [],
            "leaked_intermediates": leaked_intermediates,
            "prohibited_output_fields": prohibited,
        },
    }
