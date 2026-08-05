"""Strict graph-grounded SFT export for gold question targets.

This module intentionally does *not* use ``QuestionPlan`` or
``QuestionStem``.  It keeps the source QA question as the supervision target
and exports it only when one raw extractor edge can account for the answer,
anchor, relation, and supporting evidence.  Oracle and QA-converged graph
layers are diagnostic artefacts and never enter this training set.
"""

from __future__ import annotations

from collections import Counter, deque
import csv
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any, Iterable

from .pipeline_config import canonical_relation, config_manifest, get_pipeline_config
from .qa_graph_alignment import (
    align_qas_to_graph_result,
    content_tokens,
    normalize_space,
    relation_provenance_for,
    stable_id,
)
from .semantic_validation import question_relation_supported, relation_evidence_support


ANSWER_MARKER = "[ANSWER]"
GRAPH_SFT_CONTRACT = "graph_grounded_gold_question_v1"
RAW_GRAPH_ORIGIN = "raw_extractor_graph"
NO_DIFFICULTY_LABEL = "UNCONTROLLED"
ALLOWED_RELATION_QUALITIES = {"exact", "semantic"}
BENIGN_ALIGNMENT_WARNINGS = {"ambiguous_supporting_path"}
MAX_MASKED_PRIMARY_ANSWER_OCCURRENCES = 3
QUESTION_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "how", "in", "into", "is", "it", "of", "on", "or", "the",
    "this", "these", "to", "was", "were", "what", "when", "where", "which", "who",
    "why", "with",
}
QUESTION_ENTITY_STOPWORDS = {
    "A", "An", "As", "By", "Did", "Do", "Does", "For", "From", "How", "In",
    "Of", "On", "The", "To", "What", "When", "Where", "Which", "Who", "Why",
}
GENERIC_ANCHORS = {
    "the company", "the organization", "the group", "the album", "the band", "this tour",
    "the latter", "it", "they", "he", "she", "this", "that", "these", "those",
    "all", "both", "few", "many", "most", "several", "some",
}
MALFORMED_GOLD_QUESTION_PATTERNS = (
    # "In which year the actor born?" is a frequent HotpotQA annotation
    # error.  The grammatical form needs an auxiliary ("was ... born?").
    re.compile(
        r"^in\s+which\s+(?:year|month|day|century|decade)\s+"
        r"(?!(?:was|were|did|do|does|has|have|had|can|could|would|will)\b)"
        r".+\b(?:born|founded|ordained|released|created|written|published|made|built)\?$",
        re.IGNORECASE,
    ),
    # Avoid training inverted fragments such as "the actor born when?".
    re.compile(
        r"\b(?:born|founded|ordained|released|created|written|published|made|built)\s+"
        r"(?:when|where|who|what)\?$",
        re.IGNORECASE,
    ),
)
MEDIUM_RELATIONS = {
    "caused_by", "cause", "because_of", "purpose", "used_for", "intended_for", "method",
    "organized_as", "performed_by", "implemented_by", "compared_with", "greater_than",
    "less_than", "wider_than", "narrower_than", "difference",
}
ANSWER_TYPE_ALIASES = {
    "ORG": "ORGANIZATION",
    "GPE": "LOCATION",
    "LOC": "LOCATION",
    "FAC": "FACILITY",
    "DATE": "DATE_TIME",
    "TIME": "DATE_TIME",
    "CARDINAL": "NUMBER",
    "QUANTITY": "NUMBER",
    "PERCENT": "NUMBER",
    "MONEY": "NUMBER",
}
DERIVATIONAL_TOKEN_ALIASES = {
    "came": {"come"},
    "city": {"location", "place"},
    "coming": {"come"},
    "country": {"location", "place"},
    "state": {"location", "place"},
    "town": {"location", "place"},
    "religion": {"religious"},
    "religious": {"religion"},
    "govern": {"government"},
    "government": {"govern"},
    "led": {"lead", "leader"},
    "leader": {"lead", "led"},
    "produce": {"production"},
    "production": {"produce"},
}
ANSWER_TYPE_PROMPT_TOKENS = {
    "DATE_TIME": {"date", "year", "month", "day", "time", "period"},
    "DURATION": {"duration", "period", "time"},
    "FACILITY": {"facility", "building", "site", "place", "location"},
    "LOCATION": {"location", "place", "city", "country", "state", "region", "town"},
    "MONEY": {"money", "price", "cost", "amount", "value"},
    "NUMBER": {"number", "count", "amount", "total", "percent", "population"},
    "ORGANIZATION": {"organization", "company", "institution", "group", "team"},
    "PERSON": {"person", "people", "name", "author", "leader", "creator"},
    "WORK_OF_ART": {"work", "film", "movie", "book", "album", "song", "series"},
}
RELATION_PROMPT_TOKENS = {
    "accepts": {"accept", "accepted"},
    "alias_of": {"called", "known", "name", "alias", "title"},
    "adopts": {"adopt", "adopted"},
    "awarded": {"award", "receive", "received", "win", "won", "prize", "honor", "honour"},
    "begins_with": {"begin", "began", "start", "started"},
    "builds": {"build", "built", "rebuild", "rebuilt", "construct"},
    "changes_to": {"change", "increase", "reduce", "limit", "extend", "result"},
    "condition_for": {"condition", "depend", "require", "requires", "requirement"},
    "consumes": {"consume", "consumed"},
    "defeats": {"defeat", "defeated", "capture", "captured", "destroy", "killed", "overrun"},
    "described_as": {"describe", "described", "characteristic", "attribute", "reflect"},
    "elected_by": {"elect", "elected", "vote", "voted"},
    "elected_in": {"elect", "elected", "vote", "voted", "year"},
    "ended_in": {"end", "ended", "step", "stepped", "year"},
    "event_date": {"date", "year", "when", "conducted", "held"},
    "exemplified_by": {"example", "exemplified", "include", "included"},
    "features": {"feature", "featured", "display", "shown"},
    "founded_in": {"founded", "formed", "established", "began", "started", "opened", "year"},
    "focuses_on": {"focus", "focused"},
    "has_part": {"include", "includes", "contains", "part", "consists", "comprises"},
    "hosts": {"host", "hosted"},
    "incorporates": {"incorporate", "incorporated", "include", "included"},
    "influenced_by": {"influence", "inspired", "based", "borrowed", "derived"},
    "attempts": {"attempt", "attempted", "action"},
    "led_by": {"led", "leader", "headed", "commanded", "governed"},
    "leads": {"lead", "led", "leader", "command", "elected"},
    "located_in": {"located", "location", "place", "city", "country", "state", "stay", "remain"},
    "loses": {"lose", "lost"},
    "made_in": {"made", "make", "location", "place", "year"},
    "operated_by": {"operate", "managed", "maintain", "served", "staffed"},
    "origin_location": {"come", "came", "from", "originate", "origin", "derive"},
    "participant": {"participate", "attend", "compete", "fight", "join", "served"},
    "protected_from": {"protect", "protected"},
    "plays": {"play", "played", "role"},
    "plays_for": {"play", "played", "sign", "signed", "team", "club"},
    "provides": {"provide", "provided", "offer", "offered", "grant", "support"},
    "reported_by": {"report", "reported", "announce", "declared", "state", "claimed"},
    "sent_to": {"send", "sent", "destination"},
    "held_by": {"held", "remain", "remained", "retain", "retained"},
    "issued": {"issue", "issued"},
    "wins_at": {"win", "won", "victory"},
}

REVIEW_COLUMNS = [
    "context_id",
    "question_id",
    "source",
    "split",
    "question",
    "answer",
    "answer_start",
    "accepted",
    "reasons",
    "alignment_status",
    "alignment_score",
    "graph_origin",
    "target_relation",
    "relation_quality",
    "relation_confidence",
    "relation_specificity_score",
    "relation_support_score",
    "supporting_edge_count",
    "reasoning_hops",
    "difficulty",
    "answer_type",
    "anchor",
    "evidence",
    "masked_evidence",
    "manual_review",
    "review_note",
]


def _text(value: Any) -> str:
    return normalize_space(str(value or ""))


def _key(value: Any) -> str:
    return _text(value).casefold()


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _unique(values: Iterable[Any]) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = _text(value)
        key = _key(text)
        if text and key not in seen:
            seen.add(key)
            output.append(text)
    return output


def _config() -> dict[str, Any]:
    sft = (get_pipeline_config().get("sft", {}) or {}).get("graph_sft", {}) or {}
    return {
        "min_alignment_score": float(sft.get("min_alignment_score", 0.60)),
        "min_relation_specificity": float(sft.get("min_relation_specificity", 0.50)),
        "min_question_evidence_overlap": float(sft.get("min_question_evidence_overlap", 0.20)),
        "min_question_prompt_overlap": float(sft.get("min_question_prompt_overlap", 0.35)),
        "max_rows_per_relation": int(sft.get("max_rows_per_relation", 0) or 0),
    }


def _contains_bounded(text: str, phrase: str) -> bool:
    phrase = _text(phrase)
    if not phrase:
        return False
    return bool(re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text, flags=re.IGNORECASE))


def _safe_alias(alias: Any, answer: str) -> bool:
    alias = _text(alias)
    if len(alias) < 3 or not any(character.isalnum() for character in alias):
        return False
    key = _key(alias)
    if key in QUESTION_STOPWORDS or key == _key(answer):
        return False
    # A contained alias can corrupt masking, for example "York" inside "New York".
    return not _contains_bounded(answer, alias) and not _contains_bounded(alias, answer)


def _answer_mask_surfaces(answer: str) -> list[str]:
    answer = _text(answer)
    surfaces = [answer] if answer else []
    stripped = answer.strip(" \"'“”‘’")
    if stripped and stripped != answer and len(stripped) >= 3:
        surfaces.append(stripped)
    return _unique(surfaces)


def _can_mask_repeated_primary_answer(answer: str, occurrence_count: int) -> bool:
    answer = _text(answer)
    if occurrence_count <= 1:
        return True
    if occurrence_count > MAX_MASKED_PRIMARY_ANSWER_OCCURRENCES:
        return False
    if len(answer) < 4 or not _question_content_tokens(answer):
        return False
    if re.fullmatch(r"[\d\s,.:;/\\\-–—]+", answer):
        return False
    return True


def _mask_answer(evidence: str, answer: str, aliases: list[str]) -> tuple[str, list[str]]:
    evidence = _text(evidence)
    answer = _text(answer)
    if not evidence or not answer:
        return "", ["missing_answer_or_evidence"]
    patterns = [
        (surface, re.compile(rf"(?<!\w){re.escape(surface)}(?!\w)", flags=re.IGNORECASE))
        for surface in _answer_mask_surfaces(answer)
    ]
    surface, pattern, matches = next(
        (
            (surface, pattern, list(pattern.finditer(evidence)))
            for surface, pattern in patterns
            if list(pattern.finditer(evidence))
        ),
        ("", None, []),
    )
    if not matches:
        return "", ["answer_occurrence_not_unique_in_evidence"]
    if not _can_mask_repeated_primary_answer(answer, len(matches)):
        return "", ["answer_occurrence_not_unique_in_evidence"]
    assert pattern is not None
    masked = pattern.sub(ANSWER_MARKER, evidence)
    for alias in aliases:
        if _contains_bounded(masked, alias):
            return "", ["answer_alias_remains_visible"]
    if re.search(rf"\w{re.escape(ANSWER_MARKER)}|{re.escape(ANSWER_MARKER)}\w", masked):
        return "", ["partial_word_masking"]
    for surface in _answer_mask_surfaces(answer):
        if _contains_bounded(masked, surface):
            return "", ["answer_remains_visible"]
    return masked, []


def _question_content_tokens(text: str) -> set[str]:
    return {
        token for token in content_tokens(text)
        if token not in QUESTION_STOPWORDS and len(token) > 2
    }


def _lexical_variants(token: str) -> set[str]:
    token = _key(token)
    variants = {token} if token else set()
    variants.update(DERIVATIONAL_TOKEN_ALIASES.get(token, set()))
    if len(token) > 4 and token.endswith("ied"):
        variants.add(token[:-3] + "y")
    if len(token) > 5 and token.endswith("ies"):
        variants.add(token[:-3] + "y")
    if len(token) > 4 and token.endswith("ing"):
        variants.update({token[:-3], token[:-3] + "e"})
    if len(token) > 3 and token.endswith("ed"):
        variants.update({token[:-2], token[:-1]})
    if len(token) > 3 and token.endswith("es"):
        variants.update({token[:-2], token[:-1]})
    elif len(token) > 3 and token.endswith("s"):
        variants.add(token[:-1])
    return {value for value in variants if len(value) >= 3}


def _has_shared_prefix(left: str, right: str) -> bool:
    if left == right or min(len(left), len(right)) < 6:
        return left == right
    prefix_length = 0
    for left_char, right_char in zip(left, right):
        if left_char != right_char:
            break
        prefix_length += 1
    return prefix_length >= 5 and prefix_length / max(1, min(len(left), len(right))) >= 0.70


def _tokens_related(left: str, right: str) -> bool:
    left_forms = _lexical_variants(left)
    right_forms = _lexical_variants(right)
    if left_forms & right_forms:
        return True
    return any(_has_shared_prefix(left_form, right_form) for left_form in left_forms for right_form in right_forms)


def _token_overlap_ratio(question_tokens: set[str], prompt_tokens: set[str]) -> float:
    if not question_tokens or not prompt_tokens:
        return 0.0
    matched = sum(
        any(_tokens_related(question_token, prompt_token) for prompt_token in prompt_tokens)
        for question_token in question_tokens
    )
    return round(matched / len(question_tokens), 4)


def _question_evidence_overlap(question: str, evidence: str) -> float:
    return _token_overlap_ratio(
        _question_content_tokens(question),
        {
            token for token in content_tokens(evidence)
            if token not in QUESTION_STOPWORDS and len(token) > 2
        },
    )


def _prompt_relation_tokens(relation: str) -> set[str]:
    relation = _text(relation)
    relation_info = canonical_relation(relation)
    canonical_id = _text(relation_info.get("canonical_relation"))
    tokens = _question_content_tokens(relation.replace("_", " "))
    tokens.update(_question_content_tokens(canonical_id.replace("_", " ")))
    tokens.update(RELATION_PROMPT_TOKENS.get(canonical_id, set()))
    return {token for token in tokens if token not in QUESTION_STOPWORDS and len(token) > 2}


def _answer_type_tokens(answer_type: str) -> set[str]:
    answer_type = ANSWER_TYPE_ALIASES.get(_text(answer_type).upper(), _text(answer_type).upper())
    tokens = _question_content_tokens(answer_type.replace("_", " "))
    tokens.update(ANSWER_TYPE_PROMPT_TOKENS.get(answer_type, set()))
    return {token for token in tokens if token not in QUESTION_STOPWORDS and len(token) > 2}


def _question_prompt_overlap(question: str, evidence: str, relation: str, anchor: str, answer_type: str) -> float:
    prompt_tokens = {
        token for token in content_tokens(evidence)
        if token not in QUESTION_STOPWORDS and len(token) > 2
    }
    prompt_tokens.update(_question_content_tokens(anchor))
    prompt_tokens.update(_prompt_relation_tokens(relation))
    prompt_tokens.update(_answer_type_tokens(answer_type))
    return _token_overlap_ratio(_question_content_tokens(question), prompt_tokens)


def _question_entity_phrases(question: str) -> list[str]:
    phrases: list[str] = []
    for match in re.finditer(
        r"\b(?:[A-Z][A-Za-z0-9'’-]*|[A-Z]{2,})(?:\s+(?:[A-Z][A-Za-z0-9'’-]*|[A-Z]{2,}))*",
        _text(question),
    ):
        phrase = _text(match.group(0)).strip(" ?.,;:!")
        if not phrase or phrase in QUESTION_ENTITY_STOPWORDS:
            continue
        tokens = phrase.split()
        if len(tokens) == 1 and not (phrase.isupper() and len(phrase) > 1) and len(phrase) < 4:
            continue
        phrases.append(phrase)
    return _unique(phrases)


def _entity_phrase_supported_by_prompt(phrase: str, prompt_text: str) -> bool:
    phrase_key = _key(phrase)
    prompt_key = _key(prompt_text)
    if not phrase_key:
        return True
    if _contains_bounded(prompt_text, phrase):
        return True
    phrase_tokens = [
        token for token in re.findall(r"[^\W_]+", _key(phrase), flags=re.UNICODE)
        if token not in QUESTION_STOPWORDS and len(token) > 2
    ]
    prompt_tokens = set(content_tokens(prompt_text))
    if not phrase_tokens:
        return True
    if all(any(_tokens_related(token, prompt_token) for prompt_token in prompt_tokens) for token in phrase_tokens):
        return True
    # SQuAD often uses full names while evidence repeats only a surname.
    return len(phrase_tokens) >= 2 and any(
        _tokens_related(phrase_tokens[-1], prompt_token)
        for prompt_token in prompt_tokens
    )


def _question_entity_prompt_problem(question: str, prompt_text: str) -> str:
    for phrase in _question_entity_phrases(question):
        if not _entity_phrase_supported_by_prompt(phrase, prompt_text):
            return "question_entity_missing_from_prompt"
    return ""


def _anchor_parenthetical_label_problem(anchor: str, evidence: str) -> str:
    anchor = _text(anchor)
    if not anchor:
        return ""
    if re.search(rf"\(\s*{re.escape(anchor)}\s*:", evidence, flags=re.IGNORECASE):
        return "anchor_parenthetical_label"
    return ""


def _is_specific_anchor(anchor: str, answer: str, question: str = "") -> bool:
    anchor = _text(anchor)
    if not anchor or _key(anchor) in GENERIC_ANCHORS:
        return False
    if _contains_bounded(anchor, answer) or _contains_bounded(answer, anchor):
        return False
    if len(anchor.split()) > 12:
        if len(anchor.split()) > 18 or _question_evidence_overlap(question, anchor) < 0.25:
            return False
    return not bool(re.fullmatch(r"(?:it|they|he|she|this|that|these|those)", anchor, flags=re.IGNORECASE))


def _trusted_answer_type(alignment: dict[str, Any]) -> str:
    """Prefer a concrete graph node type over a QA-side heuristic conflict."""
    graph_type = _text(alignment.get("matched_node_type")).upper()
    graph_type = ANSWER_TYPE_ALIASES.get(graph_type, graph_type)
    if graph_type and graph_type not in {"CONCEPT", "ENTITY", "MISC", "UNKNOWN"}:
        return graph_type
    answer_type = _text(alignment.get("answer_type")).upper()
    return ANSWER_TYPE_ALIASES.get(answer_type, answer_type) or "CONCEPT"


def _alignment_status_is_sft_clean_enough(alignment: dict[str, Any]) -> bool:
    status = _key(alignment.get("status")).replace(" ", "_")
    if status == "aligned":
        return True
    if status != "aligned_with_warnings":
        return False
    warnings = {
        _key(reason).replace(" ", "_")
        for reason in _as_list(alignment.get("failure_reasons"))
        if _text(reason)
    }
    if not warnings or not warnings <= BENIGN_ALIGNMENT_WARNINGS:
        return False
    try:
        return float(alignment.get("alignment_score", 0.0)) >= 0.60
    except (TypeError, ValueError):
        return False


def _support_paths(alignment: dict[str, Any]) -> list[tuple[str, str, str]]:
    paths: list[tuple[str, str, str]] = []
    for value in _as_list(alignment.get("supporting_path")):
        if not isinstance(value, (list, tuple)) or len(value) < 3:
            continue
        triple = (_text(value[0]), _text(value[1]), _text(value[2]))
        if all(triple):
            paths.append(triple)
    return paths


def _support_node_key(value: str) -> str:
    value = _key(value)
    value = re.sub(r"^(?:the|a|an)\s+", "", value)
    return re.sub(r"\s+", " ", value)


def _matches_support_endpoint(value: str, target: str) -> bool:
    value = _text(value)
    target = _text(target)
    if not value or not target:
        return False
    return (
        _support_node_key(value) == _support_node_key(target)
        or _contains_bounded(value, target)
        or _contains_bounded(target, value)
    )


def _connected_support_path(alignment: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Return the shortest raw-edge chain joining answer and question anchor.

    ``supporting_path`` is a set of candidate triples, not automatically a
    reasoning chain.  Counting every candidate as a hop used to label many
    one-hop answers as HARD.  A row is multi-hop only if the selected raw
    triples form a connected route from the hidden answer to the anchor.
    """
    paths = _support_paths(alignment)
    answer = _text(alignment.get("answer"))
    anchor = _text(alignment.get("anchor_text"))
    if not paths or not answer or not anchor:
        return []

    adjacency: dict[str, list[tuple[str, int]]] = {}
    answer_nodes: set[str] = set()
    anchor_nodes: set[str] = set()
    for index, (subject, _predicate, obj) in enumerate(paths):
        subject_key = _support_node_key(subject)
        object_key = _support_node_key(obj)
        adjacency.setdefault(subject_key, []).append((object_key, index))
        adjacency.setdefault(object_key, []).append((subject_key, index))
        if _matches_support_endpoint(subject, answer):
            answer_nodes.add(subject_key)
        if _matches_support_endpoint(obj, answer):
            answer_nodes.add(object_key)
        if _matches_support_endpoint(subject, anchor):
            anchor_nodes.add(subject_key)
        if _matches_support_endpoint(obj, anchor):
            anchor_nodes.add(object_key)
    if not answer_nodes or not anchor_nodes:
        return []

    queue: deque[str] = deque(sorted(answer_nodes))
    parents: dict[str, tuple[str | None, int | None]] = {
        node: (None, None) for node in answer_nodes
    }
    reached = next((node for node in queue if node in anchor_nodes), None)
    while queue and reached is None:
        node = queue.popleft()
        for neighbour, edge_index in adjacency.get(node, []):
            if neighbour in parents:
                continue
            parents[neighbour] = (node, edge_index)
            if neighbour in anchor_nodes:
                reached = neighbour
                break
            queue.append(neighbour)
    if reached is None:
        return []

    edge_indices: list[int] = []
    node = reached
    while parents[node][0] is not None:
        parent, edge_index = parents[node]
        assert edge_index is not None
        edge_indices.append(edge_index)
        assert parent is not None
        node = parent
    # Reconstruction walks from anchor back to answer, which is the natural
    # prompt order: anchor -> intermediate facts -> hidden answer.
    return [paths[index] for index in edge_indices]


def _question_surface_problem(question: str) -> str:
    question = _text(question)
    if not question or not question.endswith("?"):
        return "invalid_question_punctuation"
    if not question[:1].isupper():
        return "question_not_sentence_cased"
    for pattern in MALFORMED_GOLD_QUESTION_PATTERNS:
        if pattern.search(question):
            return "malformed_gold_question_syntax"
    return ""


def _raw_support_triple(alignment: dict[str, Any]) -> dict[str, str]:
    paths = _support_paths(alignment)
    relation = _text(alignment.get("target_relation"))
    anchor = _text(alignment.get("anchor_text"))
    answer = _text(alignment.get("answer"))
    direction = _text(alignment.get("relation_direction"))
    path = next(
        (
            candidate for candidate in paths
            if _key(candidate[1]) == _key(relation)
            and (_matches_support_endpoint(candidate[0], answer) or _matches_support_endpoint(candidate[2], answer))
        ),
        paths[0] if paths else (),
    )
    if len(path) >= 3:
        subject, path_relation, obj = path
        return {"subject": subject, "predicate": relation or path_relation, "object": obj}
    if direction == "answer_is_subject":
        return {"subject": answer, "predicate": relation, "object": anchor}
    return {"subject": anchor, "predicate": relation, "object": answer}


def structural_difficulty(alignment: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Label difficulty only from the verified raw support, never dataset tags."""
    raw_paths = _support_paths(alignment)
    connected_paths = _connected_support_path(alignment)
    edge_ids = _unique(_as_list(alignment.get("supporting_edge_ids")))
    relations = _unique([path[1] for path in connected_paths])
    hops = max(1, len(connected_paths))
    relation = _key(alignment.get("target_relation")).replace(" ", "_")
    inverse = _text(alignment.get("relation_direction")) == "answer_is_subject"
    medium_signal = inverse or relation in MEDIUM_RELATIONS
    if hops >= 2:
        difficulty = "HARD"
    elif medium_signal:
        difficulty = "MEDIUM"
    else:
        difficulty = "EASY"
    return difficulty, {
        "reasoning_hops": hops,
        "supporting_edge_count": len(connected_paths),
        "raw_supporting_edge_count": len(edge_ids),
        "supporting_relation_count": max(1, len(relations)),
        "connected_support_path": bool(connected_paths),
        "prompt_supporting_path": [list(path) for path in connected_paths],
        "raw_supporting_path_count": len(raw_paths),
        "has_inverse_relation": inverse,
        "has_medium_relation": relation in MEDIUM_RELATIONS,
        "difficulty_source": "raw_graph_structure",
    }


def stable_split(context_id: str) -> str:
    value = int(hashlib.sha256(context_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    if value < 80:
        return "train"
    if value < 90:
        return "validation"
    return "test"


def _mask_prompt_segment(text: str, answer: str, aliases: list[str]) -> tuple[str, list[str]]:
    text = _text(text)
    answer = _text(answer)
    if not text:
        return "", ["empty_prompt_support"]
    if not answer:
        return "", ["missing_answer_for_prompt_masking"]
    masked = text
    matched = False
    for surface in _answer_mask_surfaces(answer):
        pattern = re.compile(rf"(?<!\w){re.escape(surface)}(?!\w)", flags=re.IGNORECASE)
        if pattern.search(masked):
            matched = True
            masked = pattern.sub(ANSWER_MARKER, masked)
    for surface in _answer_mask_surfaces(answer):
        if _contains_bounded(masked, surface):
            return "", ["answer_remains_visible_in_prompt_support"]
    for alias in aliases:
        if _contains_bounded(masked, alias):
            return "", ["answer_alias_remains_visible_in_prompt_support"]
    return masked, []


def _prompt_evidence_lines(
    alignment: dict[str, Any],
    answer: str,
    aliases: list[str],
) -> tuple[list[str], list[str], list[str]]:
    """Mask every raw supporting sentence supplied to the model.

    The first sentence is the direct answer evidence and must contain one
    exact gold span.  Additional supporting sentences are allowed to omit the
    answer, but may never reveal it if they do contain it.
    """
    primary = _text(alignment.get("evidence_sentence"))
    raw_lines = _unique([primary, *_as_list(alignment.get("supporting_evidence_sentences"))])
    if not raw_lines:
        return [], [], ["evidence_missing"]
    masked_primary, reasons = _mask_answer(primary, answer, aliases)
    if reasons:
        return [], raw_lines, reasons
    masked_lines = [masked_primary]
    for line in raw_lines[1:]:
        masked, line_reasons = _mask_prompt_segment(line, answer, aliases)
        if line_reasons:
            return [], raw_lines, line_reasons
        masked_lines.append(masked)
    return masked_lines, raw_lines, []


def _target_graph_line(
    alignment: dict[str, Any],
    answer: str,
    aliases: list[str],
) -> tuple[str, list[str]]:
    """Render the actual raw edge whose endpoint is the hidden answer.

    In a real multi-hop chain the question anchor can occur one or more edges
    away from the target relation.  Rendering ``anchor --relation--> answer``
    would then invent an edge.  The prompt must use the selected extractor
    triple itself.
    """
    support = _raw_support_triple(alignment)
    line, reasons = _mask_prompt_segment(
        f"{support['subject']} --{support['predicate']}--> {support['object']}",
        answer,
        aliases,
    )
    if reasons:
        return "", reasons
    if ANSWER_MARKER not in line:
        return "", ["target_answer_not_present_in_raw_target_edge"]
    return line, []


def _prompt_graph_lines(
    alignment: dict[str, Any],
    answer: str,
    aliases: list[str],
    connected_paths: list[tuple[str, str, str]],
) -> tuple[list[str], list[str]]:
    """Render only the connected raw chain that justifies the target answer."""
    relation = _text(alignment.get("target_relation"))
    direct_line, direct_reasons = _target_graph_line(alignment, answer, aliases)
    if direct_reasons:
        return [], direct_reasons
    lines: list[str] = []
    target_line_seen = False
    for subject, predicate, obj in connected_paths:
        is_target_edge = (
            _key(predicate) == _key(relation)
            and (_matches_support_endpoint(subject, answer) or _matches_support_endpoint(obj, answer))
        )
        if is_target_edge:
            line = direct_line
            target_line_seen = True
        else:
            line, reasons = _mask_prompt_segment(
                f"{subject} --{predicate}--> {obj}",
                answer,
                aliases,
            )
            if reasons:
                return [], reasons
        if line not in lines:
            lines.append(line)
    if not target_line_seen:
        return [], ["target_relation_not_in_connected_raw_support"]
    return lines, []


def _eligibility(alignment: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    cfg = _config()
    reasons: list[str] = []
    status = _key(alignment.get("status")).replace(" ", "_")
    graph_origin = _text(alignment.get("graph_origin"))
    answer = _text(alignment.get("answer"))
    anchor = _text(alignment.get("anchor_text"))
    question = _text(alignment.get("question"))
    relation = _text(alignment.get("target_relation"))
    evidence = _text(alignment.get("evidence_sentence"))
    relation_quality = _key(alignment.get("relation_quality"))
    provenance = _key(alignment.get("relation_provenance"))
    if not provenance:
        provenance = _key(relation_provenance_for(alignment.get("relation_source", "")))

    if not _alignment_status_is_sft_clean_enough(alignment):
        reasons.append("alignment_not_clean")
    if graph_origin != RAW_GRAPH_ORIGIN:
        reasons.append("non_raw_graph_origin")
    if bool(alignment.get("oracle_repaired")):
        reasons.append("oracle_repaired_graph")
    try:
        if float(alignment.get("alignment_score", 0.0)) < cfg["min_alignment_score"]:
            reasons.append("low_alignment_score")
    except (TypeError, ValueError):
        reasons.append("invalid_alignment_score")
    if not answer or not alignment.get("answer_node_id"):
        reasons.append("answer_node_missing")
    if not anchor or not alignment.get("anchor_node_id") or not _is_specific_anchor(anchor, answer, question):
        reasons.append("anchor_not_specific")
    if not relation:
        reasons.append("relation_missing")
    elif relation_quality not in ALLOWED_RELATION_QUALITIES:
        reasons.append("relation_not_specific")
    else:
        relation_info = canonical_relation(relation)
        if not relation_info.get("mcq_enabled"):
            reasons.append("unregistered_or_disabled_relation")
    try:
        if float(alignment.get("relation_specificity_score", 0.0)) < cfg["min_relation_specificity"]:
            reasons.append("low_relation_specificity")
    except (TypeError, ValueError):
        reasons.append("invalid_relation_specificity")
    if provenance == "question_derived":
        reasons.append("question_derived_relation")
    if not _as_list(alignment.get("supporting_edge_ids")) or not _as_list(alignment.get("supporting_path")):
        reasons.append("supporting_path_missing")
    if not evidence:
        reasons.append("evidence_missing")
    if not bool((alignment.get("evidence_answer_span") or {}).get("valid")):
        reasons.append("evidence_answer_span_missing")
    if not question or not question.endswith("?"):
        reasons.append("gold_question_invalid")
    surface_problem = _question_surface_problem(question)
    if surface_problem:
        reasons.append(surface_problem)
    if _contains_bounded(question, answer):
        reasons.append("gold_question_contains_answer")
    connected_paths = _connected_support_path(alignment)
    if not connected_paths:
        reasons.append("answer_anchor_not_connected_in_raw_support")

    aliases = [alias for alias in _as_list(alignment.get("answer_aliases")) if _safe_alias(alias, answer)]
    masked_evidences, raw_prompt_evidences, evidence_masking_reasons = _prompt_evidence_lines(
        alignment,
        answer,
        aliases,
    )
    reasons.extend(evidence_masking_reasons)
    prompt_evidence = " ".join(masked_evidences or raw_prompt_evidences)
    answer_type = _trusted_answer_type(alignment)
    prompt_entity_text = " ".join([prompt_evidence, anchor, relation])
    entity_problem = _question_entity_prompt_problem(question, prompt_entity_text)
    if entity_problem:
        reasons.append(entity_problem)
    anchor_label_problem = _anchor_parenthetical_label_problem(anchor, evidence)
    if anchor_label_problem:
        reasons.append(anchor_label_problem)
    evidence_overlap = _question_evidence_overlap(question, prompt_evidence)
    prompt_overlap = _question_prompt_overlap(question, prompt_evidence, relation, anchor, answer_type)
    if evidence_overlap < cfg["min_question_evidence_overlap"]:
        reasons.append("low_question_evidence_overlap")
    if prompt_overlap < cfg["min_question_prompt_overlap"]:
        reasons.append("low_question_prompt_overlap")

    support = _raw_support_triple(alignment)
    support["evidence"] = evidence
    relation_supported, relation_reason, relation_score = relation_evidence_support(support)
    if not relation_supported:
        reasons.append("raw_relation_not_supported:" + (relation_reason or "unknown"))
    question_supported, question_reason = question_relation_supported({
        "question": question,
        "predicate": relation,
    })
    if not question_supported:
        reasons.append("gold_question_relation_drift:" + (question_reason or "unknown"))

    masked_subgraph, graph_masking_reasons = _prompt_graph_lines(
        alignment,
        answer,
        aliases,
        connected_paths,
    )
    reasons.extend(graph_masking_reasons)
    reasons = list(dict.fromkeys(reasons))
    return reasons, {
        "answer_aliases": aliases,
        "masked_evidences": masked_evidences,
        "masked_evidence": "\n".join(masked_evidences),
        "masked_subgraph": masked_subgraph,
        "prompt_supporting_path": [list(path) for path in connected_paths],
        "question_evidence_overlap": evidence_overlap,
        "question_prompt_overlap": prompt_overlap,
        "relation_support_score": round(float(relation_score or 0.0), 4),
        "relation_support_reason": _text(relation_reason),
    }


def _prompt(
    *,
    difficulty: str,
    answer_type: str,
    relation: str,
    graph_lines: list[str],
    evidence_lines: list[str],
    include_difficulty: bool = True,
) -> str:
    lines = [
        "<TASK>",
        "GENERATE_ENGLISH_QUESTION",
    ]
    if include_difficulty:
        lines.extend([
            "",
            "<DIFFICULTY>",
            difficulty,
        ])
    lines.extend([
        "",
        "<ANSWER_TYPE>",
        answer_type,
        "",
        "<TARGET_RELATION>",
        relation,
        "",
        "<RAW_GRAPH_SUBGRAPH>",
        *graph_lines,
        "</RAW_GRAPH_SUBGRAPH>",
        "",
        "<EVIDENCE>",
        *[f"[{index}] {line}" for index, line in enumerate(evidence_lines, 1)],
        "</EVIDENCE>",
        "",
        "<CONSTRAINTS>",
        "- Write exactly one English question.",
        "- Do not reveal the hidden answer or write [ANSWER].",
        "- Use only the supplied raw graph subgraph and evidence.",
        "- Preserve the relation in natural language.",
        "- The question must have one clear answer.",
        "- Do not mention graph labels, IDs, or technical tags.",
        "</CONSTRAINTS>",
        "",
        "<QUESTION>",
    ])
    return "\n".join(lines)


def build_graph_sft_record(
    alignment: dict[str, Any],
    *,
    include_difficulty: bool = True,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Build a direct graph-to-gold-question row, or a fully explained rejection."""
    alignment = dict(alignment)
    reasons, checks = _eligibility(alignment)
    difficulty, difficulty_features = structural_difficulty(alignment)
    context_id = _text(alignment.get("context_id")) or stable_id(
        alignment.get("evidence_sentence", ""), prefix="context"
    )
    question_id = _text(alignment.get("id")) or stable_id(
        f"{context_id}\n{alignment.get('question', '')}", prefix="qa"
    )
    answer = _text(alignment.get("answer"))
    anchor = _text(alignment.get("anchor_text"))
    relation = _text(alignment.get("target_relation"))
    answer_type = _trusted_answer_type(alignment)
    exported_difficulty = difficulty if include_difficulty else NO_DIFFICULTY_LABEL
    difficulty_control = "enabled" if include_difficulty else "disabled"

    review = {
        "context_id": context_id,
        "question_id": question_id,
        "source": _text(alignment.get("dataset_source") or alignment.get("source")),
        "split": stable_split(context_id),
        "question": _text(alignment.get("question")),
        "answer": answer,
        "answer_start": alignment.get("answer_start", ""),
        "accepted": not reasons,
        "reasons": " | ".join(reasons),
        "alignment_status": _text(alignment.get("status")),
        "alignment_score": alignment.get("alignment_score", 0.0),
        "graph_origin": _text(alignment.get("graph_origin")),
        "target_relation": relation,
        "relation_quality": _text(alignment.get("relation_quality")),
        "relation_confidence": alignment.get("relation_confidence", 0.0),
        "relation_specificity_score": alignment.get("relation_specificity_score", 0.0),
        "relation_support_score": checks["relation_support_score"],
        "supporting_edge_count": difficulty_features["supporting_edge_count"],
        "reasoning_hops": difficulty_features["reasoning_hops"],
        "difficulty": exported_difficulty,
        "answer_type": answer_type,
        "anchor": anchor,
        "evidence": _text(alignment.get("evidence_sentence")),
        "masked_evidence": checks["masked_evidence"],
        "manual_review": "",
        "review_note": "",
    }
    if reasons:
        return None, review

    record = {
        "id": question_id,
        "task": "GENERATE_ENGLISH_QUESTION",
        "output_contract": GRAPH_SFT_CONTRACT,
        "split": stable_split(context_id),
        "difficulty": exported_difficulty,
        "structural_difficulty": difficulty,
        "difficulty_control": difficulty_control,
        "answer_type": answer_type,
        "target_relation": relation,
        "anchor": anchor,
        "masked_subgraph": checks["masked_subgraph"],
        "masked_evidence": checks["masked_evidences"],
        "prompt": _prompt(
            difficulty=difficulty,
            answer_type=answer_type,
            relation=relation,
            graph_lines=checks["masked_subgraph"],
            evidence_lines=checks["masked_evidences"],
            include_difficulty=include_difficulty,
        ),
        "target_question": _text(alignment.get("question")),
        "validator_metadata": {
            "context_id": context_id,
            "source": _text(alignment.get("dataset_source") or alignment.get("source")),
            "target_answer": answer,
            "answer_node_id": _text(alignment.get("answer_node_id")),
            "anchor_node_id": _text(alignment.get("anchor_node_id")),
            "answer_type_source": (
                "matched_graph_node"
                if _text(alignment.get("matched_node_type")) else _text(alignment.get("answer_type_source"))
            ),
            "supporting_edge_ids": _unique(_as_list(alignment.get("supporting_edge_ids"))),
            "supporting_path": checks["prompt_supporting_path"],
            "raw_supporting_path": alignment.get("supporting_path", []),
            "prompt_fact_count": len(checks["masked_subgraph"]),
            "prompt_evidence_count": len(checks["masked_evidences"]),
            "evidence_answer_span": alignment.get("evidence_answer_span", {}),
            "alignment_score": alignment.get("alignment_score", 0.0),
            "raw_status": _text(alignment.get("status")),
            "graph_origin": RAW_GRAPH_ORIGIN,
            "oracle_repaired": False,
            "relation_quality": _text(alignment.get("relation_quality")),
            "relation_confidence": alignment.get("relation_confidence", 0.0),
            "relation_source": _text(alignment.get("relation_source")) or "extractor_edge",
            "relation_provenance": _text(alignment.get("relation_provenance"))
            or relation_provenance_for(alignment.get("relation_source", "")),
            "relation_specificity_score": alignment.get("relation_specificity_score", 0.0),
            "relation_support_score": checks["relation_support_score"],
            "relation_support_reason": checks["relation_support_reason"],
            "question_evidence_overlap": checks["question_evidence_overlap"],
            "question_prompt_overlap": checks["question_prompt_overlap"],
            "difficulty_control": difficulty_control,
            "difficulty_source": "raw_graph_structure",
            "structural_difficulty": difficulty,
            "difficulty_features": difficulty_features,
            "masking_valid": True,
            "masking_method": "unique_gold_answer_span",
            "answer_aliases": checks["answer_aliases"],
            "sft_export_policy": "strict_raw_graph",
        },
    }
    return record, review


def _record_key(record: dict[str, Any]) -> tuple[str, str]:
    context_id = _text((record.get("validator_metadata") or {}).get("context_id"))
    return context_id, _key(record.get("target_question"))


def build_graph_sft_bundle(
    results: Iterable[dict[str, Any]],
    *,
    review_sample_size: int = 200,
    seed: int = 42,
    include_difficulty: bool = True,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    alignments: list[dict[str, Any]] = []
    review_rows: list[dict[str, Any]] = []
    graph_records: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    pipeline_error_qas = 0
    admitted_relations: Counter[str] = Counter()
    relation_cap = _config()["max_rows_per_relation"]

    for result in results:
        if result.get("pipeline_error"):
            for qa in result.get("qas", []) or []:
                pipeline_error_qas += 1
                question_id = _text(qa.get("id")) or stable_id(str(qa), prefix="qa")
                skipped.append({
                    "question_id": question_id,
                    "context_id": _text(result.get("context_id")),
                    "reason": "pipeline_error",
                    "reasons": ["pipeline_error"],
                })
            continue
        graph_records.append({
            "context_id": _text(result.get("context_id")),
            "title": _text(result.get("title")),
            "graph_origin": RAW_GRAPH_ORIGIN,
            "graph": result.get("graph", {}),
        })
        for alignment in align_qas_to_graph_result(result):
            alignment = dict(alignment)
            alignment.setdefault("graph_origin", RAW_GRAPH_ORIGIN)
            alignments.append(alignment)
            record, review = build_graph_sft_record(
                alignment,
                include_difficulty=include_difficulty,
            )
            review_rows.append(review)
            if record is None:
                skipped.append({
                    "question_id": review["question_id"],
                    "context_id": review["context_id"],
                    "reason": (review["reasons"].split(" | ")[0] if review["reasons"] else "ineligible"),
                    "reasons": [reason for reason in review["reasons"].split(" | ") if reason],
                })
                continue
            key = _record_key(record)
            if key in seen:
                review["accepted"] = False
                review["reasons"] = "duplicate_question_in_context"
                skipped.append({
                    "question_id": review["question_id"],
                    "context_id": review["context_id"],
                    "reason": "duplicate_question_in_context",
                    "reasons": ["duplicate_question_in_context"],
                })
                continue
            relation = _text(record.get("target_relation"))
            if relation_cap and admitted_relations[relation] >= relation_cap:
                review["accepted"] = False
                review["reasons"] = "relation_quota_reached"
                skipped.append({
                    "question_id": review["question_id"],
                    "context_id": review["context_id"],
                    "reason": "relation_quota_reached",
                    "reasons": ["relation_quota_reached"],
                })
                continue
            seen.add(key)
            admitted_relations[relation] += 1
            records.append(record)

    clean = [row for row in review_rows if row["accepted"]]
    flagged = [row for row in review_rows if not row["accepted"]]
    sampled = random.Random(seed).sample(clean, min(max(0, int(review_sample_size)), len(clean)))
    selected_review = flagged + sorted(sampled, key=lambda row: (row["context_id"], row["question_id"]))
    relation_counts = Counter(record["target_relation"] for record in records)
    difficulty_counts = Counter(record["difficulty"] for record in records)
    structural_difficulty_counts = Counter(record.get("structural_difficulty", "") for record in records)
    split_counts = Counter(record["split"] for record in records)
    source_counts = Counter((record.get("validator_metadata") or {}).get("source", "unknown") for record in records)
    skip_reasons = Counter(reason for row in skipped for reason in row.get("reasons", []))
    raw_statuses = Counter(_text(row.get("status")) for row in alignments)
    support_scores = [float((record.get("validator_metadata") or {}).get("relation_support_score", 0.0)) for record in records]
    alignment_scores = [float((record.get("validator_metadata") or {}).get("alignment_score", 0.0)) for record in records]
    metrics = {
        "sft_contract": GRAPH_SFT_CONTRACT,
        "sft_export_policy": "strict_raw_graph",
        "input_context_count": len(graph_records),
        "input_qa_count": len(alignments) + pipeline_error_qas,
        "alignment_count": len(alignments),
        "raw_alignment_status_counts": dict(sorted(raw_statuses.items())),
        "sft_record_count": len(records),
        "skipped_training_examples": len(skipped),
        "sft_eligibility_rate": round(len(records) / max(len(alignments), 1), 4),
        "skip_reason_counts": dict(skip_reasons.most_common()),
        "difficulty_counts": dict(sorted(difficulty_counts.items())),
        "structural_difficulty_counts": dict(sorted(structural_difficulty_counts.items())),
        "difficulty_control": "enabled" if include_difficulty else "disabled",
        "difficulty_source_counts": {"raw_graph_structure": len(records)},
        "relation_counts": dict(relation_counts.most_common()),
        "distinct_target_relations": len(relation_counts),
        "source_counts": dict(sorted(source_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "raw_graph_origin_rate": 1.0 if records else 0.0,
        "oracle_repaired_rate": 0.0 if records else 0.0,
        "raw_nonclean_sft_rate": 0.0 if records else 0.0,
        "evidence_answer_span_rate": 1.0 if records else 0.0,
        "relation_evidence_support_rate": 1.0 if records else 0.0,
        "masking_valid_rate": 1.0 if records else 0.0,
        "min_alignment_score": round(min(alignment_scores), 4) if alignment_scores else 0.0,
        "mean_alignment_score": round(sum(alignment_scores) / len(alignment_scores), 4) if alignment_scores else 0.0,
        "min_relation_support_score": round(min(support_scores), 4) if support_scores else 0.0,
        "mean_relation_support_score": round(sum(support_scores) / len(support_scores), 4) if support_scores else 0.0,
        "review_rows": len(selected_review),
        **config_manifest(),
    }
    return {
        "records": records,
        "skipped": skipped,
        "alignments": alignments,
        "review_rows": selected_review,
        "graph_records": graph_records,
        "metrics": metrics,
    }


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    return path


def _write_review_csv(path: Path, rows: Iterable[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def save_graph_sft_bundle(
    results: Iterable[dict[str, Any]],
    *,
    output_dir: Path | str,
    review_sample_size: int = 200,
    review_seed: int = 42,
    include_difficulty: bool = True,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    bundle = build_graph_sft_bundle(
        results,
        review_sample_size=review_sample_size,
        seed=review_seed,
        include_difficulty=include_difficulty,
    )
    paths = {
        "sft_jsonl_path": _write_jsonl(output_dir / "question_sft_training.jsonl", bundle["records"]),
        "alignment_jsonl_path": _write_jsonl(output_dir / "qa_alignment.jsonl", bundle["alignments"]),
        "raw_graph_jsonl_path": _write_jsonl(output_dir / "raw_extractor_graphs.jsonl", bundle["graph_records"]),
        "skipped_jsonl_path": _write_jsonl(output_dir / "question_training_skipped.jsonl", bundle["skipped"]),
        "review_csv_path": _write_review_csv(output_dir / "question_alignment_review.csv", bundle["review_rows"]),
    }
    metrics_path = output_dir / "question_training_metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(bundle["metrics"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        **{key: str(path) for key, path in paths.items()},
        "metrics_json_path": str(metrics_path),
        "sft_record_count": len(bundle["records"]),
        "alignment_rows": len(bundle["alignments"]),
        "skipped_training_examples": len(bundle["skipped"]),
        "alignment_review_rows": len(bundle["review_rows"]),
        "sft_contract": GRAPH_SFT_CONTRACT,
        "difficulty_control": bundle["metrics"]["difficulty_control"],
        "split_counts": bundle["metrics"]["split_counts"],
    }
