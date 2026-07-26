"""Deterministic question plans and masked generator inputs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re

from .qa_graph_alignment import canonical_text, normalize_space


ANSWER_MARKER = "[ANSWER]"

UNSAFE_MASK_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but",
    "by", "for", "from", "how", "if", "in", "is", "it", "of", "on", "or",
    "that", "the", "then", "these", "this", "those", "to", "was", "were",
    "what", "when", "where", "which", "who", "why", "with",
}
UNSAFE_MASK_UNITS = {
    "c", "cm", "f", "ft", "g", "h", "hr", "in", "kg", "km", "l", "lb",
    "m", "mg", "mi", "min", "ml", "mm", "oz", "s", "sec", "yd",
}
UNSAFE_MASK_LETTERS = {"a", "b", "c", "f", "m", "x", "y"}
UNSAFE_GENERIC_ALIAS_KEYS = {
    "city",
    "country",
    "form",
    "group",
    "match",
    "object",
    "person",
    "place",
    "reason",
    "reasons",
    "system",
    "the city",
    "the country",
    "the form",
    "the group",
    "the match",
    "the object",
    "the person",
    "the place",
    "the reason",
    "the reasons",
    "the system",
    "the value",
    "the work",
    "thing",
    "value",
    "work",
}


@dataclass
class MaskResult:
    """A masked string plus enough evidence to audit the transformation."""

    text: str
    masking_method: str
    masked_occurrences: int
    masking_valid: bool
    masking_reasons: list[str] = field(default_factory=list)
    source_start: int | None = None
    source_end: int | None = None
    answer_node_match: str = ""

    def to_metadata(self):
        metadata = {
            "masking_method": self.masking_method,
            "masked_occurrences": int(self.masked_occurrences),
            "masking_valid": bool(self.masking_valid),
            "masking_reasons": list(self.masking_reasons),
            "source_start": self.source_start,
            "source_end": self.source_end,
        }
        if self.answer_node_match:
            metadata["answer_node_match"] = self.answer_node_match
        return metadata


TYPE_ALIASES = {
    "DATE": "DATE_TIME",
    "TIME": "DATE_TIME",
    "CARDINAL": "NUMBER",
    "QUANTITY": "NUMBER",
    "ORG": "ORGANIZATION",
    "GPE": "LOCATION",
    "LOC": "LOCATION",
    "FAC": "FACILITY",
}

# These relations describe a name, label, or alternate form rather than a
# physical place.  Keeping them separate from LOCATION prevents prompts such
# as "Which location ...?" when the hidden answer is a local or formal name.
NAMING_RELATIONS = {
    "alias_of",
    "also_known_as",
    "alternate_name",
    "abbreviation_of",
    "called",
    "known_as",
    "named",
    "name_of",
    "short_name",
}

# The public taxonomy intentionally has no WHICH_GROUP label.  WHICH_OBJECT
# remains compatible with the export filter while the form hint below tells a
# generator to use a natural noun such as "groups" or "categories".
GROUP_PARTITION_RELATIONS = {
    "categorized_into",
    "classified_into",
    "divided_into",
    "grouped_into",
    "partitioned_into",
    "separated_into",
    "split_into",
}

NAMED_SINGULAR_ANSWER_TYPES = {
    "ACADEMIC_FIELD",
    "DATE_TIME",
    "FACILITY",
    "LOCATION",
    "ORGANIZATION",
    "PERSON",
    "WORK_OF_ART",
}

SINGULAR_ICS_TERMS = {
    "aerodynamics",
    "economics",
    "electronics",
    "ethics",
    "linguistics",
    "mathematics",
    "mechanics",
    "news",
    "physics",
    "politics",
    "statistics",
}


@dataclass
class QuestionPlan:
    question_id: str
    question_type: str
    difficulty: str
    answer_type: str
    target_relation: str
    answer_node_id: str
    question_type_source: str = ""
    question_type_confidence: float = 0.0
    anchor_node_ids: list[str] = field(default_factory=list)
    supporting_node_ids: list[str] = field(default_factory=list)
    supporting_edge_ids: list[str] = field(default_factory=list)
    relation_direction: str = ""
    constraints: dict = field(default_factory=dict)
    answer_cardinality: str = "unknown"
    answer_surface_kind: str = ""
    question_form_hint: str = ""

    def to_dict(self):
        return asdict(self)


def normalize_answer_type(answer_type):
    value = normalize_space(answer_type or "CONCEPT").upper()
    return TYPE_ALIASES.get(value, value)


def normalize_relation(relation):
    return normalize_space(relation).casefold().replace(" ", "_")


def _is_explicit_answer_list(answer):
    """Return whether a surface explicitly contains multiple answer values."""

    value = normalize_space(answer)
    key = value.casefold()
    if not value:
        return False
    if ";" in value or re.search(r"\b(?:both|one|another|the other)\b", key):
        return True
    if re.search(r",\s*(?:and|or|the other|another)\b", key):
        return True
    return bool(re.search(r"\b(?:and|or)\b", key))


def _is_strong_explicit_answer_list(answer):
    """Return whether punctuation or a list marker proves multiple values."""

    value = normalize_space(answer)
    key = value.casefold()
    return bool(
        ";" in value
        or re.search(r"\b(?:both|one|another|the other)\b", key)
        or re.search(r",\s*(?:and|or|the other|another)\b", key)
    )


def infer_answer_cardinality(answer, answer_type=""):
    """Infer safe singular/plural guidance for a hidden answer.

    This is intentionally conservative: named entities and academic fields are
    singular by default, so morphology alone does not turn "statistical
    mechanics" or "the United States" into a plural subject.  Explicit lists
    still win because they need plural question wording.
    """

    value = normalize_space(answer)
    key = canonical_text(value)
    normalized_type = normalize_answer_type(answer_type)
    if not value:
        return "unknown"
    if normalized_type in NAMED_SINGULAR_ANSWER_TYPES:
        # A conjunction can be part of one proper name (for example,
        # "Trinidad and Tobago"), so require stronger list evidence before
        # treating a named answer as plural.
        return "plural" if _is_strong_explicit_answer_list(value) else "singular"
    if _is_explicit_answer_list(value):
        return "plural"

    words = re.findall(r"[^\W_]+", key, flags=re.UNICODE)
    last_word = words[-1] if words else ""
    if last_word in SINGULAR_ICS_TERMS or last_word.endswith("ics"):
        return "singular"
    if last_word.endswith("s") and not last_word.endswith(("ss", "us")):
        return "plural"
    return "singular"


def infer_answer_surface_kind(answer, answer_type, relation="", answer_cardinality=""):
    """Describe the non-sensitive surface form a generator should ask for."""

    normalized_type = normalize_answer_type(answer_type)
    normalized_relation = normalize_relation(relation)
    cardinality = answer_cardinality or infer_answer_cardinality(answer, normalized_type)
    if normalized_relation in NAMING_RELATIONS:
        return "name"
    if normalized_type == "GROUP":
        return "group_list" if cardinality == "plural" and _is_explicit_answer_list(answer) else "group"
    if normalized_type == "LOCATION":
        return "named_location"
    return "entity"


def question_form_hint(question_type, relation, relation_direction, answer_cardinality, answer_surface_kind):
    """Give a generator grammar guidance without exposing the answer text."""

    hints = []
    if relation_direction == "answer_is_subject" and answer_cardinality in {"singular", "plural"}:
        agreement = "singular" if answer_cardinality == "singular" else "plural"
        hints.append(
            f"Use {agreement} verb agreement when the hidden answer is the grammatical subject."
        )
    if answer_surface_kind == "name":
        hints.append("Ask for the alternate, local, or formal name; do not ask where it is located.")
    elif answer_surface_kind == "group_list":
        hints.append("Ask which groups or categories are involved and preserve the complete list.")
    elif answer_surface_kind == "group":
        hints.append("Use a natural group or category noun instead of a vague object label.")
    elif answer_surface_kind == "named_location" and question_type == "WHICH_LOCATION":
        hints.append("Ask for the location by name and use singular agreement unless the evidence gives a list.")
    if normalize_relation(relation) in GROUP_PARTITION_RELATIONS:
        hints.append("Express the partition relation naturally; do not ask a vague related-to question.")
    return " ".join(hints)


def _question_type(label, source, confidence):
    return {
        "question_type": label,
        "question_type_source": source,
        "question_type_confidence": round(float(confidence), 4),
    }


def infer_planned_question_type_info(relation, answer_type, relation_direction="", event_role="", gold_question=""):
    """Infer the fine question type and retain why that label was selected."""

    relation = normalize_relation(relation)
    answer_type = normalize_answer_type(answer_type)
    relation_direction = normalize_relation(relation_direction)
    event_role = normalize_relation(event_role)
    question = normalize_space(gold_question)
    key = question.casefold()

    # Explicit question wording has priority over graph-derived metadata.  A
    # leading time/place adjunct may precede the auxiliary in a yes/no question.
    has_wh_word = bool(re.search(r"\b(?:what|which|who|whose|whom|where|when|why|how)\b", key))
    yes_no_question = bool(
        not has_wh_word
        and (
            re.match(r"^(?:is|are|was|were|do|does|did|can|could|should|would|has|have|had)\b", key)
            or re.match(
                r"^(?:throughout|during|before|after|under|within|in|at|on)\b[^?]{0,100}?\b"
                r"(?:is|are|was|were|do|does|did|can|could|should|would|has|have|had)\b",
                key,
            )
        )
    )
    if yes_no_question:
        return _question_type("BINARY_CHOICE", "explicit_wh_phrase", 0.98)
    if re.search(r"\bhow\s+many\s+(?:years?|months?|weeks?|days?|hours?|minutes?|seconds?)\b", key):
        return _question_type("HOW_LONG", "explicit_wh_phrase", 0.98)
    if re.search(r"\bhow\s+many\b", key):
        return _question_type("HOW_MANY", "explicit_wh_phrase", 0.98)
    if re.search(r"\bhow\s+much\b|\b(?:what|which)\s+(?:percent|percentage|amount|quantity)\b", key):
        return _question_type("HOW_MUCH", "explicit_wh_phrase", 0.98)
    explicit_prefixes = (
        (r"^how\s+long\b", "HOW_LONG"),
        (r"^how\s+(?:often|frequently)\b", "HOW_OFTEN"),
        (r"^how\s+(?:is|are|was|were)\b.*\borganiz(?:e|ed|ation)\b", "HOW_ORGANIZED"),
        (r"^why\b", "WHY_PURPOSE" if relation in {"purpose", "used_for", "intended_for"} else "WHY_CAUSE"),
        (r"^(?:what|which)\s+(?:effect|result|impact|consequence)\b", "WHAT_EFFECT"),
        (r"^(?:what|which)\s+purpose\b", "WHAT_PURPOSE"),
        (r"^when\b|^(?:(?:in|on|during)\s+)?(?:what|which)\s+(?:year|date|period|century)\b", "WHEN"),
        (r"^where\b", "WHERE"),
        (r"^who\b", "WHO"),
        (r"^to\s+whom\b|^whom\b", "TO_WHOM"),
    )
    for pattern, label in explicit_prefixes:
        if re.search(pattern, key):
            return _question_type(label, "explicit_wh_phrase", 0.98)

    typed_wh_patterns = (
        (r"\b(?:what|which)\s+(?:company|organization|organisation|agency|association|institution|university|league|club|group)\b", "WHICH_ORGANIZATION"),
        (r"\b(?:what|which)\s+(?:person|man|woman|author|artist|singer|president|minister|admiral|general)\b", "WHICH_PERSON"),
        (r"\b(?:what|which)\s+(?:city|country|state|province|borough|place|location|peninsula|island|region|nation)\b", "WHICH_LOCATION"),
        (r"\b(?:what|which)\s+(?:building|facility|stadium|hospital|museum|station|structure)\b", "WHICH_STRUCTURE"),
        (r"\b(?:what|which)\s+(?:book|novel|album|song|film|movie|newspaper|magazine|work)\b", "WHICH_WORK_OF_ART"),
    )
    for pattern, label in typed_wh_patterns:
        if re.search(pattern, key):
            return _question_type(label, "wh_phrase_plus_answer_type", 0.96)

    # A name relation is semantically different from a location question even
    # when the alternate name happens to be a geographic entity.  Handle it
    # before the broad answer-type mapping below.
    if relation in NAMING_RELATIONS:
        return _question_type("WHAT_DEFINITION", "naming_relation", 0.90)
    if relation in GROUP_PARTITION_RELATIONS and answer_type == "GROUP":
        return _question_type("WHICH_OBJECT", "relation_plus_answer_type", 0.90)

    wh_answer_type_labels = {
        "PERSON": "WHICH_PERSON",
        "ORGANIZATION": "WHICH_ORGANIZATION",
        "LOCATION": "WHICH_LOCATION",
        "FACILITY": "WHICH_STRUCTURE",
        "BODY_OF_WATER": "WHICH_LOCATION",
        "WORK_OF_ART": "WHICH_WORK_OF_ART",
    }
    if re.search(r"\b(?:what|which)\b", key) and answer_type in wh_answer_type_labels:
        return _question_type(wh_answer_type_labels[answer_type], "wh_phrase_plus_answer_type", 0.92)
    if re.search(r"\b(?:higher|lower|greater|less|more|wider|narrower|superior|inferior|difference|compared)\b", key):
        return _question_type("COMPARATIVE", "explicit_comparison", 0.92)

    relation_types = {
        "publication_frequency": "HOW_OFTEN",
        "frequency": "HOW_OFTEN",
        "duration": "HOW_LONG",
        "method": "HOW_METHOD",
        "organized_as": "HOW_ORGANIZED",
        "purpose": "WHAT_PURPOSE",
        "used_for": "WHAT_PURPOSE",
        "caused_by": "WHY_CAUSE",
        "cause": "WHY_CAUSE",
        "because_of": "WHY_CAUSE",
        "instance_of": "WHAT_DEFINITION",
        "defines": "WHAT_DEFINITION",
        "known_as": "WHAT_DEFINITION",
        "alias_of": "WHAT_DEFINITION",
        "word_example": "WHAT_OBJECT",
    }
    if relation in relation_types:
        return _question_type(relation_types[relation], "target_relation", 0.88)
    if relation in {
        "became_dominant_about",
        "became_science_focus_in",
        "breached_in",
        "completed_in",
        "date",
        "died_in",
        "ended_in",
        "founded_in",
        "inception",
        "opened_in",
        "released_in",
        "starred_as_in",
        "time",
    }:
        return _question_type("WHEN", "target_relation", 0.88)
    if relation in {"location", "located_in", "near", "next_to", "proximity_to", "broadcasts_from", "placed_on"}:
        return _question_type("WHERE" if key.startswith("where") else "WHICH_LOCATION", "target_relation", 0.86)
    if relation in {"quantity", "count", "number", "certification_count", "household_count", "annual_rainfall", "annual_precipitation", "ore_reserve_million_tonnes"}:
        label = "HOW_MUCH" if key.startswith("how much") else "HOW_MANY"
        return _question_type(label, "target_relation", 0.86)
    if relation in {"created_by", "defended_by", "designed_by", "written_by", "founded_by", "disbanded_by"} and answer_type == "PERSON":
        return _question_type("WHO", "target_relation", 0.88)
    if relation in {"appeared_to", "recipient"} and answer_type == "PERSON":
        return _question_type("TO_WHOM", "target_relation", 0.86)

    answer_type_labels = {
        "PERSON": "WHICH_PERSON",
        "ORGANIZATION": "WHICH_ORGANIZATION",
        "LOCATION": "WHICH_LOCATION",
        "FACILITY": "WHICH_STRUCTURE",
        "BODY_OF_WATER": "WHICH_LOCATION",
        "WORK_OF_ART": "WHICH_WORK_OF_ART",
        "DATE_TIME": "WHEN",
        "DURATION": "HOW_LONG",
        "NUMBER": "HOW_MANY",
        "CAUSE": "WHY_CAUSE",
        "GROUP": "WHICH_OBJECT",
        "WORD": "WHAT_OBJECT",
        "ATTRIBUTE": "WHAT_OBJECT",
        "DEFINITION": "WHAT_DEFINITION",
    }
    if answer_type in answer_type_labels:
        return _question_type(answer_type_labels[answer_type], "answer_type", 0.82)
    if relation_direction == "answer_is_subject" and key.startswith("how"):
        return _question_type("HOW_METHOD", "relation_direction", 0.70)
    if event_role in {"cause", "reason"}:
        return _question_type("WHY_CAUSE", "event_role", 0.76)
    if event_role == "purpose":
        return _question_type("WHY_PURPOSE", "event_role", 0.76)
    if event_role == "method":
        return _question_type("HOW_METHOD", "event_role", 0.76)
    if key.startswith("which"):
        return _question_type("WHICH_OBJECT", "explicit_wh_phrase", 0.72)
    if key.startswith("what"):
        return _question_type("WHAT_OBJECT", "explicit_wh_phrase", 0.70)
    if relation:
        return _question_type("WHAT_OBJECT", "target_relation_fallback", 0.62)
    return _question_type("WHAT_OBJECT", "fallback", 0.50)


def infer_planned_question_type(relation, answer_type, relation_direction="", event_role="", gold_question=""):
    return infer_planned_question_type_info(
        relation,
        answer_type,
        relation_direction=relation_direction,
        event_role=event_role,
        gold_question=gold_question,
    )["question_type"]


def default_constraints():
    return {
        "language": "English",
        "one_question_only": True,
        "must_not_reveal_answer": True,
        "must_be_answerable": True,
        "must_be_grounded": True,
        "no_graph_labels": True,
        "preserve_relation_meaning": True,
        "avoid_vague_relation_fallbacks": True,
    }


def build_question_plan(alignment, requested_difficulty="EASY"):
    answer_type = normalize_answer_type(alignment.get("answer_type", "CONCEPT"))
    target_relation = normalize_relation(alignment.get("target_relation", ""))
    relation_direction = normalize_relation(alignment.get("relation_direction", ""))
    question_type_info = infer_planned_question_type_info(
        target_relation,
        answer_type,
        relation_direction=relation_direction,
        gold_question=alignment.get("question", ""),
    )
    answer_cardinality = infer_answer_cardinality(alignment.get("answer", ""), answer_type)
    answer_surface_kind = infer_answer_surface_kind(
        alignment.get("answer", ""),
        answer_type,
        relation=target_relation,
        answer_cardinality=answer_cardinality,
    )
    anchor_id = alignment.get("anchor_node_id", "")
    answer_id = alignment.get("answer_node_id", "")
    supporting_nodes = [node_id for node_id in [anchor_id, answer_id] if node_id]
    return QuestionPlan(
        question_id=alignment.get("id", ""),
        question_type=question_type_info["question_type"],
        difficulty=normalize_space(requested_difficulty or "EASY").upper(),
        answer_type=answer_type,
        target_relation=target_relation,
        answer_node_id=answer_id,
        question_type_source=question_type_info["question_type_source"],
        question_type_confidence=question_type_info["question_type_confidence"],
        anchor_node_ids=[anchor_id] if anchor_id else [],
        supporting_node_ids=list(dict.fromkeys(supporting_nodes)),
        supporting_edge_ids=list(alignment.get("supporting_edge_ids", []) or []),
        relation_direction=relation_direction,
        constraints=default_constraints(),
        answer_cardinality=answer_cardinality,
        answer_surface_kind=answer_surface_kind,
        question_form_hint=question_form_hint(
            question_type_info["question_type"],
            target_relation,
            relation_direction,
            answer_cardinality,
            answer_surface_kind,
        ),
    )


def is_safe_mask_alias(alias):
    """Return whether an alias is specific enough for masking/leakage checks."""

    value = normalize_space(alias)
    key = canonical_text(value)
    if len(value) < 3 or not re.search(r"\w", value, flags=re.UNICODE):
        return False
    if key in UNSAFE_MASK_LETTERS:
        return False
    if key in UNSAFE_GENERIC_ALIAS_KEYS:
        return False
    if len(value.split()) == 1 and key in UNSAFE_MASK_STOPWORDS | UNSAFE_MASK_UNITS:
        return False
    return True


def _bounded_phrase_pattern(value):
    value = normalize_space(value)
    if not value:
        return None
    escaped = r"\s+".join(re.escape(part) for part in value.split())
    return re.compile(rf"(?<!\w){escaped}(?!\w)", flags=re.IGNORECASE | re.UNICODE)


def find_bounded_phrase_spans(text, value):
    pattern = _bounded_phrase_pattern(value)
    if pattern is None:
        return []
    return [match.span() for match in pattern.finditer(str(text or ""))]


def contains_bounded_phrase(text, value):
    return bool(find_bounded_phrase_spans(text, value))


def _safe_aliases(aliases):
    values = []
    seen = set()
    for alias in aliases or []:
        value = normalize_space(alias)
        key = canonical_text(value)
        if key and key not in seen and is_safe_mask_alias(value):
            seen.add(key)
            values.append(value)
    return values


def validate_masked_output(
    original_text,
    masked_text,
    answer,
    aliases=None,
    marker=ANSWER_MARKER,
    source_start=None,
    source_end=None,
):
    """Validate marker count, span preservation, and remaining answer leakage."""

    original = str(original_text or "")
    masked = str(masked_text or "")
    reasons = []
    occurrences = masked.count(marker)
    if marker in original:
        reasons.append("preexisting_answer_marker")
    if occurrences != 1:
        reasons.append("masked_answer_occurrence_invalid")

    if source_start is not None and source_end is not None:
        expected = original[:source_start] + marker + original[source_end:]
        if masked != expected:
            reasons.append("text_changed_outside_answer_span")

    if contains_bounded_phrase(masked, answer):
        reasons.append("answer_remains_visible")
    remaining_aliases = [
        alias for alias in _safe_aliases(aliases)
        if canonical_text(alias) != canonical_text(answer)
        and contains_bounded_phrase(masked, alias)
    ]
    if remaining_aliases:
        reasons.append("answer_alias_remains_visible")

    return {
        "masking_valid": not reasons,
        "masked_occurrences": occurrences,
        "masking_reasons": list(dict.fromkeys(reasons)),
        "remaining_aliases": remaining_aliases,
    }


def _mask_result(original, masked, answer, aliases, method, marker, start, end):
    validation = validate_masked_output(
        original,
        masked,
        answer,
        aliases=aliases,
        marker=marker,
        source_start=start,
        source_end=end,
    )
    return MaskResult(
        text=masked,
        masking_method=method,
        masked_occurrences=validation["masked_occurrences"],
        masking_valid=validation["masking_valid"],
        masking_reasons=validation["masking_reasons"],
        source_start=start,
        source_end=end,
    )


def _invalid_mask_result(text, method, reason, marker=ANSWER_MARKER):
    original = str(text or "")
    reasons = [reason]
    occurrences = original.count(marker)
    if occurrences != 1:
        reasons.append("masked_answer_occurrence_invalid")
    return MaskResult(
        text=original,
        masking_method=method,
        masked_occurrences=occurrences,
        masking_valid=False,
        masking_reasons=list(dict.fromkeys(reasons)),
    )


def mask_answer_by_span(
    text,
    answer_start,
    answer_text,
    answer_end=None,
    aliases=None,
    marker=ANSWER_MARKER,
    method="gold_span",
):
    """Mask exactly the supplied answer span without normalizing surrounding text."""

    original = str(text or "")
    try:
        start = int(answer_start)
        end = int(answer_end) if answer_end is not None else start + len(str(answer_text or ""))
    except (TypeError, ValueError):
        return _invalid_mask_result(original, method, "invalid_answer_span", marker=marker)
    if not answer_text or start < 0 or end <= start or end > len(original):
        return _invalid_mask_result(original, method, "invalid_answer_span", marker=marker)
    span_text = original[start:end]
    if normalize_space(span_text).casefold() != normalize_space(answer_text).casefold():
        return _invalid_mask_result(original, method, "answer_span_text_mismatch", marker=marker)
    if (
        (start > 0 and original[start - 1].isalnum() and span_text[:1].isalnum())
        or (end < len(original) and original[end].isalnum() and span_text[-1:].isalnum())
    ):
        return _invalid_mask_result(original, method, "answer_span_not_phrase_bounded", marker=marker)
    masked = original[:start] + marker + original[end:]
    return _mask_result(original, masked, answer_text, aliases, method, marker, start, end)


def mask_answer_text_result(text, answer, aliases=None, marker=ANSWER_MARKER):
    """Bounded fallback masking used only when a reliable span is unavailable."""

    original = str(text or "")
    answer_matches = find_bounded_phrase_spans(original, answer)
    if len(answer_matches) > 1:
        return _invalid_mask_result(original, "bounded_answer", "ambiguous_answer_match", marker=marker)
    if len(answer_matches) == 1:
        start, end = answer_matches[0]
        masked = original[:start] + marker + original[end:]
        return _mask_result(original, masked, answer, aliases, "bounded_answer", marker, start, end)

    alias_matches = []
    for alias in _safe_aliases(aliases):
        alias_matches.extend((start, end, alias) for start, end in find_bounded_phrase_spans(original, alias))
    unique_matches = {(start, end): alias for start, end, alias in alias_matches}
    if len(unique_matches) > 1:
        return _invalid_mask_result(original, "bounded_alias", "ambiguous_alias_match", marker=marker)
    if len(unique_matches) == 1:
        (start, end), alias = next(iter(unique_matches.items()))
        masked = original[:start] + marker + original[end:]
        return _mask_result(original, masked, answer, aliases, "bounded_alias", marker, start, end)
    return _invalid_mask_result(original, "none", "answer_not_found", marker=marker)


def mask_answer_text(text, answer, aliases=None, marker=ANSWER_MARKER):
    """Compatibility wrapper returning only the bounded fallback text."""

    return mask_answer_text_result(text, answer, aliases=aliases, marker=marker).text


def _endpoint_key(value):
    return canonical_text(normalize_space(value))


def _answer_node_surface_match(answer, answer_node_name, aliases, evidence):
    """Classify narrow, evidence-grounded node-label variants of a gold answer."""

    answer_key = _endpoint_key(answer)
    node_key = _endpoint_key(answer_node_name)
    if not answer_key or not node_key:
        return "missing"
    if node_key == answer_key:
        return "exact"
    alias_keys = {_endpoint_key(alias) for alias in _safe_aliases(aliases)}
    if node_key in alias_keys:
        return "safe_alias"
    if re.sub(r"^(?:in|on|at|to|from|by|during)\s+", "", answer_key) == node_key:
        return "preposition_dropped_variant"

    # A relaxed surface match is safe only when the complete node label is
    # itself present in the supplied evidence. This prevents accepting an
    # extractor expansion merely because it contains a short answer token.
    if not contains_bounded_phrase(evidence, answer_node_name):
        return "mismatch"
    spans = find_bounded_phrase_spans(answer_node_name, answer)
    if len(spans) != 1:
        return "mismatch"
    start, end = spans[0]
    prefix = answer_node_name[:start].strip().casefold()
    suffix = answer_node_name[end:].strip().casefold()
    if prefix in {"a", "an", "the"} and not suffix:
        return "article_variant"
    if prefix in {"lower", "upper", "central", "northern", "southern", "eastern", "western"} and not suffix:
        return "location_modifier_variant"
    if re.fullmatch(r"(?:the\s+)?(?:early|mid|late)[-\s]*", prefix) and not suffix:
        return "temporal_modifier_variant"
    if prefix in {"that", "this", "these", "those", "several", "some", "many", "one"} and not suffix:
        return "determiner_quantity_prefix_variant"
    if prefix in {"the grand vizier", "grand vizier"} and not suffix:
        return "title_prefix_variant"
    if not prefix and re.fullmatch(r"\([^)]{2,}(?:\))?", suffix):
        return "parenthetical_variant"
    if (
        not prefix
        and re.fullmatch(
            r"(?:new\s+)?(?:cases?|birds?|cult|cults|packages?|techniques?|structures?)",
            suffix,
        )
    ):
        return "countable_noun_suffix_variant"
    if (
        prefix in {"about", "around", "approximately", "roughly", "nearly", "over", "under"}
        and re.fullmatch(r"(?:cases?|birds?|people|students?|units?)", suffix)
    ):
        return "quantity_phrase_variant"
    if not prefix and re.fullmatch(
        r"(?:years?|months?|days?|percent|percentage points?|inches?|centimetres?|centimeters?|cm|mm|m|km|kg|g|ft|feet)",
        suffix,
    ):
        return "unit_suffix_variant"
    if (
        not prefix
        and re.fullmatch(r"(?:match|resource|borough|city|country|person|leader|school|cult|capital)", suffix)
    ):
        return "type_noun_suffix_variant"
    if (
        not prefix
        and len(re.findall(r"\w+", normalize_space(answer), flags=re.UNICODE)) >= 2
        and re.match(r"^(?:and|or)\b\s+\S", suffix)
    ):
        return "coordinated_value_variant"
    compact_prefix = prefix.strip(" ,;:-")
    compact_suffix = suffix.strip(" ,;:-")
    if (
        len(answer_key) >= 4
        and "," not in suffix
        and len(compact_prefix.split()) <= 3
        and len(compact_suffix.split()) <= 2
        and compact_suffix in {"resource", "term", "phrase", "name", "label", "capital"}
    ):
        return "container_phrase_variant"
    return "mismatch"


def masked_subgraph_result_from_alignment(alignment, marker=ANSWER_MARKER):
    answer = alignment.get("answer", "")
    answer_node_name = alignment.get("answer_node_name", "")
    alias_keys = {_endpoint_key(value) for value in _safe_aliases(alignment.get("answer_aliases", []))}
    answer_key = _endpoint_key(answer)
    answer_node_key = _endpoint_key(answer_node_name)
    answer_node_match = _answer_node_surface_match(
        answer,
        answer_node_name,
        alignment.get("answer_aliases", []),
        alignment.get("evidence_sentence", ""),
    )
    answer_node_mismatch = answer_node_match == "mismatch"
    primary_keys = {key for key in {answer_key, answer_node_key} if key}
    paths = []
    for raw_path in alignment.get("supporting_path", []) or []:
        if isinstance(raw_path, (list, tuple)) and len(raw_path) >= 3:
            paths.append([normalize_space(raw_path[0]), raw_path[1], normalize_space(raw_path[2])])

    primary_positions = []
    for path_index, (subject, _, obj) in enumerate(paths):
        if _endpoint_key(subject) in primary_keys:
            primary_positions.append((path_index, 0))
        if _endpoint_key(obj) in primary_keys:
            primary_positions.append((path_index, 2))

    method = "answer_endpoint"
    selected_positions = []
    if primary_positions:
        direction = normalize_relation(alignment.get("relation_direction", ""))
        preferred_endpoint = (
            0 if direction == "answer_is_subject"
            else 2 if direction == "answer_is_object"
            else None
        )

        def position_priority(position):
            path_index, endpoint_index = position
            endpoint_penalty = (
                0
                if preferred_endpoint is None or endpoint_index == preferred_endpoint
                else 1
            )
            return (path_index != 0, endpoint_penalty, path_index)

        selected_positions = [min(primary_positions, key=position_priority)]
    if not selected_positions and paths:
        direction = normalize_relation(alignment.get("relation_direction", ""))
        endpoint_index = 0 if direction == "answer_is_subject" else 2 if direction == "answer_is_object" else None
        if endpoint_index is not None:
            selected_positions = [(0, endpoint_index)]
            method = "relation_direction_endpoint"
        else:
            alias_positions = []
            for path_index, (subject, _, obj) in enumerate(paths):
                if _endpoint_key(subject) in alias_keys:
                    alias_positions.append((path_index, 0))
                if _endpoint_key(obj) in alias_keys:
                    alias_positions.append((path_index, 2))
            if len(alias_positions) == 1:
                selected_positions = alias_positions
                method = "alias_endpoint"

    selected = set(selected_positions)
    lines = []
    for path_index, (subject, predicate, obj) in enumerate(paths):
        if (path_index, 0) in selected:
            subject = marker
        if (path_index, 2) in selected:
            obj = marker
        lines.append(f"{subject} --{normalize_relation(predicate)}--> {obj}")

    text = "\n".join(lines)
    reasons = ["answer_node_mismatch"] if answer_node_mismatch else []
    occurrences = text.count(marker)
    if occurrences != 1:
        reasons.append("masked_subgraph_occurrence_invalid")
    if contains_bounded_phrase(text, answer):
        reasons.append("answer_remains_visible")
    if any(contains_bounded_phrase(text, alias) for alias in _safe_aliases(alignment.get("answer_aliases", []))):
        reasons.append("answer_alias_remains_visible")
    result = MaskResult(
        text=text,
        masking_method=method,
        masked_occurrences=occurrences,
        masking_valid=not reasons,
        masking_reasons=list(dict.fromkeys(reasons)),
        answer_node_match=answer_node_match,
    )
    return lines, result


def masked_subgraph_from_alignment(alignment, marker=ANSWER_MARKER):
    return masked_subgraph_result_from_alignment(alignment, marker=marker)[0]


def masked_evidence_result_from_alignment(alignment, marker=ANSWER_MARKER):
    answer = alignment.get("answer", "")
    aliases = alignment.get("answer_aliases", [])
    evidence = alignment.get("evidence_sentence", "")
    local_start = alignment.get("evidence_answer_start")
    local_end = alignment.get("evidence_answer_end")
    if local_start is not None:
        return mask_answer_by_span(
            evidence,
            local_start,
            answer,
            answer_end=local_end,
            aliases=aliases,
            marker=marker,
        )

    evidence_start = alignment.get("evidence_start")
    global_answer_start = alignment.get("answer_start")
    if evidence_start is not None and global_answer_start is not None:
        try:
            derived_start = int(global_answer_start) - int(evidence_start)
        except (TypeError, ValueError):
            return _invalid_mask_result(evidence, "derived_gold_span", "invalid_answer_span", marker=marker)
        return mask_answer_by_span(
            evidence,
            derived_start,
            answer,
            aliases=aliases,
            marker=marker,
            method="derived_gold_span",
        )
    return mask_answer_text_result(evidence, answer, aliases=aliases, marker=marker)


def masked_evidence_from_alignment(alignment, marker=ANSWER_MARKER):
    result = masked_evidence_result_from_alignment(alignment, marker=marker)
    return [result.text] if result.text else []


def generator_input_from_plan(plan, alignment, marker=ANSWER_MARKER):
    if isinstance(plan, QuestionPlan):
        plan_dict = plan.to_dict()
    else:
        plan_dict = dict(plan)
    subgraph_lines, subgraph_result = masked_subgraph_result_from_alignment(alignment, marker=marker)
    evidence_result = masked_evidence_result_from_alignment(alignment, marker=marker)
    anchor = normalize_space(alignment.get("anchor_text", ""))
    masking_reasons = []
    masking_reasons.extend(f"evidence:{reason}" for reason in evidence_result.masking_reasons)
    masking_reasons.extend(f"subgraph:{reason}" for reason in subgraph_result.masking_reasons)
    if alignment.get("anchor_node_id") and alignment.get("anchor_node_id") == alignment.get("answer_node_id"):
        masking_reasons.append("answer_anchor_collision")
    if contains_bounded_phrase(anchor, alignment.get("answer", "")):
        masking_reasons.append("answer_visible_in_anchor")
    if any(contains_bounded_phrase(anchor, alias) for alias in _safe_aliases(alignment.get("answer_aliases", []))):
        masking_reasons.append("answer_alias_visible_in_anchor")
    masking_reasons = list(dict.fromkeys(masking_reasons))
    masking_valid = evidence_result.masking_valid and subgraph_result.masking_valid and not masking_reasons
    masking_metadata = {
        "masking_method": evidence_result.masking_method,
        "masked_occurrences": evidence_result.masked_occurrences,
        "masking_valid": masking_valid,
        "masking_reasons": masking_reasons,
        "evidence": evidence_result.to_metadata(),
        "subgraph": subgraph_result.to_metadata(),
    }
    return {
        "task": "GENERATE_ENGLISH_QUESTION",
        "question_type": plan_dict.get("question_type", ""),
        "difficulty": plan_dict.get("difficulty", ""),
        "answer_type": plan_dict.get("answer_type", ""),
        "answer_cardinality": plan_dict.get("answer_cardinality", "unknown"),
        "answer_surface_kind": plan_dict.get("answer_surface_kind", ""),
        "question_form_hint": plan_dict.get("question_form_hint", ""),
        "target_relation": plan_dict.get("target_relation", ""),
        "anchor": anchor,
        "masked_subgraph": subgraph_lines,
        "masked_evidence": [evidence_result.text] if evidence_result.text else [],
        "masking_method": masking_metadata["masking_method"],
        "masked_occurrences": masking_metadata["masked_occurrences"],
        "masking_valid": masking_metadata["masking_valid"],
        "masking_reasons": masking_metadata["masking_reasons"],
        "masking": masking_metadata,
        "constraints": dict(plan_dict.get("constraints", {}) or {}),
    }


def generator_input_contains_answer(generator_input, answer, aliases=None):
    visible_text = "\n".join([
        str(generator_input.get("anchor", "")),
        *[str(value) for value in generator_input.get("masked_subgraph", []) or []],
        *[str(value) for value in generator_input.get("masked_evidence", []) or []],
    ])
    if contains_bounded_phrase(visible_text, answer):
        return True
    return any(contains_bounded_phrase(visible_text, alias) for alias in _safe_aliases(aliases))


def serialize_generator_prompt(generator_input):
    graph_lines = "\n".join(generator_input.get("masked_subgraph", []) or [])
    evidence_lines = "\n".join(generator_input.get("masked_evidence", []) or [])
    constraints = generator_input.get("constraints", {}) or {}
    constraint_lines = []
    if constraints.get("one_question_only", True):
        constraint_lines.append("- Write exactly one English question.")
    if constraints.get("must_not_reveal_answer", True):
        constraint_lines.append("- Do not include [ANSWER] or reveal the target answer.")
    if constraints.get("must_be_grounded", True):
        constraint_lines.append("- Use only the supplied facts.")
    if constraints.get("must_be_answerable", True):
        constraint_lines.append("- The question must have one clear answer.")
    if constraints.get("no_graph_labels", True):
        constraint_lines.append("- Do not mention graph labels or technical tags.")
    if constraints.get("preserve_relation_meaning"):
        constraint_lines.append("- Preserve the supplied relation exactly in natural English.")
    if constraints.get("avoid_vague_relation_fallbacks"):
        constraint_lines.append("- Do not replace the relation with vague wording such as 'related to'.")
    form_hint = normalize_space(generator_input.get("question_form_hint", ""))
    if form_hint:
        constraint_lines.append(f"- {form_hint}")
    return "\n".join([
        "<TASK>",
        generator_input.get("task", "GENERATE_ENGLISH_QUESTION"),
        "",
        "<QUESTION_TYPE>",
        generator_input.get("question_type", ""),
        "",
        "<DIFFICULTY>",
        generator_input.get("difficulty", ""),
        "",
        "<ANSWER_TYPE>",
        generator_input.get("answer_type", ""),
        "",
        "<ANSWER_CARDINALITY>",
        generator_input.get("answer_cardinality", "unknown"),
        "",
        "<ANSWER_SURFACE_KIND>",
        generator_input.get("answer_surface_kind", ""),
        "",
        "<TARGET_RELATION>",
        generator_input.get("target_relation", ""),
        "",
        "<ANCHOR>",
        generator_input.get("anchor", ""),
        "",
        "<SUPPORTING_GRAPH>",
        graph_lines,
        "</SUPPORTING_GRAPH>",
        "",
        "<EVIDENCE>",
        evidence_lines,
        "</EVIDENCE>",
        "",
        "<CONSTRAINTS>",
        "\n".join(constraint_lines),
        "</CONSTRAINTS>",
        "",
        "<QUESTION>",
    ])
