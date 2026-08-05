from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import re
import ssl
import time
from typing import Any, Iterable
from urllib.parse import urlencode
from urllib.error import HTTPError, URLError
from urllib.request import urlopen


ANSWER_MARKER = "[ANSWER]"
OUTPUT_CONTRACT = "gtsqa_graph_to_question_v2"
DEFAULT_DATASET = "Graphcore/GTSQA"
DEFAULT_CONFIG = "gtsqa"
DEFAULT_SPLITS = "train"
DEFAULT_OUTPUT_DIR = Path("data/gtsqa_graph_sft_v2")
QUESTION_SYSTEM_PROMPT = (
    "You are a precise educational question writer. "
    "Generate exactly one grounded English question. "
    "Output only the question and nothing else."
)


WIKIDATA_SUFFIX_RE = re.compile(r"\s*\(([PQ]\d+)\)\s*$")
TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)

RELATION_CANONICAL_OVERRIDES = {
    "located in the administrative territorial entity": "located_in",
    "position played on team / speciality": "position_played",
    "place of birth": "born_in",
    "place of death": "died_in",
    "country of citizenship": "citizen_of",
    "headquarters location": "headquarters_location",
    "member of political party": "member_of_political_party",
    "member of sports team": "plays_for",
    "father": "father",
    "mother": "mother",
    "child": "child",
    "spouse": "spouse",
    "performer": "performed_by",
    "cast member": "cast_member",
    "director": "directed_by",
    "director of photography": "cinematographer",
    "producer": "produced_by",
    "production company": "production_company",
    "publisher": "publisher",
    "record label": "record_label",
    "original broadcaster": "broadcaster",
    "architect": "architect",
    "discoverer or inventor": "discovered_by",
    "founded by": "founded_by",
    "educated at": "educated_at",
    "employer": "employer",
    "occupation": "occupation",
    "position held": "position_held",
    "work location": "work_location",
    "award received": "awarded",
    "cause of death": "death_cause",
    "date of birth": "birth_date",
    "date of death": "death_date",
    "inception": "founded_in",
    "publication date": "publication_date",
    "country": "country",
    "capital": "capital",
    "capital of": "capital_of",
    "shares border with": "borders",
    "located in time zone": "time_zone",
    "twinned administrative body": "twinned_with",
    "religion": "religion",
    "languages spoken, written or signed": "language",
    "language of work or name": "language",
    "instrument": "instrument",
    "sport": "sport",
    "field of work": "field_of_work",
    "academic degree": "academic_degree",
    "doctoral advisor": "doctoral_advisor",
    "student": "student",
    "named after": "named_after",
    "heritage designation": "heritage_designation",
    "maintained by": "maintained_by",
    "operator": "operator",
    "connecting line": "connecting_line",
    "military branch": "military_branch",
    "highest point": "highest_point",
}

RELATION_ANSWER_TYPE = {
    "architect": "PERSON",
    "author": "PERSON",
    "born_in": "LOCATION",
    "broadcaster": "ORGANIZATION",
    "capital": "LOCATION",
    "capital_of": "LOCATION",
    "cast_member": "PERSON",
    "child": "PERSON",
    "cinematographer": "PERSON",
    "citizen_of": "LOCATION",
    "country": "LOCATION",
    "death_cause": "CONCEPT",
    "death_date": "DATE_TIME",
    "died_in": "LOCATION",
    "directed_by": "PERSON",
    "discovered_by": "PERSON",
    "doctoral_advisor": "PERSON",
    "educated_at": "ORGANIZATION",
    "employer": "ORGANIZATION",
    "father": "PERSON",
    "founded_by": "PERSON",
    "founded_in": "DATE_TIME",
    "headquarters_location": "LOCATION",
    "language": "LANGUAGE",
    "maintained_by": "ORGANIZATION",
    "member_of_political_party": "ORGANIZATION",
    "military_branch": "ORGANIZATION",
    "mother": "PERSON",
    "operator": "ORGANIZATION",
    "performed_by": "PERSON",
    "plays_for": "ORGANIZATION",
    "position_held": "CONCEPT",
    "produced_by": "PERSON",
    "production_company": "ORGANIZATION",
    "publication_date": "DATE_TIME",
    "publisher": "ORGANIZATION",
    "record_label": "ORGANIZATION",
    "religion": "CONCEPT",
    "spouse": "PERSON",
    "student": "PERSON",
    "time_zone": "DATE_TIME",
}

RELATION_CANONICAL_OVERRIDES.update({
    "site of astronomical discovery": "site_of_astronomical_discovery",
    "place of burial": "place_of_burial",
    "official language": "official_language",
    "native language": "native_language",
    "residence": "residence",
    "country of origin": "country_of_origin",
    "narrative location": "narrative_location",
    "filming location": "filming_location",
    "head coach": "head_coach",
    "head of government": "head_of_government",
    "religious order": "religious_order",
    "main subject": "main_subject",
    "applies to jurisdiction": "applies_to_jurisdiction",
    "contains administrative territorial entity": "contains_administrative_territorial_entity",
    "movement": "movement",
    "official language": "official_language",
    "original language of film or TV show": "original_language_of_film_or_tv_show",
})

RELATION_ANSWER_TYPE.update({
    "academic_degree": "ACADEMIC_DEGREE",
    "applies_to_jurisdiction": "LOCATION",
    "awarded": "AWARD",
    "borders": "LOCATION",
    "connecting_line": "TRANSPORT_LINE",
    "contains_administrative_territorial_entity": "LOCATION",
    "country_of_origin": "LOCATION",
    "field_of_work": "ACADEMIC_FIELD",
    "filming_location": "LOCATION",
    "head_coach": "PERSON",
    "head_of_government": "PERSON",
    "heritage_designation": "HERITAGE_DESIGNATION",
    "highest_point": "LOCATION",
    "instrument": "INSTRUMENT",
    "main_subject": "TOPIC",
    "movement": "MOVEMENT",
    "named_after": "PERSON",
    "narrative_location": "LOCATION",
    "native_language": "LANGUAGE",
    "occupation": "OCCUPATION",
    "official_language": "LANGUAGE",
    "original_language_of_film_or_tv_show": "LANGUAGE",
    "place_of_burial": "LOCATION",
    "position_played": "SPORT_POSITION",
    "religious_order": "ORGANIZATION",
    "residence": "LOCATION",
    "site_of_astronomical_discovery": "FACILITY",
    "sport": "SPORT",
    "twinned_with": "LOCATION",
    "work_location": "LOCATION",
    "located_in": "LOCATION",
    "mouth_of_the_watercourse": "LOCATION",
    "located_on_terrain_feature": "LOCATION",
    "located_on_street": "LOCATION",
    "contains_settlement": "LOCATION",
    "location": "LOCATION",
    "located_in_or_next_to_body_of_water": "LOCATION",
    "adjacent_station": "FACILITY",
    "terminus": "FACILITY",
    "continent": "LOCATION",
    "constellation": "ASTRONOMICAL_OBJECT",
    "death_cause": "CAUSE",
    "position_held": "POSITION",
    "religion": "RELIGION",
    "part_of": "PARENT_ENTITY",
    "family": "FAMILY",
    "track_gauge": "MEASUREMENT",
    "architectural_style": "STYLE",
    "voice_type": "VOICE_TYPE",
    "medical_condition": "MEDICAL_CONDITION",
    "league": "ORGANIZATION",
    "copyright_license": "LICENSE",
    "home_venue": "FACILITY",
    "diocese": "ORGANIZATION",
    "collection": "COLLECTION",
    "from_narrative_universe": "FICTIONAL_UNIVERSE",
    "genre": "GENRE",
    "part_of_the_series": "WORK_OF_ART",
    "decays_to": "PARTICLE",
    "software_engine": "SOFTWARE",
    "legal_form": "LEGAL_FORM",
    "distribution_format": "MEDIA_FORMAT",
    "chromosome": "CHROMOSOME",
    "made_from_material": "MATERIAL",
    "followed_by": "WORK_OF_ART",
    "has_part": "COMPONENT",
    "crosses": "LOCATION",
    "significant_event": "EVENT",
    "conflict": "EVENT",
    "input_method": "INPUT_METHOD",
    "platform": "PLATFORM",
    "tributary": "WATERCOURSE",
    "vessel_class": "VEHICLE_CLASS",
    "military_rank": "RANK",
    "occupant": "ENTITY",
    "participant_in": "EVENT",
    "parent_organization": "ORGANIZATION",
    "sexual_orientation": "SEXUAL_ORIENTATION",
    "esrb_rating": "RATING",
    "member_of": "ORGANIZATION",
    "political_ideology": "IDEOLOGY",
    "cathedral": "FACILITY",
    "canonization_status": "STATUS",
    "affiliation": "ORGANIZATION",
    "family_name": "NAME",
    "depicts": "TOPIC",
    "noble_title": "TITLE",
    "convicted_of": "CRIME",
    "said_to_be_the_same_as": "ENTITY",
    "pegi_rating": "RATING",
    "use": "USE",
    "owned_by": "ORGANIZATION",
    "replaced_by": "ENTITY",
    "notable_work": "WORK_OF_ART",
    "based_on": "WORK_OF_ART",
    "present_in_work": "WORK_OF_ART",
    "parent_astronomical_body": "ASTRONOMICAL_OBJECT",
    "ethnic_group": "ETHNIC_GROUP",
    "manufacturer": "ORGANIZATION",
    "industry": "INDUSTRY",
    "stock_exchange": "ORGANIZATION",
    "mother_house": "ORGANIZATION",
    "described_by_source": "WORK_OF_ART",
    "creator": "PERSON",
    "encodes": "GENE_PRODUCT",
    "participant": "ENTITY",
    "composer": "PERSON",
    "powered_by": "POWER_SOURCE",
    "iucn_conservation_status": "CONSERVATION_STATUS",
})

RELATION_DOMAIN_TYPE = {
    "academic_degree": "PERSON",
    "affiliation": "ENTITY",
    "architect": "WORK_OF_ART",
    "author": "WORK_OF_ART",
    "awarded": "ENTITY",
    "based_on": "WORK_OF_ART",
    "borders": "LOCATION",
    "born_in": "PERSON",
    "broadcaster": "WORK_OF_ART",
    "capital": "LOCATION",
    "capital_of": "LOCATION",
    "cast_member": "WORK_OF_ART",
    "child": "PERSON",
    "cinematographer": "WORK_OF_ART",
    "citizen_of": "PERSON",
    "collection": "ENTITY",
    "composer": "WORK_OF_ART",
    "connecting_line": "FACILITY",
    "contains_administrative_territorial_entity": "LOCATION",
    "contains_settlement": "LOCATION",
    "country": "LOCATION",
    "country_of_origin": "WORK_OF_ART",
    "creator": "WORK_OF_ART",
    "death_cause": "PERSON",
    "described_by_source": "ENTITY",
    "died_in": "PERSON",
    "directed_by": "WORK_OF_ART",
    "discovered_by": "ENTITY",
    "doctoral_advisor": "PERSON",
    "educated_at": "PERSON",
    "employer": "PERSON",
    "family_name": "PERSON",
    "father": "PERSON",
    "field_of_work": "PERSON",
    "film_editor": "WORK_OF_ART",
    "filming_location": "WORK_OF_ART",
    "followed_by": "WORK_OF_ART",
    "founded_by": "ORGANIZATION",
    "genre": "WORK_OF_ART",
    "has_part": "ENTITY",
    "head_coach": "ORGANIZATION",
    "head_of_government": "LOCATION",
    "headquarters_location": "ORGANIZATION",
    "heritage_designation": "ENTITY",
    "highest_point": "LOCATION",
    "home_venue": "ORGANIZATION",
    "instrument": "PERSON",
    "language": "ENTITY",
    "league": "ORGANIZATION",
    "located_in": "ENTITY",
    "located_on_street": "FACILITY",
    "lyrics_by": "WORK_OF_ART",
    "maintained_by": "ENTITY",
    "manufacturer": "PRODUCT",
    "member_of": "ENTITY",
    "member_of_political_party": "PERSON",
    "military_branch": "PERSON",
    "mother": "PERSON",
    "named_after": "ENTITY",
    "notable_work": "PERSON",
    "occupation": "PERSON",
    "operator": "ENTITY",
    "owned_by": "ENTITY",
    "parent_organization": "ORGANIZATION",
    "part_of": "ENTITY",
    "participant_in": "ENTITY",
    "performed_by": "WORK_OF_ART",
    "place_of_burial": "PERSON",
    "plays_for": "PERSON",
    "position_held": "PERSON",
    "position_played": "PERSON",
    "present_in_work": "ENTITY",
    "produced_by": "WORK_OF_ART",
    "production_company": "WORK_OF_ART",
    "publisher": "WORK_OF_ART",
    "record_label": "WORK_OF_ART",
    "religion": "PERSON",
    "residence": "PERSON",
    "site_of_astronomical_discovery": "ASTRONOMICAL_OBJECT",
    "sport": "SPORT_POSITION",
    "spouse": "PERSON",
    "student": "PERSON",
    "twinned_with": "LOCATION",
    "work_location": "PERSON",
}

BAD_QUESTION_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\blocation of .* situated\b",
        r"\blocated .* located\b",
        r"\bsituated .* situated\b",
        r"\bthe venue of .* the venue\b",
        r"\bwhere is the .* where\b",
    )
]
TECHNICAL_TARGET_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bQID\b",
        r"\bQ\d+\b",
        r"\bWikidata\b",
        r"\bin the graph\b",
        r"\baccording to the graph\b",
        r"\bgraph indicates?\b",
        r"\bgraph shows?\b",
    )
]
MULTI_QUESTION_PATTERN = re.compile(
    r",\s+and\s+(?:what|which|who|where|when|why|how)\b",
    flags=re.IGNORECASE,
)
RARE_QUESTION_TYPES = {"BINARY_CHOICE", "COMPARATIVE", "TO_WHOM", "WHAT_PURPOSE"}


def normalize_space(value: Any) -> str:
    return " ".join(str("" if value is None else value).replace("\u00a0", " ").split())


def stable_id(value: Any, *, prefix: str = "gtsqa") -> str:
    digest = hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:16]
    return f"{prefix}_{digest}"


def stable_split(value: str) -> str:
    bucket = int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "validation"
    return "test"


def parse_wikidata_term(value: Any) -> tuple[str, str]:
    text = normalize_space(value)
    match = WIKIDATA_SUFFIX_RE.search(text)
    if not match:
        return text, ""
    return normalize_space(text[: match.start()]), match.group(1)


def strip_wikidata_id(value: Any) -> str:
    label, _qid = parse_wikidata_term(value)
    return normalize_space(re.sub(r"\s*\([PQ]\d+\)", "", label))


def canonical_relation_label(value: Any) -> str:
    label = strip_wikidata_id(value)
    key = normalize_space(label).casefold()
    if key in RELATION_CANONICAL_OVERRIDES:
        return RELATION_CANONICAL_OVERRIDES[key]
    key = key.replace("/", " ")
    key = re.sub(r"[^a-z0-9]+", "_", key)
    return key.strip("_") or "related_to"


def bounded_contains(text: str, phrase: str) -> bool:
    text = normalize_space(re.sub(r"[_-]+", " ", str(text or "")))
    phrase = normalize_space(re.sub(r"[_-]+", " ", str(phrase or "")))
    if not text or not phrase:
        return False
    escaped = r"\s+".join(re.escape(part) for part in phrase.split())
    return bool(re.search(rf"(?<!\w){escaped}(?!\w)", text, flags=re.IGNORECASE | re.UNICODE))


def unique_texts(values: Iterable[Any]) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = normalize_space(value)
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            output.append(text)
    return output


def as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def normalize_triple(value: Any) -> list[str]:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        return []
    return [normalize_space(value[0]), normalize_space(value[1]), normalize_space(value[2])]


def normalize_subgraph(value: Any) -> list[list[str]]:
    return [triple for triple in (normalize_triple(item) for item in as_list(value)) if triple]


def relation_label(value: str, *, keep_wikidata_ids: bool) -> str:
    value = normalize_space(value)
    return value if keep_wikidata_ids else canonical_relation_label(value)


def node_label(value: str, *, keep_wikidata_ids: bool) -> str:
    value = normalize_space(value)
    return value if keep_wikidata_ids else strip_wikidata_id(value)


def same_wikidata_entity(left: str, right: str) -> bool:
    left_label, left_id = parse_wikidata_term(left)
    right_label, right_id = parse_wikidata_term(right)
    if left_id and right_id and left_id == right_id:
        return True
    return left_label.casefold() == right_label.casefold()


def answer_qids(row: dict[str, Any], answer_qid: str) -> list[str]:
    candidates = as_list(row.get("all_answers_wikidata")) or as_list(row.get("all_answers_wikikg2"))
    values = unique_texts(candidates)
    return values or ([answer_qid] if answer_qid else [])


def relation_direction(edge: list[str], answer_node: str) -> str:
    if len(edge) < 3:
        return ""
    if same_wikidata_entity(edge[0], answer_node):
        return "answer_is_subject"
    if same_wikidata_entity(edge[2], answer_node):
        return "answer_is_object"
    return ""


def wh_answer_type(question: str, answer_label: str) -> str:
    question_key = normalize_space(question).casefold()
    if re.search(r"\b(?:who|whom|whose|by whom|to whom)\b", question_key):
        return "PERSON"
    if re.search(r"\b(?:where|which country|which city|which state|which location)\b", question_key):
        return "LOCATION"
    if re.search(r"\b(?:when|what year|which year|what date|which date)\b", question_key):
        return "DATE_TIME"
    if re.search(r"\b(?:how many|how much|number of|what number)\b", question_key):
        return "NUMBER"
    if re.search(r"\b(?:which company|which organization|which team|which party|which university)\b", question_key):
        return "ORGANIZATION"
    if re.search(r"\b(?:which album|which film|which movie|which book|which song|which work)\b", question_key):
        return "WORK_OF_ART"
    if re.search(r"\b(?:what|which) sport\b", question_key):
        return "SPORT"
    if re.search(r"\b(?:what|which) language\b", question_key):
        return "LANGUAGE"
    if re.search(r"\b(?:what|which) instrument\b", question_key):
        return "INSTRUMENT"
    if re.search(r"\b(?:what|which) occupation|profession\b", question_key):
        return "OCCUPATION"
    if re.search(r"\b(?:what|which) award\b", question_key):
        return "AWARD"
    if re.search(r"\b(?:what|which) religion\b", question_key):
        return "RELIGION"
    if re.search(r"\b(?:what|which) movement\b", question_key):
        return "MOVEMENT"
    if re.search(r"\b(?:what|which) position\b", question_key):
        return "POSITION"
    if re.search(r"\b(?:what|which) military branch\b", question_key):
        return "ORGANIZATION"
    if re.fullmatch(r"\d+(?:[.,]\d+)?", normalize_space(answer_label)):
        return "NUMBER"
    return "CONCEPT"


def infer_answer_type(
    question: str,
    relation: str,
    answer_label: str,
    relation_direction_value: str,
) -> str:
    relation_direction_value = normalize_space(relation_direction_value)
    if relation_direction_value == "answer_is_subject":
        relation_type = RELATION_DOMAIN_TYPE.get(relation)
        if relation_type:
            return relation_type
    elif relation_direction_value == "answer_is_object":
        relation_type = RELATION_ANSWER_TYPE.get(relation)
        if relation_type:
            return relation_type
    relation_type = RELATION_ANSWER_TYPE.get(relation)
    if relation_type and relation_type != "CONCEPT":
        return relation_type
    return wh_answer_type(question, answer_label)


def has_technical_target_language(question: str) -> bool:
    return any(pattern.search(question or "") for pattern in TECHNICAL_TARGET_PATTERNS)


def has_multi_question_target(question: str) -> bool:
    return bool(MULTI_QUESTION_PATTERN.search(question or ""))


def question_quality_score(question: str, answer_label: str) -> int:
    question = normalize_space(question)
    if not question:
        return 10_000
    score = 0
    if not question.endswith("?"):
        score += 500
    if bounded_contains(question, answer_label):
        score += 500
    lower = question.casefold()
    score += sum(120 for pattern in BAD_QUESTION_PATTERNS if pattern.search(question))
    score += max(0, len(TOKEN_RE.findall(question)) - 26) * 4
    score += lower.count(" located") * 10
    score += lower.count(" situated") * 10
    score += lower.count(" of which ") * 5
    return score


def target_fields_for_row(row: dict[str, Any], *, target_mode: str, answer_label: str) -> list[str]:
    if target_mode == "question":
        return ["question"]
    if target_mode == "paraphrase":
        return ["paraphrased_question"]
    if target_mode == "both":
        return ["question", "paraphrased_question"]
    candidates = [
        ("question", normalize_space(row.get("question"))),
        ("paraphrased_question", normalize_space(row.get("paraphrased_question"))),
    ]
    candidates = [(field, text) for field, text in candidates if text]
    if not candidates:
        return ["question"]
    best_field, _text = min(
        candidates,
        key=lambda item: (question_quality_score(item[1], answer_label), 0 if item[0] == "paraphrased_question" else 1),
    )
    return [best_field]


def mask_node(value: str, answer_node: str, *, keep_wikidata_ids: bool) -> tuple[str, bool]:
    if same_wikidata_entity(value, answer_node):
        return ANSWER_MARKER, True
    return node_label(value, keep_wikidata_ids=keep_wikidata_ids), False


def target_edge(subgraph: list[list[str]], answer_node: str) -> list[str]:
    for triple in reversed(subgraph):
        if same_wikidata_entity(triple[0], answer_node) or same_wikidata_entity(triple[2], answer_node):
            return triple
    return subgraph[-1] if subgraph else []


def structural_difficulty(row: dict[str, Any], subgraph: list[list[str]]) -> tuple[str, dict[str, Any]]:
    try:
        hops = int(row.get("n_hops") or 0)
    except (TypeError, ValueError):
        hops = 0
    if hops <= 0:
        hops = max(1, len(subgraph))
    relation_count = len({triple[1] for triple in subgraph if len(triple) >= 3}) or 1
    edge_count = len(subgraph)
    answer_node = normalize_space(row.get("answer_node"))
    masked_edge_count = sum(
        int(same_wikidata_entity(triple[0], answer_node) or same_wikidata_entity(triple[2], answer_node))
        for triple in subgraph
        if len(triple) >= 3
    )
    branching = edge_count > max(hops, 1)
    intersection = masked_edge_count > 1 or len(as_list(row.get("seed_entities"))) > 1
    if hops == 1 and edge_count == 1 and not intersection:
        difficulty = "EASY"
    elif hops <= 2 and edge_count <= 3 and not branching and not intersection:
        difficulty = "MEDIUM"
    else:
        difficulty = "HARD"
    return difficulty, {
        "reasoning_hops": hops,
        "supporting_edge_count": len(subgraph),
        "supporting_relation_count": relation_count,
        "masked_answer_edge_count": masked_edge_count,
        "branching": branching,
        "intersection": intersection,
        "difficulty_source": "gtsqa_n_hops",
        "graph_isomorphism": normalize_space(row.get("graph_isomorphism")),
        "minimal_graph_isomorphism": normalize_space(row.get("minimal_graph_isomorphism")),
        "redundant": bool(row.get("redundant")),
    }


def render_masked_subgraph(
    subgraph: list[list[str]],
    answer_node: str,
    *,
    keep_wikidata_ids: bool,
) -> tuple[list[str], int]:
    lines: list[str] = []
    masked_count = 0
    for subject, predicate, obj in subgraph:
        subject_text, subject_masked = mask_node(subject, answer_node, keep_wikidata_ids=keep_wikidata_ids)
        object_text, object_masked = mask_node(obj, answer_node, keep_wikidata_ids=keep_wikidata_ids)
        masked_count += int(subject_masked) + int(object_masked)
        predicate_text = relation_label(predicate, keep_wikidata_ids=keep_wikidata_ids)
        line = f"{subject_text} --{predicate_text}--> {object_text}"
        if line not in lines:
            lines.append(line)
    return lines, masked_count


def build_prompt(
    *,
    difficulty: str,
    answer_type: str,
    target_relation: str,
    graph_lines: list[str],
    include_difficulty: bool,
) -> str:
    lines = [
        "<TASK>",
        "GENERATE_ENGLISH_QUESTION",
    ]
    if include_difficulty:
        lines.extend(["", "<DIFFICULTY>", difficulty])
    lines.extend([
        "",
        "<ANSWER_TYPE>",
        answer_type,
        "",
        "<TARGET_RELATION>",
        target_relation,
        "",
        "<RAW_GRAPH_SUBGRAPH>",
        *graph_lines,
        "</RAW_GRAPH_SUBGRAPH>",
        "",
        "<CONSTRAINTS>",
        "- Write exactly one English question.",
        "- Do not reveal the hidden answer or write [ANSWER].",
        "- Use only the supplied knowledge graph subgraph.",
        "- Preserve the target relation in natural language.",
        "- The question must have one clear answer.",
        "- Do not mention graph labels, IDs, or technical tags.",
        "</CONSTRAINTS>",
        "",
        "<QUESTION>",
    ])
    return "\n".join(lines)


def build_production_generator_input(
    *,
    question: str,
    answer_label: str,
    answer_type: str,
    difficulty: str,
    target_relation: str,
    relation_direction_value: str,
    anchor: str,
    graph_lines: list[str],
) -> dict[str, Any]:
    from trainmcq_pipeline.question_plan import (
        default_constraints,
        infer_answer_cardinality,
        infer_answer_surface_kind,
        infer_planned_question_type,
        question_form_hint,
    )

    answer_cardinality = infer_answer_cardinality(answer_label, answer_type)
    answer_surface_kind = infer_answer_surface_kind(
        answer_label,
        answer_type,
        relation=target_relation,
        answer_cardinality=answer_cardinality,
    )
    question_type = infer_planned_question_type(
        target_relation,
        answer_type,
        relation_direction=relation_direction_value,
        gold_question=question,
    )
    return {
        "task": "GENERATE_ENGLISH_QUESTION",
        "question_type": question_type,
        "difficulty": difficulty,
        "answer_type": answer_type,
        "answer_cardinality": answer_cardinality,
        "answer_surface_kind": answer_surface_kind,
        "question_form_hint": question_form_hint(
            question_type,
            target_relation,
            relation_direction_value,
            answer_cardinality,
            answer_surface_kind,
        ),
        "target_relation": target_relation,
        "anchor": anchor,
        "masked_subgraph": graph_lines,
        "masked_evidence": [],
        "constraints": default_constraints(),
    }


def serialize_production_prompt(generator_input: dict[str, Any]) -> str:
    from trainmcq_pipeline.question_plan import serialize_generator_prompt

    return serialize_generator_prompt(generator_input)


def graph_signature(seed_entities: list[Any], graph_lines: list[str], target_relation: str) -> str:
    payload = {
        "seed_entities": sorted(strip_wikidata_id(value).casefold() for value in seed_entities),
        "target_relation": target_relation,
        "masked_subgraph": [normalize_space(line).casefold() for line in graph_lines],
    }
    return stable_id(payload, prefix="gtsqa_graph")


def answer_visible_in_prompt(
    prompt_parts: Iterable[str],
    answer_label: str,
    answer_qid: str,
    *,
    min_label_length: int = 3,
) -> bool:
    if not answer_label:
        return False
    visible_text = "\n".join(str(part or "") for part in prompt_parts)
    if len(answer_label) >= min_label_length and bounded_contains(visible_text, answer_label):
        return True
    return bool(answer_qid and answer_qid in visible_text)


def build_record(
    row: dict[str, Any],
    *,
    source_split: str,
    target_field: str,
    include_difficulty: bool,
    keep_wikidata_ids: bool,
    keep_answer_leaks: bool,
    require_single_answer: bool = True,
) -> tuple[dict[str, Any] | None, list[str]]:
    question = normalize_space(row.get(target_field))
    answer_node = normalize_space(row.get("answer_node"))
    answer_label, answer_qid = parse_wikidata_term(answer_node)
    all_answer_qids = answer_qids(row, answer_qid)
    subgraph = normalize_subgraph(row.get("answer_subgraph"))
    if not question:
        return None, ["missing_question"]
    if not question.endswith("?"):
        return None, ["question_not_interrogative"]
    if has_technical_target_language(question):
        return None, ["technical_target_language"]
    if has_multi_question_target(question):
        return None, ["multi_question_target"]
    if not answer_node:
        return None, ["missing_answer_node"]
    if not subgraph:
        return None, ["missing_answer_subgraph"]
    if require_single_answer and len(all_answer_qids) != 1:
        return None, ["non_single_answer"]
    if not keep_answer_leaks and bounded_contains(question, answer_label):
        return None, ["question_contains_answer"]

    graph_lines, masked_count = render_masked_subgraph(
        subgraph,
        answer_node,
        keep_wikidata_ids=keep_wikidata_ids,
    )
    if masked_count <= 0:
        return None, ["answer_not_in_subgraph"]

    edge = target_edge(subgraph, answer_node)
    relation = relation_label(edge[1], keep_wikidata_ids=keep_wikidata_ids) if len(edge) >= 3 else ""
    anchor_source = row.get("seed_entities")
    anchor = node_label(as_list(anchor_source)[0], keep_wikidata_ids=keep_wikidata_ids) if as_list(anchor_source) else ""
    if not anchor and len(edge) >= 3:
        anchor_endpoint = edge[0] if same_wikidata_entity(edge[2], answer_node) else edge[2]
        anchor = node_label(anchor_endpoint, keep_wikidata_ids=keep_wikidata_ids)

    direction = relation_direction(edge, answer_node)
    source_id = normalize_space(row.get("id")) or stable_id(row, prefix="gtsqa_raw")
    record_id = f"gtsqa_{source_id}_{target_field}" if target_field != "question" else f"gtsqa_{source_id}"
    difficulty, difficulty_features = structural_difficulty(row, subgraph)
    exported_difficulty = difficulty if include_difficulty else "UNCONTROLLED"
    difficulty_control = "enabled" if include_difficulty else "disabled"
    answer_type = infer_answer_type(question, relation, answer_label, direction)
    generator_input = build_production_generator_input(
        question=question,
        answer_label=answer_label,
        answer_type=answer_type,
        difficulty=exported_difficulty,
        target_relation=relation,
        relation_direction_value=direction,
        anchor=anchor,
        graph_lines=graph_lines,
    )
    if generator_input["question_type"] in RARE_QUESTION_TYPES:
        return None, ["rare_question_type"]
    prompt = serialize_production_prompt(generator_input)
    signature = graph_signature(as_list(row.get("seed_entities")), graph_lines, relation)
    min_leak_length = 2 if relation in {"family_name"} or answer_type == "NAME" else 3
    if not keep_answer_leaks and answer_visible_in_prompt(
        [anchor, relation, *graph_lines, prompt],
        answer_label,
        answer_qid,
        min_label_length=min_leak_length,
    ):
        return None, ["answer_remains_visible_in_prompt"]

    record = {
        "id": record_id,
        "task": "GENERATE_ENGLISH_QUESTION",
        "output_contract": OUTPUT_CONTRACT,
        "split": stable_split(signature),
        "difficulty": exported_difficulty,
        "structural_difficulty": difficulty,
        "difficulty_control": difficulty_control,
        "question_type": generator_input["question_type"],
        "answer_type": answer_type,
        "answer_cardinality": generator_input["answer_cardinality"],
        "answer_surface_kind": generator_input["answer_surface_kind"],
        "target_relation": relation,
        "anchor": anchor,
        "masked_subgraph": graph_lines,
        "masked_evidence": [],
        "constraints": generator_input["constraints"],
        "prompt": prompt,
        "target_question": question,
        "messages": [
            {
                "role": "system",
                "content": QUESTION_SYSTEM_PROMPT,
            },
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": question},
        ],
        "validator_metadata": {
            "source": "gtsqa",
            "source_dataset": DEFAULT_DATASET,
            "source_config": DEFAULT_CONFIG,
            "source_split": source_split,
            "source_id": source_id,
            "target_field": target_field,
            "target_answer": answer_label,
            "answer_node": answer_node,
            "answer_qid": answer_qid,
            "all_answer_qids": all_answer_qids,
            "answer_count": len(all_answer_qids),
            "seed_entities": as_list(row.get("seed_entities")),
            "answer_subgraph": subgraph,
            "full_answer_subgraph_wikidata": normalize_subgraph(row.get("full_answer_subgraph_wikidata")),
            "full_answer_subgraph_wikikg2": normalize_subgraph(row.get("full_answer_subgraph_wikikg2")),
            "sparql_query": normalize_space(row.get("sparql_query")),
            "n_hops": difficulty_features["reasoning_hops"],
            "prompt_fact_count": len(graph_lines),
            "prompt_evidence_count": 0,
            "graph_signature": signature,
            "graph_origin": "public_gtsqa_answer_subgraph",
            "oracle_repaired": False,
            "relation_quality": "public_gold_subgraph",
            "relation_source": "gtsqa_answer_subgraph",
            "relation_provenance": "public_dataset",
            "relation_direction": direction,
            "difficulty_control": difficulty_control,
            "difficulty_source": "gtsqa_n_hops",
            "structural_difficulty": difficulty,
            "difficulty_features": difficulty_features,
            "masking_valid": True,
            "masking_method": "wikidata_answer_node",
            "answer_variable": "answer_0",
            "masked_answer_node_id": answer_qid,
            "masked_answer_occurrences": masked_count,
            "sft_export_policy": "public_gtsqa_graph_to_question",
            "redundant": bool(row.get("redundant")),
            "test_type": as_list(row.get("test_type")),
        },
    }
    return record, []


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object.")
            yield row


def iter_hf_dataset_rows(
    *,
    dataset: str,
    config: str,
    splits: list[str],
    start_offset: int,
    max_rows: int,
) -> Iterable[tuple[str, dict[str, Any]]]:
    from datasets import load_dataset

    for split in splits:
        loaded = load_dataset(dataset, config, split=split)
        start = max(0, int(start_offset))
        stop = len(loaded)
        if max_rows:
            stop = min(stop, start + max(0, int(max_rows)))
        if start or stop < len(loaded):
            loaded = loaded.select(range(start, stop))
        for row in loaded:
            yield split, dict(row)


def fetch_hf_rows(
    *,
    dataset: str,
    config: str,
    split: str,
    start_offset: int,
    page_size: int,
    max_rows: int,
    timeout: float,
    pause_seconds: float,
    verify_ssl: bool,
    max_retries: int,
    retry_base_seconds: float,
) -> Iterable[dict[str, Any]]:
    offset = max(0, int(start_offset))
    emitted = 0
    total: int | None = None
    page_size = min(max(1, int(page_size)), 100)
    while True:
        if max_rows and emitted >= max_rows:
            return
        length = min(page_size, max_rows - emitted) if max_rows else page_size
        query = urlencode({
            "dataset": dataset,
            "config": config,
            "split": split,
            "offset": offset,
            "length": length,
        })
        url = f"https://datasets-server.huggingface.co/rows?{query}"
        ssl_context = None if verify_ssl else ssl._create_unverified_context()
        attempt = 0
        while True:
            try:
                with urlopen(url, timeout=timeout, context=ssl_context) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                break
            except HTTPError as error:
                retryable = error.code in {429, 500, 502, 503, 504}
                if not retryable or attempt >= max_retries:
                    raise
                retry_after = error.headers.get("Retry-After")
                try:
                    sleep_seconds = float(retry_after) if retry_after else 0.0
                except ValueError:
                    sleep_seconds = 0.0
                if sleep_seconds <= 0:
                    sleep_seconds = retry_base_seconds * (2 ** attempt)
                print(
                    f"HF rows API returned HTTP {error.code}; retrying offset {offset} "
                    f"in {sleep_seconds:.1f}s.",
                    flush=True,
                )
                time.sleep(sleep_seconds)
                attempt += 1
            except URLError:
                if attempt >= max_retries:
                    raise
                sleep_seconds = retry_base_seconds * (2 ** attempt)
                print(
                    f"HF rows API connection failed; retrying offset {offset} "
                    f"in {sleep_seconds:.1f}s.",
                    flush=True,
                )
                time.sleep(sleep_seconds)
                attempt += 1
        rows = payload.get("rows") or []
        if total is None:
            try:
                total = int(payload.get("num_rows_total") or 0)
            except (TypeError, ValueError):
                total = 0
        if not rows:
            return
        for item in rows:
            row = item.get("row", item)
            if isinstance(row, dict):
                yield row
                emitted += 1
                if max_rows and emitted >= max_rows:
                    return
        offset += len(rows)
        if total and offset >= total:
            return
        if pause_seconds > 0:
            time.sleep(pause_seconds)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    return count


def write_jsonl_row(handle: Any, row: dict[str, Any]) -> None:
    handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def convert_rows(
    source_rows: Iterable[tuple[str, dict[str, Any]]],
    *,
    include_paraphrases: bool,
    include_difficulty: bool,
    keep_wikidata_ids: bool,
    keep_answer_leaks: bool,
    seed: int,
) -> dict[str, Any]:
    target_fields = ["question", "paraphrased_question"] if include_paraphrases else ["question"]
    records: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    seen_graph_signatures: set[str] = set()
    input_rows = 0
    for source_split, row in source_rows:
        input_rows += 1
        for target_field in target_fields:
            record, reasons = build_record(
                row,
                source_split=source_split,
                target_field=target_field,
                include_difficulty=include_difficulty,
                keep_wikidata_ids=keep_wikidata_ids,
                keep_answer_leaks=keep_answer_leaks,
            )
            if record is None:
                skipped.append({
                    "source_split": source_split,
                    "source_id": row.get("id", ""),
                    "target_field": target_field,
                    "reason": reasons[0] if reasons else "unknown",
                    "reasons": reasons,
                })
                continue
            key = (
                normalize_space(record["target_question"]).casefold(),
                "\n".join(record["masked_subgraph"]).casefold(),
            )
            if key in seen_targets:
                skipped.append({
                    "source_split": source_split,
                    "source_id": row.get("id", ""),
                    "target_field": target_field,
                    "reason": "duplicate_question_subgraph",
                    "reasons": ["duplicate_question_subgraph"],
                })
                continue
            seen_targets.add(key)
            records.append(record)
    random.Random(seed).shuffle(records)
    return {"records": records, "skipped": skipped, "input_rows": input_rows}


def metrics_for(bundle: dict[str, Any], *, args: argparse.Namespace) -> dict[str, Any]:
    records = bundle["records"]
    skipped = bundle["skipped"]
    return {
        "sft_contract": OUTPUT_CONTRACT,
        "sft_export_policy": "public_gtsqa_graph_to_question",
        "input_rows": bundle["input_rows"],
        "sft_record_count": len(records),
        "skipped_training_examples": len(skipped),
        "split_counts": dict(sorted(Counter(row["split"] for row in records).items())),
        "difficulty_counts": dict(sorted(Counter(row["difficulty"] for row in records).items())),
        "structural_difficulty_counts": dict(
            sorted(Counter(row["structural_difficulty"] for row in records).items())
        ),
        "source_split_counts": dict(
            sorted(Counter((row.get("validator_metadata") or {}).get("source_split", "") for row in records).items())
        ),
        "target_relation_counts": dict(Counter(row["target_relation"] for row in records).most_common(50)),
        "skip_reason_counts": dict(Counter(reason for row in skipped for reason in row["reasons"]).most_common()),
        "difficulty_control": "enabled" if not args.disable_difficulty_control else "disabled",
        "include_paraphrases": bool(args.include_paraphrases),
        "keep_wikidata_ids": bool(args.keep_wikidata_ids),
        "keep_answer_leaks": bool(args.keep_answer_leaks),
        "verify_ssl": not bool(args.disable_ssl_verification),
        "source": {
            "mode": "jsonl" if args.input_jsonl else args.source_loader,
            "dataset": args.dataset,
            "config": args.config,
            "splits": args.splits,
            "input_jsonl": str(args.input_jsonl) if args.input_jsonl else "",
            "start_offset": int(args.start_offset),
            "max_rows": int(args.max_rows),
        },
    }


def convert_to_files(
    source_rows: Iterable[tuple[str, dict[str, Any]]],
    *,
    sft_path: Path,
    skipped_path: Path,
    include_paraphrases: bool,
    include_difficulty: bool,
    keep_wikidata_ids: bool,
    keep_answer_leaks: bool,
    require_single_answer: bool,
    target_mode: str,
    redundant_mode: str,
    max_redundant_share: float,
    progress_every: int,
) -> dict[str, Any]:
    sft_path.parent.mkdir(parents=True, exist_ok=True)
    skipped_path.parent.mkdir(parents=True, exist_ok=True)
    seen_graph_signatures: set[str] = set()
    graph_signature_splits: dict[str, set[str]] = {}
    stats: dict[str, Any] = {
        "input_rows": 0,
        "sft_record_count": 0,
        "skipped_training_examples": 0,
        "split_counts": Counter(),
        "difficulty_counts": Counter(),
        "structural_difficulty_counts": Counter(),
        "answer_type_counts": Counter(),
        "question_type_counts": Counter(),
        "source_split_counts": Counter(),
        "target_relation_counts": Counter(),
        "skip_reason_counts": Counter(),
        "redundant_kept": 0,
        "redundant_dropped": 0,
        "nonredundant_kept": 0,
        "graph_signature_splits": graph_signature_splits,
    }
    progress_every = max(0, int(progress_every))
    redundant_mode = normalize_space(redundant_mode).casefold()
    max_redundant_share = max(0.0, min(1.0, float(max_redundant_share)))
    with sft_path.open("w", encoding="utf-8", newline="\n") as sft_file, skipped_path.open(
        "w", encoding="utf-8", newline="\n"
    ) as skipped_file:
        for source_split, row in source_rows:
            stats["input_rows"] += 1
            answer_label, _answer_qid = parse_wikidata_term(row.get("answer_node"))
            target_fields = (
                ["question", "paraphrased_question"]
                if include_paraphrases
                else target_fields_for_row(row, target_mode=target_mode, answer_label=answer_label)
            )
            for target_field in target_fields:
                record, reasons = build_record(
                    row,
                    source_split=source_split,
                    target_field=target_field,
                    include_difficulty=include_difficulty,
                    keep_wikidata_ids=keep_wikidata_ids,
                    keep_answer_leaks=keep_answer_leaks,
                    require_single_answer=require_single_answer,
                )
                if record is not None:
                    metadata = record.get("validator_metadata") or {}
                    key = normalize_space(metadata.get("graph_signature")).casefold()
                    if key in seen_graph_signatures:
                        record = None
                        reasons = ["duplicate_graph_signature"]
                    else:
                        redundant = bool(metadata.get("redundant"))
                        if redundant and redundant_mode == "drop":
                            record = None
                            reasons = ["redundant_graph"]
                        elif redundant and redundant_mode == "cap":
                            redundant_after = int(stats["redundant_kept"]) + 1
                            total_after = int(stats["sft_record_count"]) + 1
                            if redundant_after / max(total_after, 1) > max_redundant_share:
                                record = None
                                reasons = ["redundant_cap"]
                        if record is not None:
                            seen_graph_signatures.add(key)
                if record is None:
                    skipped = {
                        "source_split": source_split,
                        "source_id": row.get("id", ""),
                        "target_field": target_field,
                        "reason": reasons[0] if reasons else "unknown",
                        "reasons": reasons,
                    }
                    write_jsonl_row(skipped_file, skipped)
                    stats["skipped_training_examples"] += 1
                    stats["skip_reason_counts"].update(reasons or ["unknown"])
                    if "redundant_cap" in reasons or "redundant_graph" in reasons:
                        stats["redundant_dropped"] += 1
                    continue
                write_jsonl_row(sft_file, record)
                stats["sft_record_count"] += 1
                stats["split_counts"].update([record["split"]])
                stats["difficulty_counts"].update([record["difficulty"]])
                stats["structural_difficulty_counts"].update([record["structural_difficulty"]])
                stats["answer_type_counts"].update([record["answer_type"]])
                stats["question_type_counts"].update([record["question_type"]])
                metadata = record.get("validator_metadata") or {}
                stats["source_split_counts"].update([metadata.get("source_split", "")])
                stats["target_relation_counts"].update([record["target_relation"]])
                if metadata.get("redundant"):
                    stats["redundant_kept"] += 1
                else:
                    stats["nonredundant_kept"] += 1
                signature = normalize_space(metadata.get("graph_signature"))
                if signature:
                    graph_signature_splits.setdefault(signature, set()).add(record["split"])
            if progress_every and stats["input_rows"] % progress_every == 0:
                print(
                    "Converted "
                    f"{stats['input_rows']} raw rows -> {stats['sft_record_count']} SFT rows "
                    f"({stats['skipped_training_examples']} skipped).",
                    flush=True,
                )
    return stats


def metrics_from_stats(stats: dict[str, Any], *, args: argparse.Namespace) -> dict[str, Any]:
    graph_signature_splits = stats.get("graph_signature_splits") or {}
    graph_signature_split_conflicts = sum(
        1 for splits in graph_signature_splits.values() if len(set(splits) - {""}) > 1
    )
    concept_count = int((stats.get("answer_type_counts") or Counter()).get("CONCEPT", 0))
    sft_record_count = int(stats["sft_record_count"])
    return {
        "sft_contract": OUTPUT_CONTRACT,
        "sft_export_policy": "public_gtsqa_graph_to_question",
        "input_rows": int(stats["input_rows"]),
        "sft_record_count": sft_record_count,
        "skipped_training_examples": int(stats["skipped_training_examples"]),
        "split_counts": dict(sorted(stats["split_counts"].items())),
        "difficulty_counts": dict(sorted(stats["difficulty_counts"].items())),
        "structural_difficulty_counts": dict(sorted(stats["structural_difficulty_counts"].items())),
        "answer_type_counts": dict(sorted(stats["answer_type_counts"].items())),
        "concept_answer_type_rate": round(concept_count / max(sft_record_count, 1), 4),
        "question_type_counts": dict(sorted(stats["question_type_counts"].items())),
        "source_split_counts": dict(sorted(stats["source_split_counts"].items())),
        "target_relation_counts": dict(stats["target_relation_counts"].most_common(50)),
        "skip_reason_counts": dict(stats["skip_reason_counts"].most_common()),
        "redundant_kept": int(stats["redundant_kept"]),
        "redundant_dropped": int(stats["redundant_dropped"]),
        "nonredundant_kept": int(stats["nonredundant_kept"]),
        "redundant_share": round(int(stats["redundant_kept"]) / max(sft_record_count, 1), 4),
        "graph_signature_count": len(graph_signature_splits),
        "graph_signature_split_conflicts": graph_signature_split_conflicts,
        "difficulty_control": "enabled" if not args.disable_difficulty_control else "disabled",
        "target_mode": args.target_mode,
        "include_paraphrases": bool(args.include_paraphrases),
        "keep_wikidata_ids": bool(args.keep_wikidata_ids),
        "keep_answer_leaks": bool(args.keep_answer_leaks),
        "require_single_answer": not bool(args.allow_multi_answer),
        "redundant_mode": args.redundant_mode,
        "max_redundant_share": float(args.max_redundant_share),
        "verify_ssl": not bool(args.disable_ssl_verification),
        "source": {
            "mode": "jsonl" if args.input_jsonl else args.source_loader,
            "dataset": args.dataset,
            "config": args.config,
            "splits": args.splits,
            "input_jsonl": str(args.input_jsonl) if args.input_jsonl else "",
            "start_offset": int(args.start_offset),
            "max_rows": int(args.max_rows),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert Graphcore/GTSQA rows into TrainMCQ-compatible SFT JSONL."
    )
    parser.add_argument("--input-jsonl", type=Path, default=None, help="Optional local JSONL of raw GTSQA rows.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--splits", default=DEFAULT_SPLITS, help="Comma-separated HF source splits to read.")
    parser.add_argument(
        "--source-loader",
        choices=("auto", "datasets", "rows-api"),
        default="auto",
        help="Use Hugging Face datasets/pyarrow when available; rows-api needs no third-party packages.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--start-offset", type=int, default=0, help="HF source split row offset to start from.")
    parser.add_argument("--max-rows", type=int, default=0, help="Maximum raw rows per source split; 0 means all.")
    parser.add_argument("--page-size", type=int, default=100, help="HF rows API page size; capped at 100.")
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--pause-seconds", type=float, default=0.1)
    parser.add_argument("--max-retries", type=int, default=8)
    parser.add_argument("--retry-base-seconds", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--progress-every", type=int, default=1000)
    parser.add_argument(
        "--target-mode",
        choices=("question", "paraphrase", "both", "best"),
        default="best",
        help="Which GTSQA question text to export. 'best' picks the lower-penalty original/paraphrase.",
    )
    parser.add_argument("--include-paraphrases", action="store_true")
    parser.add_argument("--disable-difficulty-control", action="store_true")
    parser.add_argument("--keep-wikidata-ids", action="store_true")
    parser.add_argument("--keep-answer-leaks", action="store_true")
    parser.add_argument("--allow-multi-answer", action="store_true")
    parser.add_argument(
        "--redundant-mode",
        choices=("keep", "drop", "cap"),
        default="cap",
        help="How to handle GTSQA rows marked redundant.",
    )
    parser.add_argument("--max-redundant-share", type=float, default=0.10)
    parser.add_argument(
        "--disable-ssl-verification",
        action="store_true",
        help="Use only when the local Python certificate store cannot verify Hugging Face HTTPS.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    splits = [split.strip() for split in str(args.splits).split(",") if split.strip()]
    if not splits:
        raise ValueError("--splits must name at least one split.")

    if args.input_jsonl is not None:
        raw_rows = (("jsonl", row) for row in iter_jsonl(args.input_jsonl))
    else:
        loader = args.source_loader
        if loader == "auto":
            loader = "datasets" if importlib.util.find_spec("datasets") else "rows-api"
            args.source_loader = loader
        if loader == "datasets":
            raw_rows = iter_hf_dataset_rows(
                dataset=args.dataset,
                config=args.config,
                splits=splits,
                start_offset=max(0, int(args.start_offset)),
                max_rows=max(0, int(args.max_rows)),
            )
        else:
            raw_rows = (
                (split, row)
                for split in splits
                for row in fetch_hf_rows(
                    dataset=args.dataset,
                    config=args.config,
                    split=split,
                    start_offset=max(0, int(args.start_offset)),
                    page_size=args.page_size,
                    max_rows=max(0, int(args.max_rows)),
                    timeout=float(args.timeout),
                    pause_seconds=float(args.pause_seconds),
                    verify_ssl=not bool(args.disable_ssl_verification),
                    max_retries=max(0, int(args.max_retries)),
                    retry_base_seconds=max(0.1, float(args.retry_base_seconds)),
                )
            )

    sft_path = args.output_dir / "question_sft_training.jsonl"
    skipped_path = args.output_dir / "question_training_skipped.jsonl"
    metrics_path = args.output_dir / "question_training_metrics.json"
    stats = convert_to_files(
        raw_rows,
        sft_path=sft_path,
        skipped_path=skipped_path,
        include_paraphrases=bool(args.include_paraphrases),
        include_difficulty=not bool(args.disable_difficulty_control),
        keep_wikidata_ids=bool(args.keep_wikidata_ids),
        keep_answer_leaks=bool(args.keep_answer_leaks),
        require_single_answer=not bool(args.allow_multi_answer),
        target_mode=str(args.target_mode),
        redundant_mode=str(args.redundant_mode),
        max_redundant_share=float(args.max_redundant_share),
        progress_every=int(args.progress_every),
    )
    metrics = metrics_from_stats(stats, args=args)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "sft_jsonl_path": str(sft_path),
        "skipped_jsonl_path": str(skipped_path),
        "metrics_json_path": str(metrics_path),
        "sft_record_count": int(stats["sft_record_count"]),
        "skipped_training_examples": int(stats["skipped_training_examples"]),
        "split_counts": metrics["split_counts"],
        "difficulty_counts": metrics["difficulty_counts"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
