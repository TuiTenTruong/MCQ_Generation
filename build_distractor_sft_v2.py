from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DEFAULT_QUESTION_SFT = "data/question_sft_clean_v2_5k/question_sft_training.jsonl"
HIGH_PRECISION_DISTRACTOR_TYPES = {
    "DATE_TIME",
    "EVENT",
    "FACILITY",
    "GROUP",
    "LANGUAGE",
    "LAW",
    "LOCATION",
    "MAGAZINE",
    "NEWSPAPER",
    "NORP",
    "NUMBER",
    "ORGANIZATION",
    "PERSON",
    "PRODUCT",
    "WORK_OF_ART",
}
CONCEPTUAL_DISTRACTOR_TYPES = {
    "ACTION",
    "ATTRIBUTE",
    "CAUSE",
    "CLAIM",
    "CONCEPT",
    "PROPERTY",
    "PURPOSE",
    "RELIGIOUS_CONCEPT",
    "STAGE",
    "WORD",
}
GENERIC_BAD_ANSWERS = {
    "",
    "unknown",
    "none",
    "n/a",
    "yes",
    "no",
    "true",
    "false",
    "thing",
    "object",
    "person",
    "place",
    "event",
    "organization",
    "magazine",
    "newspaper",
    "film",
    "movie",
    "song",
    "book",
    "season",
    "year",
    "title",
    "rank",
}
MONTH_NAMES = {
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
}
NUMBER_WORDS = {
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "hundred",
    "thousand",
    "million",
    "billion",
    "percent",
}
ORG_KEYWORDS = {
    "academy",
    "administration",
    "agency",
    "airlines",
    "army",
    "association",
    "bank",
    "board",
    "bureau",
    "church",
    "club",
    "college",
    "commission",
    "committee",
    "company",
    "corp",
    "corporation",
    "council",
    "court",
    "department",
    "district",
    "foundation",
    "government",
    "group",
    "hospital",
    "institute",
    "ministry",
    "museum",
    "party",
    "school",
    "society",
    "team",
    "university",
}
WORK_KEYWORDS = {
    "album",
    "award",
    "book",
    "championship",
    "episode",
    "film",
    "game",
    "magazine",
    "movie",
    "novel",
    "opera",
    "play",
    "prize",
    "series",
    "show",
    "song",
    "tournament",
}
FACILITY_KEYWORDS = {
    "airport",
    "arena",
    "base",
    "bridge",
    "building",
    "boulevard",
    "campus",
    "center",
    "centre",
    "field",
    "hall",
    "highway",
    "park",
    "plant",
    "road",
    "station",
    "stadium",
    "street",
    "theatre",
}
LAW_KEYWORDS = {"act", "amendment", "bill", "code", "constitution", "convention", "law", "treaty"}
EVENT_KEYWORDS = {"battle", "championship", "election", "festival", "games", "revolution", "war"}
LOCATION_BAD_WORDS = {
    "album",
    "award",
    "book",
    "coach",
    "film",
    "language",
    "languages",
    "novel",
    "series",
    "show",
    "sitcom",
    "tank",
}
NUMBER_BAD_WORDS = {
    "airport",
    "areas",
    "boulevard",
    "championships",
    "church",
    "concession",
    "concessions",
    "district",
    "organizations",
    "program",
    "road",
    "rudiments",
    "station",
    "street",
}
DATE_BAD_WORDS = {
    "championship",
    "championships",
    "games",
    "street",
    "station",
    "road",
    "program",
}
PERSON_BAD_WORDS = {
    "air",
    "airport",
    "award",
    "boulevard",
    "channel",
    "church",
    "college",
    "company",
    "film",
    "foot",
    "guard",
    "institute",
    "network",
    "pizza",
    "school",
    "street",
    "university",
}
LOCATION_PREFIXES = {
    "east",
    "fort",
    "lake",
    "las",
    "los",
    "mount",
    "new",
    "north",
    "port",
    "republic",
    "saint",
    "san",
    "santa",
    "south",
    "st",
    "united",
    "west",
}
SPACY_NLP = None
SPACY_LOAD_FAILED = False
SPACY_LABEL_CACHE: dict[str, set[str]] = {}
ANSWER_TYPE_CACHE: dict[tuple[str, str, bool, bool], bool] = {}


def normalize(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"\s+", " ", value)
    return re.sub(r"^[\"'`]+|[\"'`]+$", "", value)


def tokens(value: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", normalize(value))


def token_count(value: str) -> int:
    return len(tokens(value))


def metadata_for(row: dict[str, Any]) -> dict[str, Any]:
    metadata = row.get("validator_metadata")
    return metadata if isinstance(metadata, dict) else {}


def features_for(row: dict[str, Any]) -> dict[str, Any]:
    features = metadata_for(row).get("difficulty_features")
    return features if isinstance(features, dict) else {}


def row_value(row: dict[str, Any], *keys: str, default: str = "UNKNOWN") -> str:
    metadata = metadata_for(row)
    features = features_for(row)
    for source in (row, metadata, features):
        for key in keys:
            value = source.get(key)
            if value not in (None, ""):
                return str(value)
    return default


def row_answer(row: dict[str, Any]) -> str:
    return row_value(row, "target_answer", "answer", "answer_text", default="")


def row_source(row: dict[str, Any]) -> str:
    return row_value(row, "source", "source_dataset", "dataset_source").lower()


def row_difficulty(row: dict[str, Any]) -> str:
    return row_value(row, "difficulty", "sampling_difficulty").upper()


def row_answer_type(row: dict[str, Any]) -> str:
    return row_value(row, "answer_type", default="UNKNOWN").upper()


def row_relation(row: dict[str, Any]) -> str:
    return row_value(row, "target_relation", "relation", default="UNKNOWN").lower()


def row_context_id(row: dict[str, Any]) -> str:
    return row_value(row, "context_id", default="")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row["_line_number"] = line_number
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            clean_row = dict(row)
            clean_row.pop("_line_number", None)
            handle.write(json.dumps(clean_row, ensure_ascii=False) + "\n")


def answer_is_usable(answer: str) -> bool:
    answer_norm = normalize(answer)
    answer_tokens = tokens(answer)
    if answer_norm in GENERIC_BAD_ANSWERS:
        return False
    if len(answer_norm) < 2:
        return False
    if len(answer_tokens) > 10:
        return False
    return True


def has_uppercase_signal(answer: str) -> bool:
    return bool(re.search(r"[A-Z]", answer))


def lower_word_set(answer: str) -> set[str]:
    return set(tokens(answer))


def has_any_keyword(answer: str, keywords: set[str]) -> bool:
    words = lower_word_set(answer)
    return any(keyword in words for keyword in keywords)


def looks_like_acronym(answer: str) -> bool:
    cleaned = re.sub(r"[^A-Za-z]", "", answer)
    return 2 <= len(cleaned) <= 8 and cleaned.isupper()


def looks_like_person(answer: str) -> bool:
    if normalize(answer).startswith("the "):
        return False
    if has_any_keyword(answer, PERSON_BAD_WORDS | ORG_KEYWORDS | WORK_KEYWORDS | FACILITY_KEYWORDS | LAW_KEYWORDS):
        return False
    if re.search(r"\d", answer):
        return False
    parts = re.findall(r"[A-Za-z][A-Za-z.'-]*", answer)
    if not 1 <= len(parts) <= 5:
        return False
    lowercase_words = {"of", "the", "and", "de", "da", "di", "van", "von", "bin", "al"}
    strong_parts = [part for part in parts if part.lower() not in lowercase_words]
    if not strong_parts:
        return False
    return all(part[:1].isupper() for part in strong_parts)


def looks_like_location(answer: str) -> bool:
    if has_any_keyword(answer, LOCATION_BAD_WORDS | WORK_KEYWORDS | ORG_KEYWORDS):
        return False
    if has_any_keyword(answer, FACILITY_KEYWORDS):
        return True
    if "," in answer:
        return has_uppercase_signal(answer)
    lowered_tokens = tokens(answer)
    if lowered_tokens and lowered_tokens[0] in LOCATION_PREFIXES:
        return looks_like_short_title(answer, max_tokens=7)
    if len(lowered_tokens) == 1 and has_uppercase_signal(answer):
        return True
    return looks_like_short_title(answer, max_tokens=5) and not looks_like_person(answer)


def spacy_labels(answer: str, use_spacy_ner: bool) -> set[str]:
    global SPACY_LOAD_FAILED, SPACY_NLP
    if not use_spacy_ner or SPACY_LOAD_FAILED:
        return set()
    cache_key = normalize(answer)
    if cache_key in SPACY_LABEL_CACHE:
        return SPACY_LABEL_CACHE[cache_key]
    if SPACY_NLP is None:
        try:
            import spacy

            SPACY_NLP = spacy.load("en_core_web_sm")
        except Exception:
            SPACY_LOAD_FAILED = True
            return set()
    doc = SPACY_NLP(answer)
    labels = {ent.label_ for ent in doc.ents if ent.text.strip()}
    SPACY_LABEL_CACHE[cache_key] = labels
    return labels


def question_expected_answer_types(question: str) -> set[str]:
    q = normalize(question)
    if re.search(r"\b(what|which) (city|country|state|county|district|island|ocean|nation|place|river)\b", q):
        return {"LOCATION"}
    if q.startswith("where ") or " where " in q or re.search(r"\bin what (city|country|state|county|district|island|ocean|nation|place|river)\b", q):
        return {"LOCATION"}
    if re.search(r"\b(when|what year|which year|in what year|in which year)\b", q):
        return {"DATE_TIME"}
    if re.search(r"\b(how many|how much|population|how high|how tall|how old|what percentage)\b", q):
        return {"NUMBER"}
    if re.search(r"\bwhich (band|team|club|company|organization|organisation|agency|court|school|university|league|party|body|business)\b", q):
        return {"ORGANIZATION"}
    if re.search(r"\bwhat (band|team|club|company|organization|organisation|agency|court|school|university|league|party|body|business|institute)\b", q):
        return {"ORGANIZATION"}
    if re.search(r"\bwhich (writer|author|actor|actress|director|composer|artist|player|coach|person|man|woman|poet|scientist|politician)\b", q):
        return {"PERSON"}
    if q.startswith("who ") or " who " in q:
        return {"PERSON", "ORGANIZATION"}
    if re.search(r"\bwhat (title|role|position|rank|term|nickname|form of publication)\b", q):
        return {"TITLE"}
    if re.search(r"\b(what is the term|what was the term|term for|nickname|rank)\b", q):
        return {"TITLE"}
    if re.search(r"\bwhat (award|prize|album|song|film|movie|book|novel|show|series|channel|newspaper|magazine)\b", q):
        return {"WORK_OF_ART"}
    if re.search(r"\bwhat (act|law|treaty|amendment|bill)\b", q):
        return {"LAW"}
    if re.search(r"\bwhat nationality\b", q):
        return {"NORP"}
    if re.search(r"\bwhich empire\b", q):
        return {"NORP", "ORGANIZATION"}
    return set()


def question_answer_type_compatible(row: dict[str, Any]) -> bool:
    expected = question_expected_answer_types(str(row.get("target_question", "")))
    if not expected:
        return False
    answer_type = row_answer_type(row)
    if "TITLE" in expected:
        return answer_type in {"ATTRIBUTE", "CONCEPT"}
    return answer_type in expected


def spacy_type_allows(answer_type: str, labels: set[str]) -> bool | None:
    if not labels:
        return None
    expected = {
        "DATE_TIME": {"DATE", "TIME"},
        "EVENT": {"EVENT"},
        "FACILITY": {"FAC"},
        "LAW": {"LAW"},
        "LOCATION": {"GPE", "LOC", "FAC"},
        "NORP": {"NORP"},
        "NUMBER": {"CARDINAL", "MONEY", "ORDINAL", "PERCENT", "QUANTITY"},
        "ORGANIZATION": {"ORG"},
        "PERSON": {"PERSON"},
        "WORK_OF_ART": {"WORK_OF_ART", "EVENT"},
    }.get(answer_type)
    if expected is None:
        return None
    if labels & expected:
        return True
    contradictory = {
        "LOCATION": {"PERSON", "ORG", "WORK_OF_ART"},
        "ORGANIZATION": {"PERSON", "GPE", "LOC", "WORK_OF_ART"},
        "PERSON": {"ORG", "GPE", "LOC", "FAC", "WORK_OF_ART", "NORP"},
        "WORK_OF_ART": {"PERSON", "GPE", "LOC", "ORG"},
        "NORP": {"PERSON", "ORG", "GPE", "LOC", "WORK_OF_ART"},
        "LOCATION": {"PERSON", "ORG", "WORK_OF_ART", "NORP"},
        "NUMBER": {"DATE", "TIME", "EVENT", "FAC", "GPE", "LOC", "ORG", "PERSON", "WORK_OF_ART"},
    }.get(answer_type, set())
    if labels & contradictory:
        return False
    return None


def looks_like_short_title(answer: str, max_tokens: int = 5) -> bool:
    parts = re.findall(r"[A-Za-z][A-Za-z.'-]*", answer)
    if not 1 <= len(parts) <= max_tokens:
        return False
    lowercase_words = {"a", "an", "and", "for", "in", "of", "on", "the", "to"}
    strong_parts = [part for part in parts if part.lower() not in lowercase_words]
    return bool(strong_parts) and all(part[:1].isupper() for part in strong_parts)


def looks_like_date(answer: str) -> bool:
    lowered = normalize(answer)
    return bool(re.search(r"\b\d{3,4}\b|\b\d{1,2}[/-]\d{1,2}", lowered)) or any(
        month in lowered for month in MONTH_NAMES
    )


def looks_like_number(answer: str) -> bool:
    lowered = normalize(answer)
    return bool(re.search(r"\d", lowered)) or any(word in lowered.split() for word in NUMBER_WORDS)


def _answer_matches_type_uncached(
    answer: str,
    answer_type: str,
    *,
    include_conceptual_types: bool,
    use_spacy_ner: bool = True,
) -> bool:
    answer_type = answer_type.upper()
    if answer_type in CONCEPTUAL_DISTRACTOR_TYPES and not include_conceptual_types:
        return False
    if answer_type not in HIGH_PRECISION_DISTRACTOR_TYPES and answer_type not in CONCEPTUAL_DISTRACTOR_TYPES:
        return False
    if not answer_is_usable(answer):
        return False
    spacy_decision = spacy_type_allows(answer_type, spacy_labels(answer, use_spacy_ner))
    if spacy_decision is False:
        return False
    if spacy_decision is True and answer_type not in {"NUMBER", "DATE_TIME"}:
        return True
    if answer_type == "PERSON":
        return looks_like_person(answer) and token_count(answer) >= 2
    if answer_type == "DATE_TIME":
        return looks_like_date(answer) and token_count(answer) <= 5 and not has_any_keyword(answer, DATE_BAD_WORDS)
    if answer_type == "NUMBER":
        return looks_like_number(answer) and token_count(answer) <= 5 and not has_any_keyword(answer, NUMBER_BAD_WORDS)
    if answer_type in {"LOCATION", "ORGANIZATION", "WORK_OF_ART", "NORP", "FACILITY", "EVENT", "LANGUAGE", "MAGAZINE", "NEWSPAPER", "GROUP", "PRODUCT", "LAW"}:
        if answer_type == "ORGANIZATION":
            return (
                has_any_keyword(answer, ORG_KEYWORDS)
                or looks_like_acronym(answer)
                or (
                    has_uppercase_signal(answer)
                    and not looks_like_person(answer)
                    and not has_any_keyword(answer, FACILITY_KEYWORDS | WORK_KEYWORDS | LAW_KEYWORDS)
                    and token_count(answer) >= 2
                )
            )
        if answer_type == "WORK_OF_ART":
            return (
                (has_any_keyword(answer, WORK_KEYWORDS) and not (token_count(answer) == 1 and normalize(answer) in WORK_KEYWORDS))
                or (
                    looks_like_short_title(answer, max_tokens=8)
                    and not looks_like_person(answer)
                    and not has_any_keyword(answer, ORG_KEYWORDS | FACILITY_KEYWORDS | LAW_KEYWORDS)
                )
            )
        if answer_type == "LOCATION":
            return looks_like_location(answer)
        if answer_type == "NORP":
            return (
                not has_any_keyword(answer, LOCATION_BAD_WORDS | WORK_KEYWORDS | ORG_KEYWORDS | FACILITY_KEYWORDS)
                and looks_like_short_title(answer, max_tokens=4)
            )
        if answer_type == "FACILITY":
            return has_any_keyword(answer, FACILITY_KEYWORDS)
        if answer_type == "LAW":
            return looks_like_acronym(answer) or has_any_keyword(answer, LAW_KEYWORDS)
        if answer_type == "EVENT":
            return has_any_keyword(answer, EVENT_KEYWORDS) or (
                looks_like_short_title(answer, max_tokens=8) and not looks_like_person(answer)
            )
        if answer_type in {"MAGAZINE", "NEWSPAPER"}:
            return has_any_keyword(answer, {"magazine", "journal", "newspaper", "times", "post"}) or looks_like_short_title(answer, max_tokens=6)
        if answer_type == "LANGUAGE":
            return has_any_keyword(answer, {"language"}) or looks_like_short_title(answer, max_tokens=3)
        if answer_type in {"GROUP", "PRODUCT"}:
            return has_uppercase_signal(answer) and not looks_like_person(answer)
    if answer_type in CONCEPTUAL_DISTRACTOR_TYPES:
        if looks_like_person(answer) and answer_type not in {"CONCEPT", "RELIGIOUS_CONCEPT"}:
            return False
        return len(tokens(answer)) <= 6
    return False


def answer_matches_type(
    answer: str,
    answer_type: str,
    *,
    include_conceptual_types: bool,
    use_spacy_ner: bool = True,
) -> bool:
    normalized_answer = normalize(answer)
    normalized_type = answer_type.upper()
    cache_key = (normalized_answer, normalized_type, bool(include_conceptual_types), bool(use_spacy_ner))
    if cache_key not in ANSWER_TYPE_CACHE:
        ANSWER_TYPE_CACHE[cache_key] = _answer_matches_type_uncached(
            answer,
            normalized_type,
            include_conceptual_types=include_conceptual_types,
            use_spacy_ner=use_spacy_ner,
        )
    return ANSWER_TYPE_CACHE[cache_key]


def too_close(candidate: str, correct: str, aliases: list[str]) -> bool:
    candidate_norm = normalize(candidate)
    answer_norms = [normalize(correct)] + [normalize(alias) for alias in aliases if alias]
    if candidate_norm in answer_norms:
        return True
    for answer_norm in answer_norms:
        if len(answer_norm) >= 4 and (candidate_norm in answer_norm or answer_norm in candidate_norm):
            return True
    candidate_tokens = set(tokens(candidate))
    correct_tokens = set(tokens(correct))
    if candidate_tokens and correct_tokens:
        overlap = len(candidate_tokens & correct_tokens) / max(1, min(len(candidate_tokens), len(correct_tokens)))
        if overlap >= 0.8:
            return True
    return False


def length_balance(candidate: str, correct: str) -> float:
    cand_len = max(1, len(tokens(candidate)))
    corr_len = max(1, len(tokens(correct)))
    ratio = min(cand_len, corr_len) / max(cand_len, corr_len)
    return ratio


def candidate_score(row: dict[str, Any], candidate_row: dict[str, Any]) -> float:
    correct = row_answer(row)
    candidate = row_answer(candidate_row)
    score = 0.0
    score += 2.0 if row_relation(candidate_row) == row_relation(row) else 0.0
    score += 1.0 if row_value(candidate_row, "question_type", default="") == row_value(row, "question_type", default="") else 0.0
    score += 0.5 if row_source(candidate_row) == row_source(row) else 0.0
    score += 0.4 if row_difficulty(candidate_row) == row_difficulty(row) else 0.0
    score += length_balance(candidate, correct)
    return score


def build_candidate_indexes(
    rows: list[dict[str, Any]], *, include_conceptual_types: bool
) -> dict[str, dict[Any, list[dict[str, Any]]]]:
    indexes: dict[str, dict[Any, list[dict[str, Any]]]] = {
        "type_relation": defaultdict(list),
        "type_qtype": defaultdict(list),
        "type": defaultdict(list),
    }
    for row in rows:
        if not question_answer_type_compatible(row):
            continue
        answer = row_answer(row)
        answer_type = row_answer_type(row)
        if not answer_matches_type(answer, answer_type, include_conceptual_types=include_conceptual_types):
            continue
        relation = row_relation(row)
        qtype = row_value(row, "question_type", default="")
        indexes["type_relation"][(answer_type, relation)].append(row)
        indexes["type_qtype"][(answer_type, qtype)].append(row)
        indexes["type"][answer_type].append(row)
    return indexes


def select_distractors(
    row: dict[str, Any],
    indexes: dict[str, dict[Any, list[dict[str, Any]]]],
    *,
    count: int,
    rng: random.Random,
    include_conceptual_types: bool,
) -> tuple[list[str], list[dict[str, Any]], list[str]]:
    correct = row_answer(row)
    aliases = metadata_for(row).get("answer_aliases")
    aliases = aliases if isinstance(aliases, list) else []
    answer_type = row_answer_type(row)
    relation = row_relation(row)
    qtype = row_value(row, "question_type", default="")
    context_id = row_context_id(row)
    own_id = str(row.get("id", ""))
    evidence_text = " ".join(str(item) for item in row.get("masked_evidence", []) or [])
    evidence_norm = normalize(evidence_text)

    pools = [
        indexes["type_relation"].get((answer_type, relation), []),
        indexes["type_qtype"].get((answer_type, qtype), []),
        indexes["type"].get(answer_type, []),
    ]
    candidates: dict[str, dict[str, Any]] = {}
    rejections = Counter()
    for pool_name, pool in zip(("same_type_relation", "same_type_qtype", "same_type"), pools):
        shuffled = list(pool)
        rng.shuffle(shuffled)
        for candidate_row in shuffled:
            candidate = row_answer(candidate_row).strip()
            candidate_norm = normalize(candidate)
            if not candidate_norm:
                rejections["empty_candidate"] += 1
                continue
            if str(candidate_row.get("id", "")) == own_id or row_context_id(candidate_row) == context_id:
                rejections["same_context_or_id"] += 1
                continue
            if too_close(candidate, correct, aliases):
                rejections["too_close_to_answer"] += 1
                continue
            if candidate_norm in evidence_norm:
                rejections["candidate_appears_in_evidence"] += 1
                continue
            if length_balance(candidate, correct) < 0.25:
                rejections["length_mismatch"] += 1
                continue
            current = candidates.get(candidate_norm)
            item = {
                "text": candidate,
                "source": pool_name,
                "source_id": str(candidate_row.get("id", "")),
                "score": candidate_score(row, candidate_row),
            }
            if current is None or item["score"] > current["score"]:
                candidates[candidate_norm] = item
    ranked = sorted(candidates.values(), key=lambda item: float(item["score"]), reverse=True)
    selected = ranked[:count]
    if len(selected) < count:
        rejections["not_enough_candidates"] += 1
    return [item["text"] for item in selected], selected, list(rejections.elements())


def build_prompt(row: dict[str, Any]) -> str:
    graph = "\n".join(str(item) for item in row.get("masked_subgraph", []) or [])
    evidence = "\n".join(str(item) for item in row.get("masked_evidence", []) or [])
    return (
        "<TASK>\n"
        "GENERATE_ENGLISH_DISTRACTORS\n\n"
        f"<DIFFICULTY>\n{row_difficulty(row)}\n\n"
        f"<QUESTION>\n{str(row.get('target_question', '')).strip()}\n</QUESTION>\n\n"
        f"<CORRECT_ANSWER>\n{row_answer(row)}\n</CORRECT_ANSWER>\n\n"
        f"<ANSWER_TYPE>\n{row_answer_type(row)}\n\n"
        f"<TARGET_RELATION>\n{row_relation(row)}\n\n"
        f"<SUPPORTING_GRAPH>\n{graph}\n</SUPPORTING_GRAPH>\n\n"
        f"<EVIDENCE>\n{evidence}\n</EVIDENCE>\n\n"
        "<CONSTRAINTS>\n"
        "- Return exactly three English distractors.\n"
        "- Every distractor must be plausible but incorrect.\n"
        "- Every distractor must have the same answer type as the correct answer.\n"
        "- Do not include the correct answer or aliases.\n"
        "- Do not explain the choices.\n"
        "- Return JSON only: {\"distractors\": [\"...\", \"...\", \"...\"]}.\n"
        "</CONSTRAINTS>\n\n"
        "<OUTPUT>"
    )


def build_distractor_rows(
    rows: list[dict[str, Any]],
    *,
    count: int,
    seed: int,
    include_conceptual_types: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    indexes = build_candidate_indexes(rows, include_conceptual_types=include_conceptual_types)
    sft_rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for row in rows:
        answer = row_answer(row)
        answer_type = row_answer_type(row)
        if not question_answer_type_compatible(row):
            skipped.append(
                {
                    "id": row.get("id", ""),
                    "reason": "question_answer_type_mismatch",
                    "answer": answer,
                    "answer_type": answer_type,
                    "question": row.get("target_question", ""),
                    "expected_types": sorted(question_expected_answer_types(str(row.get("target_question", "")))),
                }
            )
            continue
        if not answer_matches_type(answer, answer_type, include_conceptual_types=include_conceptual_types):
            skipped.append(
                {
                    "id": row.get("id", ""),
                    "reason": "unusable_or_unsupported_answer_type",
                    "answer": answer,
                    "answer_type": answer_type,
                }
            )
            continue
        distractors, metadata, rejections = select_distractors(
            row,
            indexes,
            count=count,
            rng=rng,
            include_conceptual_types=include_conceptual_types,
        )
        if len(distractors) < count:
            skipped.append(
                {
                    "id": row.get("id", ""),
                    "reason": "not_enough_distractors",
                    "answer_type": row_answer_type(row),
                    "target_relation": row_relation(row),
                    "selected_count": len(distractors),
                    "rejections": Counter(rejections),
                }
            )
            continue
        target_text = json.dumps({"distractors": distractors}, ensure_ascii=False)
        sft_rows.append(
            {
                "id": f"{row.get('id', '')}::distractors",
                "source_question_id": row.get("id", ""),
                "task": "GENERATE_ENGLISH_DISTRACTORS",
                "difficulty": row_difficulty(row),
                "question_type": row_value(row, "question_type", default=""),
                "answer_type": row_answer_type(row),
                "target_relation": row_relation(row),
                "prompt": build_prompt(row),
                "target_text": target_text,
                "target_distractors": distractors,
                "validator_metadata": {
                    "source": row_source(row),
                    "target_answer": answer,
                    "source_context_id": row_context_id(row),
                    "distractor_metadata": metadata,
                },
            }
        )
    return sft_rows, skipped


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "row_count": len(rows),
        "source_counts": dict(sorted(Counter(row_value(row, "source", default="UNKNOWN").lower() for row in rows).items())),
        "difficulty_counts": dict(sorted(Counter(row_value(row, "difficulty", default="UNKNOWN").upper() for row in rows).items())),
        "answer_type_counts": dict(Counter(row_value(row, "answer_type", default="UNKNOWN") for row in rows).most_common(30)),
        "relation_counts": dict(Counter(row_value(row, "target_relation", default="UNKNOWN") for row in rows).most_common(30)),
    }


def write_review_csv(path: Path, rows: list[dict[str, Any]], limit: int, seed: int) -> None:
    sample = list(rows)
    random.Random(seed).shuffle(sample)
    sample = sample[:limit]
    fields = [
        "id",
        "source",
        "difficulty",
        "answer_type",
        "target_relation",
        "question_type",
        "target_answer",
        "target_distractors",
        "prompt_question",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in sample:
            metadata = metadata_for(row)
            question_match = re.search(r"<QUESTION>\n(.+?)\n</QUESTION>", str(row.get("prompt", "")), flags=re.DOTALL)
            writer.writerow(
                {
                    "id": row.get("id", ""),
                    "source": row_value(row, "source", default=metadata.get("source", "")),
                    "difficulty": row.get("difficulty", ""),
                    "answer_type": row.get("answer_type", ""),
                    "target_relation": row.get("target_relation", ""),
                    "question_type": row.get("question_type", ""),
                    "target_answer": metadata.get("target_answer", ""),
                    "target_distractors": " | ".join(row.get("target_distractors", [])),
                    "prompt_question": question_match.group(1).strip() if question_match else "",
                }
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build relation-aware distractor SFT from clean question SFT rows.")
    parser.add_argument("--question-sft", default=DEFAULT_QUESTION_SFT)
    parser.add_argument("--output-dir", default="data/distractor_sft_clean_v2_5k")
    parser.add_argument("--distractors-per-row", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--review-sample-size", type=int, default=300)
    parser.add_argument("--combined-output", default="data/multitask_sft_clean_v2_10k/question_distractor_sft_training.jsonl")
    parser.add_argument(
        "--include-conceptual-types",
        action="store_true",
        help="Include hard-to-validate conceptual answer types. Default is high-precision entity/date/number distractors only.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    question_sft_path = Path(args.question_sft)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    question_rows = load_jsonl(question_sft_path)
    distractor_rows, skipped = build_distractor_rows(
        question_rows,
        count=args.distractors_per_row,
        seed=args.seed,
        include_conceptual_types=args.include_conceptual_types,
    )

    distractor_path = output_dir / "distractor_sft_training.jsonl"
    skipped_path = output_dir / "distractor_sft_skipped.jsonl"
    summary_path = output_dir / "summary.json"
    review_path = output_dir / "review_sample.csv"

    write_jsonl(distractor_path, distractor_rows)
    with skipped_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in skipped:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_review_csv(review_path, distractor_rows, args.review_sample_size, args.seed)

    combined_path = Path(args.combined_output)
    combined_rows = []
    for row in question_rows:
        item = dict(row)
        item["task"] = item.get("task") or "GENERATE_ENGLISH_QUESTION"
        combined_rows.append(item)
    combined_rows.extend(distractor_rows)
    random.Random(args.seed).shuffle(combined_rows)
    write_jsonl(combined_path, combined_rows)

    summary = {
        "question_sft_path": str(question_sft_path),
        "output_dir": str(output_dir),
        "question_rows": len(question_rows),
        "distractor_rows": len(distractor_rows),
        "skipped_rows": len(skipped),
        "distractor_summary": summarize(distractor_rows),
        "skip_reason_counts": dict(Counter(row.get("reason", "") for row in skipped).most_common()),
        "include_conceptual_types": bool(args.include_conceptual_types),
        "supported_high_precision_answer_types": sorted(HIGH_PRECISION_DISTRACTOR_TYPES),
        "conceptual_answer_types": sorted(CONCEPTUAL_DISTRACTOR_TYPES),
        "combined_output": str(combined_path),
        "combined_rows": len(combined_rows),
        "outputs": {
            "distractor_jsonl": str(distractor_path),
            "skipped_jsonl": str(skipped_path),
            "summary_json": str(summary_path),
            "review_csv": str(review_path),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
