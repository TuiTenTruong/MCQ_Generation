from __future__ import annotations

import argparse
import json
from pathlib import Path

from trainmcq_pipeline.qa_graph_alignment import stable_id


FIRST_NAMES = (
    "Amelia", "Bennett", "Clara", "Darius", "Elena", "Felix", "Gina",
    "Hector", "Iris", "Jonas", "Keira", "Liam", "Mara", "Nolan",
    "Opal", "Priya", "Quinn", "Rhea", "Silas", "Talia",
)
LAST_NAMES = (
    "Arden", "Blake", "Chen", "Dover", "Ellis", "Foster", "Gray",
    "Hale", "Irwin", "Jensen", "Kline", "Lopez", "Marin", "Nash",
    "Ortiz", "Patel", "Reed", "Stone", "Vale", "Wright",
)
ENTITY_STEMS = (
    "Aurora", "Beacon", "Cedar", "Dunhill", "Easton", "Falkirk",
    "Granite", "Harbor", "Ivory", "Juniper", "Keystone", "Lakeside",
    "Meridian", "Northstar", "Oakridge", "Pioneer", "Quarry",
    "Riverton", "Summit", "Westport",
)
SAFE_TITLE_STEMS = tuple(
    stem for stem in ENTITY_STEMS
    if not stem.casefold().endswith(("a", "an", "ian"))
)
CITIES = (
    "Albany", "Boulder", "Camden", "Dayton", "Eugene", "Fresno",
    "Galveston", "Hartford", "Irvine", "Juneau", "Knoxville",
    "Lancaster", "Madison", "Newark", "Olympia", "Portland",
    "Raleigh", "Salem", "Tacoma", "Wichita",
)
PRODUCERS = (
    "Atlas Studios", "Blue River Films", "Civic Media", "Dover Pictures",
    "Evergreen Arts", "Frontier Studios", "Granite Media", "Harbor Films",
    "Ivory Pictures", "Juniper Studios",
)
SYSTEMS = (
    "Mac OS", "Windows NT", "Solaris", "Linux", "FreeBSD", "OpenVMS",
    "AIX", "HP-UX", "IRIX", "NetWare",
)
BANDS = (
    "Amber Line", "Briar Field", "Copper Lane", "Delta Shore",
    "Echo Park", "Forest Hill", "Golden Arc", "Harbor Road",
    "Ivory Coast", "Juniper Sky",
)
COUNTRIES = (
    "Japan", "Canada", "Norway", "Brazil", "India", "France",
    "Germany", "Chile", "Kenya", "Spain",
)
TITLE_QUALIFIERS = (
    "Alpha", "Bravo", "Cobalt", "Delta", "Echo", "Falcon", "Gold", "Harbor",
    "Ivory", "Jade", "Keystone", "Lunar", "Maple", "North", "Opal",
    "Pioneer", "Quartz", "River", "Silver", "Topaz", "Unity", "Vista",
    "West", "Zenith", "Atlas", "Beacon", "Cedar", "Dover", "Elm", "Frost",
    "Granite", "Hill", "Iron", "Juniper", "Kite", "Lake", "Metro", "Nova",
    "Oak", "Prairie", "Quarry", "Ridge", "Summit", "Trail", "Urban",
    "Valley", "Willow", "York",
)

TEMPLATE_COUNT = 20
MEDIUM_TEMPLATE_COUNT = 4
HARD_TEMPLATE_COUNT = 3
BALANCED_DIFFICULTY_LABELS = ("EASY", "MEDIUM", "HARD")
BALANCED_DIFFICULTY_CYCLE = (
    "EASY", "MEDIUM", "HARD",
    "MEDIUM", "HARD", "EASY",
    "HARD", "EASY", "MEDIUM",
)
FIRE_CAUSES = (
    "faulty wiring overheated",
    "a battery pack ruptured",
    "chemical vapors ignited",
    "a furnace valve failed",
    "sparks reached dry insulation",
    "an engine line cracked",
    "lightning struck its roof",
    "a storage heater malfunctioned",
)


def _person(index: int) -> str:
    return f"{FIRST_NAMES[index % len(FIRST_NAMES)]} {LAST_NAMES[(index * 3) % len(LAST_NAMES)]}"


def _stem(index: int) -> str:
    return ENTITY_STEMS[index % len(ENTITY_STEMS)]


def _safe_title_stem(index: int) -> str:
    return SAFE_TITLE_STEMS[index % len(SAFE_TITLE_STEMS)]


def _city(index: int) -> str:
    return CITIES[(index * 5) % len(CITIES)]


def _year(index: int) -> str:
    return str(1950 + (index * 7) % 74)


def _producer(index: int) -> str:
    return PRODUCERS[(index * 7) % len(PRODUCERS)]


def _system(index: int) -> str:
    return SYSTEMS[(index * 3) % len(SYSTEMS)]


def _band(index: int) -> str:
    return BANDS[(index * 5) % len(BANDS)]


def _country(index: int) -> str:
    return COUNTRIES[(index * 3) % len(COUNTRIES)]


def _percent(index: int) -> str:
    return f"{10 + (index * 3) % 40}%"


def _title_qualifier(index: int) -> str:
    base = len(TITLE_QUALIFIERS)
    number = index
    words = []
    while number > 0:
        number -= 1
        words.append(TITLE_QUALIFIERS[number % base])
        number //= base
    return " ".join(reversed(words))


def _unique_title(title: str, seen_titles: dict[str, int]) -> str:
    seen_count = seen_titles.get(title, 0)
    seen_titles[title] = seen_count + 1
    if seen_count == 0:
        return title
    return f"{title} {_title_qualifier(seen_count)}"


def _row_from_fact(
    index: int,
    title: str,
    context: str,
    question: str,
    answer: str,
    relation_hint: str,
    sampling_difficulty: str = "EASY",
    sampling_difficulty_source: str = "synthetic_relation_template",
):
    answer_start = context.index(answer)
    row_id = stable_id(f"{index}\n{question}\n{answer}\n{context}", prefix="sft_seed")
    return {
        "id": row_id,
        "title": title,
        "context": context,
        "question": question,
        "answers": {"text": [answer], "answer_start": [answer_start]},
        "answer": answer,
        "answer_start": answer_start,
        "source": "synthetic_sft_seed",
        "squad_index": index,
        "sampling_difficulty": sampling_difficulty,
        "sampling_difficulty_source": sampling_difficulty_source,
        "expected_relation": relation_hint,
    }


def _build_easy_seed_rows(count: int):
    rows = []
    seen_titles = {}
    for index in range(count):
        variant_index = index + index // TEMPLATE_COUNT
        stem = _stem(variant_index)
        title_stem = _safe_title_stem(variant_index)
        person = _person(variant_index)
        city = _city(variant_index)
        year = _year(variant_index)
        template_index = index % TEMPLATE_COUNT

        if template_index == 0:
            title = f"{stem} Institute"
            context = f"{title} was founded by {person} in {year}."
            question = f"Who founded {title}?"
            answer = person
            relation = "founded_by"
        elif template_index == 1:
            title = f"{stem} Press"
            context = f"{title} was founded in {year} by {person}."
            question = f"When was {title} founded?"
            answer = year
            relation = "founded_in"
        elif template_index == 2:
            title = f"{stem} Observatory"
            context = f"{title} is located in {city}."
            question = f"Where is {title} located?"
            answer = city
            relation = "located_in"
        elif template_index == 3:
            title = f"{stem} Robotics"
            context = f"{title} is headquartered in {city}."
            question = f"Where is {title} headquartered?"
            answer = city
            relation = "headquartered_in"
        elif template_index == 4:
            title = f"The {stem} Chronicle"
            context = f"{title} was created by {person}."
            question = f"Who created {title}?"
            answer = person
            relation = "created_by"
        elif template_index == 5:
            title = f"{stem} Hall"
            context = f"{title} was designed by {person}."
            question = f"Who designed {title}?"
            answer = person
            relation = "designed_by"
        elif template_index == 6:
            title = f"{title_stem} Record"
            context = f"{title} was released in {year}."
            question = f"When was {title} released?"
            answer = year
            relation = "released_in"
        elif template_index == 7:
            title = f"{stem} Bridge"
            context = f"{title} was completed in {year}."
            question = f"When was {title} completed?"
            answer = year
            relation = "completed_in"
        elif template_index == 8:
            title = f"The {stem} Film"
            answer = _producer(index)
            context = f"{title} was produced by {answer}."
            question = f"Who produced {title}?"
            relation = "produced_by"
        elif template_index == 9:
            title = f"The {stem} Reform Party"
            context = f"{title} formed in {year}."
            question = f"When did {title} form?"
            answer = year
            relation = "formed_in"
        elif template_index == 10:
            title = f"{stem} Software"
            answer = _system(index)
            context = f"{title} only worked with {answer}."
            question = f"What system did {title} work with?"
            relation = "compatible_with"
        elif template_index == 11:
            title = f"The {stem} desalination unit"
            answer = year
            donor = _country(index)
            context = f"{title} was donated by {donor} in {answer}."
            question = f"When was {title} donated?"
            relation = "donated_in"
        elif template_index == 12:
            title = f"{stem} anti-aircraft defence"
            answer = "German V-1 cruise missiles"
            context = f"{title} defended against {answer}."
            question = f"What did {title} defend against?"
            relation = "defended_against"
        elif template_index == 13:
            title = f"{stem} Group"
            answer = year
            context = f"{title} closed its office in {answer}."
            question = f"When did {title} close its office?"
            relation = "closed_in"
        elif template_index == 14:
            title = f"The {title_stem} Series"
            context = f"{title} was released in {year}."
            question = f"When was {title} released?"
            answer = year
            relation = "released_in"
        elif template_index == 15:
            title = f"{stem} Productions"
            context = f"{title} is headquartered in {city}."
            question = f"Where is {title} headquartered?"
            answer = city
            relation = "headquartered_in"
        elif template_index == 16:
            title = f"{stem} Quest"
            answer = _producer(index)
            context = f"{title} was produced and distributed by {answer}."
            question = f"Which company produced and distributed {title}?"
            relation = "produced_by"
        elif template_index == 17:
            title = f"{title_stem} Album"
            answer = _band(index)
            context = f"{title} is an album by the band {answer} that was released in {year}."
            question = f"Which band made {title}?"
            relation = "created_by"
        elif template_index == 18:
            title = f"{stem} vocabulary"
            answer = _percent(index)
            context = f"{title} is predominantly Germanic in origin, with loanwords of {answer}."
            question = f"What percentage of {title} came from loanwords?"
            relation = "loanword_percentage"
        else:
            title = f"{stem} Medical Service"
            answer = city
            context = f"{title} is based in {answer}."
            question = f"Where is {title} based?"
            relation = "headquartered_in"

        unique_title = _unique_title(title, seen_titles)
        if unique_title != title:
            context = context.replace(title, unique_title)
            question = question.replace(title, unique_title)
            title = unique_title

        rows.append(_row_from_fact(index, title, context, question, answer, relation))
    return rows


def _medium_title(index: int, kind: str, seen_titles: dict[str, int]) -> str:
    stem = _stem(index)
    return _unique_title(f"the {stem} {kind}", seen_titles)


def _cause(index: int) -> str:
    return FIRE_CAUSES[(index * 5) % len(FIRE_CAUSES)]


def _build_medium_seed_rows(count: int, start_index: int = 0):
    rows = []
    seen_titles = {}
    for offset in range(count):
        index = start_index + offset
        variant_index = index + index // MEDIUM_TEMPLATE_COUNT
        template_index = offset % MEDIUM_TEMPLATE_COUNT
        cause = _cause(variant_index)

        if template_index == 0:
            title = _medium_title(variant_index, "factory", seen_titles)
            context = f"{title} caught on fire after {cause}."
            question = f"What caused {title} to catch on fire?"
        elif template_index == 1:
            title = _medium_title(variant_index, "ship", seen_titles)
            context = f"{title} caught on fire after {cause}."
            question = f"What caused {title} to catch on fire?"
        elif template_index == 2:
            title = _medium_title(variant_index, "building", seen_titles)
            context = f"{title} caught on fire after {cause}."
            question = f"What caused {title} to catch on fire?"
        else:
            title = _medium_title(variant_index, "vehicle", seen_titles)
            context = f"{title} caught on fire after {cause}."
            question = f"What caused {title} to catch on fire?"

        rows.append(_row_from_fact(
            index,
            title,
            context,
            question,
            cause,
            "caused_by",
            sampling_difficulty="MEDIUM",
            sampling_difficulty_source="synthetic_causal_template",
        ))
    return rows


def _producer_entity(index: int) -> str:
    return f"{_safe_title_stem(index)} Studios {_title_qualifier(index // len(SAFE_TITLE_STEMS) + 1)}"


def _band_entity(index: int) -> str:
    return f"{_safe_title_stem(index)} Band {_title_qualifier(index // len(SAFE_TITLE_STEMS) + 1)}"


def _build_hard_seed_rows(count: int, start_index: int = 0):
    rows = []
    seen_titles = {}
    for offset in range(count):
        index = start_index + offset
        variant_index = index + index // HARD_TEMPLATE_COUNT
        stem = _stem(variant_index)
        title_stem = _safe_title_stem(variant_index)
        city = _city(variant_index)
        country = _country(variant_index)
        year = _year(variant_index)
        template_index = offset % HARD_TEMPLATE_COUNT

        if template_index == 0:
            title = _unique_title(f"The {stem} Film", seen_titles)
            producer = _producer_entity(variant_index)
            context = f"{title} was produced by {producer}. {producer} is headquartered in {city}."
            question = f"Where is the company that produced {title} headquartered?"
            answer = city
            relation = "headquartered_in"
        elif template_index == 1:
            title = _unique_title(f"{stem} Robotics", seen_titles)
            context = f"{title} is headquartered in {city}. {city} is located in {country}."
            question = f"Which country is the city where {title} is headquartered located in?"
            answer = country
            relation = "located_in"
        else:
            title = _unique_title(f"{title_stem} Album", seen_titles)
            band = _band_entity(variant_index)
            context = f"{title} is an album by the band {band} that was released in {year}. {band} is based in {city}."
            question = f"Where is the band that made {title} based?"
            answer = city
            relation = "headquartered_in"

        rows.append(_row_from_fact(
            index,
            title,
            context,
            question,
            answer,
            relation,
            sampling_difficulty="HARD",
            sampling_difficulty_source="synthetic_multihop_template",
        ))
    return rows


def _balanced_difficulty_targets(count: int):
    base = count // len(BALANCED_DIFFICULTY_LABELS)
    remainder = count % len(BALANCED_DIFFICULTY_LABELS)
    return {
        label: base + (1 if position < remainder else 0)
        for position, label in enumerate(BALANCED_DIFFICULTY_LABELS)
    }


def _balanced_difficulty_sequence(count: int):
    remaining = _balanced_difficulty_targets(count)
    sequence = []
    cursor = 0
    while len(sequence) < count:
        preferred = BALANCED_DIFFICULTY_CYCLE[cursor % len(BALANCED_DIFFICULTY_CYCLE)]
        cursor += 1
        if remaining.get(preferred, 0) <= 0:
            preferred = next(label for label in BALANCED_DIFFICULTY_LABELS if remaining.get(label, 0) > 0)
        sequence.append(preferred)
        remaining[preferred] -= 1
    return sequence


def _reindex_rows(rows):
    reindexed = []
    for index, row in enumerate(rows):
        row = dict(row)
        row["squad_index"] = index
        row["id"] = stable_id(
            f"{index}\n{row['question']}\n{row['answer']}\n{row['context']}",
            prefix="sft_seed",
        )
        reindexed.append(row)
    return reindexed


def _build_balanced_seed_rows(count: int):
    targets = _balanced_difficulty_targets(count)
    pools = {
        "EASY": iter(_build_easy_seed_rows(targets["EASY"])),
        "MEDIUM": iter(_build_medium_seed_rows(targets["MEDIUM"], start_index=targets["EASY"])),
        "HARD": iter(_build_hard_seed_rows(
            targets["HARD"],
            start_index=targets["EASY"] + targets["MEDIUM"],
        )),
    }
    rows = [next(pools[label]) for label in _balanced_difficulty_sequence(count)]
    return _reindex_rows(rows)


def build_seed_rows(count: int, difficulty_profile: str = "easy"):
    profile = str(difficulty_profile or "easy").strip().casefold()
    if profile == "easy":
        return _build_easy_seed_rows(count)
    if profile == "balanced":
        return _build_balanced_seed_rows(count)
    raise ValueError("difficulty_profile must be 'easy' or 'balanced'.")


def contexts_from_rows(rows):
    contexts = []
    for text_id, row in enumerate(rows):
        qa = {
            key: row[key]
            for key in (
                "id",
                "question",
                "answers",
                "answer",
                "answer_start",
                "source",
                "sampling_difficulty",
                "sampling_difficulty_source",
                "expected_relation",
            )
        }
        contexts.append({
            "context_id": stable_id(row["context"], prefix="context"),
            "text_id": text_id,
            "source": row["source"],
            "squad_index": row["squad_index"],
            "squad_indices": [row["squad_index"]],
            "title": row["title"],
            "text": row["context"],
            "qas": [qa],
            "qa_count": 1,
        })
    return contexts


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def _difficulty_counts(rows):
    counts = {label: 0 for label in BALANCED_DIFFICULTY_LABELS}
    for row in rows:
        label = str(row.get("sampling_difficulty", "") or "").upper()
        counts[label] = counts.get(label, 0) + 1
    return counts


def build_bundle(count: int, difficulty_profile: str = "easy"):
    rows = build_seed_rows(count, difficulty_profile=difficulty_profile)
    contexts = contexts_from_rows(rows)
    sampling_counts = _difficulty_counts(rows)
    summary = {
        "question_count": len(rows),
        "context_count": len(contexts),
        "source_question_counts": {"synthetic_sft_seed": len(rows)},
        "sampling_difficulty_counts": sampling_counts,
        "source_sampling_difficulty_counts": {
            "synthetic_sft_seed": sampling_counts
        },
        "template_count": TEMPLATE_COUNT,
        "profile_template_counts": {
            "EASY": TEMPLATE_COUNT,
            "MEDIUM": MEDIUM_TEMPLATE_COUNT,
            "HARD": HARD_TEMPLATE_COUNT,
        },
        "difficulty_profile": str(difficulty_profile or "easy").strip().casefold(),
        "goal": "strict_sft_seed_input" if str(difficulty_profile or "easy").strip().casefold() == "easy" else "balanced_sft_seed_input",
    }
    return {"questions": rows, "contexts": contexts, "summary": summary}


def parse_args():
    parser = argparse.ArgumentParser(description="Build deterministic high-signal QA inputs for SFT smoke checks.")
    parser.add_argument("--questions", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, default=Path("data/sft_seed_100"))
    parser.add_argument(
        "--difficulty-profile",
        choices=("easy", "balanced"),
        default="easy",
        help="Use the original strict easy seed, or a balanced EASY/MEDIUM/HARD seed.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bundle = build_bundle(args.questions, difficulty_profile=args.difficulty_profile)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "questions.jsonl", bundle["questions"])
    write_jsonl(args.output_dir / "contexts.jsonl", bundle["contexts"])
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(bundle["summary"], file, indent=2, ensure_ascii=False)
    print("SFT seed question set artifacts:")
    print(f"  questions_jsonl_path: {args.output_dir / 'questions.jsonl'}")
    print(f"  contexts_jsonl_path: {args.output_dir / 'contexts.jsonl'}")
    print(f"  summary_json_path: {args.output_dir / 'summary.json'}")
    for key, value in bundle["summary"].items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
