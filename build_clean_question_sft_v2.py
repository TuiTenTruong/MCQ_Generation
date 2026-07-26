from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DEFAULT_INPUT_CANDIDATES = [
    "local_run_outputs/question_alignment_real_15k_merged/question_sft_training.jsonl",
    "modal_outputs/qwen25-3b-trainmcq-15k-a10-e2-eval-rerun1/question_sft_training.jsonl",
]

STRONG_RELATION_QUALITIES = {"exact", "semantic"}
GRAPH_LABEL_TERMS = {
    "[answer]",
    "<supporting_graph>",
    "</supporting_graph>",
    "supporting_graph",
    "masked_subgraph",
    "target_relation",
    "graph label",
    "--",
}
WEAK_RELATIONS = {
    "",
    "attribute",
    "related_to",
    "associated_with",
    "manual_required",
}


def normalize(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"\s+", " ", value)
    return re.sub(r"^[\"'`]+|[\"'`]+$", "", value)


def token_count(value: str) -> int:
    return len(re.findall(r"[a-z0-9]+", normalize(value)))


def metadata_for(row: dict[str, Any]) -> dict[str, Any]:
    metadata = row.get("validator_metadata")
    return metadata if isinstance(metadata, dict) else {}


def features_for(row: dict[str, Any]) -> dict[str, Any]:
    metadata = metadata_for(row)
    features = metadata.get("difficulty_features")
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


def row_source(row: dict[str, Any]) -> str:
    return row_value(row, "source", "source_dataset", "dataset_source").lower()


def row_difficulty(row: dict[str, Any]) -> str:
    return row_value(row, "difficulty", "sampling_difficulty").upper()


def row_relation_quality(row: dict[str, Any]) -> str:
    return row_value(row, "relation_quality", "repair_quality", default="").lower()


def row_relation(row: dict[str, Any]) -> str:
    return row_value(row, "target_relation", "relation", default="").lower()


def row_answer(row: dict[str, Any]) -> str:
    return row_value(row, "target_answer", "answer", "answer_text", default="")


def row_specificity(row: dict[str, Any]) -> float:
    value = features_for(row).get("relation_specificity_score")
    return float(value) if isinstance(value, (int, float)) else 0.0


def find_default_input() -> Path:
    for candidate in DEFAULT_INPUT_CANDIDATES:
        path = Path(candidate)
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Could not find a default SFT JSONL. Pass --input explicitly."
    )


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
            clean_row.pop("_selection_score", None)
            handle.write(json.dumps(clean_row, ensure_ascii=False) + "\n")


def question_reject_reasons(row: dict[str, Any], *, min_specificity: float, allow_generic_fallback: bool) -> list[str]:
    reasons: list[str] = []
    prompt = str(row.get("prompt", "")).strip()
    question = str(row.get("target_question", "")).strip()
    relation_quality = row_relation_quality(row)
    relation = row_relation(row)
    answer = row_answer(row)
    normalized_question = normalize(question)
    normalized_answer = normalize(answer)

    if not prompt:
        reasons.append("missing_prompt")
    if not question:
        reasons.append("missing_target_question")
    if question.count("?") != 1 or not question.endswith("?"):
        reasons.append("not_one_clean_question")
    if token_count(question) < 4:
        reasons.append("question_too_short")
    if token_count(question) > 28:
        reasons.append("question_too_long")
    if any(term in normalized_question for term in GRAPH_LABEL_TERMS):
        reasons.append("question_contains_graph_label")
    if normalized_answer and len(normalized_answer) >= 4 and normalized_answer in normalized_question:
        reasons.append("question_leaks_answer")
    if relation in WEAK_RELATIONS:
        reasons.append("weak_relation")
    if relation_quality not in STRONG_RELATION_QUALITIES:
        if not (allow_generic_fallback and relation_quality == "generic_fallback"):
            reasons.append("low_relation_quality")
    if row_specificity(row) < min_specificity:
        reasons.append("low_relation_specificity")
    metadata = metadata_for(row)
    if metadata.get("eligible_for_sft") is False:
        reasons.append("not_eligible_for_sft")
    if metadata.get("masking_valid") is False:
        reasons.append("invalid_masking")
    return reasons


def quality_score(row: dict[str, Any], relation_frequency: Counter[str], question_type_frequency: Counter[str]) -> float:
    relation_quality = row_relation_quality(row)
    relation = row_relation(row)
    question_type = row_value(row, "question_type", default="")
    features = features_for(row)
    score = 0.0
    score += 2.0 if relation_quality == "exact" else 1.0
    score += row_specificity(row)
    score += 0.2 if bool(features.get("has_causal_relation")) else 0.0
    score += 0.2 if bool(features.get("has_comparison_relation")) else 0.0
    score += 0.1 if bool(features.get("has_temporal_constraint")) else 0.0
    score += 0.1 if bool(features.get("has_location_constraint")) else 0.0
    score += 1.0 / (1.0 + relation_frequency[relation] ** 0.5)
    score += 0.2 / (1.0 + question_type_frequency[question_type] ** 0.5)
    score -= max(0, token_count(str(row.get("target_question", ""))) - 18) * 0.01
    return score


def quota(total: int, keys: list[tuple[str, str]]) -> dict[tuple[str, str], int]:
    base = total // len(keys)
    remainder = total % len(keys)
    return {key: base + (1 if index < remainder else 0) for index, key in enumerate(keys)}


def select_balanced(
    rows: list[dict[str, Any]],
    *,
    total: int,
    seed: int,
    max_relation_share: float,
    relation_cap_relax_step: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    relation_frequency = Counter(row_relation(row) for row in rows)
    question_type_frequency = Counter(row_value(row, "question_type", default="") for row in rows)
    for row in rows:
        row["_selection_score"] = quality_score(row, relation_frequency, question_type_frequency) + rng.random() * 0.001

    desired_cells = [
        ("squad", "EASY"),
        ("squad", "MEDIUM"),
        ("squad", "HARD"),
        ("hotpotqa", "EASY"),
        ("hotpotqa", "MEDIUM"),
        ("hotpotqa", "HARD"),
    ]
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[(row_source(row), row_difficulty(row))].append(row)
    available_cells = [cell for cell in desired_cells if buckets.get(cell)]
    if not available_cells:
        raise ValueError("No source/difficulty buckets are available after filtering.")

    for bucket_rows in buckets.values():
        bucket_rows.sort(key=lambda item: float(item["_selection_score"]), reverse=True)

    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    relation_counts: Counter[str] = Counter()
    target_quotas = quota(total, available_cells)
    relation_cap = max(1, int(round(total * max_relation_share)))
    attempts: list[dict[str, Any]] = []

    def row_key(row: dict[str, Any]) -> str:
        return str(row.get("id") or row.get("_line_number"))

    def add_row(row: dict[str, Any], cap: int) -> bool:
        key = row_key(row)
        relation = row_relation(row)
        if key in selected_ids:
            return False
        if relation_counts[relation] >= cap:
            return False
        selected.append(row)
        selected_ids.add(key)
        relation_counts[relation] += 1
        return True

    current_share = max_relation_share
    while len(selected) < total and current_share <= 0.40:
        selected.clear()
        selected_ids.clear()
        relation_counts.clear()
        relation_cap = max(1, int(round(total * current_share)))
        cell_selected_counts: Counter[tuple[str, str]] = Counter()

        for cell in available_cells:
            for row in buckets[cell]:
                if cell_selected_counts[cell] >= target_quotas[cell]:
                    break
                if add_row(row, relation_cap):
                    cell_selected_counts[cell] += 1

        if len(selected) < total:
            leftovers = [row for row in rows if row_key(row) not in selected_ids]
            leftovers.sort(key=lambda item: float(item["_selection_score"]), reverse=True)
            for row in leftovers:
                if len(selected) >= total:
                    break
                add_row(row, relation_cap)

        attempts.append(
            {
                "max_relation_share": round(current_share, 4),
                "relation_cap": relation_cap,
                "selected": len(selected),
                "cell_selected_counts": {f"{source}:{difficulty}": count for (source, difficulty), count in sorted(cell_selected_counts.items())},
            }
        )
        if len(selected) >= total:
            break
        current_share += relation_cap_relax_step

    if len(selected) < total:
        raise ValueError(
            f"Only selected {len(selected)} rows out of requested {total}. "
            f"Relax filters or lower --total."
        )

    selected = selected[:total]
    rng.shuffle(selected)
    return selected, {"selection_attempts": attempts, "final_relation_cap": relation_cap}


def summarize(rows: list[dict[str, Any]], rejected_reasons: Counter[str] | None = None) -> dict[str, Any]:
    source_counts = Counter(row_source(row) for row in rows)
    difficulty_counts = Counter(row_difficulty(row) for row in rows)
    relation_quality_counts = Counter(row_relation_quality(row) for row in rows)
    relation_counts = Counter(row_relation(row) for row in rows)
    question_type_counts = Counter(row_value(row, "question_type", default="") for row in rows)
    source_difficulty_counts = Counter((row_source(row), row_difficulty(row)) for row in rows)
    answer_type_counts = Counter(row_value(row, "answer_type", default="") for row in rows)
    return {
        "row_count": len(rows),
        "source_counts": dict(sorted(source_counts.items())),
        "difficulty_counts": dict(sorted(difficulty_counts.items())),
        "relation_quality_counts": dict(sorted(relation_quality_counts.items())),
        "top_relation_counts": dict(relation_counts.most_common(30)),
        "top_question_type_counts": dict(question_type_counts.most_common(30)),
        "answer_type_counts": dict(answer_type_counts.most_common(30)),
        "source_difficulty_counts": {
            f"{source}:{difficulty}": count
            for (source, difficulty), count in sorted(source_difficulty_counts.items())
        },
        "rejected_reason_counts": dict(rejected_reasons.most_common()) if rejected_reasons else {},
    }


def write_review_csv(path: Path, rows: list[dict[str, Any]], limit: int, seed: int) -> None:
    sample = list(rows)
    random.Random(seed).shuffle(sample)
    sample = sample[:limit]
    fields = [
        "id",
        "source",
        "difficulty",
        "relation_quality",
        "relation_specificity_score",
        "target_relation",
        "question_type",
        "answer_type",
        "target_answer",
        "target_question",
        "masked_subgraph",
        "masked_evidence",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in sample:
            writer.writerow(
                {
                    "id": row.get("id", ""),
                    "source": row_source(row),
                    "difficulty": row_difficulty(row),
                    "relation_quality": row_relation_quality(row),
                    "relation_specificity_score": row_specificity(row),
                    "target_relation": row_relation(row),
                    "question_type": row_value(row, "question_type", default=""),
                    "answer_type": row_value(row, "answer_type", default=""),
                    "target_answer": row_answer(row),
                    "target_question": row.get("target_question", ""),
                    "masked_subgraph": " | ".join(str(item) for item in row.get("masked_subgraph", []) or []),
                    "masked_evidence": " | ".join(str(item) for item in row.get("masked_evidence", []) or []),
                }
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a cleaner balanced v2 question-generation SFT dataset.")
    parser.add_argument("--input", default="", help="Input question_sft_training.jsonl. Defaults to known 15K output paths.")
    parser.add_argument("--output-dir", default="data/question_sft_clean_v2_5k")
    parser.add_argument("--total", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-specificity", type=float, default=0.45)
    parser.add_argument("--max-relation-share", type=float, default=0.15)
    parser.add_argument("--relation-cap-relax-step", type=float, default=0.025)
    parser.add_argument("--allow-generic-fallback", action="store_true")
    parser.add_argument("--review-sample-size", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input) if args.input else find_default_input()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_jsonl(input_path)
    rejected: list[dict[str, Any]] = []
    rejected_reasons: Counter[str] = Counter()
    candidates: list[dict[str, Any]] = []
    for row in rows:
        reasons = question_reject_reasons(
            row,
            min_specificity=args.min_specificity,
            allow_generic_fallback=args.allow_generic_fallback,
        )
        if reasons:
            rejected_row = {
                "id": row.get("id", ""),
                "line_number": row.get("_line_number"),
                "source": row_source(row),
                "difficulty": row_difficulty(row),
                "relation_quality": row_relation_quality(row),
                "target_relation": row_relation(row),
                "target_question": row.get("target_question", ""),
                "reasons": reasons,
            }
            rejected.append(rejected_row)
            rejected_reasons.update(reasons)
        else:
            candidates.append(row)

    selected, selection_info = select_balanced(
        candidates,
        total=args.total,
        seed=args.seed,
        max_relation_share=args.max_relation_share,
        relation_cap_relax_step=args.relation_cap_relax_step,
    )

    sft_path = output_dir / "question_sft_training.jsonl"
    rejected_path = output_dir / "rejected_question_sft.jsonl"
    summary_path = output_dir / "summary.json"
    review_path = output_dir / "review_sample.csv"

    write_jsonl(sft_path, selected)
    with rejected_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rejected:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_review_csv(review_path, selected, limit=args.review_sample_size, seed=args.seed)

    summary = {
        "input_path": str(input_path),
        "output_dir": str(output_dir),
        "requested_total": args.total,
        "input_summary": summarize(rows),
        "candidate_summary": summarize(candidates, rejected_reasons),
        "selected_summary": summarize(selected),
        **selection_info,
        "filters": {
            "allowed_relation_qualities": sorted(STRONG_RELATION_QUALITIES),
            "allow_generic_fallback": bool(args.allow_generic_fallback),
            "min_specificity": args.min_specificity,
            "max_relation_share_initial": args.max_relation_share,
            "weak_relations": sorted(WEAK_RELATIONS),
        },
        "outputs": {
            "sft_jsonl": str(sft_path),
            "rejected_jsonl": str(rejected_path),
            "review_csv": str(review_path),
            "summary_json": str(summary_path),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary["selected_summary"], indent=2, ensure_ascii=False))
    print("Selection attempts:")
    print(json.dumps(selection_info["selection_attempts"], indent=2, ensure_ascii=False))
    print(f"Saved: {sft_path}")
    print(f"Saved: {summary_path}")
    print(f"Saved: {review_path}")


if __name__ == "__main__":
    main()
