from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import json
from pathlib import Path
from typing import Any, Iterable


DEFAULT_LOCAL_MODEL = Path("models/Qwen2.5-3B-Instruct")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate and strictly validate question stems from a graph-first "
            "QuestionPlan pool. This stage never generates options."
        )
    )
    parser.add_argument("--plans", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--difficulty-quota",
        default="",
        help="Comma-separated quotas such as HARD=all,EASY=20. Empty means all plans.",
    )
    parser.add_argument(
        "--max-per-relation",
        type=int,
        default=0,
        help="Optional cap per difficulty/relation during batch selection; 0 disables it.",
    )
    parser.add_argument("--max-candidates", type=int, default=4)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--model-id",
        default=(str(DEFAULT_LOCAL_MODEL) if DEFAULT_LOCAL_MODEL.exists() else "Qwen/Qwen2.5-3B-Instruct"),
        help="Local Hugging Face model directory or model id.",
    )
    parser.add_argument("--adapter-path", type=Path)
    parser.add_argument(
        "--runtime-profile",
        choices=("cuda_4bit", "cuda_bf16", "cuda_fp16", "cpu"),
        default="cuda_4bit",
    )
    parser.add_argument("--allow-model-downloads", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")
            count += 1
    return count


def parse_difficulty_quota(value: str) -> dict[str, int | None]:
    output: dict[str, int | None] = {}
    for raw_item in str(value or "").split(","):
        item = raw_item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid difficulty quota: {item}")
        raw_difficulty, raw_count = item.split("=", 1)
        difficulty = raw_difficulty.strip().upper()
        if difficulty not in {"EASY", "MEDIUM", "HARD"}:
            raise ValueError(f"Unsupported difficulty: {difficulty}")
        count_text = raw_count.strip().casefold()
        if count_text in {"all", "*"}:
            count = None
        else:
            count = int(count_text)
            if count < 0:
                raise ValueError("Difficulty quotas cannot be negative")
        output[difficulty] = count
    return output


def select_balanced_plans(
    plans: Iterable[dict[str, Any]],
    quotas: dict[str, int | None],
    *,
    max_per_relation: int = 0,
) -> list[dict[str, Any]]:
    plans = list(plans)
    if not quotas:
        difficulty_order = list(dict.fromkeys(
            str(plan.get("difficulty_target", "EASY") or "EASY").upper()
            for plan in plans
        ))
        quotas = {difficulty: None for difficulty in difficulty_order}

    selected = []
    for difficulty, requested_count in quotas.items():
        buckets: dict[str, deque[dict[str, Any]]] = defaultdict(deque)
        for plan in plans:
            observed = str(plan.get("difficulty_target", "EASY") or "EASY").upper()
            if observed != difficulty:
                continue
            relation = str(plan.get("query_relation", "unknown") or "unknown")
            buckets[relation].append(plan)

        available = sum(len(bucket) for bucket in buckets.values())
        target = available if requested_count is None else min(requested_count, available)
        relation_counts = Counter()
        relation_order = sorted(buckets, key=lambda key: (-len(buckets[key]), key))
        while len([row for row in selected if row.get("difficulty_target") == difficulty]) < target:
            progressed = False
            for relation in relation_order:
                if not buckets[relation]:
                    continue
                if max_per_relation > 0 and relation_counts[relation] >= max_per_relation:
                    continue
                selected.append(buckets[relation].popleft())
                relation_counts[relation] += 1
                progressed = True
                if len([row for row in selected if row.get("difficulty_target") == difficulty]) >= target:
                    break
            if not progressed:
                break
    return selected


def prepare_plan_edge(plan: dict[str, Any]) -> dict[str, Any]:
    """Adapt a serialized QuestionPlan candidate to the shared generator API."""

    from trainmcq_pipeline.preprocess import normalize_space

    edge = dict(plan)
    answer = normalize_space(plan.get("answer_text", plan.get("locked_answer", "")))
    anchor = normalize_space(plan.get("anchor_text", plan.get("locked_anchor", "")))
    difficulty = normalize_space(
        plan.get("difficulty_target", plan.get("requested_difficulty", "EASY"))
    ).upper() or "EASY"
    paths = list(plan.get("reasoning_path", plan.get("supporting_path", [])) or [])
    evidence_sentences = list(
        plan.get("evidence_sentences", plan.get("supporting_evidence_sentences", [])) or []
    )
    reasoning_relations = [
        normalize_space(path[1])
        for path in paths
        if isinstance(path, (list, tuple)) and len(path) >= 3 and normalize_space(path[1])
    ]
    edge.update({
        "subject": anchor,
        "subject_type": normalize_space(plan.get("subject_type", "CONCEPT")) or "CONCEPT",
        "object": answer,
        "object_type": normalize_space(plan.get("answer_type", "CONCEPT")) or "CONCEPT",
        "source": normalize_space(plan.get("anchor_node_id", plan.get("source", ""))),
        "target": normalize_space(plan.get("answer_node_id", plan.get("target", ""))),
        "predicate": normalize_space(plan.get("query_relation", plan.get("predicate", ""))),
        "locked_answer": answer,
        "locked_answer_type": normalize_space(plan.get("answer_type", "CONCEPT")) or "CONCEPT",
        "locked_answer_node_id": normalize_space(plan.get("answer_node_id", "")),
        "locked_answer_aliases": list(plan.get("locked_answer_aliases", []) or []),
        "locked_anchor": anchor,
        "locked_anchor_node_id": normalize_space(plan.get("anchor_node_id", "")),
        "requested_difficulty": difficulty,
        "planning_strategy": (
            "verified_two_hop_chain" if difficulty == "HARD" else "verified_direct_fact"
        ),
        "reasoning_relation_sequence": reasoning_relations,
        "supporting_path": paths,
        "supporting_edge_ids": list(
            plan.get("reasoning_edge_ids", plan.get("supporting_edge_ids", [])) or []
        ),
        "supporting_evidence_sentences": evidence_sentences,
        "evidence_list": evidence_sentences,
        "evidence": normalize_space(" ".join(str(value) for value in evidence_sentences)),
        "score": float(plan.get("score", plan.get("edge_quality", 0.0)) or 0.0),
        "dataset_source": normalize_space(plan.get("dataset_source", "")),
    })
    return edge


def _candidate_audit(candidate: dict[str, Any], validation: dict[str, Any]) -> dict[str, Any]:
    return {
        "question": candidate.get("question", ""),
        "domain": candidate.get("domain", ""),
        "question_source": candidate.get("question_source", ""),
        "generator_validation_passed": bool(candidate.get("validation_passed")),
        "generator_validation_reason": candidate.get("validation_reason", ""),
        "generation_error": candidate.get("generation_error", ""),
        "generation_raw_output": candidate.get("generation_raw_output", ""),
        "stem_validation": validation,
    }


def generate_stems(
    plans: Iterable[dict[str, Any]],
    *,
    max_candidates: int,
    max_attempts: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from trainmcq_pipeline.question_generator import generate_question_candidates
    from trainmcq_pipeline.question_stem import validate_question_stem

    accepted = []
    rejected = []
    for plan in plans:
        plan_id = str(plan.get("plan_id", plan.get("id", "")) or "")
        edge = prepare_plan_edge(plan)
        try:
            candidates = generate_question_candidates(
                edge,
                max_candidates=max(1, int(max_candidates)),
                max_attempts=max(1, int(max_attempts)),
                candidate_validator=lambda candidate: validate_question_stem(candidate, edge),
                include_generation_errors=True,
            )
        except Exception as error:
            rejected.append({
                "plan_id": plan_id,
                "context_id": plan.get("context_id", ""),
                "difficulty_target": plan.get("difficulty_target", ""),
                "query_relation": plan.get("query_relation", ""),
                "stage": "question_generation",
                "reasons": [f"generator_error:{type(error).__name__}:{error}"],
                "candidates": [],
            })
            continue

        audited = []
        valid_candidates = []
        for candidate in candidates:
            if candidate.get("generation_error"):
                validation = {
                    "valid": False,
                    "reasons": ["generation_error:" + str(candidate["generation_error"])],
                    "checks": {},
                }
            else:
                validation = validate_question_stem(candidate, edge)
            audited.append(_candidate_audit(candidate, validation))
            if validation["valid"]:
                valid_candidates.append((candidate, validation))

        if not valid_candidates:
            reasons = list(dict.fromkeys(
                reason
                for item in audited
                for reason in item.get("stem_validation", {}).get("reasons", [])
            ))
            rejected.append({
                "plan_id": plan_id,
                "context_id": plan.get("context_id", ""),
                "difficulty_target": plan.get("difficulty_target", ""),
                "query_relation": plan.get("query_relation", ""),
                "stage": "stem_validation",
                "reasons": reasons or ["no_question_candidate"],
                "candidates": audited,
            })
            continue

        candidate, validation = sorted(
            valid_candidates,
            key=lambda item: (
                item[0].get("question_source") != "qwen",
                len(str(item[0].get("question", ""))),
            ),
        )[0]
        accepted.append({
            **plan,
            "question": candidate.get("question", ""),
            "domain": candidate.get("domain", ""),
            "model_output": {
                "question": candidate.get("question", ""),
                "domain": candidate.get("domain", ""),
            },
            "question_source": candidate.get("question_source", ""),
            "stem_validation": validation,
            "stem_contract": "question_plus_domain_only_v1",
            "options_generated": False,
        })
    return accepted, rejected


def build_metrics(
    selected: list[dict[str, Any]],
    accepted: list[dict[str, Any]],
    rejected: list[dict[str, Any]],
    *,
    model_manifest: dict[str, Any],
) -> dict[str, Any]:
    rejected_reasons = Counter(
        reason
        for row in rejected
        for reason in row.get("reasons", []) or ["unknown"]
    )
    return {
        "selected_plan_count": len(selected),
        "accepted_stem_count": len(accepted),
        "rejected_stem_count": len(rejected),
        "stem_acceptance_rate": len(accepted) / len(selected) if selected else 0.0,
        "selected_by_difficulty": dict(Counter(
            row.get("difficulty_target", "unknown") for row in selected
        )),
        "accepted_by_difficulty": dict(Counter(
            row.get("difficulty_target", "unknown") for row in accepted
        )),
        "accepted_by_relation": dict(Counter(
            row.get("query_relation", "unknown") for row in accepted
        ).most_common()),
        "accepted_by_question_source": dict(Counter(
            row.get("question_source", "unknown") for row in accepted
        )),
        "rejected_by_reason": dict(rejected_reasons.most_common()),
        "generator_contract": "question_plus_domain_only_v1",
        "options_generated": False,
        "model": model_manifest,
    }


def main() -> int:
    args = parse_args()
    quotas = parse_difficulty_quota(args.difficulty_quota)
    plans = read_jsonl(args.plans)
    selected = select_balanced_plans(
        plans,
        quotas,
        max_per_relation=max(0, int(args.max_per_relation)),
    )

    from trainmcq_pipeline.qwen import configure_qwen, qwen_manifest

    model_id = str(args.model_id)
    model_path = Path(model_id)
    if model_path.exists():
        model_id = str(model_path.resolve())
    adapter_path = str(args.adapter_path.resolve()) if args.adapter_path else None
    configure_qwen(
        model_id=model_id,
        adapter_path=adapter_path,
        runtime_profile=args.runtime_profile,
        allow_model_downloads=args.allow_model_downloads,
        max_new_tokens=args.max_new_tokens,
    )
    accepted, rejected = generate_stems(
        selected,
        max_candidates=args.max_candidates,
        max_attempts=args.max_attempts,
    )
    metrics = build_metrics(
        selected,
        accepted,
        rejected,
        model_manifest=qwen_manifest(),
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    accepted_path = args.output_dir / "question_stems_accepted.jsonl"
    rejected_path = args.output_dir / "question_stems_rejected.jsonl"
    selected_path = args.output_dir / "question_stems_selected_plans.jsonl"
    metrics_path = args.output_dir / "question_stem_metrics.json"
    write_jsonl(selected_path, selected)
    write_jsonl(accepted_path, accepted)
    write_jsonl(rejected_path, rejected)
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "selected_path": str(selected_path),
        "accepted_path": str(accepted_path),
        "rejected_path": str(rejected_path),
        "metrics_path": str(metrics_path),
        **metrics,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
