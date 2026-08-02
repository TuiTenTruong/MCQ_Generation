from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from typing import Any, Iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build graph-grounded QuestionPlan candidates from raw graph JSONL."
    )
    parser.add_argument("--raw-graphs", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--difficulties",
        default="EASY,HARD",
        help="Comma-separated structural plan levels (EASY, MEDIUM, HARD).",
    )
    parser.add_argument("--max-plans-per-context", type=int, default=10)
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            yield row


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")
            count += 1
    return count


def graph_from_payload(payload: dict[str, Any], raw_row: dict[str, Any] | None = None):
    """Rehydrate the serialized graph without changing edge provenance."""
    from trainmcq_pipeline.runtime import nx

    raw_row = raw_row or {}
    graph = nx.MultiDiGraph()
    for node in payload.get("nodes", []) or []:
        node = dict(node)
        node_id = str(node.pop("id", "") or "").strip()
        if not node_id:
            continue
        node.setdefault("name", node_id)
        node.setdefault("type", "CONCEPT")
        node.setdefault("aliases", [node["name"]])
        node.setdefault("graph_level", "entity")
        graph.add_node(node_id, **node)

    literal_edges = []
    for index, serialized_edge in enumerate(payload.get("edges", []) or []):
        edge = dict(serialized_edge)
        source = str(edge.pop("source", "") or "").strip()
        target = str(edge.pop("target", "") or "").strip()
        key = str(edge.pop("key", "") or edge.get("predicate", "") or f"edge_{index}")
        if edge.get("edge_role") == "literal" or not target:
            literal_edges.append({"source": source, "target": target, "key": key, **edge})
            continue
        if not source:
            continue
        if source not in graph:
            graph.add_node(
                source,
                name=edge.get("subject", source),
                type=edge.get("subject_type", "CONCEPT"),
                aliases=[edge.get("subject", source)],
                graph_level="entity",
            )
        if target not in graph:
            graph.add_node(
                target,
                name=edge.get("object", target),
                type=edge.get("object_type", "CONCEPT"),
                aliases=[edge.get("object", target)],
                graph_level="entity",
            )
        graph.add_edge(source, target, key=key, **edge)

    graph.graph["literal_edges"] = literal_edges
    graph.graph["context_id"] = str(raw_row.get("context_id", "") or "")
    graph.graph["dataset_source"] = str(raw_row.get("source", "") or "")
    graph.graph["require_multidocument_hard"] = (
        graph.graph["dataset_source"].casefold() == "hotpotqa"
    )
    return graph


def _difficulty_values(value: str) -> list[str]:
    allowed = {"EASY", "MEDIUM", "HARD"}
    output = []
    for item in str(value or "").split(","):
        difficulty = item.strip().upper()
        if not difficulty:
            continue
        if difficulty not in allowed:
            raise ValueError(f"Unsupported difficulty: {difficulty}")
        if difficulty not in output:
            output.append(difficulty)
    if not output:
        raise ValueError("--difficulties must select at least one level")
    return output


def _normalized_plan(
    plan: dict[str, Any],
    *,
    raw_row: dict[str, Any],
    difficulty: str,
    index: int,
) -> dict[str, Any]:
    import re

    from trainmcq_pipeline.provenance import normalize_space, provenance_fields

    plan = dict(plan)
    provenance = provenance_fields(plan)
    edge_ids = list(dict.fromkeys(plan.get("supporting_edge_ids", []) or []))
    evidence = list(dict.fromkeys(
        normalize_space(value)
        for value in plan.get("supporting_evidence_sentences", []) or []
        if normalize_space(value)
    ))
    answer = normalize_space(plan.get("locked_answer", plan.get("object", "")))
    answer_type = normalize_space(
        plan.get("locked_answer_type", plan.get("object_type", "CONCEPT"))
    ).upper() or "CONCEPT"
    anchor = normalize_space(plan.get("locked_anchor", plan.get("subject", "")))
    anchor = normalize_space(re.sub(r"\(\s*\)", "", anchor))
    reasoning_path = []
    for path in plan.get("supporting_path", []) or []:
        if not isinstance(path, (list, tuple)) or len(path) < 3:
            continue
        reasoning_path.append([
            normalize_space(re.sub(r"\(\s*\)", "", str(path[0] or ""))),
            normalize_space(path[1]),
            normalize_space(re.sub(r"\(\s*\)", "", str(path[2] or ""))),
        ])
    context_id = normalize_space(raw_row.get("context_id", ""))
    plan_id = normalize_space(plan.get("id", plan.get("claim_id", "")))
    if not plan_id:
        plan_id = f"plan__{context_id}__{difficulty.casefold()}__{index}"
    return {
        **plan,
        **provenance,
        "plan_id": plan_id,
        "context_id": context_id,
        "dataset_source": normalize_space(raw_row.get("source", "")),
        "context_title": normalize_space(raw_row.get("title", "")),
        "difficulty_target": difficulty,
        "query_relation": normalize_space(plan.get("predicate", "")),
        "answer_node_id": normalize_space(
            plan.get("locked_answer_node_id", plan.get("target", ""))
        ),
        "answer_text": answer,
        "answer_type": answer_type,
        "anchor_node_id": normalize_space(
            plan.get("locked_anchor_node_id", plan.get("source", ""))
        ),
        "anchor_text": anchor,
        "subject": anchor,
        "locked_anchor": anchor,
        "reasoning_edge_ids": edge_ids,
        "reasoning_path": reasoning_path,
        "supporting_path": reasoning_path,
        "evidence_sentences": evidence,
        "difficulty_proof": {
            "fact_count": len(edge_ids),
            "evidence_sentence_count": len(evidence),
            "document_count": len(provenance.get("document_ids", []) or []),
            "requires_multidocument": bool(
                difficulty == "HARD"
                and normalize_space(raw_row.get("source", "")).casefold() == "hotpotqa"
            ),
            "policy": (
                "verified_two_hop_chain"
                if difficulty == "HARD"
                else "verified_direct_fact"
            ),
        },
        "distractor_policy": (
            "same_type_near_miss_one_hop"
            if difficulty == "HARD"
            else "same_type_graph_neighbor"
        ),
        "generator_contract": "question_plus_domain_only_v1",
    }


def _plan_contract_reason(plan: dict[str, Any]) -> str:
    difficulty = str(plan.get("difficulty_target", "") or "").upper()
    if not plan.get("answer_node_id") or not plan.get("answer_text"):
        return "answer_lock_incomplete"
    if not plan.get("anchor_node_id") or not plan.get("anchor_text"):
        return "anchor_lock_incomplete"
    if not plan.get("query_relation"):
        return "query_relation_missing"
    if not plan.get("reasoning_edge_ids") or not plan.get("reasoning_path"):
        return "reasoning_proof_missing"
    if not plan.get("evidence_sentences"):
        return "evidence_missing"
    if not plan.get("evidence_ids") or not plan.get("document_ids"):
        return "provenance_incomplete"
    if not _specific_plan_anchor(
        plan.get("anchor_text", ""),
        plan.get("subject_type", ""),
    ):
        return "anchor_not_specific"
    answer_key = " ".join(str(plan.get("answer_text", "") or "").casefold().split())
    if re.match(
        r"^(?:the\s+)?(?:most|least|fewest|many|several|some|various|multiple)\b",
        answer_key,
    ):
        return "answer_not_specific"
    answer_type = str(plan.get("answer_type", "") or "").upper()
    answer_text = " ".join(str(plan.get("answer_text", "") or "").split())
    if answer_type == "PERSON" and re.match(r"^(?:the|a|an)\s+", answer_text, flags=re.IGNORECASE):
        return "answer_not_specific"
    if answer_type in {"ORG", "ORGANIZATION", "LOCATION", "WORK_OF_ART"}:
        named_content = re.sub(r"^(?:the|a|an)\s+", "", answer_text, flags=re.IGNORECASE)
        if (
            re.match(r"^(?:the|a|an)\s+", answer_text, flags=re.IGNORECASE)
            and not re.search(r"\b[A-Z][\w'’.-]*\b", named_content)
        ):
            return "answer_not_specific"
    proof = plan.get("difficulty_proof", {}) or {}
    if difficulty == "EASY" and int(proof.get("fact_count", 0)) != 1:
        return "easy_requires_one_fact"
    if difficulty == "MEDIUM" and not 1 <= int(proof.get("fact_count", 0)) <= 2:
        return "medium_requires_one_or_two_facts"
    if difficulty == "HARD":
        if int(proof.get("fact_count", 0)) < 2:
            return "hard_requires_two_facts"
        if int(proof.get("evidence_sentence_count", 0)) < 2:
            return "hard_requires_two_evidence_sentences"
        if proof.get("requires_multidocument") and int(proof.get("document_count", 0)) < 2:
            return "hard_hotpot_requires_two_documents"
        if not _specific_hard_endpoint(plan.get("anchor_text", ""), plan.get("subject_type", "")):
            return "hard_anchor_not_specific"
        if not _specific_hard_endpoint(plan.get("answer_text", ""), plan.get("answer_type", "")):
            return "hard_answer_not_specific"
        paths = list(plan.get("reasoning_path", []) or [])
        intermediates = [
            path[2]
            for path in paths[:-1]
            if isinstance(path, (list, tuple)) and len(path) >= 3
        ]
        if not intermediates or any(
            not _specific_hard_endpoint(value, "CONCEPT")
            for value in intermediates
        ):
            return "hard_intermediate_not_specific"
    return ""


def _specific_plan_anchor(text: Any, anchor_type: Any = "") -> bool:
    text = " ".join(str(text or "").split()).strip(" .,:;!?\"'")
    key = text.casefold()
    if not text:
        return False
    first = key.split()[0] if key.split() else ""
    if first in {
        "he", "her", "him", "his", "it", "its", "others", "she", "someone",
        "something", "that", "their", "them", "these", "they", "this", "those",
    }:
        return False
    if re.match(r"^(?:the|a|an)\s+(?:only|same|former|latter)\b", key):
        return False

    words = re.findall(r"[^\W_]+(?:[-'’][^\W_]+)*", text, flags=re.UNICODE)
    content = [
        word for word in words
        if word.casefold() not in {"a", "an", "and", "at", "for", "in", "of", "on", "the", "to"}
    ]
    if not content:
        return False
    proper = [
        word for word in content
        if len(word) >= 2 and (
            word.isupper()
            or (word[:1].isupper() and any(char.islower() for char in word[1:]))
        )
    ]
    if re.match(r"^(?:a|an|the)\s+", key) and len(content) < 4 and not proper:
        return False
    if all(word == word.casefold() for word in content) and len(content) < 4:
        return False
    if not proper and "," in text:
        return False
    if first in {"current", "present", "subsequent", "previous", "following", "resulting"} and len(content) < 4:
        return False
    if re.match(r"^(?:the\s+)?(?:current|variable|value)\s+[A-Za-z]$", text, flags=re.IGNORECASE):
        return False
    return True


def _specific_hard_endpoint(text: Any, endpoint_type: Any) -> bool:
    import re

    text = " ".join(str(text or "").split()).strip(" .,:;!?\"'")
    endpoint_type = str(endpoint_type or "").strip().upper()
    if not text:
        return False
    if endpoint_type in {
        "DATE", "DATE_TIME", "TIME", "NUMBER", "PERCENT", "MONEY", "DURATION",
    }:
        return True
    words = re.findall(r"[^\W_]+(?:[-'\u2019][^\W_]+)*", text, flags=re.UNICODE)
    content = [
        word for word in words
        if word.casefold() not in {"a", "an", "the", "of", "and", "or"}
    ]
    if not content:
        return False
    if any(any(char.isdigit() for char in word) for word in content):
        return True
    if any(word.isupper() and len(word) >= 2 for word in content):
        return True
    proper_count = sum(
        bool(word[:1].isupper() and any(char.islower() for char in word[1:]))
        for word in content
    )
    return proper_count >= 1 and not text.casefold().startswith(("a ", "an ", "the "))


def _relation_id(value: Any) -> str:
    return "_".join(str(value or "").strip().casefold().split())


def _reachable_answer_nodes(graph, anchor_node_id: Any, relations: Iterable[Any]) -> set[str]:
    """Resolve a planned relation sequence over every supported graph edge."""

    current = {str(anchor_node_id or "").strip()}
    if not next(iter(current), ""):
        return set()
    for raw_relation in relations:
        relation = _relation_id(raw_relation)
        next_nodes = set()
        for node_id in current:
            if node_id not in graph:
                continue
            for _, target, key, edge in graph.out_edges(node_id, keys=True, data=True):
                if edge.get("edge_role", "fact_relation") != "fact_relation":
                    continue
                if edge.get("graph_support_eligible") is False:
                    continue
                if edge.get("negated") or edge.get("modal") or edge.get("attribution") or edge.get("attributed"):
                    continue
                edge_relation = _relation_id(
                    edge.get("canonical_relation", edge.get("predicate", key))
                )
                if edge_relation == relation:
                    next_nodes.add(str(target))
        current = next_nodes
        if not current:
            break
    return current


def _direct_evidence_ambiguity_reason(item: dict[str, Any]) -> str:
    """Detect coordinated answers that extraction represented as one edge."""

    from trainmcq_pipeline.graph_builder import cached_nlp, canonical_phrase

    relation = _relation_id(item.get("canonical_relation", item.get("predicate", "")))
    markers = {
        "created_by": r"\b(?:created|made|built)\s+by\s+",
        "developed_by": r"\bdeveloped\s+by\s+",
        "directed_by": r"\bdirected\s+by\s+",
        "features": r"\b(?:features?|stars?|starring)\s+",
        "founded_by": r"\b(?:founded|established)\s+by\s+",
        "has_part": r"\b(?:includes?|contains?|comprises?|consists\s+of)\s+",
        "led_by": r"\bled\s+by\s+",
        "operated_by": r"\b(?:operated|managed|maintained)\s+by\s+",
        "owned_by": r"\b(?:owned|acquired)\s+by\s+",
        "produced_by": r"\bproduced\s+by\s+",
        "published_by": r"\bpublished\s+by\s+",
        "recorded_by": r"\b(?:recorded|album)\s+by\s+",
        "written_by": r"\bwritten\s+by\s+",
    }
    marker = markers.get(relation)
    if not marker:
        return ""
    answer = " ".join(str(item.get("object", "") or "").split())
    evidence_values = item.get("supporting_evidence_sentences", []) or item.get("evidence_list", []) or [item.get("evidence", "")]
    if not isinstance(evidence_values, (list, tuple)):
        evidence_values = [evidence_values]
    for evidence in evidence_values:
        evidence = " ".join(str(evidence or "").split())
        for match in re.finditer(marker, evidence, flags=re.IGNORECASE):
            slot = evidence[match.end():]
            slot = re.split(
                r"\s+and\s+(?:written|produced|directed|developed|created|released)\s+by\b"
                r"|,\s*(?:who|which|where|when|while|during|recorded|released)\b",
                slot,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            if answer.casefold() not in slot.casefold():
                continue
            named_entities = {
                canonical_phrase(entity.text)
                for entity in cached_nlp(slot).ents
                if entity.label_ not in {
                    "CARDINAL", "DATE", "MONEY", "ORDINAL", "PERCENT", "QUANTITY", "TIME",
                }
                and canonical_phrase(entity.text)
            }
            proper_sequences = {
                canonical_phrase(value)
                for value in re.findall(
                    r"\b[A-Z][^\W\d_]+(?:[-\s]+[A-Z][^\W\d_]+){0,3}",
                    slot,
                    flags=re.UNICODE,
                )
                if canonical_phrase(value)
            }
            if len(named_entities | proper_sequences) >= 2:
                return "coordinated_answers_in_evidence"
            if relation in {"features", "has_part"} and (
                re.search(r",\s*(?:the\s+)?[A-Z]", slot)
                or re.search(r"\band\s+(?:the\s+)?[A-Z]", slot)
            ):
                return "coordinated_answers_in_evidence"
    return ""


def build_pool(
    rows: Iterable[dict[str, Any]],
    *,
    difficulties: list[str],
    max_plans_per_context: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    from trainmcq_pipeline.graph_builder import rank_edges
    from trainmcq_pipeline.item_planner import plan_graph_items
    from trainmcq_pipeline.mcq import diversify_ranked_edges, validate_edge_for_question

    accepted = []
    rejected = []
    seen_plan_signatures = set()
    contexts = 0
    for raw_row in rows:
        contexts += 1
        context_id = str(raw_row.get("context_id", "") or "")
        if raw_row.get("pipeline_error"):
            rejected.append({
                "context_id": context_id,
                "stage": "raw_graph",
                "reason": "pipeline_error",
            })
            continue
        graph = graph_from_payload(raw_row.get("graph", {}) or {}, raw_row)
        ranked_edges = diversify_ranked_edges(rank_edges(
            graph,
            context_text=raw_row.get("text", ""),
            focus_keyphrases=raw_row.get("focus_keyphrases", []) or [],
        ))
        for difficulty in difficulties:
            planning = plan_graph_items(
                graph,
                ranked_edges,
                requested_difficulty=difficulty,
            )
            for item in planning.rejected:
                rejected.append({
                    "context_id": context_id,
                    "source": raw_row.get("source", ""),
                    "difficulty": difficulty,
                    "stage": "item_planning",
                    **item,
                })
            accepted_for_context = 0
            for index, item in enumerate(planning.items):
                if accepted_for_context >= max(0, int(max_plans_per_context)):
                    break
                valid, reason = validate_edge_for_question(item)
                if not valid:
                    rejected.append({
                        "context_id": context_id,
                        "source": raw_row.get("source", ""),
                        "difficulty": difficulty,
                        "stage": "edge_validation",
                        "reason": reason or "edge_invalid",
                        "edge_ids": item.get("supporting_edge_ids", []),
                    })
                    continue
                ambiguity_reason = (
                    "" if difficulty == "HARD" else _direct_evidence_ambiguity_reason(item)
                )
                if ambiguity_reason:
                    rejected.append({
                        "context_id": context_id,
                        "source": raw_row.get("source", ""),
                        "difficulty": difficulty,
                        "stage": "answer_uniqueness",
                        "reason": ambiguity_reason,
                        "edge_ids": item.get("supporting_edge_ids", []),
                    })
                    continue
                relations = list(item.get("reasoning_relation_sequence", []) or [])
                if not relations:
                    relations = [item.get("canonical_relation", item.get("predicate", ""))]
                answer_nodes = _reachable_answer_nodes(
                    graph,
                    item.get("source", ""),
                    relations,
                )
                planned_answer_node = str(item.get("target", "") or "")
                if planned_answer_node not in answer_nodes:
                    rejected.append({
                        "context_id": context_id,
                        "source": raw_row.get("source", ""),
                        "difficulty": difficulty,
                        "stage": "answer_uniqueness",
                        "reason": "planned_answer_not_reachable",
                        "edge_ids": item.get("supporting_edge_ids", []),
                    })
                    continue
                if len(answer_nodes) != 1:
                    rejected.append({
                        "context_id": context_id,
                        "source": raw_row.get("source", ""),
                        "difficulty": difficulty,
                        "stage": "answer_uniqueness",
                        "reason": "query_answer_not_unique",
                        "candidate_answer_node_ids": sorted(answer_nodes),
                        "edge_ids": item.get("supporting_edge_ids", []),
                    })
                    continue
                plan = _normalized_plan(
                    item,
                    raw_row=raw_row,
                    difficulty=difficulty,
                    index=index,
                )
                anchor_node = graph.nodes.get(plan.get("anchor_node_id"), {})
                answer_node = graph.nodes.get(plan.get("answer_node_id"), {})
                plan["locked_anchor_aliases"] = list(dict.fromkeys(
                    str(value) for value in anchor_node.get("aliases", []) or [] if str(value).strip()
                ))
                plan["locked_answer_aliases"] = list(dict.fromkeys(
                    str(value) for value in answer_node.get("aliases", []) or [] if str(value).strip()
                ))
                contract_reason = _plan_contract_reason(plan)
                if contract_reason:
                    rejected.append({
                        "context_id": context_id,
                        "source": raw_row.get("source", ""),
                        "difficulty": difficulty,
                        "stage": "plan_contract",
                        "reason": contract_reason,
                        "edge_ids": plan.get("reasoning_edge_ids", []),
                    })
                    continue
                plan["unique_answer_candidate_count"] = len(answer_nodes)
                plan["unique_answer_proven"] = len(answer_nodes) == 1
                signature = (
                    str(plan.get("context_id", "") or "").casefold(),
                    str(plan.get("difficulty_target", "") or "").casefold(),
                    str(plan.get("anchor_text", "") or "").casefold(),
                    str(plan.get("query_relation", "") or "").casefold(),
                    str(plan.get("answer_text", "") or "").casefold(),
                )
                if signature in seen_plan_signatures:
                    rejected.append({
                        "context_id": context_id,
                        "source": raw_row.get("source", ""),
                        "difficulty": difficulty,
                        "stage": "plan_deduplication",
                        "reason": "duplicate_plan_semantics",
                        "edge_ids": plan.get("reasoning_edge_ids", []),
                    })
                    continue
                seen_plan_signatures.add(signature)
                accepted.append(plan)
                accepted_for_context += 1

    accepted_by_source = Counter(plan.get("dataset_source", "unknown") for plan in accepted)
    accepted_by_difficulty = Counter(plan.get("difficulty_target", "unknown") for plan in accepted)
    accepted_by_source_difficulty = Counter(
        f"{plan.get('dataset_source', 'unknown')}:{plan.get('difficulty_target', 'unknown')}"
        for plan in accepted
    )
    accepted_by_relation = Counter(plan.get("query_relation", "unknown") for plan in accepted)
    rejected_by_reason = Counter(item.get("reason", "unknown") for item in rejected)
    metrics = {
        "contexts": contexts,
        "accepted_plan_count": len(accepted),
        "rejected_plan_count": len(rejected),
        "accepted_by_source": dict(sorted(accepted_by_source.items())),
        "accepted_by_difficulty": dict(sorted(accepted_by_difficulty.items())),
        "accepted_by_source_difficulty": dict(sorted(accepted_by_source_difficulty.items())),
        "accepted_by_relation": dict(accepted_by_relation.most_common()),
        "rejected_by_reason": dict(rejected_by_reason.most_common()),
        "difficulty_policy": "structural_plan_v1",
        "generator_contract": "question_plus_domain_only_v1",
        "options_in_question_generator_target": False,
    }
    return accepted, rejected, metrics


def main() -> int:
    args = parse_args()
    difficulties = _difficulty_values(args.difficulties)
    accepted, rejected, metrics = build_pool(
        read_jsonl(args.raw_graphs),
        difficulties=difficulties,
        max_plans_per_context=args.max_plans_per_context,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plan_path = args.output_dir / "question_plan_pool.jsonl"
    rejected_path = args.output_dir / "question_plan_rejected.jsonl"
    metrics_path = args.output_dir / "question_plan_metrics.json"
    write_jsonl(plan_path, accepted)
    write_jsonl(rejected_path, rejected)
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "plan_path": str(plan_path),
        "rejected_path": str(rejected_path),
        "metrics_path": str(metrics_path),
        **metrics,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
