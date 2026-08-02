from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable


DEFAULT_LOCAL_MODEL = Path("models/Qwen2.5-3B-Instruct")
TYPE_ALIASES = {
    "GPE": "LOCATION",
    "LOC": "LOCATION",
    "FAC": "FACILITY",
    "ORG": "ORGANIZATION",
    "DATE": "DATE_TIME",
    "TIME": "DATE_TIME",
    "CARDINAL": "NUMBER",
    "QUANTITY": "NUMBER",
    "PERCENT": "NUMBER",
    "ORDINAL": "NUMBER",
}
PUBLICATION_TYPES = {"PUBLICATION", "NEWSPAPER", "MAGAZINE", "JOURNAL", "YEARBOOK"}
GENERIC_CATALOG_NAMES = {
    "concept", "entity", "event", "group", "location", "organization", "organisation",
    "other", "person", "place", "something", "thing", "unknown", "work",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate distractors and assemble four-option MCQs only from question "
            "stems that already passed the stem contract."
        )
    )
    parser.add_argument("--stems", type=Path, required=True)
    parser.add_argument("--raw-graphs", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-items", type=int, default=0, help="0 means all accepted stems.")
    parser.add_argument("--catalog-limit", type=int, default=160)
    parser.add_argument("--qwen-retries", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument(
        "--model-id",
        default=(
            str(DEFAULT_LOCAL_MODEL)
            if DEFAULT_LOCAL_MODEL.exists()
            else "Qwen/Qwen2.5-3B-Instruct"
        ),
    )
    parser.add_argument("--adapter-path", type=Path)
    parser.add_argument(
        "--runtime-profile",
        choices=("cuda_4bit", "cuda_bf16", "cuda_fp16", "cpu"),
        default="cuda_4bit",
    )
    parser.add_argument("--allow-model-downloads", action="store_true")
    parser.add_argument("--allow-wikidata", action="store_true")
    parser.add_argument(
        "--allow-cross-encoder",
        action="store_true",
        help="Enable the optional CrossEncoder reranker; it may require a cached model.",
    )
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


def _space(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _type_key(value: Any) -> str:
    value = _space(value).upper().replace(" ", "_") or "CONCEPT"
    return TYPE_ALIASES.get(value, value)


def _name_key(value: Any) -> str:
    return _space(value).casefold().strip(" .,:;!?\"'")


def _catalog_name_is_usable(name: str, node_type: str = "", graph_level: str = "") -> bool:
    key = _name_key(name)
    node_type = _type_key(node_type)
    if _space(graph_level).casefold() in {"topic", "relation"}:
        return False
    if not key or key in GENERIC_CATALOG_NAMES:
        return False
    if not (2 <= len(name) <= 120) or len(name.split()) > 12:
        return False
    if re.fullmatch(r"[-+.,;:!?()\[\]{}\d\s]+", name):
        return False
    if re.search(r"\b(?:unknown|n/?a|null|none)\b", key):
        return False
    if node_type == "PERSON":
        words = name.split()
        if not (2 <= len(words) <= 5):
            return False
        if re.search(
            r"\b(?:airport|avenue|books?|bridge|city|college|company|corporation|"
            r"county|film|highway|hospital|hotel|institute|lake|mount|museum|road|"
            r"school|sea|street|university)\b",
            key,
        ):
            return False
    return True


def build_corpus_node_catalog(raw_rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate reusable graph nodes while retaining their source contexts."""

    catalog: dict[tuple[str, str], dict[str, Any]] = {}
    for raw_row in raw_rows:
        context_id = _space(raw_row.get("context_id", ""))
        dataset_source = _space(raw_row.get("source", ""))
        graph_payload = raw_row.get("graph", {}) or {}
        catalog_key_by_node_id = {}
        for node in graph_payload.get("nodes", []) or []:
            if str(node.get("node_kind", "")).casefold() == "relation":
                continue
            if str(node.get("schema_role", "")).casefold() in {"levi_relation", "relation"}:
                continue
            name = _space(node.get("name", node.get("canonical_name", "")))
            node_type = _type_key(node.get("type", "CONCEPT"))
            graph_level = _space(node.get("graph_level", ""))
            if not _catalog_name_is_usable(name, node_type, graph_level):
                continue
            key = (node_type, _name_key(name))
            node_id = _space(node.get("id", ""))
            if node_id:
                catalog_key_by_node_id[node_id] = key
            aliases = [
                _space(value)
                for value in node.get("aliases", []) or []
                if _catalog_name_is_usable(_space(value), node_type, graph_level)
            ]
            record = catalog.setdefault(key, {
                "name": name,
                "type": node_type,
                "aliases": [],
                "source_context_ids": [],
                "dataset_sources": [],
                "contexts": [],
                "relations_as_object": [],
                "relations_as_subject": [],
                "object_relation_subjects": {},
                "score": float(node.get("final_score", node.get("score", 0.0)) or 0.0),
            })
            record["aliases"] = list(dict.fromkeys(record["aliases"] + [name] + aliases))
            if context_id and context_id not in record["source_context_ids"]:
                record["source_context_ids"].append(context_id)
            if dataset_source and dataset_source not in record["dataset_sources"]:
                record["dataset_sources"].append(dataset_source)
            for context in node.get("contexts", []) or []:
                context = _space(context)
                if context and context not in record["contexts"] and len(record["contexts"]) < 8:
                    record["contexts"].append(context)
            record["score"] = max(
                float(record.get("score", 0.0) or 0.0),
                float(node.get("final_score", node.get("score", 0.0)) or 0.0),
            )
        for edge in graph_payload.get("edges", []) or []:
            if edge.get("edge_role", "fact_relation") != "fact_relation":
                continue
            relation = _space(edge.get("predicate", edge.get("key", "")))
            if not relation:
                continue
            for side, field, relation_field in (
                ("subject", "source", "relations_as_subject"),
                ("object", "target", "relations_as_object"),
            ):
                node_id = _space(edge.get(field, ""))
                key = catalog_key_by_node_id.get(node_id)
                record = catalog.get(key) if key else None
                if record is not None and relation not in record[relation_field]:
                    record[relation_field].append(relation)
                if record is not None and side == "object":
                    subjects = record["object_relation_subjects"].setdefault(relation, [])
                    subject = _space(edge.get("subject", ""))
                    if subject and subject not in subjects:
                        subjects.append(subject)
    return sorted(
        catalog.values(),
        key=lambda row: (-float(row.get("score", 0.0) or 0.0), _name_key(row["name"])),
    )


def _types_match(candidate_type: str, target_type: str) -> bool:
    candidate_type = _type_key(candidate_type)
    target_type = _type_key(target_type)
    if candidate_type == target_type:
        return True
    return candidate_type in PUBLICATION_TYPES and target_type in PUBLICATION_TYPES


def augment_graph_with_catalog(
    graph,
    catalog: Iterable[dict[str, Any]],
    question_data: dict[str, Any],
    *,
    context_id: str,
    limit: int = 160,
) -> list[dict[str, Any]]:
    """Add typed, isolated corpus nodes as Easy distractor candidates.

    Isolation is deliberate: a catalog node is graph-grounded but cannot satisfy
    the supporting path. It therefore preserves answer uniqueness. For HARD,
    isolation also means it cannot pass the required near-miss gate.
    """

    from trainmcq_pipeline.question_generator import infer_fine_answer_type

    target_type = _type_key(
        question_data.get("anchor_fine_type")
        or question_data.get("anchor_ner")
        or "CONCEPT"
    )
    answer_key = _name_key(question_data.get("anchor", ""))
    supporting_paths = question_data.get("supporting_path", []) or []
    final_path = supporting_paths[-1] if supporting_paths else []
    final_relation = _space(final_path[1]) if len(final_path) >= 3 else _space(question_data.get("predicate", ""))
    answer_side = "object"
    if len(final_path) >= 3 and _name_key(final_path[0]) == answer_key:
        answer_side = "subject"
    relation_field = f"relations_as_{answer_side}"
    query_subject = _space(question_data.get("subject", ""))
    graph_names = {
        _name_key(data.get("name", ""))
        for _, data in graph.nodes(data=True)
        if _name_key(data.get("name", ""))
    }
    added = []
    ordered_catalog = sorted(
        catalog,
        key=lambda row: (
            final_relation not in (row.get(relation_field, []) or []),
            -float(row.get("score", 0.0) or 0.0),
            _name_key(row.get("name", "")),
        ),
    )
    for row in ordered_catalog:
        name = _space(row.get("name", ""))
        name_key = _name_key(name)
        if not name or name_key == answer_key or name_key in graph_names:
            continue
        source_context_ids = list(row.get("source_context_ids", []) or [])
        if source_context_ids and all(value == context_id for value in source_context_ids):
            continue
        inferred = _type_key(infer_fine_answer_type(
            name,
            row.get("type", "CONCEPT"),
            question_data.get("question", ""),
            question_data.get("evidence", ""),
        ))
        if not _types_match(inferred, target_type):
            continue
        if target_type == "LOCATION" and final_relation == "has_capital":
            if (
                len(name.split()) > 4
                or "," in name
                or re.search(
                    r"\b(?:area|freeway|highway|road|station|street)\b",
                    _name_key(name),
                )
                or _name_key(name).startswith(("the city", "through the city"))
            ):
                continue
            raw_location_context = _space(" ".join(row.get("contexts", []) or []))
            location_context = _name_key(raw_location_context)
            city_evidence = bool(re.search(
                r"\b(?:capital|city|municipality|town|village)\b",
                location_context,
            ))
            language_evidence = bool(re.search(r"\b(?:dialect|language)\b", location_context))
            escaped_name = re.escape(name)
            region_evidence = bool(
                re.search(
                    rf"\b(?:country|province|region|state|territory)\s+of\s+{escaped_name}\b|"
                    rf"\b{escaped_name}\b\s+(?:is|was)\s+(?:a\s+|the\s+)?"
                    r"(?:country|province|region|state|territory)\b|"
                    rf",\s*{escaped_name}(?:\s*\([^)]*\))?\s*(?:;|\)|$)",
                    raw_location_context,
                    flags=re.IGNORECASE,
                )
            )
            if not city_evidence or language_evidence or region_evidence:
                continue
        relation_peer = final_relation in (row.get(relation_field, []) or [])
        peer_subjects = list(
            (row.get("object_relation_subjects", {}) or {}).get(final_relation, [])
        ) if answer_side == "object" else []
        peer_subject_keys = [_name_key(value) for value in peer_subjects]
        query_subject_key = _name_key(query_subject)
        subject_compatible = True
        if final_relation == "used_for" and "license" in query_subject_key:
            subject_compatible = any("license" in value for value in peer_subject_keys)
        if final_relation == "has_part" and "career" in query_subject_key:
            subject_compatible = any("career" in value for value in peer_subject_keys)
        if relation_peer and not subject_compatible:
            continue
        if target_type in {"CONCEPT", "AWARD", "RELIGION", "ARCHITECTURAL_STYLE"} and not relation_peer:
            continue
        digest = hashlib.sha1(f"{target_type}\0{name_key}".encode("utf-8")).hexdigest()[:16]
        node_id = f"catalog__{target_type.casefold()}__{digest}"
        graph.add_node(
            node_id,
            name=name,
            canonical_name=name,
            type=target_type,
            aliases=list(row.get("aliases", []) or [name]),
            graph_level="corpus_catalog",
            node_kind="entity",
            contexts=source_context_ids,
            catalog_source_context_ids=source_context_ids,
            catalog_dataset_sources=list(row.get("dataset_sources", []) or []),
            catalog_relation_peer=relation_peer,
            catalog_relation=final_relation if relation_peer else "",
            catalog_answer_side=answer_side,
            catalog_peer_subjects=peer_subjects,
            catalog_subject_compatible=subject_compatible,
            score=float(row.get("score", 0.0) or 0.0),
        )
        added.append({
            "node_id": node_id,
            "name": name,
            "type": target_type,
            "source_context_ids": source_context_ids,
            "relation_peer": relation_peer,
            "relation": final_relation if relation_peer else "",
            "peer_subjects": peer_subjects,
            "subject_compatible": subject_compatible,
        })
        graph_names.add(name_key)
        if len(added) >= max(0, int(limit)):
            break
    graph.graph["corpus_catalog_node_count"] = len(added)
    return added


def stem_to_question_data(stem: dict[str, Any]) -> dict[str, Any]:
    """Convert a passed stem artifact to the legacy distractor/MCQ API."""

    from trainmcq_pipeline.question_generator import (
        expected_answer_type_from_question,
        infer_fine_answer_type,
    )

    question = _space(stem.get("question", ""))
    answer = _space(stem.get("answer_text", stem.get("locked_answer", "")))
    answer_type = _space(stem.get("answer_type", stem.get("locked_answer_type", "CONCEPT"))).upper()
    difficulty = _space(stem.get("difficulty_target", stem.get("requested_difficulty", "EASY"))).upper()
    paths = [
        list(path[:3])
        for path in stem.get("reasoning_path", stem.get("supporting_path", [])) or []
        if isinstance(path, (list, tuple)) and len(path) >= 3
    ]
    evidence_sentences = list(dict.fromkeys(
        _space(value)
        for value in stem.get("evidence_sentences", stem.get("supporting_evidence_sentences", [])) or []
        if _space(value)
    ))
    evidence = _space(" ".join(evidence_sentences))
    document_ids = list(dict.fromkeys(stem.get("document_ids", stem.get("supporting_document_ids", [])) or []))
    document_titles = list(dict.fromkeys(stem.get("document_titles", stem.get("supporting_document_titles", [])) or []))
    evidence_ids = list(dict.fromkeys(stem.get("evidence_ids", stem.get("supporting_evidence_ids", [])) or []))
    edge_ids = list(dict.fromkeys(stem.get("reasoning_edge_ids", stem.get("supporting_edge_ids", [])) or []))
    relations = [_space(path[1]) for path in paths if _space(path[1])]
    fine_type = infer_fine_answer_type(answer, answer_type, question, evidence)
    requires_multidocument = bool(
        difficulty == "HARD"
        and _space(stem.get("dataset_source", "")).casefold() == "hotpotqa"
    )
    hard_structure_valid = bool(
        difficulty != "HARD"
        or (
            len(paths) >= 2
            and len(edge_ids) >= 2
            and len(evidence_sentences) >= 2
            and (not requires_multidocument or len(document_ids) >= 2)
        )
    )
    observed = {
        "supporting_fact_count": len(edge_ids) or len(paths),
        "supporting_evidence_count": len(evidence_sentences),
        "supporting_document_count": len(document_ids),
        "supporting_subgraph_connected": bool(stem.get("supporting_subgraph_connected", True)),
        "supporting_provenance_complete": bool(stem.get("supporting_provenance_complete", True)),
        "verified_multihop": len(paths) >= 2,
        "verified_multidocument": len(document_ids) >= 2,
        "is_hotpotqa": _space(stem.get("dataset_source", "")).casefold() == "hotpotqa",
    }
    question_plan = {
        "plan_id": _space(stem.get("plan_id", "")),
        "plan_valid": True,
        "rejection_reasons": [],
        "difficulty_proof": {
            "valid": hard_structure_valid,
            "observed": observed,
            "policy": "verified_two_hop_chain" if difficulty == "HARD" else "verified_direct_fact",
        },
        "generator_contract": stem.get("generator_contract", "question_plus_domain_only_v1"),
        "stem_contract": stem.get("stem_contract", ""),
    }
    return {
        "question": question,
        "domain": _space(stem.get("domain", stem.get("anchor_text", ""))),
        "anchor": answer,
        "anchor_ner": answer_type or "CONCEPT",
        "anchor_fine_type": fine_type,
        "anchor_aliases": list(stem.get("locked_answer_aliases", []) or []),
        "expected_answer_type": expected_answer_type_from_question(question),
        "evidence": evidence,
        "predicate": _space(stem.get("query_relation", stem.get("predicate", ""))),
        "subject": _space(stem.get("anchor_text", stem.get("subject", ""))),
        "object": answer,
        "edge_score": float(stem.get("score", stem.get("confidence", 0.0)) or 0.0),
        "claim_id": _space(stem.get("claim_id", "")),
        "supporting_edge_ids": edge_ids,
        "supporting_edge_count": len(edge_ids),
        "supporting_path": paths,
        "supporting_evidence_sentences": evidence_sentences,
        "supporting_evidence_ids": evidence_ids,
        "supporting_document_ids": document_ids,
        "supporting_document_titles": document_titles,
        "supporting_subgraph_strategy": (
            "verified_two_hop_chain" if difficulty == "HARD" else "verified_direct_fact"
        ),
        "requested_difficulty": difficulty,
        "require_multidocument_hard": requires_multidocument,
        "compositional_query": len(paths) >= 2,
        "reasoning_relations": relations,
        "relation_direction": stem.get("relation_direction", "answer_is_object"),
        "question_source": stem.get("question_source", "unknown"),
        "question_plan": question_plan,
        "source_context_id": _space(stem.get("context_id", "")),
        "source_plan_id": _space(stem.get("plan_id", "")),
    }


def stem_input_contract_reason(stem: dict[str, Any]) -> str:
    if stem.get("options_generated") not in {False, None}:
        return "stem_already_contains_options"
    if _space(stem.get("stem_contract", "")) not in {
        "",
        "question_plus_domain_only_v1",
    }:
        return "unsupported_stem_contract"
    validation = stem.get("stem_validation", {}) or {}
    if validation and not validation.get("valid", False):
        return "stem_validation_not_passed"
    if not _space(stem.get("question", "")) or not _space(stem.get("answer_text", "")):
        return "stem_question_or_locked_answer_missing"
    if not stem.get("reasoning_path") and not stem.get("supporting_path"):
        return "stem_reasoning_path_missing"
    return ""


def _validated_candidates(question_data, candidates, graph):
    from trainmcq_pipeline.mcq_validator import validate_distractor_candidate

    strict_relation_peer_types = {"CONCEPT", "AWARD", "RELIGION", "ARCHITECTURAL_STYLE"}
    expected_type = _type_key(
        question_data.get("anchor_fine_type")
        or question_data.get("anchor_ner")
        or "CONCEPT"
    )

    accepted = []
    rejected = []
    seen = set()
    for raw_candidate in candidates or []:
        candidate = dict(raw_candidate)
        key = _name_key(candidate.get("text", ""))
        if not key or key in seen:
            continue
        seen.add(key)
        validation = validate_distractor_candidate(question_data, candidate, graph)
        relation_peer = bool(
            validation.get("relation_peer")
            or (
                candidate.get("catalog_relation_peer")
                and candidate.get("catalog_subject_compatible", True)
            )
        )
        if validation.get("valid") and expected_type in strict_relation_peer_types and not relation_peer:
            validation = dict(validation)
            validation["valid"] = False
            validation["reasons"] = list(dict.fromkeys(
                list(validation.get("reasons", []) or []) + ["distractor_not_relation_peer"]
            ))
        answer_similarity = float(candidate.get("answer_similarity", 0.0) or 0.0)
        if (
            validation.get("valid")
            and expected_type in strict_relation_peer_types
            and answer_similarity < 0.30
        ):
            validation = dict(validation)
            validation["valid"] = False
            validation["reasons"] = list(dict.fromkeys(
                list(validation.get("reasons", []) or []) + ["distractor_semantic_similarity_too_low"]
            ))
        predicate = _space(question_data.get("predicate", ""))
        if (
            validation.get("valid")
            and predicate == "published_by"
            and expected_type == "ORGANIZATION"
            and not re.search(
                r"\b(?:books?|company|corporation|group|media|press|publish(?:er|ing)?)\b",
                _name_key(candidate.get("text", "")),
            )
        ):
            validation = dict(validation)
            validation["valid"] = False
            validation["reasons"] = list(dict.fromkeys(
                list(validation.get("reasons", []) or []) + ["publisher_distractor_not_plausible"]
            ))
        candidate["graph_validation"] = validation
        if not validation.get("valid"):
            rejected.append(candidate)
            continue
        candidate.update({
            "graph_grounded": True,
            "graph_type": validation.get("graph_type", ""),
            "failure_reason": validation.get("failure_reason", ""),
            "near_miss": bool(validation.get("near_miss")),
            "near_miss_score": validation.get("near_miss_score", 0.0),
        })
        accepted.append(candidate)
    return accepted, rejected


def _select_semantically_distinct(question_data, ranked, graph, count=3):
    from trainmcq_pipeline import distractor_generator as dg
    from trainmcq_pipeline.mcq_validator import options_semantically_equivalent

    eligible = dg.select_ranked_distractors(question_data, ranked, len(ranked))
    eligible = sorted(
        eligible,
        key=lambda candidate: (
            bool(
                candidate.get("catalog_relation_peer")
                or (candidate.get("graph_validation", {}) or {}).get("relation_peer")
            ),
            float(candidate.get("final_score", candidate.get("score", 0.0)) or 0.0),
        ),
        reverse=True,
    )
    selected = []
    for candidate in eligible:
        value = candidate.get("text", "")
        if options_semantically_equivalent(graph, question_data.get("anchor", ""), value):
            continue
        if any(
            options_semantically_equivalent(graph, value, prior.get("text", ""))
            for prior in selected
        ):
            continue
        selected.append(candidate)
        if len(selected) >= count:
            break
    return selected


def _rejection_record(stem, stage: str, reason: str, **extra):
    return {
        "context_id": stem.get("context_id", ""),
        "plan_id": stem.get("plan_id", ""),
        "difficulty_target": stem.get("difficulty_target", ""),
        "question": stem.get("question", ""),
        "answer_text": stem.get("answer_text", ""),
        "stage": stage,
        "reason": reason,
        **extra,
    }


def generate_one_mcq(stem, raw_row, catalog, *, catalog_limit=160):
    from build_question_plan_pool import graph_from_payload
    from trainmcq_pipeline import distractor_generator as dg
    from trainmcq_pipeline.mcq import assemble_mcq, verify_mcq
    from trainmcq_pipeline.mcq_validator import option_satisfies_plan

    question_data = stem_to_question_data(stem)
    graph = graph_from_payload(raw_row.get("graph", {}) or {}, raw_row)
    if not option_satisfies_plan(
        question_data["anchor"],
        question_data["anchor"],
        question_data["supporting_path"],
        graph,
    ):
        return None, _rejection_record(stem, "preflight", "correct_answer_plan_not_proven"), {}

    added_catalog_nodes = augment_graph_with_catalog(
        graph,
        catalog,
        question_data,
        context_id=question_data["source_context_id"],
        limit=catalog_limit,
    )
    try:
        _, ranked = dg.generate_distractors(question_data, graph, count=3)
    except Exception as error:
        return None, _rejection_record(
            stem,
            "distractor_generation",
            f"{type(error).__name__}:{error}",
        ), {"catalog_nodes_added": added_catalog_nodes}

    valid_candidates, graph_rejected = _validated_candidates(question_data, ranked, graph)
    reranked = dg.rank_candidates(question_data, valid_candidates)
    selected = _select_semantically_distinct(question_data, reranked, graph, 3)
    emergency = []
    if len(selected) < 3:
        try:
            emergency = dg.emergency_qwen_distractor_candidates(
                question_data,
                previous_candidates=ranked,
                count=9,
            )
        except Exception as error:
            emergency = [{
                "text": "",
                "source": "qwen_emergency_error",
                "error": f"{type(error).__name__}:{error}",
            }]
        emergency_valid, emergency_rejected = _validated_candidates(
            question_data,
            emergency,
            graph,
        )
        graph_rejected.extend(emergency_rejected)
        reranked = dg.rank_candidates(question_data, valid_candidates + emergency_valid)
        selected = _select_semantically_distinct(question_data, reranked, graph, 3)

    diagnostics = {
        "context_id": stem.get("context_id", ""),
        "plan_id": stem.get("plan_id", ""),
        "question_data": question_data,
        "catalog_node_count": len(added_catalog_nodes),
        "catalog_nodes_added": added_catalog_nodes,
        "ranked_candidate_count": len(ranked),
        "graph_valid_candidate_count": len(valid_candidates),
        "graph_rejected_candidates": graph_rejected,
        "emergency_candidates": emergency,
        "selected_candidates": selected,
    }
    if len(selected) < 3:
        reasons = Counter(
            reason
            for candidate in graph_rejected
            for reason in (candidate.get("graph_validation", {}) or {}).get("reasons", [])
        )
        return None, _rejection_record(
            stem,
            "distractor_count",
            "fewer_than_three_graph_valid_distractors",
            selected_count=len(selected),
            candidate_rejection_counts=dict(reasons),
        ), diagnostics

    mcq = assemble_mcq(question_data, selected)
    verified, reason = verify_mcq(mcq, question_data, selected, graph=graph)
    if not verified:
        return None, _rejection_record(stem, "final_verifier", reason), diagnostics
    mcq.update({
        "context_id": stem.get("context_id", ""),
        "plan_id": stem.get("plan_id", ""),
        "dataset_source": stem.get("dataset_source", ""),
        "stem_contract": stem.get("stem_contract", ""),
        "option_stage_contract": "post_stem_graph_validated_options_v1",
        "options_generated_after_stem": True,
    })
    return mcq, None, diagnostics


def build_metrics(stems, accepted, rejected, diagnostics, catalog):
    selected_by_difficulty = Counter(
        _space(row.get("difficulty_target", "UNKNOWN")).upper() or "UNKNOWN"
        for row in stems
    )
    accepted_by_difficulty = Counter(
        _space(row.get("requested_difficulty", "UNKNOWN")).upper() or "UNKNOWN"
        for row in accepted
    )
    rejected_by_stage = Counter(row.get("stage", "unknown") for row in rejected)
    rejected_by_reason = Counter(row.get("reason", "unknown") for row in rejected)
    candidate_rejection_counts = Counter()
    for row in rejected:
        candidate_rejection_counts.update(row.get("candidate_rejection_counts", {}) or {})
    accepted_by_relation = Counter(
        _space(row.get("predicate", "unknown")) or "unknown"
        for row in accepted
    )
    option_analyses = [
        analysis
        for mcq in accepted
        for analysis in (mcq.get("graph_validation", {}) or {}).get("option_analysis", []) or []
    ]
    return {
        "selected_stem_count": len(stems),
        "accepted_mcq_count": len(accepted),
        "rejected_mcq_count": len(rejected),
        "acceptance_rate": round(len(accepted) / len(stems), 4) if stems else 0.0,
        "selected_by_difficulty": dict(sorted(selected_by_difficulty.items())),
        "accepted_by_difficulty": dict(sorted(accepted_by_difficulty.items())),
        "accepted_by_relation": dict(sorted(accepted_by_relation.items())),
        "rejected_by_stage": dict(sorted(rejected_by_stage.items())),
        "rejected_by_reason": dict(sorted(rejected_by_reason.items())),
        "candidate_rejection_counts": dict(sorted(candidate_rejection_counts.items())),
        "unique_answer_rate": round(
            sum(bool((row.get("graph_validation", {}) or {}).get("unique_answer")) for row in accepted)
            / len(accepted),
            4,
        ) if accepted else 0.0,
        "graph_grounded_distractor_rate": round(
            sum(bool(row.get("graph_type")) for row in option_analyses) / len(option_analyses),
            4,
        ) if option_analyses else 0.0,
        "semantic_unique_option_rate": round(
            sum(bool((row.get("graph_validation", {}) or {}).get("semantic_unique_options")) for row in accepted)
            / len(accepted),
            4,
        ) if accepted else 0.0,
        "near_miss_distractor_rate": round(
            sum(bool(row.get("near_miss")) for row in option_analyses) / len(option_analyses),
            4,
        ) if option_analyses else 0.0,
        "corpus_catalog_size": len(catalog),
        "diagnostic_count": len(diagnostics),
        "stem_contract_required": "question_plus_domain_only_v1",
        "option_stage_contract": "post_stem_graph_validated_options_v1",
        "validator_policy": "graph_mcq_validator_v1",
        "difficulty_policy": "complete_item_difficulty_v1",
    }


def main() -> None:
    args = parse_args()
    if args.max_items < 0 or args.catalog_limit < 0 or args.qwen_retries < 1:
        raise ValueError("--max-items/--catalog-limit must be non-negative and --qwen-retries positive")

    stems = read_jsonl(args.stems)
    if args.max_items:
        stems = stems[: args.max_items]
    raw_rows = read_jsonl(args.raw_graphs)
    raw_by_context = {
        _space(row.get("context_id", "")): row
        for row in raw_rows
        if _space(row.get("context_id", ""))
    }
    catalog = build_corpus_node_catalog(raw_rows)

    from trainmcq_pipeline import distractor_generator as dg
    from trainmcq_pipeline.qwen import configure_qwen, qwen_manifest

    configure_qwen(
        model_id=args.model_id,
        adapter_path=args.adapter_path,
        runtime_profile=args.runtime_profile,
        allow_model_downloads=args.allow_model_downloads,
        max_new_tokens=args.max_new_tokens,
    )
    dg.QWEN_DISTRACTOR_MAX_ATTEMPTS = args.qwen_retries
    if not args.allow_wikidata:
        dg.wikidata_candidates = lambda question_data, limit=30: []
    if not args.allow_cross_encoder:
        dg.distractor_cross_encoder = None
        dg.cross_encoder_error = "disabled_by_offline_mcq_builder"

    accepted = []
    rejected = []
    diagnostics = []
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    for index, stem in enumerate(stems, start=1):
        contract_reason = stem_input_contract_reason(stem)
        if contract_reason:
            rejected.append(_rejection_record(stem, "stem_contract", contract_reason))
            write_jsonl(output_dir / "mcqs_accepted.jsonl", accepted)
            write_jsonl(output_dir / "mcqs_rejected.jsonl", rejected)
            write_jsonl(output_dir / "mcq_diagnostics.jsonl", diagnostics)
            continue
        context_id = _space(stem.get("context_id", ""))
        raw_row = raw_by_context.get(context_id)
        if raw_row is None:
            rejected.append(_rejection_record(stem, "input_join", "raw_graph_context_missing"))
            continue
        print(
            f"[{index}/{len(stems)}] {stem.get('difficulty_target', '')} "
            f"{stem.get('query_relation', '')} | {stem.get('question', '')}",
            flush=True,
        )
        mcq, rejection, diagnostic = generate_one_mcq(
            stem,
            raw_row,
            catalog,
            catalog_limit=args.catalog_limit,
        )
        if diagnostic:
            diagnostics.append(diagnostic)
        if mcq is not None:
            accepted.append(mcq)
        else:
            rejected.append(rejection)
        # Preserve completed work if a later local-model call is interrupted.
        write_jsonl(output_dir / "mcqs_accepted.jsonl", accepted)
        write_jsonl(output_dir / "mcqs_rejected.jsonl", rejected)
        write_jsonl(output_dir / "mcq_diagnostics.jsonl", diagnostics)

    write_jsonl(output_dir / "mcqs_accepted.jsonl", accepted)
    write_jsonl(output_dir / "mcqs_rejected.jsonl", rejected)
    write_jsonl(output_dir / "mcq_diagnostics.jsonl", diagnostics)
    metrics = build_metrics(stems, accepted, rejected, diagnostics, catalog)
    metrics["qwen"] = qwen_manifest()
    metrics["wikidata_enabled"] = bool(args.allow_wikidata)
    metrics["source_stems"] = str(args.stems)
    metrics["source_raw_graphs"] = str(args.raw_graphs)
    (output_dir / "mcq_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
