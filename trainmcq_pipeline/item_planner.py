"""Graph-first planning for question stems before distractor generation."""

from __future__ import annotations

from dataclasses import dataclass, field

from .provenance import merge_evidence_records, normalize_space, provenance_fields


@dataclass
class ItemPlanningResult:
    items: list[dict] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)


def _edge_id(source, target, key, edge, index=0):
    return normalize_space(
        edge.get("id", "")
        or edge.get("claim_id", "")
        or "__".join(str(value) for value in (source, key, target) if value)
        or f"edge_{index}"
    )


def _node_name(graph, node_id):
    node = graph.nodes.get(node_id, {}) if node_id in graph else {}
    return normalize_space(node.get("name", "")) or normalize_space(node_id)


def _node_type(graph, node_id):
    node = graph.nodes.get(node_id, {}) if node_id in graph else {}
    return normalize_space(node.get("type", "")) or "CONCEPT"


def _evidence_values(edge):
    values = edge.get("evidence", [])
    if not isinstance(values, (list, tuple)):
        values = [values]
    return list(dict.fromkeys(
        normalize_space(value) for value in values if normalize_space(value)
    ))


def _question_fact_edges(graph):
    output = []
    for index, (source, target, key, edge) in enumerate(graph.edges(keys=True, data=True)):
        role = normalize_space(edge.get("edge_role", "fact_relation"))
        if role != "fact_relation":
            continue
        if edge.get("graph_support_eligible") is False:
            continue
        if edge.get("negated") or edge.get("modal") or edge.get("attribution") or edge.get("attributed"):
            continue
        subject = normalize_space(edge.get("subject", "")) or _node_name(graph, source)
        obj = normalize_space(edge.get("object", "")) or _node_name(graph, target)
        predicate = normalize_space(edge.get("predicate", key))
        if not subject or not obj or not predicate or subject.casefold() == obj.casefold():
            continue
        output.append({
            **dict(edge),
            "source": source,
            "target": target,
            "key": key,
            "id": _edge_id(source, target, key, edge, index=index),
            "subject": subject,
            "subject_type": normalize_space(edge.get("subject_type", "")) or _node_type(graph, source),
            "object": obj,
            "object_type": normalize_space(edge.get("object_type", "")) or _node_type(graph, target),
            "predicate": predicate,
            "evidence": _evidence_values(edge),
        })
    return output


def _has_direct_shortcut(edges, start_id, answer_id, excluded_ids):
    for edge in edges:
        if edge.get("id") in excluded_ids:
            continue
        endpoints = {edge.get("source"), edge.get("target")}
        if {start_id, answer_id} <= endpoints:
            return True
    return False


def _combined_provenance(first, second):
    records = merge_evidence_records(
        first.get("evidence_records", []) or [],
        second.get("evidence_records", []) or [],
    )
    return provenance_fields({
        "evidence_records": records,
        "evidence_ids": list(first.get("evidence_ids", []) or [])
        + list(second.get("evidence_ids", []) or []),
        "document_ids": list(first.get("document_ids", []) or [])
        + list(second.get("document_ids", []) or []),
        "document_titles": list(first.get("document_titles", []) or [])
        + list(second.get("document_titles", []) or []),
        "supporting_evidence_ids": list(first.get("supporting_evidence_ids", []) or [])
        + list(second.get("supporting_evidence_ids", []) or []),
    })


def _two_hop_items(graph, *, require_multidocument=False):
    edges = _question_fact_edges(graph)
    outgoing = {}
    for edge in edges:
        outgoing.setdefault(edge.get("source"), []).append(edge)

    items = []
    rejected = []
    seen = set()
    for first in edges:
        intermediate_id = first.get("target")
        for second in outgoing.get(intermediate_id, []):
            start_id = first.get("source")
            answer_id = second.get("target")
            edge_ids = [first.get("id"), second.get("id")]
            plan_key = tuple(edge_ids)
            if plan_key in seen:
                continue
            seen.add(plan_key)
            reason = ""
            if not start_id or not intermediate_id or not answer_id:
                reason = "missing_path_endpoint"
            elif len({start_id, intermediate_id, answer_id}) < 3:
                reason = "cyclic_or_repeated_endpoint"
            elif not first.get("relation_registered") or not second.get("relation_registered"):
                reason = "hard_requires_registered_relations"
            elif first.get("mcq_target_eligible") is False:
                reason = "support_edge_not_target_eligible"
            elif second.get("mcq_target_eligible") is False:
                reason = "answer_edge_not_target_eligible"
            elif _has_direct_shortcut(edges, start_id, answer_id, set(edge_ids)):
                reason = "direct_shortcut_exists"

            provenance = _combined_provenance(first, second)
            first_evidence = _evidence_values(first)
            second_evidence = _evidence_values(second)
            evidence_values = list(dict.fromkeys(first_evidence + second_evidence))
            first_provenance = provenance_fields(first)
            second_provenance = provenance_fields(second)
            if not reason and (not first_evidence or not second_evidence):
                reason = "hard_requires_evidence_for_each_fact"
            if not reason and len(evidence_values) < 2:
                reason = "hard_requires_two_evidence_sentences"
            if not reason and (
                not first_provenance.get("evidence_ids")
                or not second_provenance.get("evidence_ids")
                or not first_provenance.get("document_ids")
                or not second_provenance.get("document_ids")
                or len(provenance.get("evidence_ids", [])) < 2
            ):
                reason = "hard_provenance_incomplete"
            if (
                not reason
                and require_multidocument
                and len(provenance.get("document_ids", [])) < 2
            ):
                reason = "hard_hotpot_requires_two_documents"
            if reason:
                rejected.append({"edge_ids": edge_ids, "reason": reason})
                continue

            subject = first.get("subject", "")
            intermediate = first.get("object", "")
            answer = second.get("object", "")
            score = min(
                float(first.get("score", first.get("confidence", 0.0)) or 0.0),
                float(second.get("score", second.get("confidence", 0.0)) or 0.0),
            )
            items.append({
                **dict(second),
                **provenance,
                "id": "plan__" + "__".join(edge_ids),
                "claim_id": "plan__" + "__".join(edge_ids),
                "source": start_id,
                "target": answer_id,
                "subject": subject,
                "subject_type": first.get("subject_type", _node_type(graph, start_id)),
                "object": answer,
                "object_type": second.get("object_type", _node_type(graph, answer_id)),
                "evidence": " ".join(evidence_values),
                "evidence_list": evidence_values,
                "score": score,
                "confidence": score,
                "locked_answer": answer,
                "locked_answer_type": second.get("object_type", _node_type(graph, answer_id)),
                "locked_answer_node_id": answer_id,
                "locked_anchor": subject,
                "locked_anchor_node_id": start_id,
                "relation_direction": "answer_is_object",
                "supporting_edge_ids": edge_ids,
                "supporting_edge_payloads": [dict(first), dict(second)],
                "supporting_path": [
                    [subject, first.get("predicate", ""), intermediate],
                    [intermediate, second.get("predicate", ""), answer],
                ],
                "supporting_evidence_sentences": evidence_values,
                "supporting_subgraph_connected": True,
                "supporting_evidence_complete": True,
                "supporting_provenance_complete": True,
                "requested_difficulty": "HARD",
                "require_multidocument_hard": bool(require_multidocument),
                "reasoning_relation_sequence": [
                    first.get("predicate", ""),
                    second.get("predicate", ""),
                ],
                "planning_strategy": "verified_two_hop_chain",
                "dataset_source": normalize_space(graph.graph.get("dataset_source", "")),
            })
    items.sort(
        key=lambda item: (
            len(item.get("document_ids", []) or []),
            float(item.get("score", 0.0) or 0.0),
        ),
        reverse=True,
    )
    return ItemPlanningResult(items=items, rejected=rejected)


def _direct_items(ranked_edges, requested_difficulty, *, dataset_source=""):
    items = []
    for index, edge in enumerate(ranked_edges or []):
        item = dict(edge)
        evidence = _evidence_values(item)
        item["evidence"] = evidence[0] if evidence else normalize_space(item.get("evidence", ""))
        item.setdefault("evidence_list", evidence)
        item.setdefault("supporting_edge_ids", [
            normalize_space(item.get("id", item.get("claim_id", ""))) or f"edge_{index}"
        ])
        item.setdefault("supporting_path", [[
            normalize_space(item.get("subject", "")),
            normalize_space(item.get("predicate", "")),
            normalize_space(item.get("object", "")),
        ]])
        item.setdefault("supporting_evidence_sentences", evidence)
        item.setdefault("supporting_subgraph_connected", True)
        item.setdefault("supporting_evidence_complete", bool(evidence))
        item["requested_difficulty"] = requested_difficulty
        item["planning_strategy"] = "verified_direct_fact"
        item["dataset_source"] = normalize_space(dataset_source)
        items.append(item)
    return ItemPlanningResult(items=items, rejected=[])


def plan_graph_items(graph, ranked_edges, *, requested_difficulty="EASY"):
    """Return graph-grounded targets before question/distractor generation."""

    requested = normalize_space(requested_difficulty or "EASY").upper()
    if requested == "HARD":
        source = normalize_space(graph.graph.get("dataset_source", graph.graph.get("source", ""))).casefold()
        require_multidocument = source == "hotpotqa" or bool(graph.graph.get("require_multidocument_hard"))
        return _two_hop_items(
            graph,
            require_multidocument=require_multidocument,
        )
    return _direct_items(
        ranked_edges,
        requested,
        dataset_source=graph.graph.get("dataset_source", ""),
    )
