"""Deterministic graph validator for complete multiple-choice items."""

from __future__ import annotations

import re
import unicodedata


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


def _space(value):
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _key(value):
    text = unicodedata.normalize("NFKD", _space(value)).casefold()
    text = "".join(char for char in text if not unicodedata.combining(char))
    return _space(re.sub(r"[^\w]+", " ", text, flags=re.UNICODE))


def _relation_key(value):
    return _key(value).replace(" ", "_")


def _type_key(value):
    value = _space(value).upper().replace(" ", "_") or "CONCEPT"
    return TYPE_ALIASES.get(value, value)


def _node_values(node):
    values = [node.get("name", ""), node.get("canonical_name", "")]
    values.extend(node.get("aliases", []) or [])
    return {_key(value) for value in values if _key(value)}


def _graph_node_matches(graph, value):
    target = _key(value)
    matches = []
    if not target:
        return matches
    for node_id, node in graph.nodes(data=True):
        if target in _node_values(node):
            matches.append((node_id, node))
    return matches


def options_semantically_equivalent(graph, left, right):
    """Detect two labels that denote the same graph entity or alias cluster."""

    left_key = _key(left)
    right_key = _key(right)
    if not left_key or not right_key:
        return False
    if left_key == right_key:
        return True
    article_words = {"a", "an", "the"}
    left_tokens = [token for token in left_key.split() if token not in article_words]
    right_tokens = [token for token in right_key.split() if token not in article_words]
    if left_tokens and left_tokens == right_tokens:
        return True
    left_set = set(left_tokens)
    right_set = set(right_tokens)
    if min(len(left_set), len(right_set)) >= 2 and (
        left_set <= right_set or right_set <= left_set
    ):
        return True

    left_nodes = {node_id for node_id, _ in _graph_node_matches(graph, left)}
    right_nodes = {node_id for node_id, _ in _graph_node_matches(graph, right)}
    if left_nodes & right_nodes:
        return True
    if not left_nodes or not right_nodes:
        return False

    alias_adjacency = {node_id: set() for node_id in graph.nodes}
    for source, target, key, edge in graph.edges(keys=True, data=True):
        relation = _relation_key(edge.get("predicate", key))
        if relation not in {"alias_of", "known_as", "has_name"}:
            continue
        alias_adjacency.setdefault(source, set()).add(target)
        alias_adjacency.setdefault(target, set()).add(source)
    frontier = list(left_nodes)
    visited = set(left_nodes)
    while frontier:
        node_id = frontier.pop()
        for neighbor in alias_adjacency.get(node_id, set()):
            if neighbor in right_nodes:
                return True
            if neighbor not in visited:
                visited.add(neighbor)
                frontier.append(neighbor)
    return False


def _fact_rows(graph):
    rows = []
    for source, target, key, edge in graph.edges(keys=True, data=True):
        if edge.get("edge_role", "fact_relation") != "fact_relation":
            continue
        subject = _space(edge.get("subject", "")) or _space(graph.nodes[source].get("name", source))
        obj = _space(edge.get("object", "")) or _space(graph.nodes[target].get("name", target))
        rows.append({
            "subject": subject,
            "predicate": _space(edge.get("predicate", key)),
            "object": obj,
            "subject_key": _key(subject),
            "predicate_key": _relation_key(edge.get("predicate", key)),
            "object_key": _key(obj),
        })
    for edge in graph.graph.get("literal_edges", []) or []:
        source = edge.get("source")
        subject = _space(edge.get("subject", ""))
        if not subject and source in graph:
            subject = _space(graph.nodes[source].get("name", source))
        obj = _space(edge.get("object", ""))
        rows.append({
            "subject": subject,
            "predicate": _space(edge.get("predicate", edge.get("key", ""))),
            "object": obj,
            "subject_key": _key(subject),
            "predicate_key": _relation_key(edge.get("predicate", edge.get("key", ""))),
            "object_key": _key(obj),
        })
    return rows


def _edge_exists(rows, subject, predicate, obj):
    subject_key = _key(subject)
    predicate_key = _relation_key(predicate)
    object_key = _key(obj)
    return any(
        row["subject_key"] == subject_key
        and row["predicate_key"] == predicate_key
        and row["object_key"] == object_key
        for row in rows
    )


def option_satisfies_plan(option, correct_answer, supporting_paths, graph):
    """Evaluate the exact graph query after replacing the answer endpoint."""

    rows = _fact_rows(graph)
    answer_key = _key(correct_answer)
    replaced = False
    for path in supporting_paths or []:
        if not isinstance(path, (list, tuple)) or len(path) < 3:
            return False
        subject, predicate, obj = path[:3]
        if _key(subject) == answer_key:
            subject = option
            replaced = True
        if _key(obj) == answer_key:
            obj = option
            replaced = True
        if not _edge_exists(rows, subject, predicate, obj):
            return False
    return replaced and bool(supporting_paths)


def _option_graph_type(graph, option):
    matches = _graph_node_matches(graph, option)
    if matches:
        return _type_key(matches[0][1].get("type", "CONCEPT"))
    option_key = _key(option)
    for edge in graph.graph.get("literal_edges", []) or []:
        if _key(edge.get("object", "")) == option_key:
            return _type_key(edge.get("object_type", edge.get("literal_value_type", "CONCEPT")))
    return ""


def _near_miss_profile(graph, option, supporting_paths):
    option_nodes = [node_id for node_id, _ in _graph_node_matches(graph, option)]
    path_nodes = []
    paths = [path for path in supporting_paths or [] if isinstance(path, (list, tuple)) and len(path) >= 3]
    for path in paths:
        for endpoint in (path[0], path[2]):
            path_nodes.extend(node_id for node_id, _ in _graph_node_matches(graph, endpoint))
    final_relation = _relation_key(paths[-1][1]) if paths else ""
    relation_peer = any(
        row["predicate_key"] == final_relation and row["object_key"] == _key(option)
        for row in _fact_rows(graph)
    )
    adjacent_to_path = False
    distance_two = False
    if option_nodes and path_nodes:
        undirected = graph.to_undirected(as_view=True)
        for option_node in option_nodes:
            for path_node in path_nodes:
                if option_node == path_node:
                    continue
                try:
                    distance = __import__("networkx").shortest_path_length(
                        undirected,
                        option_node,
                        path_node,
                    )
                except Exception:
                    continue
                adjacent_to_path = adjacent_to_path or distance == 1
                distance_two = distance_two or distance == 2
    score = 1.0 if relation_peer else 0.8 if adjacent_to_path else 0.55 if distance_two else 0.0
    return {
        "near_miss": bool(score >= 0.55),
        "near_miss_score": score,
        "relation_peer": relation_peer,
        "adjacent_to_reasoning_path": adjacent_to_path,
        "within_two_hops": distance_two,
    }


def _failure_reason(option, correct_answer, supporting_paths, graph):
    rows = _fact_rows(graph)
    paths = [path for path in supporting_paths or [] if isinstance(path, (list, tuple)) and len(path) >= 3]
    if len(paths) >= 2:
        first = paths[0]
        final = paths[-1]
        intermediate = final[0]
        if _edge_exists(rows, intermediate, final[1], option):
            return "wrong_first_hop"
        if _edge_exists(rows, first[0], first[1], first[2]):
            return "wrong_final_hop"
        return "wrong_reasoning_chain"
    return "relation_not_satisfied"


def validate_distractor_candidate(question_data, candidate, graph):
    answer = _space(question_data.get("anchor", ""))
    option = _space(candidate.get("text", ""))
    paths = question_data.get("supporting_path", []) or []
    expected_type = _type_key(
        question_data.get("anchor_fine_type")
        or question_data.get("anchor_ner")
        or "CONCEPT"
    )
    graph_type = _option_graph_type(graph, option)
    near_miss = _near_miss_profile(graph, option, paths)
    reasons = []
    if not graph_type:
        reasons.append("distractor_not_graph_grounded")
    elif expected_type not in {"", "CONCEPT"} and graph_type != expected_type:
        reasons.append("distractor_type_mismatch")
    if options_semantically_equivalent(graph, answer, option):
        reasons.append("distractor_alias_of_answer")
    if option_satisfies_plan(option, answer, paths, graph):
        reasons.append("distractor_also_satisfies_plan")
    if (
        _space(question_data.get("requested_difficulty", "")).upper() == "HARD"
        and not near_miss.get("near_miss")
    ):
        reasons.append("distractor_not_near_miss")
    failure_reason = "" if reasons else _failure_reason(option, answer, paths, graph)
    return {
        "valid": not reasons,
        "reasons": reasons,
        "graph_type": graph_type,
        "failure_reason": failure_reason,
        **near_miss,
    }


def validate_mcq_against_graph(mcq, question_data, distractors, graph):
    """Require one graph-proven answer and graph-grounded, typed near misses."""

    answer = _space(question_data.get("anchor", ""))
    paths = question_data.get("supporting_path", []) or []
    expected_type = _type_key(
        question_data.get("anchor_fine_type")
        or question_data.get("anchor_ner")
        or question_data.get("effective_answer_type")
        or "CONCEPT"
    )
    reasons = []
    analysis = []
    if not option_satisfies_plan(answer, answer, paths, graph):
        reasons.append("correct_answer_plan_not_proven")

    for item in distractors or []:
        option = _space(item.get("text", ""))
        candidate_validation = validate_distractor_candidate(question_data, item, graph)
        graph_type = candidate_validation["graph_type"]
        item_reasons = candidate_validation["reasons"]
        failure_reason = candidate_validation["failure_reason"]
        if not item_reasons:
            item["failure_reason"] = failure_reason
            item["graph_grounded"] = True
            item["graph_type"] = graph_type
            item["near_miss"] = bool(candidate_validation.get("near_miss"))
            item["near_miss_score"] = candidate_validation.get("near_miss_score", 0.0)
        analysis.append({
            "option": option,
            "graph_type": graph_type,
            "failure_reason": failure_reason,
            "near_miss": bool(candidate_validation.get("near_miss")),
            "near_miss_score": candidate_validation.get("near_miss_score", 0.0),
            "valid": not item_reasons,
            "reasons": item_reasons,
        })
        reasons.extend(item_reasons)

    option_values = list((mcq.get("options", {}) or {}).values())
    semantic_duplicates = []
    for index, left in enumerate(option_values):
        for right in option_values[index + 1:]:
            if options_semantically_equivalent(graph, left, right):
                semantic_duplicates.append([left, right])
    if semantic_duplicates:
        reasons.append("semantic_duplicate_options")
    satisfying = [
        option
        for option in option_values
        if option_satisfies_plan(option, answer, paths, graph)
    ]
    if len(satisfying) != 1 or _key(satisfying[0] if satisfying else "") != _key(answer):
        reasons.append("unique_answer_violation")

    reasons = list(dict.fromkeys(reasons))
    return {
        "valid": not reasons,
        "reasons": reasons,
        "unique_answer": len(satisfying) == 1,
        "semantic_unique_options": not semantic_duplicates,
        "semantic_duplicate_pairs": semantic_duplicates,
        "satisfying_options": satisfying,
        "option_analysis": analysis,
        "policy_version": "graph_mcq_validator_v1",
    }
