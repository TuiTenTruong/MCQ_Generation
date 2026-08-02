"""Graph assembly phase from validated and scored candidates."""

from .candidate_generation import generate_link_candidates
from .candidate_scoring import score_link
from .candidate_validation import validate_link
from .pipeline_config import canonical_relation
from .provenance import merge_evidence_records, provenance_fields


def _merge_graph_provenance(target, incoming):
    combined = merge_evidence_records(
        target.get("evidence_records", []) or [],
        incoming.get("evidence_records", []) or [],
    )
    target.update(provenance_fields({
        **target,
        "evidence_records": combined,
        "evidence_ids": list(target.get("evidence_ids", []) or [])
        + list(incoming.get("evidence_ids", []) or []),
        "document_ids": list(target.get("document_ids", []) or [])
        + list(incoming.get("document_ids", []) or []),
        "document_titles": list(target.get("document_titles", []) or [])
        + list(incoming.get("document_titles", []) or []),
        "supporting_evidence_ids": list(target.get("supporting_evidence_ids", []) or [])
        + list(incoming.get("supporting_evidence_ids", []) or []),
    }))
    return target


def _node_source_reliability(node):
    sources = set(node.get("candidate_sources", []) or [])
    values = []
    for source in sources:
        values.append({
            "triple_endpoint": 0.95,
            "spacy_entity": 0.90,
            "noun_chunk": 0.70,
            "keybert": 0.40,
        }.get(source, 0.30))
    return max(values or [0.30])


def _node_mention_support(node):
    scores = node.get("candidate_scores", []) or []
    values = [float(score.get("mention_support", 0.0)) for score in scores if isinstance(score, dict)]
    return max(values or [0.0])


def _triple_endpoint_keys(triples):
    from . import graph_builder as gb

    keys = set()
    for triple in triples:
        for value in [triple.get("subject", ""), triple.get("object", "")]:
            canonical = gb.canonical_phrase(value)
            if canonical:
                keys.add(canonical)
    return keys


def _triple_endpoint_scores(triples):
    from . import graph_builder as gb

    scores = {}
    for triple in triples:
        score = max(0.0, min(1.0, float(triple.get("score", triple.get("confidence", 0.0)) or 0.0)))
        for value in [triple.get("subject", ""), triple.get("object", "")]:
            canonical = gb.canonical_phrase(value)
            if canonical:
                scores[canonical] = max(score, float(scores.get(canonical, 0.0)))
    return scores


def _node_matches_triple_endpoint(node, endpoint_keys):
    from . import graph_builder as gb

    suffixes = {"magazine", "yearbook", "newspaper", "journal", "publication", "outlet"}
    values = [node.get("name", ""), node.get("canonical_name", "")]
    values.extend(node.get("aliases", []) or [])
    for value in values:
        if not gb.normalize_space(value):
            continue
        canonical = gb.canonical_phrase(value)
        if canonical in endpoint_keys:
            return True
        tokens = canonical.split()
        if len(tokens) > 1 and tokens[-1] in suffixes and " ".join(tokens[:-1]) in endpoint_keys:
            return True
    return False


def _node_triple_endpoint_support(node, endpoint_scores):
    from . import graph_builder as gb

    suffixes = {"magazine", "yearbook", "newspaper", "journal", "publication", "outlet"}
    values = [node.get("name", ""), node.get("canonical_name", "")]
    values.extend(node.get("aliases", []) or [])
    best = 0.0
    for value in values:
        if not gb.normalize_space(value):
            continue
        canonical = gb.canonical_phrase(value)
        best = max(best, float(endpoint_scores.get(canonical, 0.0)))
        tokens = canonical.split()
        if len(tokens) > 1 and tokens[-1] in suffixes:
            best = max(best, float(endpoint_scores.get(" ".join(tokens[:-1]), 0.0)))
    return best


IMPORTANT_REPEATED_ENTITY_TYPES = {
    "PERSON",
    "ORG",
    "GPE",
    "LOC",
    "LOCATION",
    "FACILITY",
    "EVENT",
    "PRODUCT",
    "PUBLICATION",
    "WORK_OF_ART",
}


TYPE_VOTE_PRIOR = {
    "NEWSPAPER": 0.98,
    "MAGAZINE": 0.98,
    "JOURNAL": 0.98,
    "YEARBOOK": 0.98,
    "PUBLICATION": 0.80,
    "PERSON": 0.95,
    "ORG": 0.90,
    "GPE": 0.88,
    "LOC": 0.86,
    "FAC": 0.86,
    "WORK_OF_ART": 0.94,
    "DATE": 0.84,
    "TIME": 0.84,
    "CONCEPT": 0.20,
}
TYPE_RELATION_PRIOR = {
    # A validated instance relation is stronger evidence than repeated generic
    # NER labels (for example, a publication title tagged as PERSON).
    "instance_of": 4.00,
    "apposition": 1.20,
    "alias_of": 1.10,
    "subclass_of": 1.05,
    "candidate": 1.00,
}


def _select_type_from_votes(votes):
    from . import graph_builder as gb

    if not votes:
        return "CONCEPT"
    return max(
        votes,
        key=lambda item: (
            votes[item],
            TYPE_VOTE_PRIOR.get(item, 0.50),
            gb.graph_type_bucket(item) != "CONCEPT",
        ),
    )


def _type_vote_key(node_type, source="", relation="", evidence=""):
    from . import graph_builder as gb

    return repr((
        gb.normalize_space(str(source or "candidate")),
        gb.normalize_space(str(relation or "candidate")),
        gb.canonical_phrase(str(evidence or "")),
        gb.normalize_space(str(node_type or "CONCEPT")),
    ))


def _recompute_type_votes(node):
    records = node.get("_type_vote_records", {}) or {}
    votes = {}
    for record in records.values():
        node_type = record.get("type") or "CONCEPT"
        votes[node_type] = float(votes.get(node_type, 0.0)) + float(record.get("confidence", 0.0))
    if not votes:
        votes = dict(node.get("type_votes", {}) or {})
    node["type_votes"] = votes
    if votes:
        node["type"] = _select_type_from_votes(votes)
    return node


def _add_type_vote(node, node_type, confidence, source="candidate", relation="candidate", evidence=""):
    node_type = node_type or "CONCEPT"
    relation = relation or "candidate"
    weighted_confidence = float(confidence) * TYPE_RELATION_PRIOR.get(relation, 1.0)
    records = dict(node.get("_type_vote_records", {}) or {})
    key = _type_vote_key(node_type, source, relation, evidence)
    current = records.get(key)
    if current is None or weighted_confidence > float(current.get("confidence", 0.0)):
        records[key] = {
            "type": node_type,
            "confidence": float(weighted_confidence),
            "source": source or "candidate",
            "relation": relation,
            "evidence": evidence or "",
        }
    node["_type_vote_records"] = records
    return _recompute_type_votes(node)


def _is_repeated_important_named_entity(node):
    from . import graph_builder as gb

    sources = set(node.get("candidate_sources", []) or [])
    if "spacy_entity" not in sources:
        return False
    node_type = gb.graph_type_bucket(node.get("type"))
    if node_type not in IMPORTANT_REPEATED_ENTITY_TYPES:
        return False
    source_counts = node.get("source_counts", {}) or {}
    entity_mentions = int(source_counts.get("spacy_entity", 0) or 0)
    return entity_mentions >= 2 or len(node.get("contexts", []) or []) >= 2


def _isolated_node_summary(node, reason):
    return {
        "id": node.get("id", ""),
        "name": node.get("name", ""),
        "type": node.get("type", ""),
        "canonical_name": node.get("canonical_name", ""),
        "candidate_sources": list(node.get("candidate_sources", []) or []),
        "edge_support": float(node.get("edge_support", 0.0)),
        "reason": reason,
    }


def _type_from_instance_object(object_text):
    from . import graph_builder as gb

    key = gb.canonical_phrase(object_text)
    tokens = set(key.split())
    if tokens & {"yearbook"}:
        return "YEARBOOK"
    if tokens & {"magazine"}:
        return "MAGAZINE"
    if tokens & {"newspaper"} or key == "paper":
        return "NEWSPAPER"
    if tokens & {"journal"}:
        return "JOURNAL"
    if tokens & {"publication", "outlet"}:
        return "PUBLICATION"
    if tokens & {"university", "college", "school", "institute"}:
        return "ORG"
    if tokens & {"company", "corporation", "firm", "organization", "organisation"}:
        return "ORG"
    if tokens & {"centre", "center", "facility", "museum", "stadium", "station", "venue"}:
        return "FACILITY"
    if tokens & {"element"}:
        return "CHEMICAL_ELEMENT"
    return ""


def _literal_value_type(triple):
    from . import graph_builder as gb

    predicate = gb.normalize_predicate(triple.get("predicate", ""), triple.get("object", ""), triple.get("evidence", ""))
    object_text = triple.get("object", "")
    if predicate == "placed_at" and gb.canonical_phrase(object_text) in {
        "above", "atop", "below", "beneath", "beside", "inside", "outside",
        "under", "underneath", "within",
    }:
        return "SPATIAL_RELATION"
    if predicate == "publication_frequency":
        return "FREQUENCY"
    if predicate == "certification_count":
        return "NUMBER"
    if predicate in {
        "ore_reserve_million_tonnes",
        "distance_from_richmond_km",
        "airline_count",
        "passenger_traffic_increase_percent",
    }:
        return "NUMBER"
    if predicate in {"became_dominant_about", "drive_time_to_williamsburg"}:
        return "DURATION"
    if predicate in {"direction_from_richmond"}:
        return "DIRECTION"
    if predicate in {
        "became_science_focus_in",
        "breached_in",
        "died_in",
        "founded_in",
        "starred_as_in",
    }:
        return "DATE_TIME"
    if gb.is_temporal_phrase(object_text):
        return "DATE_TIME"
    return ""


def _remove_literal_only_nodes(nodes, triples):
    from . import graph_builder as gb

    literal_keys = set()
    nonliteral_keys = set()
    for triple in triples:
        subject_key = gb.canonical_phrase(triple.get("subject", ""))
        object_key = gb.canonical_phrase(triple.get("object", ""))
        if _literal_value_type(triple):
            if object_key:
                literal_keys.add(object_key)
            if subject_key:
                nonliteral_keys.add(subject_key)
        else:
            if subject_key:
                nonliteral_keys.add(subject_key)
            if object_key:
                nonliteral_keys.add(object_key)

    output = []
    removed = 0
    for node in nodes:
        values = [node.get("name", ""), node.get("canonical_name", "")]
        values.extend(node.get("aliases", []) or [])
        keys = {gb.canonical_phrase(value) for value in values if gb.normalize_space(value)}
        if keys and keys <= literal_keys and not (keys & nonliteral_keys):
            removed += 1
            continue
        output.append(node)
    return output, {"literal_only_nodes_removed": removed}


def _apply_instance_of_types(nodes, triples):
    from . import graph_builder as gb

    inferred = {}
    for triple in triples:
        predicate = gb.normalize_predicate(triple.get("predicate", ""), triple.get("object", ""), triple.get("evidence", ""))
        if predicate not in TYPE_RELATION_PRIOR or predicate == "candidate":
            continue
        inferred_type = _type_from_instance_object(triple.get("object", ""))
        subject_key = gb.canonical_phrase(triple.get("subject", ""))
        if inferred_type and subject_key:
            current = inferred.get(subject_key)
            candidate = {
                "type": inferred_type,
                "relation": predicate,
                "evidence": triple.get("evidence", ""),
                "score": float(triple.get("score", triple.get("confidence", 0.0)) or 0.0),
            }
            if current is None or TYPE_RELATION_PRIOR.get(predicate, 0.0) > TYPE_RELATION_PRIOR.get(current.get("relation", ""), 0.0) or candidate["score"] > float(current.get("score", 0.0)):
                inferred[subject_key] = candidate

    if not inferred:
        return [dict(node) for node in nodes], {"instance_type_inferred_nodes": 0}

    updated = 0
    output = []
    for node in nodes:
        node = dict(node)
        values = [node.get("name", ""), node.get("canonical_name", "")]
        values.extend(node.get("aliases", []) or [])
        matched_type = ""
        matched_relation = ""
        matched_evidence = ""
        for value in values:
            match = inferred.get(gb.canonical_phrase(value), {})
            matched_type = match.get("type", "") if isinstance(match, dict) else str(match or "")
            if matched_type:
                matched_relation = match.get("relation", "instance_of") if isinstance(match, dict) else "instance_of"
                matched_evidence = match.get("evidence", "") if isinstance(match, dict) else ""
                break
        if matched_type and node.get("type") != matched_type:
            node = _add_type_vote(node, matched_type, 0.95, source="relation", relation=matched_relation, evidence=matched_evidence)
            updated += 1
        output.append(node)
    return output, {"instance_type_inferred_nodes": updated}


def _apply_relation_schema_types(nodes, triples):
    """Use validated, single-type relation slots to correct noisy NER labels."""
    from . import graph_builder as gb

    inferable_types = {
        "BODY_OF_WATER",
        "EVENT",
        "FACILITY",
        "LANGUAGE",
        "LOCATION",
        "ORGANIZATION",
        "PERSON",
        "PRODUCT",
        "WORK_OF_ART",
    }
    inferred = {}
    for triple in triples:
        relation_info = canonical_relation(triple.get("predicate", ""))
        if not relation_info.get("relation_registered"):
            continue
        score = float(triple.get("score", triple.get("confidence", 0.0)) or 0.0)
        if score < 0.65:
            continue
        for side, schema_key in (
            ("subject", "relation_domain"),
            ("object", "relation_range"),
        ):
            expected = {
                gb.graph_type_bucket(value)
                for value in relation_info.get(schema_key, []) or []
            }
            if (
                relation_info.get("canonical_relation") == "instance_of"
                and side == "object"
                and "CONCEPT" in expected
            ):
                expected = {"CONCEPT"}
            else:
                expected &= inferable_types
            if len(expected) != 1:
                continue
            endpoint_key = gb.canonical_phrase(triple.get(side, ""))
            if not endpoint_key:
                continue
            candidate = {
                "type": next(iter(expected)),
                "relation": relation_info.get("canonical_relation", triple.get("predicate", "")),
                "evidence": triple.get("evidence", ""),
                "score": score,
            }
            current = inferred.get(endpoint_key)
            if current is None or score > current["score"]:
                inferred[endpoint_key] = candidate

    updated = 0
    output = []
    for node in nodes:
        cloned = dict(node)
        keys = {
            gb.canonical_phrase(value)
            for value in [
                cloned.get("name", ""),
                cloned.get("canonical_name", ""),
                *(cloned.get("aliases", []) or []),
            ]
            if gb.normalize_space(value)
        }
        candidates = [inferred[key] for key in keys if key in inferred]
        if candidates:
            best = max(candidates, key=lambda item: item["score"])
            previous_type = gb.graph_type_bucket(cloned.get("type", ""))
            cloned = _add_type_vote(
                cloned,
                best["type"],
                max(3.0, 4.0 * best["score"]),
                source="validated_relation_schema",
                relation=best["relation"],
                evidence=best["evidence"],
            )
            if gb.graph_type_bucket(cloned.get("type", "")) != previous_type:
                updated += 1
        output.append(cloned)
    return output, {"relation_schema_type_inferred_nodes": updated}


def _apply_equivalence_types(nodes, triples):
    """Propagate strong non-CONCEPT types across alias/apposition relations."""
    from . import graph_builder as gb

    output = [dict(node) for node in nodes]
    node_by_key = {}
    for node in output:
        values = [node.get("name", ""), node.get("canonical_name", "")]
        values.extend(node.get("aliases", []) or [])
        for value in values:
            key = gb.canonical_phrase(value)
            if key:
                node_by_key[key] = node

    updated = 0
    for triple in triples:
        relation = gb.normalize_predicate(
            triple.get("predicate", ""),
            triple.get("object", ""),
            triple.get("evidence", ""),
        )
        if relation not in {"alias_of", "apposition"}:
            continue
        left = node_by_key.get(gb.canonical_phrase(triple.get("subject", "")))
        right = node_by_key.get(gb.canonical_phrase(triple.get("object", "")))
        if left is None or right is None:
            continue
        left_type = gb.graph_type_bucket(left.get("type"))
        right_type = gb.graph_type_bucket(right.get("type"))
        if left_type == "CONCEPT" and right_type != "CONCEPT":
            _add_type_vote(left, right.get("type"), 0.92, source="relation", relation=relation, evidence=triple.get("evidence", ""))
            updated += 1
        elif right_type == "CONCEPT" and left_type != "CONCEPT":
            _add_type_vote(right, left.get("type"), 0.92, source="relation", relation=relation, evidence=triple.get("evidence", ""))
            updated += 1
    return output, {"equivalence_type_inferred_nodes": updated}


def _apply_triple_node_support(nodes, triples):
    from . import graph_builder as gb

    endpoint_keys = _triple_endpoint_keys(triples)
    endpoint_scores = _triple_endpoint_scores(triples)
    supported = 0
    removed_keybert_only = 0
    removed_unsupported_non_entity = 0
    kept_repeated_entities = 0
    kept_grounded_mentions = 0
    isolated_nodes = []
    output = []
    for node in nodes:
        node = dict(node)
        sources = set(node.get("candidate_sources", []) or [])
        edge_support = _node_triple_endpoint_support(node, endpoint_scores)
        if edge_support <= 0.0 and _node_matches_triple_endpoint(node, endpoint_keys):
            edge_support = max(float(node.get("edge_support", 0.0)), 0.35)
        node["edge_support"] = edge_support
        if edge_support:
            supported += 1
            quality = float(node.get("quality_score", 0.0))
            final_score = (
                0.35 * quality
                + 0.20 * _node_source_reliability(node)
                + 0.30 * edge_support
                + 0.15 * _node_mention_support(node)
            )
            node["final_score"] = max(float(node.get("final_score", 0.0)), max(0.0, min(1.0, final_score)))
        elif sources == {"keybert"}:
            removed_keybert_only += 1
            isolated_nodes.append(_isolated_node_summary(node, "keybert_without_edge_support"))
            continue
        elif _is_repeated_important_named_entity(node):
            kept_repeated_entities += 1
        elif node.get("grounded_mention"):
            node["isolated_grounded_mention"] = True
            kept_grounded_mentions += 1
        else:
            removed_unsupported_non_entity += 1
            isolated_nodes.append(_isolated_node_summary(node, "isolated_without_edge_support"))
            continue
        output.append(node)
    return output, {
        "triple_supported_nodes": supported,
        "kept_repeated_important_entities": kept_repeated_entities,
        "kept_grounded_mentions_without_triples": kept_grounded_mentions,
        "removed_keybert_only_nodes_without_triples": removed_keybert_only,
        "removed_unsupported_non_entity_nodes_without_triples": removed_unsupported_non_entity,
        "isolated_candidate_nodes": isolated_nodes,
    }


def _combined_object_parts(text):
    from . import graph_builder as gb

    text = gb.normalize_space(text)
    if not gb.re.search(r"\b(?:and|or)\b|,", text, flags=gb.re.IGNORECASE):
        return set()
    parts = [
        gb.canonical_phrase(part)
        for part in gb.re.split(r"\s+\b(?:and|or)\b\s+|,", text, flags=gb.re.IGNORECASE)
    ]
    return {part for part in parts if part}


def _is_named_split_endpoint(text):
    """Keep individual named answers even when a coordinated list also exists."""
    from . import graph_builder as gb

    text = gb.normalize_space(text)
    doc = gb.cached_nlp(text)
    key = gb.canonical_phrase(text)
    named_labels = {"PERSON", "ORG", "GPE", "LOC", "FAC", "WORK_OF_ART", "PRODUCT", "EVENT"}
    if any(
        entity.label_ in named_labels and gb.canonical_phrase(entity.text) == key
        for entity in doc.ents
    ):
        return True
    lexical = [token for token in doc if not token.is_punct and not token.is_space]
    return len(lexical) >= 2 and all(token.pos_ == "PROPN" for token in lexical)


def _dedup_split_objects_when_combined_exists(triples):
    from . import graph_builder as gb

    combined_by_group = {}
    for triple in triples:
        parts = _combined_object_parts(triple.get("object", ""))
        if not parts:
            continue
        if "_combined" not in str(triple.get("source", "")) and len(parts) < 2:
            continue
        group = (
            gb.canonical_phrase(triple.get("subject", "")),
            gb.predicate_key(gb.normalize_predicate(triple.get("predicate", ""), triple.get("object", ""), triple.get("evidence", ""))),
            gb.canonical_phrase(triple.get("evidence", "")),
            bool(triple.get("negated")),
            bool(triple.get("attribution") or triple.get("attributed")),
        )
        combined_by_group.setdefault(group, []).append((triple, parts))

    if not combined_by_group:
        return triples, 0

    output = []
    removed = 0
    for triple in triples:
        if _is_named_split_endpoint(triple.get("object", "")):
            output.append(triple)
            continue
        group = (
            gb.canonical_phrase(triple.get("subject", "")),
            gb.predicate_key(gb.normalize_predicate(triple.get("predicate", ""), triple.get("object", ""), triple.get("evidence", ""))),
            gb.canonical_phrase(triple.get("evidence", "")),
            bool(triple.get("negated")),
            bool(triple.get("attribution") or triple.get("attributed")),
        )
        object_key = gb.canonical_phrase(triple.get("object", ""))
        split_is_covered = False
        for combined, parts in combined_by_group.get(group, []):
            if combined is triple:
                continue
            if object_key in parts and float(combined.get("score", 0.0)) >= float(triple.get("score", 0.0)) - 0.05:
                split_is_covered = True
                break
        if split_is_covered:
            removed += 1
            continue
        output.append(triple)
    return output, removed


def _descriptor_alias_key(text):
    from . import graph_builder as gb

    key = gb.canonical_phrase(text)
    key = gb.re.sub(r"^(?:the|a|an)\s+", "", key, flags=gb.re.IGNORECASE)
    key = gb.re.sub(r"^\d+\s+story\s+", "", key, flags=gb.re.IGNORECASE)
    key = gb.re.sub(r"^(?:artist|architect|author|designer|creator)\s+", "", key, flags=gb.re.IGNORECASE)
    return gb.normalize_space(key)


def _dedup_alias_variant_triples(triples):
    """Keep the highest-score triple when endpoints differ only by descriptors."""
    from . import graph_builder as gb
    from .semantic_validation import relation_family_key

    merged = {}
    order = []
    for triple in triples:
        key = (
            _descriptor_alias_key(triple.get("subject", "")),
            relation_family_key(triple.get("predicate", ""), triple.get("evidence", "")),
            _descriptor_alias_key(triple.get("object", "")),
            gb.canonical_phrase(triple.get("evidence", "")),
            bool(triple.get("negated")),
            bool(triple.get("attribution") or triple.get("attributed")),
        )
        if key not in merged:
            merged[key] = triple
            order.append(key)
            continue
        current = merged[key]
        if float(triple.get("score", 0.0)) > float(current.get("score", 0.0)):
            merged[key] = triple
    output = [merged[key] for key in order]
    return output, len(triples) - len(output)


def assemble_nodes(candidates, min_score=0.35):
    """Convert scored node candidates into merged node payloads."""
    from . import graph_builder as gb

    nodes = {}
    kept = 0
    for candidate in candidates:
        if not candidate.valid or candidate.final_score < min_score:
            continue
        kept += 1
        phrase = (
            gb.normalize_space(candidate.text)
            if candidate.features.get("preserve_endpoint_span")
            else gb.normalize_entity_boundary_text(candidate.text, candidate.sentence)
        )
        classification_context = candidate.sentence or phrase
        node_type = gb.normalize_spacy_entity_label(phrase, candidate.normalized_label, classification_context)
        canonical = gb.canonical_phrase(phrase)
        node_id = gb.canonical_id(canonical)
        if node_id not in nodes:
            node_score = max(
                float(candidate.keybert_score),
                float(candidate.scores.get("supporting_triple_score", candidate.final_score)),
            )
            nodes[node_id] = {
                "id": node_id,
                "name": phrase,
                "canonical_name": canonical,
                "type": node_type,
                "score": float(node_score),
                "quality_score": float(candidate.scores.get("node_quality", candidate.final_score)),
                "final_score": float(candidate.final_score),
                "aliases": set(),
                "contexts": [],
                "candidate_sources": set(),
                "source_counts": {},
                "candidate_scores": [],
                "type_votes": {},
                "_type_vote_records": {},
                "grounded_mention": False,
            }
        node = nodes[node_id]
        _add_type_vote(
            node,
            node_type,
            max(float(candidate.final_score), TYPE_VOTE_PRIOR.get(node_type, 0.50)),
            source=candidate.source,
            relation="candidate",
            evidence=candidate.sentence,
        )
        node_score = max(
            float(candidate.keybert_score),
            float(candidate.scores.get("supporting_triple_score", candidate.final_score)),
        )
        node["score"] = max(float(node.get("score", 0.0)), float(node_score))
        node["quality_score"] = max(float(node.get("quality_score", 0.0)), float(candidate.scores.get("node_quality", candidate.final_score)))
        node["final_score"] = max(float(node.get("final_score", 0.0)), float(candidate.final_score))
        node["aliases"].add(phrase)
        node["candidate_sources"].add(candidate.source)
        node["source_counts"][candidate.source] = int(node["source_counts"].get(candidate.source, 0)) + 1
        node["candidate_scores"].append(dict(candidate.scores))
        node["grounded_mention"] = bool(
            node.get("grounded_mention") or candidate.features.get("grounded_mention")
        )
        if candidate.sentence and candidate.sentence not in node["contexts"]:
            node["contexts"].append(candidate.sentence)
        if node["type"] == "CONCEPT" and node_type != "CONCEPT":
            node["type"] = node_type

    result = []
    for node in nodes.values():
        node["aliases"] = sorted(node["aliases"], key=str.casefold)
        node["candidate_sources"] = sorted(node["candidate_sources"])
        result.append(node)
    return result, {"scored_nodes_kept": kept, "assembled_nodes": len(result)}


def assemble_triples(candidates, min_score=0.35):
    """Convert scored triple candidates into deduplicated triple payloads."""
    from . import graph_builder as gb
    from .pipeline_config import contextual_relation_entry, get_relation_registry

    triples = []
    kept = 0
    relation_registry_version = get_relation_registry().get("version", "")
    for candidate in candidates:
        if not candidate.valid:
            continue
        if candidate.final_score < min_score:
            continue
        if candidate.features.get("preserve_subject_span"):
            subject = gb.normalize_space(candidate.features.get("aligned_subject", candidate.subject_text))
        else:
            subject = gb.normalize_entity_boundary_text(
                candidate.features.get("aligned_subject", candidate.subject_text),
                candidate.evidence,
            )
        if candidate.features.get("preserve_object_span"):
            object_text = gb.normalize_space(candidate.features.get("aligned_object", candidate.object_text))
        else:
            object_text = gb.normalize_entity_boundary_text(
                candidate.features.get("aligned_object", candidate.object_text),
                candidate.evidence,
            )
        predicate_input = candidate.features.get("assembled_predicate", candidate.predicate_text)
        observed_predicate = gb.normalize_predicate(
            predicate_input,
            object_text,
            candidate.evidence,
        )
        relation_meta = contextual_relation_entry(
            observed_predicate,
            object_text=object_text,
            evidence=candidate.evidence,
        )
        predicate = str(relation_meta.get("canonical_id") or "open_relation")
        answer_type_hint = str(candidate.features.get("answer_type_hint", "")).upper()
        literal_value_type = _literal_value_type({
            "predicate": predicate,
            "object": object_text,
            "evidence": candidate.evidence,
        })
        if not literal_value_type and answer_type_hint in {
            "DATE_TIME", "NUMBER", "PERCENT", "DURATION", "DIRECTION", "FREQUENCY"
        }:
            literal_value_type = answer_type_hint
        kept += 1
        triples.append({
            "subject": subject,
            "subject_type": str(candidate.features.get("subject_type", "")).upper(),
            "predicate": predicate,
            "observed_predicate": observed_predicate,
            "canonical_relation": predicate,
            "relation_family": relation_meta.get("family", ""),
            "relation_registry_version": relation_registry_version,
            "open_relation": bool(relation_meta.get("open_relation")),
            "object": object_text,
            "literal": bool(literal_value_type),
            "literal_value_type": literal_value_type,
            "object_type": literal_value_type or str(candidate.features.get("object_type", "")).upper(),
            "evidence": candidate.evidence,
            "confidence": float(candidate.scores.get("raw_confidence", candidate.raw_confidence)),
            "score": float(candidate.final_score),
            "source": candidate.source,
            "source_family": candidate.scores.get("source_family", candidate.features.get("source_family", "")),
            "pattern_id": candidate.scores.get("pattern_id", candidate.features.get("pattern_id", "")),
            "negated": bool(candidate.features.get("negated")),
            "modal": bool(candidate.features.get("modal")),
            "modal_source": candidate.features.get("modal_source", ""),
            "attribution": bool(candidate.features.get("attribution")),
            "attributed": bool(candidate.features.get("attribution")),
            "attribution_source": candidate.features.get("attribution_source", ""),
            "predicate_surface": candidate.features.get("predicate_surface", candidate.predicate_text),
            "predicate_lemma": candidate.features.get("predicate_lemma", predicate.replace("_", " ")),
            "answer_type_hint": answer_type_hint,
            "relation_grounding": dict(candidate.features.get("relation_grounding", {}) or {}),
            "subject_span": candidate.features.get("subject_span"),
            "object_span": candidate.features.get("object_span"),
            "score_features": dict(candidate.scores),
        })

    before_combined_dedup = len(triples)
    triples, split_deduped = _dedup_split_objects_when_combined_exists(triples)
    before_exact_dedup = len(triples)
    triples = gb.deduplicate_triples(triples)
    exact_deduped = before_exact_dedup - len(triples)
    triples, alias_variant_deduped = _dedup_alias_variant_triples(triples)
    return triples, {
        "validated_triples": kept,
        "deduplicated_split_object_triples": split_deduped,
        "deduplicated_exact_triples": exact_deduped,
        "deduplicated_alias_variant_triples": alias_variant_deduped,
        "deduplicated_triples": before_combined_dedup - len(triples),
        "total_triples": len(triples),
    }


def assemble_linked_nodes(nodes, threshold=0.86):
    """Cluster node payloads after link candidate validation and scoring."""
    from . import graph_builder as gb

    threshold = max(float(threshold), 0.90)
    clean_nodes, candidates = generate_link_candidates(nodes, threshold=threshold)
    if len(clean_nodes) < 2:
        return clean_nodes, {
            "generated_links": len(candidates),
            "validated_links": 0,
            "scored_links_kept": 0,
            "assembled_node_clusters": len(clean_nodes),
        }

    parent = list(range(len(clean_nodes)))
    rank = [0] * len(parent)

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left, right):
        left_root, right_root = find(left), find(right)
        if left_root == right_root:
            return
        if rank[left_root] < rank[right_root]:
            parent[left_root] = right_root
        elif rank[left_root] > rank[right_root]:
            parent[right_root] = left_root
        else:
            parent[right_root] = left_root
            rank[left_root] += 1

    valid_links = 0
    kept_links = 0
    for candidate in candidates:
        left = clean_nodes[candidate.left_index]
        right = clean_nodes[candidate.right_index]
        validate_link(candidate, left, right)
        if not candidate.valid:
            continue
        valid_links += 1
        score_link(candidate)
        if candidate.final_score >= threshold or candidate.source in {
            "exact_surface",
            "exact_canonical",
            "article_or_possessive_alias",
            "type_suffix_alias",
            "acronym",
        }:
            kept_links += 1
            if candidate.source != "embedding_similarity_90":
                union(candidate.left_index, candidate.right_index)

    clusters = {}
    for index, node in enumerate(clean_nodes):
        clusters.setdefault(find(index), []).append(node)

    merged_nodes = []
    for cluster in clusters.values():
        cluster = sorted(
            cluster,
            key=lambda node: (
                gb.graph_type_bucket(node.get("type")) == "CONCEPT",
                -float(node.get("final_score", node.get("quality_score", 0.0))),
                len(node.get("name", "")),
            ),
        )
        merged = dict(cluster[0])
        for node in cluster[1:]:
            merged = gb.merge_node_payload(merged, node)
        merged["aliases"] = sorted({gb.normalize_space(a) for a in merged.get("aliases", []) if gb.normalize_space(a)}, key=str.casefold)
        merged["contexts"] = list(dict.fromkeys(merged.get("contexts", [])))
        merged["frequency"] = len(merged["contexts"])
        merged_nodes.append(merged)

    return merged_nodes, {
        "generated_links": len(candidates),
        "validated_links": valid_links,
        "scored_links_kept": kept_links,
        "assembled_node_clusters": len(merged_nodes),
        "entity_resolution_threshold": threshold,
    }


def _mark_entity_node(node):
    from . import graph_builder as gb

    node = dict(node)
    original_name = gb.normalize_space(node.get("name", ""))
    cleaned_name = gb.normalize_entity_boundary_text(original_name, " ".join(node.get("contexts", []) or []))
    if cleaned_name and cleaned_name != original_name:
        aliases = set(node.get("aliases", []) or [])
        aliases.add(original_name)
        aliases.add(cleaned_name)
        canonical = gb.canonical_phrase(cleaned_name)
        node["id"] = gb.canonical_id(canonical)
        node["name"] = cleaned_name
        node["canonical_name"] = canonical
        node["aliases"] = sorted(aliases, key=str.casefold)
    node.setdefault("graph_level", "entity")
    node.setdefault("node_kind", "entity")
    node.setdefault("schema_role", "entity")
    return node


def _topic_payload(topic, rank):
    from . import graph_builder as gb

    phrase = gb.normalize_space(topic)
    canonical = gb.canonical_phrase(phrase)
    return {
        "id": "topic__" + gb.canonical_id(canonical),
        "name": phrase,
        "canonical_name": canonical,
        "type": "TOPIC",
        "graph_level": "topic",
        "node_kind": "topic",
        "schema_role": "concept_topic",
        "score": max(0.35, 1.0 - 0.03 * int(rank)),
        "quality_score": 1.0,
        "final_score": max(0.35, 1.0 - 0.03 * int(rank)),
        "aliases": [phrase],
        "contexts": [],
        "candidate_sources": ["keybert"],
        "source_counts": {"keybert": 1},
        "type_votes": {"TOPIC": 1.0},
        "topic_rank": int(rank),
    }


def _topic_match_score(entity, topic):
    from . import graph_builder as gb

    topic_text = gb.normalize_space(topic.get("name", ""))
    if not topic_text:
        return 0.0
    haystack = " ".join([
        entity.get("name", ""),
        entity.get("canonical_name", ""),
        " ".join(entity.get("aliases", []) or []),
        " ".join(entity.get("contexts", [])[:2] if isinstance(entity.get("contexts", []), list) else []),
    ])
    overlap = gb.keyword_overlap_score(haystack, [topic_text])
    if gb.normalize_space(topic_text).casefold() in gb.normalize_space(haystack).casefold():
        overlap = max(overlap, 1.0)
    return float(overlap)


def _add_topic_layer(graph, node_pool, topics):
    from . import graph_builder as gb

    topic_values = []
    seen = set()
    for topic in list(topics or [])[:12]:
        phrase = gb.normalize_space(topic)
        if not phrase:
            continue
        canonical = gb.canonical_phrase(phrase)
        if canonical in seen:
            continue
        seen.add(canonical)
        topic_values.append(phrase)

    topic_nodes_added = 0
    topic_edges_added = 0
    for rank, topic in enumerate(topic_values, start=1):
        topic_node = _topic_payload(topic, rank)
        topic_id = topic_node["id"]
        if topic_id not in graph:
            graph.add_node(topic_id, **topic_node)
            topic_nodes_added += 1
        for entity in node_pool:
            entity_id = entity.get("id", "")
            if entity_id not in graph:
                continue
            if graph.nodes[entity_id].get("graph_level") != "entity":
                continue
            score = _topic_match_score(graph.nodes[entity_id], topic_node)
            if score < 0.15:
                continue
            edge_key = "belongs_to_topic__" + topic_id
            if graph.has_edge(entity_id, topic_id, key=edge_key):
                continue
            graph.add_edge(
                entity_id,
                topic_id,
                key=edge_key,
                predicate="belongs_to_topic",
                edge_role="topic_membership",
                graph_level="entity_to_topic",
                weight=0.1,
                confidence=round(score, 4),
                score=round(0.1 * score, 4),
                sources=["keybert"],
                evidence=[],
            )
            topic_edges_added += 1
    graph.graph["topic_nodes"] = topic_nodes_added
    graph.graph["topic_edges"] = topic_edges_added
    return {"topic_nodes": topic_nodes_added, "topic_edges": topic_edges_added}


def _add_levi_relation_node(graph, source, target, edge_key, triple, evidence_values, source_values):
    from . import graph_builder as gb

    relation_id = "rel__" + gb.canonical_id("__".join([
        source,
        str(edge_key),
        target,
        gb.canonical_phrase(" ".join(evidence_values[:1])),
    ]))
    predicate = triple.get("predicate", "")
    triple_provenance = provenance_fields(triple)
    if relation_id not in graph:
        graph.add_node(
            relation_id,
            id=relation_id,
            name=predicate,
            canonical_name=gb.canonical_phrase(predicate),
            type="RELATION",
            graph_level="relation",
            node_kind="relation",
            schema_role="levi_relation",
            predicate=predicate,
            subject=triple.get("subject", ""),
            object=triple.get("object", ""),
            source_entity=source,
            target_entity=target,
            confidence=triple.get("confidence", 0.0),
            score=float(triple.get("score", triple.get("confidence", 0.0))),
            quality_score=1.0,
            final_score=float(triple.get("score", triple.get("confidence", 0.0))),
            sources=source_values or ["unknown"],
            evidence=evidence_values,
            aliases=[predicate],
            contexts=evidence_values,
            candidate_sources=source_values or ["unknown"],
            source_counts={source: 1 for source in (source_values or ["unknown"])},
            **triple_provenance,
        )
    else:
        node = graph.nodes[relation_id]
        node["score"] = max(float(node.get("score", 0.0)), float(triple.get("score", triple.get("confidence", 0.0))))
        node["confidence"] = max(float(node.get("confidence", 0.0)), float(triple.get("confidence", 0.0)))
        node["evidence"] = list(dict.fromkeys(list(node.get("evidence", []) or []) + evidence_values))
        node["contexts"] = list(dict.fromkeys(list(node.get("contexts", []) or []) + evidence_values))
        _merge_graph_provenance(node, triple_provenance)

    in_key = "levi_subject__" + relation_id
    out_key = "levi_object__" + relation_id
    if not graph.has_edge(source, relation_id, key=in_key):
        graph.add_edge(
            source,
            relation_id,
            key=in_key,
            predicate="has_relation",
            edge_role="levi_subject",
            graph_level="entity_to_relation",
            weight=1,
            confidence=triple.get("confidence", 0.0),
            score=float(triple.get("score", triple.get("confidence", 0.0))),
            sources=source_values or ["unknown"],
            evidence=evidence_values,
            **triple_provenance,
        )
    if not graph.has_edge(relation_id, target, key=out_key):
        graph.add_edge(
            relation_id,
            target,
            key=out_key,
            predicate="relation_object",
            edge_role="levi_object",
            graph_level="relation_to_entity",
            weight=1,
            confidence=triple.get("confidence", 0.0),
            score=float(triple.get("score", triple.get("confidence", 0.0))),
            sources=source_values or ["unknown"],
            evidence=evidence_values,
            **triple_provenance,
        )
    return relation_id


def assemble_graph(nodes, triples, topics=None):
    """Build the final MultiDiGraph from node and triple payloads."""
    from . import graph_builder as gb

    def ensure_graph_node(node):
        node_id = node["id"]
        if node_id in graph:
            # Relation-slot typing is applied after the initial node pool has
            # been copied into the graph.  Synchronize the corrected vote state
            # without merging the same candidate counts a second time.
            current = graph.nodes[node_id]
            for key in ("type", "type_votes", "_type_vote_records"):
                if key in node:
                    current[key] = node[key]
            return node_id
        return gb.merge_node(graph, node)

    graph = gb.nx.MultiDiGraph()
    graph.graph["literal_edges"] = []
    graph.graph["schema"] = {
        "graph_type": "claim_first_question_ready_multidigraph",
        "node_levels": ["entity", "topic", "relation", "event"],
        "claim_store": "grounded_support_with_target_eligibility",
        "topic_edge": "belongs_to_topic",
        "levi_transform": True,
        "direct_fact_edges_retained_for_mcq": True,
        "support_only_edges_use_direct_projection": True,
        "evidence_provenance": "document_sentence_v1",
    }
    nodes, literal_node_stats = _remove_literal_only_nodes(nodes, triples)
    nodes, type_stats = _apply_instance_of_types(nodes, triples)
    nodes, relation_schema_type_stats = _apply_relation_schema_types(nodes, triples)
    nodes, equivalence_type_stats = _apply_equivalence_types(nodes, triples)
    nodes, support_stats = _apply_triple_node_support(nodes, triples)
    node_pool, link_stats = assemble_linked_nodes(nodes, threshold=gb.ENTITY_LINK_SIM_THRESHOLD)
    node_pool = [_mark_entity_node(node) for node in node_pool]
    for node in node_pool:
        gb.merge_node(graph, node)

    def endpoint_supported_by_evidence(phrase, evidence):
        phrase = gb.normalize_space(phrase).casefold()
        evidence = gb.normalize_space(evidence).casefold()
        return bool(phrase and evidence and phrase in evidence)

    def node_exactly_represents(phrase, node):
        phrase = gb.normalize_entity_boundary_text(phrase)
        phrase_canonical = gb.canonical_phrase(phrase)
        return bool(phrase_canonical and gb.exact_node_match(phrase_canonical, node))

    def resolve_endpoint_node(phrase, evidence, triple):
        matched_node = gb.match_node(phrase, node_pool)
        if matched_node is not None and node_exactly_represents(phrase, matched_node):
            return matched_node
        if matched_node is not None and not endpoint_supported_by_evidence(phrase, evidence):
            return matched_node

        fallback_node = gb.make_fallback_node(phrase, evidence, supporting_triple=triple)
        for existing_node in node_pool:
            if node_exactly_represents(fallback_node.get("name", ""), existing_node):
                return existing_node
        fallback_node = _mark_entity_node(fallback_node)
        node_pool.append(fallback_node)
        return fallback_node

    def apply_relation_slot_type(node, triple, side):
        relation_info = canonical_relation(triple.get("predicate", ""))
        schema_key = "relation_domain" if side == "subject" else "relation_range"
        expected = {
            gb.graph_type_bucket(value)
            for value in relation_info.get(schema_key, []) or []
        }
        expected -= {"CONCEPT", "ENTITY", "UNKNOWN", "DATE_TIME", "NUMBER"}
        if len(expected) != 1:
            return node
        return _add_type_vote(
            node,
            next(iter(expected)),
            4.0,
            source="validated_relation_schema_runtime",
            relation=relation_info.get("canonical_relation", triple.get("predicate", "")),
            evidence=triple.get("evidence", ""),
        )

    assembled_edges = 0
    target_eligible_edges = 0
    support_only_edges = 0
    skipped_self_loops = 0
    levi_relation_nodes = set()
    for triple in triples:
        mcq_target_eligible = bool(triple.get("mcq_target_eligible", True))
        canonical_predicate = triple["predicate"]
        graph_predicate = (
            canonical_predicate
            if mcq_target_eligible
            else triple.get("observed_predicate", "") or canonical_predicate
        )
        subject_node = resolve_endpoint_node(triple["subject"], triple["evidence"], triple)
        subject_node = apply_relation_slot_type(subject_node, triple, "subject")

        literal_value_type = _literal_value_type(triple)
        if literal_value_type:
            source = ensure_graph_node(subject_node)
            evidence_values = list(triple.get("evidence_list", [triple["evidence"]]))
            evidence_values = [value for value in evidence_values if value]
            source_values = [value for value in str(triple.get("source", "unknown")).split("+") if value]
            literal_key = (
                source,
                gb.canonical_id(graph_predicate),
                gb.normalize_space(triple.get("object", "")).casefold(),
                tuple(evidence_values),
            )
            existing = {
                (
                    edge.get("source"),
                    edge.get("key"),
                    gb.normalize_space(edge.get("object", "")).casefold(),
                    tuple(edge.get("evidence", [])),
                )
                for edge in graph.graph.get("literal_edges", [])
            }
            if literal_key not in existing:
                graph.graph.setdefault("literal_edges", []).append({
                    "source": source,
                    "target": "",
                    "key": gb.canonical_id(graph_predicate),
                    "predicate": graph_predicate,
                    "observed_predicate": triple.get("observed_predicate", triple["predicate"]),
                    **canonical_relation(canonical_predicate),
                    "subject": triple.get("subject", ""),
                    "object": triple.get("object", ""),
                    "object_type": "DATE_TIME" if literal_value_type in {"DATE_TIME", "FREQUENCY"} else literal_value_type,
                    "literal_value_type": literal_value_type,
                    "weight": 1,
                    "confidence": triple["confidence"],
                    "score": float(triple.get("score", triple["confidence"])),
                    "sources": source_values or ["unknown"],
                    "evidence": evidence_values or [triple["evidence"]],
                    "negated": bool(triple.get("negated")),
                    "modal": bool(triple.get("modal")),
                    "modal_source": triple.get("modal_source", ""),
                    "attribution": bool(triple.get("attribution") or triple.get("attributed")),
                    "attributed": bool(triple.get("attributed") or triple.get("attribution")),
                    "attribution_source": triple.get("attribution_source", ""),
                    "predicate_surface": triple.get("predicate_surface", ""),
                    "predicate_lemma": triple.get("predicate_lemma", ""),
                    "relation_grounding": triple.get("relation_grounding", {}),
                    "subject_span": triple.get("subject_span"),
                    "object_span": triple.get("object_span"),
                    "claim_id": triple.get("claim_id", ""),
                    "claim_status": triple.get("claim_status", ""),
                    "questionability_score": triple.get("questionability_score", triple.get("score", triple["confidence"])),
                    "claim_reasons": list(triple.get("claim_reasons", []) or []),
                    "graph_support_eligible": bool(triple.get("graph_support_eligible", True)),
                    "mcq_target_eligible": mcq_target_eligible,
                    "literal": True,
                    "edge_role": "literal",
                    "graph_level": "entity_to_literal",
                    **provenance_fields(triple),
                })
                assembled_edges += 1
                if mcq_target_eligible:
                    target_eligible_edges += 1
                else:
                    support_only_edges += 1
            continue

        object_node = resolve_endpoint_node(triple["object"], triple["evidence"], triple)
        object_node = apply_relation_slot_type(object_node, triple, "object")

        if gb.normalize_predicate(triple.get("predicate", ""), triple.get("object", ""), triple.get("evidence", "")) == "instance_of":
            inferred_type = _type_from_instance_object(triple.get("object", ""))
            if inferred_type:
                subject_node = _add_type_vote(
                    subject_node,
                    inferred_type,
                    0.95,
                    source=triple.get("source", "triple"),
                    relation="instance_of",
                    evidence=triple.get("evidence", ""),
                )

        source = ensure_graph_node(subject_node)
        target = ensure_graph_node(object_node)
        if source == target:
            skipped_self_loops += 1
            continue

        edge_key = gb.canonical_id(graph_predicate)
        evidence_values = list(triple.get("evidence_list", [triple["evidence"]]))
        evidence_values = [value for value in evidence_values if value]
        source_values = [value for value in str(triple.get("source", "unknown")).split("+") if value]
        if graph.has_edge(source, target, key=edge_key):
            edge = graph[source][target][edge_key]
            edge["weight"] += 1
            edge["evidence"] = list(dict.fromkeys(edge["evidence"] + evidence_values))
            edge["sources"] = sorted(set(edge.get("sources", [])) | set(source_values or ["unknown"]))
            edge["confidence"] = max(float(edge.get("confidence", 0.0)), float(triple["confidence"]))
            edge["score"] = max(float(edge.get("score", 0.0)), float(triple.get("score", triple["confidence"])))
            edge["negated"] = bool(edge.get("negated") or triple.get("negated"))
            edge["modal"] = bool(edge.get("modal") or triple.get("modal"))
            edge["attribution"] = bool(edge.get("attribution") or triple.get("attribution") or triple.get("attributed"))
            edge["attributed"] = bool(edge.get("attributed") or triple.get("attributed") or triple.get("attribution"))
            if not edge.get("predicate_lemma"):
                edge["predicate_lemma"] = triple.get("predicate_lemma", "")
            if not edge.get("predicate_surface"):
                edge["predicate_surface"] = triple.get("predicate_surface", "")
            observed = triple.get("observed_predicate", triple["predicate"])
            edge["observed_predicates"] = list(dict.fromkeys(
                list(edge.get("observed_predicates", []) or [])
                + [value for value in [edge.get("observed_predicate", ""), observed] if value]
            ))
            edge["observed_predicate"] = edge["observed_predicates"][0]
            if not edge.get("relation_grounding"):
                edge["relation_grounding"] = triple.get("relation_grounding", {})
            if triple.get("modal_source") and not edge.get("modal_source"):
                edge["modal_source"] = triple.get("modal_source", "")
            if triple.get("attribution_source") and not edge.get("attribution_source"):
                edge["attribution_source"] = triple.get("attribution_source", "")
            if triple.get("claim_id") and not edge.get("claim_id"):
                edge["claim_id"] = triple.get("claim_id", "")
            edge["claim_status"] = triple.get("claim_status", edge.get("claim_status", ""))
            edge["questionability_score"] = max(
                float(edge.get("questionability_score", edge.get("score", 0.0)) or 0.0),
                float(triple.get("questionability_score", triple.get("score", triple["confidence"])) or 0.0),
            )
            edge["claim_reasons"] = list(dict.fromkeys(list(edge.get("claim_reasons", []) or []) + list(triple.get("claim_reasons", []) or [])))
            edge["graph_support_eligible"] = bool(
                edge.get("graph_support_eligible", True)
                or triple.get("graph_support_eligible", True)
            )
            edge["mcq_target_eligible"] = bool(
                edge.get("mcq_target_eligible", False) or mcq_target_eligible
            )
            edge.setdefault("edge_role", "fact_relation")
            edge.setdefault("graph_level", "entity_to_entity")
            edge.setdefault("graph_projection", "direct_compat")
            edge.update(canonical_relation(canonical_predicate))
            _merge_graph_provenance(edge, triple)
        else:
            graph.add_edge(
                source,
                target,
                key=edge_key,
                predicate=graph_predicate,
                observed_predicate=triple.get("observed_predicate", triple["predicate"]),
                observed_predicates=[triple.get("observed_predicate", triple["predicate"])],
                **canonical_relation(canonical_predicate),
                subject=triple.get("subject", ""),
                object=triple.get("object", ""),
                weight=1,
                confidence=triple["confidence"],
                score=float(triple.get("score", triple["confidence"])),
                sources=source_values or ["unknown"],
                evidence=evidence_values or [triple["evidence"]],
                negated=bool(triple.get("negated")),
                modal=bool(triple.get("modal")),
                modal_source=triple.get("modal_source", ""),
                attribution=bool(triple.get("attribution") or triple.get("attributed")),
                attributed=bool(triple.get("attributed") or triple.get("attribution")),
                attribution_source=triple.get("attribution_source", ""),
                predicate_surface=triple.get("predicate_surface", ""),
                predicate_lemma=triple.get("predicate_lemma", ""),
                relation_grounding=triple.get("relation_grounding", {}),
                subject_span=triple.get("subject_span"),
                object_span=triple.get("object_span"),
                claim_id=triple.get("claim_id", ""),
                claim_status=triple.get("claim_status", ""),
                questionability_score=triple.get("questionability_score", triple.get("score", triple["confidence"])),
                claim_reasons=list(triple.get("claim_reasons", []) or []),
                graph_support_eligible=bool(triple.get("graph_support_eligible", True)),
                mcq_target_eligible=mcq_target_eligible,
                edge_role="fact_relation",
                graph_level="entity_to_entity",
                graph_projection="direct_compat",
                **provenance_fields(triple),
            )
        if mcq_target_eligible:
            levi_relation_nodes.add(
                _add_levi_relation_node(
                    graph,
                    source,
                    target,
                    edge_key,
                    triple,
                    evidence_values,
                    source_values,
                )
            )
            target_eligible_edges += 1
        else:
            support_only_edges += 1
        assembled_edges += 1

    topic_stats = _add_topic_layer(graph, node_pool, topics or [])
    stats = dict(literal_node_stats)
    stats.update(type_stats)
    stats.update(relation_schema_type_stats)
    stats.update(equivalence_type_stats)
    stats.update(support_stats)
    stats.update(link_stats)
    stats.update(topic_stats)
    stats.update({
        "assembled_edges": assembled_edges,
        "target_eligible_edges": target_eligible_edges,
        "support_only_edges": support_only_edges,
        "levi_relation_nodes": len(levi_relation_nodes),
        "skipped_self_loop_edges": skipped_self_loops,
        "final_nodes": graph.number_of_nodes(),
        "final_edges": graph.number_of_edges() + len(graph.graph.get("literal_edges", [])),
        "literal_edges": len(graph.graph.get("literal_edges", [])),
    })
    return graph, stats
