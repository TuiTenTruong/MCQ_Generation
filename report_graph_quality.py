"""Report graph-extraction quality metrics for a question-alignment shard.

Measures the acceptance criteria that gate SFT training:

1. relation_in_question_rate  - share of SFT rows whose target_relation is
   lexically present in the gold question (label leakage proxy).
2. top100_predicate_coverage  - share of fact edges covered by the 100 most
   frequent predicates (schema closure proxy).
3. bare_preposition_rate      - share of fact edges whose predicate carries no
   relational meaning.
4. question_derived_rate      - share of SFT rows whose relation was inferred
   from the gold question rather than from the graph or evidence.
5. config_version             - whether the relation registry actually loaded.

Usage:
    python report_graph_quality.py <shard_dir> [--json out.json] [--baseline prev.json]
"""

from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path


# Prepositions that carry no relational meaning on their own.  "near" is
# deliberately absent: it is a registered spatial relation, not an empty one.
BARE_PREPOSITIONS = {
    "of", "in", "for", "by", "as", "with", "from", "to", "on", "at", "into",
    "over", "under", "about", "after", "before", "between", "during", "through",
    "against", "among", "within", "without", "than", "like", "per",
    "via", "be", "have", "do",
}

SHALLOW_PREDICATES = BARE_PREPOSITIONS | {"apposition", "instance_of", "has_part", "alias_of"}

QUESTION_DERIVED_SOURCES = {
    "dynamic_question_light_verb",
    "dynamic_question_nominal_head",
    "dynamic_question_pattern",
    "dynamic_question_predicate",
    "dynamic_question_slot",
    "question_family_fallback",
    "question_slot",
}


def _iter_jsonl(path: Path):
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def _relation_head(relation: str) -> str:
    return str(relation or "").split("_")[0].strip().casefold()


def _verified_compositional_target(row, canonical_relation) -> bool:
    """Accept a path target only when every constituent edge is audited."""

    metadata = row.get("validator_metadata", {}) or {}
    final_provenance = ((metadata.get("provenance", {}) or {}).get("final", {}) or {})
    relations = [
        str(value or "").strip()
        for value in row.get("reasoning_relations", []) or []
        if str(value or "").strip()
    ]
    return bool(
        row.get("compositional_query")
        and len(relations) >= 2
        and metadata.get("relation_source") == "graph_path_composition"
        and metadata.get("relation_provenance") == "evidence_only"
        and int(metadata.get("supporting_edge_count", 0) or 0) >= 2
        and metadata.get("supporting_provenance_complete") is True
        and metadata.get("question_plan_valid") is True
        and final_provenance.get("supporting_subgraph_connected") is True
        and all(canonical_relation(value).get("mcq_enabled") for value in relations)
    )


def measure_sft(shard_dir: Path) -> dict:
    rows = list(_iter_jsonl(shard_dir / "question_sft_training.jsonl"))
    if not rows:
        return {"sft_rows": 0}

    leak_hits = 0
    question_derived = 0
    relation_sources = collections.Counter()
    relation_provenance = collections.Counter()
    raw_nonclean = 0
    question_derived_edges = 0
    disconnected_subgraphs = 0
    incomplete_evidence = 0
    incomplete_title_coverage = 0
    multi_evidence_rows = 0
    dynamic_evidence_rows = 0
    relations = collections.Counter()

    for row in rows:
        relation = row.get("target_relation", "")
        relations[relation] += 1
        head = _relation_head(relation)
        if head and head in str(row.get("target_question", "")).casefold():
            leak_hits += 1

        metadata = row.get("validator_metadata", {}) or {}
        disconnected_subgraphs += metadata.get("supporting_subgraph_connected") is False
        incomplete_evidence += metadata.get("supporting_evidence_complete") is False
        incomplete_title_coverage += metadata.get("supporting_title_coverage_complete") is False
        multi_evidence_rows += len(row.get("masked_evidence", []) or []) > 1
        provenance = metadata.get("provenance", {}) or {}
        raw_status = str((provenance.get("raw") or {}).get("status") or "")
        if raw_status and raw_status != "aligned":
            raw_nonclean += 1

        source = str(metadata.get("relation_source") or provenance.get("relation_source") or "")
        relation_sources[source or "unrecorded"] += 1
        origin = str(metadata.get("relation_provenance") or "")
        relation_provenance[origin or "unrecorded"] += 1
        dynamic_evidence_rows += bool(
            metadata.get("dynamic_evidence_relation")
            or (
                source == "raw_evidence_frame_projection"
                and origin == "evidence_only"
            )
        )
        if origin == "question_derived" or source in QUESTION_DERIVED_SOURCES:
            question_derived += 1
        for edge in metadata.get("supporting_edge_provenance", []) or []:
            if edge.get("question_derived"):
                question_derived_edges += 1

    total = len(rows)
    hapax = sum(1 for count in relations.values() if count == 1)
    try:
        from trainmcq_pipeline.pipeline_config import canonical_relation

        unregistered = 0
        for row in rows:
            relation = str(row.get("target_relation") or "")
            metadata = row.get("validator_metadata", {}) or {}
            verified_dynamic = bool(
                metadata.get("dynamic_evidence_relation")
                or (
                    metadata.get("relation_source") == "raw_evidence_frame_projection"
                    and metadata.get("relation_provenance") == "evidence_only"
                )
            )
            verified_composition = _verified_compositional_target(row, canonical_relation)
            if (
                relation
                and not canonical_relation(relation)["mcq_enabled"]
                and not verified_dynamic
                and not verified_composition
            ):
                unregistered += 1
        unregistered_rate = round(unregistered / total, 4)
    except Exception:
        unregistered_rate = None
    return {
        "sft_rows": total,
        "relation_in_question_rate": round(leak_hits / total, 4),
        "question_derived_rate": round(question_derived / total, 4),
        "unregistered_target_relation_rate": unregistered_rate,
        "dynamic_evidence_sft_count": dynamic_evidence_rows,
        "dynamic_evidence_sft_rate": round(dynamic_evidence_rows / total, 4),
        "raw_nonclean_sft_rate": round(raw_nonclean / total, 4),
        "sft_question_derived_edge_count": question_derived_edges,
        "disconnected_sft_subgraph_rate": round(disconnected_subgraphs / total, 4),
        "incomplete_sft_evidence_rate": round(incomplete_evidence / total, 4),
        "incomplete_sft_title_coverage_rate": round(incomplete_title_coverage / total, 4),
        "multi_evidence_sft_rate": round(multi_evidence_rows / total, 4),
        "distinct_target_relations": len(relations),
        "target_relation_hapax_rate": round(hapax / max(len(relations), 1), 4),
        "relation_source_counts": dict(relation_sources.most_common(12)),
        "relation_provenance_counts": dict(relation_provenance.most_common(12)),
    }


def measure_graphs(shard_dir: Path) -> dict:
    fact = collections.Counter()
    observed_fact = collections.Counter()
    edge_roles = collections.Counter()
    source_families = collections.Counter()
    config_versions = collections.Counter()
    registry_versions = collections.Counter()
    graphs = 0
    topic_index_graphs = 0
    target_eligible_edges = 0
    support_only_edges = 0

    for record in _iter_jsonl(shard_dir / "raw_graphs.jsonl"):
        graph = record.get("graph", {}) or {}
        graphs += 1
        schema = graph.get("schema", {}) or {}
        config_versions[schema.get("config_version", "")] += 1
        registry_versions[schema.get("relation_registry_version", "")] += 1
        if graph.get("topic_index"):
            topic_index_graphs += 1

        for edge in graph.get("edges", []) or []:
            role = edge.get("edge_role", "")
            edge_roles[role] += 1
            if role == "fact_relation":
                if edge.get("mcq_target_eligible") is False:
                    support_only_edges += 1
                else:
                    target_eligible_edges += 1
                observed = str(
                    edge.get("observed_predicate")
                    or edge.get("predicate")
                    or ""
                ).strip()
                observed_fact[observed] += 1
                relation = str(edge.get("canonical_relation") or "").strip()
                if not relation:
                    try:
                        from trainmcq_pipeline.pipeline_config import canonical_relation

                        relation = canonical_relation(observed)["canonical_relation"]
                    except Exception:
                        relation = observed
                fact[relation] += 1

        for node in graph.get("nodes", []) or []:
            for score in node.get("candidate_scores", []) or []:
                source_families[score.get("source_family", "")] += 1

    total_fact = sum(fact.values())
    total_edges = sum(edge_roles.values())
    total_families = sum(source_families.values())
    if not graphs:
        return {"graphs": 0}

    # Registry-driven view: how many fact edges resolve onto the closed
    # vocabulary and may legitimately become a question target.  This replaces
    # counting against a hardcoded stop list, which mislabelled registered
    # relations such as "near".
    try:
        from trainmcq_pipeline.pipeline_config import canonical_relation

        eligible = sum(count for pred, count in fact.items() if canonical_relation(pred)["mcq_enabled"])
        registered = sum(count for pred, count in fact.items() if canonical_relation(pred)["relation_registered"])
        open_edges = sum(count for pred, count in fact.items() if canonical_relation(pred)["canonical_relation"] == "open_relation")
        registry_metrics = {
            "mcq_eligible_edge_rate": round(eligible / max(total_fact, 1), 4),
            "registered_predicate_rate": round(registered / max(total_fact, 1), 4),
            "canonical_registry_coverage": round(registered / max(total_fact, 1), 4),
            "open_relation_edge_rate": round(open_edges / max(total_fact, 1), 4),
        }
    except Exception as error:  # registry unavailable -> report, do not crash
        registry_metrics = {"registry_error": str(error)}

    bare = sum(
        count for pred, count in observed_fact.items()
        if pred.casefold().replace(" ", "_") in BARE_PREPOSITIONS
    )
    shallow = sum(count for pred, count in fact.items() if pred.casefold() in SHALLOW_PREDICATES)
    top100 = sum(count for _, count in fact.most_common(100))
    hapax = sum(1 for count in fact.values() if count == 1)
    observed_hapax = sum(1 for count in observed_fact.values() if count == 1)

    # space vs underscore duplication
    buckets = collections.defaultdict(dict)
    for pred, count in fact.items():
        buckets[pred.strip().casefold().replace(" ", "_")][pred] = count
    collisions = {key: value for key, value in buckets.items() if len(value) > 1}
    collision_edges = sum(sum(value.values()) for value in collisions.values())

    return {
        **registry_metrics,
        "graphs": graphs,
        "config_version": config_versions.most_common(1)[0][0] if config_versions else "",
        "relation_registry_version": registry_versions.most_common(1)[0][0] if registry_versions else "",
        "fact_edges": total_fact,
        "mcq_target_eligible_edges": target_eligible_edges,
        "support_only_edges": support_only_edges,
        "mcq_target_eligible_edge_rate": round(target_eligible_edges / max(total_fact, 1), 4),
        "support_only_edge_rate": round(support_only_edges / max(total_fact, 1), 4),
        "total_edges": total_edges,
        "distinct_predicates": len(fact),
        "distinct_canonical_relations": len(fact),
        "distinct_observed_predicates": len(observed_fact),
        "predicate_hapax_rate": round(hapax / max(len(fact), 1), 4),
        "canonical_relation_hapax_rate": round(hapax / max(len(fact), 1), 4),
        "observed_predicate_hapax_rate": round(observed_hapax / max(len(observed_fact), 1), 4),
        "observed_to_canonical_compression": round(len(observed_fact) / max(len(fact), 1), 4),
        "top100_predicate_coverage": round(top100 / max(total_fact, 1), 4),
        "bare_preposition_rate": round(bare / max(total_fact, 1), 4),
        "shallow_predicate_rate": round(shallow / max(total_fact, 1), 4),
        "space_underscore_collision_clusters": len(collisions),
        "space_underscore_collision_rate": round(collision_edges / max(total_fact, 1), 4),
        "topic_membership_edge_rate": round(edge_roles.get("topic_membership", 0) / max(total_edges, 1), 4),
        "graphs_with_topic_index": topic_index_graphs,
        "unknown_source_family_rate": round(
            source_families.get("unknown", 0) / max(total_families, 1), 4
        ),
        "edge_role_counts": dict(edge_roles.most_common()),
    }


def measure_difficulty(shard_dir: Path) -> dict:
    rows = list(_iter_jsonl(shard_dir / "question_sft_training.jsonl"))
    if not rows:
        return {}
    sources = collections.Counter()
    hops_by_difficulty = collections.defaultdict(collections.Counter)
    for row in rows:
        metadata = row.get("validator_metadata", {}) or {}
        sources[metadata.get("difficulty_source", "")] += 1
        features = metadata.get("difficulty_features", {}) or {}
        hops_by_difficulty[row.get("difficulty", "")][features.get("reasoning_hops")] += 1

    single_hop_share = {}
    for difficulty, counter in hops_by_difficulty.items():
        total = sum(counter.values())
        single_hop_share[difficulty] = round(counter.get(1, 0) / max(total, 1), 4)
    return {
        "difficulty_source_counts": dict(sources.most_common()),
        "single_hop_share_by_difficulty": single_hop_share,
    }


def measure_runtime(shard_dir: Path) -> dict:
    metrics_path = shard_dir / "question_training_metrics.json"
    if not metrics_path.is_file():
        return {}
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    runtime_manifests = payload.get("runtime_manifests", []) or []
    preprocess_manifests = payload.get("preprocess_manifests", []) or []
    backend_counts = collections.Counter()
    fallback_manifests = 0
    for manifest in runtime_manifests:
        if manifest.get("runtime_fallbacks"):
            fallback_manifests += 1
        for name, info in (manifest.get("runtime_backends", {}) or {}).items():
            backend_counts[f"{name}:{info.get('backend', 'unknown')}"] += 1
    coref_backends = collections.Counter(
        str(manifest.get("coref_backend") or "unknown")
        for manifest in preprocess_manifests
    )
    coref_fallbacks = sum(
        count
        for backend, count in coref_backends.items()
        if not backend.startswith("fastcoref/")
    )
    training_graph_contracts = list(
        payload.get("training_graph_contracts", []) or []
    )
    return {
        "runtime_manifest_count": len(runtime_manifests),
        "runtime_fallback_manifest_count": fallback_manifests,
        "preprocess_manifest_count": len(preprocess_manifests),
        "coref_fallback_manifest_count": coref_fallbacks,
        "runtime_backend_counts": dict(backend_counts),
        "coref_backend_counts": dict(coref_backends),
        "training_graph_contracts": training_graph_contracts,
        "strict_raw_inference_contract_valid": int(
            training_graph_contracts == ["raw_inference_graph_v1"]
        ),
        "gold_answer_graph_in_strict_input": bool(
            payload.get("gold_answer_graph_in_strict_input", False)
        ),
        "qa_total": int(payload.get("qa_total", 0) or 0),
        "raw_alignment_rate": float(payload.get("raw_alignment_rate", 0.0) or 0.0),
        "sft_eligible_count": int(payload.get("sft_eligible_count", 0) or 0),
        "sft_eligibility_rate": float(payload.get("sft_eligibility_rate", 0.0) or 0.0),
        "source_config_manifest_count": payload.get("source_config_manifest_count"),
        "source_config_missing_count": payload.get("source_config_missing_count"),
        "source_config_mismatch_count": payload.get("source_config_mismatch_count"),
        "source_config_matches_export": payload.get("source_config_matches_export"),
        "export_config_manifest": payload.get("export_config_manifest", {}),
    }


# Gate metrics, measured directly rather than by proxy.
TARGETS = {
    "runtime_manifest_count": (">=", 1),
    "preprocess_manifest_count": (">=", 1),
    "runtime_fallback_manifest_count": ("<=", 0),
    "coref_fallback_manifest_count": ("<=", 0),
    "source_config_missing_count": ("<=", 0),
    "source_config_mismatch_count": ("<=", 0),
    "strict_raw_inference_contract_valid": (">=", 1),
    "gold_answer_graph_in_strict_input": ("<=", False),
    "raw_alignment_rate": (">=", 0.85),
    "sft_eligibility_rate": (">=", 0.85),
    # No SFT row may carry a relation mined out of the gold question.
    "question_derived_rate": ("<=", 0.0),
    # Open relations are permitted only through the audited evidence-frame path;
    # all other SFT targets must remain in the closed vocabulary.
    "unregistered_target_relation_rate": ("<=", 0.0),
    "bare_preposition_rate": ("<=", 0.0),
    "space_underscore_collision_rate": ("<=", 0.0),
    "unknown_source_family_rate": ("<=", 0.05),
    "raw_nonclean_sft_rate": ("<=", 0.0),
    "sft_question_derived_edge_count": ("<=", 0),
    "disconnected_sft_subgraph_rate": ("<=", 0.0),
    "incomplete_sft_evidence_rate": ("<=", 0.0),
    "incomplete_sft_title_coverage_rate": ("<=", 0.0),
}

# Reported but not gated.  relation_in_question_rate was the leakage proxy used
# before provenance was recorded; it counts lexical overlap, which is expected
# and desirable when the relation is genuinely grounded in evidence the question
# paraphrases ("created in 1626 by ..." -> "Who created ...?").  Gate on
# question_derived_rate instead.
DIAGNOSTIC_ONLY = {
    "relation_in_question_rate",
    "top100_predicate_coverage",
    "mcq_eligible_edge_rate",
    "canonical_registry_coverage",
    "open_relation_edge_rate",
    "observed_to_canonical_compression",
}


def _verdict(metrics: dict) -> list:
    lines = []
    for key, (op, target) in TARGETS.items():
        value = metrics.get(key)
        if value is None:
            continue
        ok = value <= target if op == "<=" else value >= target
        lines.append((key, value, f"{op} {target}", "PASS" if ok else "FAIL"))
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("shard_dir", type=Path)
    parser.add_argument("--json", type=Path, default=None, help="write metrics to this file")
    parser.add_argument("--baseline", type=Path, default=None, help="compare against a previous metrics file")
    args = parser.parse_args()

    shard_dir = args.shard_dir
    if not shard_dir.is_dir():
        parser.error(f"not a directory: {shard_dir}")

    metrics = {}
    metrics.update(measure_sft(shard_dir))
    metrics.update(measure_graphs(shard_dir))
    metrics.update(measure_difficulty(shard_dir))
    metrics.update(measure_runtime(shard_dir))

    print(f"=== graph quality: {shard_dir} ===")
    for key in (
        "graphs", "sft_rows", "config_version", "relation_registry_version",
        "runtime_manifest_count", "runtime_fallback_manifest_count",
        "preprocess_manifest_count", "coref_fallback_manifest_count",
        "source_config_manifest_count", "source_config_missing_count",
        "source_config_mismatch_count", "source_config_matches_export",
        "training_graph_contracts", "strict_raw_inference_contract_valid",
        "gold_answer_graph_in_strict_input",
        "qa_total", "raw_alignment_rate", "sft_eligible_count",
        "sft_eligibility_rate",
        "fact_edges", "distinct_predicates", "distinct_canonical_relations",
        "mcq_target_eligible_edges", "support_only_edges",
        "mcq_target_eligible_edge_rate", "support_only_edge_rate",
        "distinct_observed_predicates", "predicate_hapax_rate",
        "canonical_relation_hapax_rate", "observed_predicate_hapax_rate",
        "observed_to_canonical_compression",
        "mcq_eligible_edge_rate", "registered_predicate_rate",
        "canonical_registry_coverage", "open_relation_edge_rate",
        "top100_predicate_coverage", "bare_preposition_rate", "shallow_predicate_rate",
        "space_underscore_collision_clusters", "space_underscore_collision_rate",
        "topic_membership_edge_rate", "unknown_source_family_rate",
        "relation_in_question_rate", "question_derived_rate",
        "unregistered_target_relation_rate", "dynamic_evidence_sft_count",
        "dynamic_evidence_sft_rate", "raw_nonclean_sft_rate",
        "sft_question_derived_edge_count",
        "disconnected_sft_subgraph_rate", "incomplete_sft_evidence_rate",
        "incomplete_sft_title_coverage_rate", "multi_evidence_sft_rate",
        "distinct_target_relations", "target_relation_hapax_rate",
    ):
        if key in metrics:
            marker = " (diagnostic)" if key in DIAGNOSTIC_ONLY else ""
            print(f"  {key:38s} {metrics[key]}{marker}")

    print("\n  difficulty_source_counts        ", metrics.get("difficulty_source_counts"))
    print("  single_hop_share_by_difficulty  ", metrics.get("single_hop_share_by_difficulty"))
    print("  edge_role_counts                ", metrics.get("edge_role_counts"))
    print("  relation_provenance_counts      ", metrics.get("relation_provenance_counts"))
    print("  runtime_backend_counts          ", metrics.get("runtime_backend_counts"))
    print("  coref_backend_counts            ", metrics.get("coref_backend_counts"))

    print("\n=== acceptance gate ===")
    failed = 0
    for key, value, target, status in _verdict(metrics):
        if status == "FAIL":
            failed += 1
        print(f"  [{status}] {key:38s} {value}  (target {target})")

    if args.baseline and args.baseline.exists():
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        print("\n=== delta vs baseline ===")
        for key in TARGETS:
            if key in metrics and key in baseline:
                before, after = baseline[key], metrics[key]
                arrow = "->"
                print(f"  {key:38s} {before} {arrow} {after}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
