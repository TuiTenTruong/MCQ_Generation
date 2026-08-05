"""Report raw-graph SFT quality metrics for a question-alignment shard.

Measures the acceptance criteria that gate SFT training:

The production corpus is built from raw extractor graph alignments and gold
questions.  It must contain no oracle/converged graph supervision and every
accepted relation, answer span, and answer mask must be verified.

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


def measure_sft(shard_dir: Path) -> dict:
    rows = list(_iter_jsonl(shard_dir / "question_sft_training.jsonl"))
    if not rows:
        return {"sft_rows": 0}

    leak_hits = 0
    question_derived = 0
    relation_sources = collections.Counter()
    relation_provenance = collections.Counter()
    oracle_repaired = 0
    raw_nonclean = 0
    raw_graph_origin = 0
    relation_support_passed = 0
    evidence_span_passed = 0
    masking_passed = 0
    question_overlap_values = []
    split_contexts = collections.defaultdict(set)
    split_counts = collections.Counter()
    contracts = collections.Counter()
    relations = collections.Counter()

    for row in rows:
        relation = row.get("target_relation", "")
        relations[relation] += 1
        head = _relation_head(relation)
        if head and head in str(row.get("target_question", "")).casefold():
            leak_hits += 1

        metadata = row.get("validator_metadata", {}) or {}
        provenance = metadata.get("provenance", {}) or {}
        contracts[str(row.get("output_contract") or "legacy")] += 1
        if provenance.get("oracle_repaired") or metadata.get("oracle_repaired"):
            oracle_repaired += 1
        raw_status = str(
            (provenance.get("raw") or {}).get("status")
            or metadata.get("raw_status")
            or ""
        )
        if raw_status and raw_status != "aligned":
            raw_nonclean += 1
        graph_origin = str(
            (provenance.get("final") or {}).get("graph_origin")
            or metadata.get("graph_origin")
            or ""
        )
        if graph_origin == "raw_extractor_graph":
            raw_graph_origin += 1
        if bool(metadata.get("masking_valid")):
            masking_passed += 1
        if bool((metadata.get("evidence_answer_span") or {}).get("valid")):
            evidence_span_passed += 1
        if float(metadata.get("relation_support_score", 0.0) or 0.0) >= 0.65:
            relation_support_passed += 1
        overlap = metadata.get("question_evidence_overlap")
        if overlap is not None:
            try:
                question_overlap_values.append(float(overlap))
            except (TypeError, ValueError):
                pass
        context_id = str(metadata.get("context_id") or row.get("id") or "")
        split = str(row.get("split") or "")
        split_contexts[context_id].add(split)
        split_counts[split or "unassigned"] += 1

        source = str(metadata.get("relation_source") or provenance.get("relation_source") or "")
        relation_sources[source or "unrecorded"] += 1
        origin = str(metadata.get("relation_provenance") or "")
        relation_provenance[origin or "unrecorded"] += 1
        if origin == "question_derived" or source in QUESTION_DERIVED_SOURCES:
            question_derived += 1

    total = len(rows)
    hapax = sum(1 for count in relations.values() if count == 1)
    try:
        from trainmcq_pipeline.pipeline_config import canonical_relation

        unregistered = sum(
            count for relation, count in relations.items()
            if relation and not canonical_relation(relation)["mcq_enabled"]
        )
        unregistered_rate = round(unregistered / total, 4)
    except Exception:
        unregistered_rate = None
    return {
        "sft_rows": total,
        "relation_in_question_rate": round(leak_hits / total, 4),
        "question_derived_rate": round(question_derived / total, 4),
        "unregistered_target_relation_rate": unregistered_rate,
        "oracle_repaired_rate": round(oracle_repaired / total, 4),
        "raw_nonclean_sft_rate": round(raw_nonclean / total, 4),
        "raw_graph_origin_rate": round(raw_graph_origin / total, 4),
        "relation_evidence_support_rate": round(relation_support_passed / total, 4),
        "evidence_answer_span_rate": round(evidence_span_passed / total, 4),
        "masking_valid_rate": round(masking_passed / total, 4),
        "mean_question_evidence_overlap": round(
            sum(question_overlap_values) / len(question_overlap_values), 4
        ) if question_overlap_values else None,
        "context_split_leakage_count": sum(1 for splits in split_contexts.values() if len(splits - {""}) > 1),
        "split_counts": dict(sorted(split_counts.items())),
        "output_contract_counts": dict(contracts),
        "distinct_target_relations": len(relations),
        "target_relation_hapax_rate": round(hapax / max(len(relations), 1), 4),
        "relation_source_counts": dict(relation_sources.most_common(12)),
        "relation_provenance_counts": dict(relation_provenance.most_common(12)),
    }


def measure_graphs(shard_dir: Path) -> dict:
    fact = collections.Counter()
    edge_roles = collections.Counter()
    source_families = collections.Counter()
    config_versions = collections.Counter()
    registry_versions = collections.Counter()
    graphs = 0
    topic_index_graphs = 0

    graph_path = shard_dir / "raw_extractor_graphs.jsonl"
    if not graph_path.exists():
        graph_path = shard_dir / "qa_oracle_graphs.jsonl"
    for record in _iter_jsonl(graph_path):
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
                fact[str(edge.get("predicate", "")).strip()] += 1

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

        eligible = sum(
            count for pred, count in fact.items() if canonical_relation(pred)["mcq_enabled"]
        )
        registered = sum(
            count for pred, count in fact.items() if canonical_relation(pred)["relation_registered"]
        )
        registry_metrics = {
            "mcq_eligible_edge_rate": round(eligible / max(total_fact, 1), 4),
            "registered_predicate_rate": round(registered / max(total_fact, 1), 4),
        }
    except Exception as error:  # registry unavailable -> report, do not crash
        registry_metrics = {"registry_error": str(error)}

    bare = sum(count for pred, count in fact.items() if pred.casefold() in BARE_PREPOSITIONS)
    shallow = sum(count for pred, count in fact.items() if pred.casefold() in SHALLOW_PREDICATES)
    top100 = sum(count for _, count in fact.most_common(100))
    hapax = sum(1 for count in fact.values() if count == 1)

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
        "total_edges": total_edges,
        "distinct_predicates": len(fact),
        "predicate_hapax_rate": round(hapax / max(len(fact), 1), 4),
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
        difficulty = row.get("difficulty", "")
        if str(difficulty).upper() == "UNCONTROLLED":
            difficulty = row.get("structural_difficulty") or metadata.get("structural_difficulty") or difficulty
        hops_by_difficulty[difficulty][features.get("reasoning_hops")] += 1

    single_hop_share = {}
    for difficulty, counter in hops_by_difficulty.items():
        total = sum(counter.values())
        single_hop_share[difficulty] = round(counter.get(1, 0) / max(total, 1), 4)
    return {
        "difficulty_source_counts": dict(sources.most_common()),
        "single_hop_share_by_difficulty": single_hop_share,
    }


# Gate metrics, measured directly rather than by proxy.
TARGETS = {
    # No SFT row may carry a relation mined out of the gold question.
    "question_derived_rate": ("<=", 0.0),
    # Every fact edge kept as a question target must be in the closed vocabulary.
    "unregistered_target_relation_rate": ("<=", 0.0),
    "bare_preposition_rate": ("<=", 0.0),
    "space_underscore_collision_rate": ("<=", 0.0),
    "unknown_source_family_rate": ("<=", 0.05),
    "oracle_repaired_rate": ("<=", 0.0),
    "raw_nonclean_sft_rate": ("<=", 0.0),
    "raw_graph_origin_rate": (">=", 1.0),
    "relation_evidence_support_rate": (">=", 1.0),
    "evidence_answer_span_rate": (">=", 1.0),
    "masking_valid_rate": (">=", 1.0),
    "context_split_leakage_count": ("<=", 0),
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
    parser.add_argument(
        "--min-sft-rows",
        type=int,
        default=0,
        help="Fail when fewer than this many accepted SFT rows are present; use 15000 for the final corpus.",
    )
    args = parser.parse_args()

    shard_dir = args.shard_dir
    if not shard_dir.is_dir():
        parser.error(f"not a directory: {shard_dir}")

    metrics = {}
    metrics.update(measure_sft(shard_dir))
    metrics.update(measure_graphs(shard_dir))
    metrics.update(measure_difficulty(shard_dir))

    print(f"=== graph quality: {shard_dir} ===")
    for key in (
        "graphs", "sft_rows", "config_version", "relation_registry_version",
        "fact_edges", "distinct_predicates", "predicate_hapax_rate",
        "mcq_eligible_edge_rate", "registered_predicate_rate",
        "top100_predicate_coverage", "bare_preposition_rate", "shallow_predicate_rate",
        "space_underscore_collision_clusters", "space_underscore_collision_rate",
        "topic_membership_edge_rate", "unknown_source_family_rate",
        "relation_in_question_rate", "question_derived_rate",
        "unregistered_target_relation_rate", "oracle_repaired_rate",
        "raw_nonclean_sft_rate", "raw_graph_origin_rate",
        "relation_evidence_support_rate", "evidence_answer_span_rate", "masking_valid_rate",
        "mean_question_evidence_overlap", "context_split_leakage_count",
        "split_counts",
        "distinct_target_relations", "target_relation_hapax_rate",
    ):
        if key in metrics:
            marker = " (diagnostic)" if key in DIAGNOSTIC_ONLY else ""
            print(f"  {key:38s} {metrics[key]}{marker}")

    print("\n  difficulty_source_counts        ", metrics.get("difficulty_source_counts"))
    print("  single_hop_share_by_difficulty  ", metrics.get("single_hop_share_by_difficulty"))
    print("  edge_role_counts                ", metrics.get("edge_role_counts"))
    print("  relation_provenance_counts      ", metrics.get("relation_provenance_counts"))

    print("\n=== acceptance gate ===")
    failed = 0
    for key, value, target, status in _verdict(metrics):
        if status == "FAIL":
            failed += 1
        print(f"  [{status}] {key:38s} {value}  (target {target})")

    minimum_rows = max(0, int(args.min_sft_rows))
    if minimum_rows:
        enough_rows = int(metrics.get("sft_rows", 0) or 0) >= minimum_rows
        if not enough_rows:
            failed += 1
        print(
            f"  [{'PASS' if enough_rows else 'FAIL'}] {'sft_rows':38s} "
            f"{metrics.get('sft_rows', 0)}  (target >= {minimum_rows})"
        )
        split_counts = metrics.get("split_counts", {}) or {}
        all_splits_present = all(
            int(split_counts.get(split, 0) or 0) > 0
            for split in ("train", "validation", "test")
        )
        if not all_splits_present:
            failed += 1
        print(
            f"  [{'PASS' if all_splits_present else 'FAIL'}] {'context_level_splits':38s} "
            f"{split_counts}  (train/validation/test all non-empty)"
        )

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
