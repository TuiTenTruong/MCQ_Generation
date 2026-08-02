"""Claim-first staging between extraction and graph materialization."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path

from .pipeline_config import get_pipeline_config, relation_entry, source_reliability
from .preprocess import normalize_space


SCHEMA_PATH = Path(__file__).with_name("graph_schema_mvp.json")


@dataclass
class EvidenceSpan:
    text: str
    char_start: int = 0
    char_end: int = 0
    doc_id: str = ""
    page: int | None = None
    section: str = ""
    sentence_id: str = ""
    evidence_id: str = ""
    title: str = ""
    is_supporting: bool = False


@dataclass
class Claim:
    claim_id: str
    head_text: str
    predicate: str
    tail_text: str
    evidence: EvidenceSpan
    status: str
    score: float
    questionability_score: float
    source: str = ""
    confidence: float = 0.0
    reasons: list[str] = field(default_factory=list)
    triple: dict = field(default_factory=dict)
    extractor_agreement: list[str] = field(default_factory=list)
    graph_support_eligible: bool = False
    mcq_target_eligible: bool = False


def load_claim_schema():
    config = get_pipeline_config()
    claim_config = config.get("claim", {}) or {}
    try:
        with open(SCHEMA_PATH, "r", encoding="utf-8") as file:
            schema = json.load(file)
    except FileNotFoundError:
        schema = {
            "version": "inline_fallback",
            "relations": {},
            "literal_types": ["DATE_TIME", "FREQUENCY", "NUMBER"],
            "claim_thresholds": {},
        }
    schema["claim_thresholds"] = {
        "accepted": float(claim_config.get("accepted_threshold", 0.35)),
        "uncertain": float(claim_config.get("uncertain_threshold", 0.25)),
    }
    schema["unknown_relation_prior"] = float(claim_config.get("unknown_relation_prior", 0.25))
    return schema


def _canonical_key(text):
    from . import graph_builder as gb

    return gb.canonical_phrase(text)


def _predicate_schema_key(predicate):
    return normalize_space(predicate).replace(" ", "_").upper()


def _relation_schema_entry(predicate, schema):
    registry_entry = relation_entry(predicate)
    if not registry_entry.get("open_relation"):
        return {
            **registry_entry,
            "base_weight": float(registry_entry.get("manual_prior", registry_entry.get("base_weight", 0.75))),
            "mcq_enabled": bool(registry_entry.get("mcq_enabled", True)),
        }

    relations = schema.get("relations", {}) or {}
    key = _predicate_schema_key(predicate)
    if key in relations:
        return relations[key]
    alias_map = {
        "INSTANCE_OF": "IS_A",
        "SUBCLASS_OF": "IS_A",
        "KNOWN_AS": "DEFINES",
        "ALIAS_OF": "DEFINES",
    }
    mapped = alias_map.get(key)
    if mapped and mapped in relations:
        return relations[mapped]
    return {
        **registry_entry,
        "mcq_enabled": False,
        "base_weight": float(schema.get("unknown_relation_prior", 0.25)),
    }


def evidence_span_from_triple(triple, doc_id="", sentence_id=""):
    from .provenance import provenance_fields

    evidence = normalize_space(triple.get("evidence", ""))
    provenance = provenance_fields(triple)
    primary = next(iter(provenance.get("evidence_records", []) or []), {})
    return EvidenceSpan(
        text=evidence,
        char_start=0,
        char_end=len(evidence),
        doc_id=primary.get("document_id", primary.get("doc_id", "")) or doc_id,
        sentence_id=str(primary.get("sentence_id", sentence_id) or sentence_id),
        evidence_id=primary.get("evidence_id", ""),
        title=primary.get("title", ""),
        is_supporting=bool(primary.get("is_supporting", False)),
    )


def claim_semantic_key(triple):
    subject = _canonical_key(triple.get("subject", ""))
    predicate = _predicate_schema_key(triple.get("predicate", ""))
    tail = _canonical_key(triple.get("object", ""))
    qualifiers = (
        bool(triple.get("negated")),
        bool(triple.get("modal")),
        bool(triple.get("attribution") or triple.get("attributed")),
        normalize_space(triple.get("literal_value_type", "")),
    )
    return subject, predicate, tail, qualifiers


def _span_grounding_score(triple):
    evidence = normalize_space(triple.get("evidence", ""))
    if not evidence:
        return 0.0
    subject_span = triple.get("subject_span")
    object_span = triple.get("object_span")
    subject_ok = 1.0 if subject_span is not None else float(normalize_space(triple.get("subject", "")).casefold() in evidence.casefold())
    object_ok = 1.0 if object_span is not None else float(normalize_space(triple.get("object", "")).casefold() in evidence.casefold())
    if triple.get("literal"):
        object_ok = max(object_ok, 1.0 if normalize_space(triple.get("object", "")) else 0.0)
    return 0.5 * subject_ok + 0.5 * object_ok


def _source_agreement_score(triple):
    sources = [source for source in str(triple.get("source", "")).split("+") if source]
    return min(1.0, 0.35 * max(0, len(set(sources)) - 1))


def _duplicate_support_score(triple):
    return min(1.0, 0.25 * max(0, int(triple.get("duplicate_count", 1) or 1) - 1))


def _source_family_support_score(triple):
    features = triple.get("score_features", {}) or {}
    if "source_reliability" in features:
        return max(0.0, min(1.0, float(features.get("source_reliability") or 0.0)))
    if "source_reliability" in triple:
        return max(0.0, min(1.0, float(triple.get("source_reliability") or 0.0)))
    reliability, _ = source_reliability(triple.get("source", ""), features)
    return max(0.0, min(1.0, float(reliability or 0.0)))


def _answer_uniqueness_score(triple):
    obj = normalize_space(triple.get("object", ""))
    pred = normalize_space(triple.get("predicate", ""))
    if not obj or not pred:
        return 0.0
    if _canonical_key(obj) in {"thing", "area", "group", "people", "place", "way", "part"}:
        return 0.1
    if pred in {"related_to", "associated_with"}:
        return 0.1
    return 0.8 if len(obj.split()) <= 8 else 0.55


def _distractor_support_score(triple):
    valid_count = int(triple.get("valid_distractor_count", triple.get("distractor_count", 0)) or 0)
    same_type_count = int(triple.get("same_type_candidate_count", triple.get("same_type_distractor_count", 0)) or 0)
    if valid_count >= 3:
        return 1.0
    if valid_count > 0:
        return min(0.85, 0.25 + 0.20 * valid_count)
    if same_type_count >= 3:
        return 0.65
    if same_type_count > 0:
        return 0.35
    obj = normalize_space(triple.get("object", ""))
    return 0.20 if obj and len(obj.split()) <= 6 else 0.0


def _learning_relevance_score(triple, focus_keyphrases=None):
    from . import graph_builder as gb

    focus_keyphrases = focus_keyphrases or []
    text = " ".join([
        triple.get("subject", ""),
        triple.get("predicate", ""),
        triple.get("object", ""),
        triple.get("evidence", ""),
    ])
    if not focus_keyphrases:
        return 0.5
    return max(0.0, min(1.0, gb.keyword_overlap_score(text, focus_keyphrases)))


def questionability_score(triple, schema_entry=None, focus_keyphrases=None, semantic_result=None):
    score = max(0.0, min(1.0, float(triple.get("score", triple.get("confidence", 0.0)) or 0.0)))
    evidence_score = _span_grounding_score(triple)
    schema_entry = schema_entry or {}
    schema_prior = float(schema_entry.get("manual_prior", schema_entry.get("base_weight", 0.25)) or 0.25)
    schema_score = schema_prior if schema_entry.get("mcq_enabled", True) else min(0.20, schema_prior)
    if triple.get("negated") or triple.get("modal") or triple.get("attribution") or triple.get("attributed"):
        schema_score = min(schema_score, 0.55)
    answer_score = _answer_uniqueness_score(triple)
    distractor_proxy = _distractor_support_score(triple)
    learning_score = _learning_relevance_score(triple, focus_keyphrases)
    graph_support = max(
        _source_agreement_score(triple),
        _duplicate_support_score(triple),
        _source_family_support_score(triple),
    )
    if semantic_result is None:
        from .semantic_validation import relation_evidence_support

        semantic_result = relation_evidence_support(triple)
    _, _, semantic_support = semantic_result
    return max(0.0, min(1.0, (
        0.30 * evidence_score
        + 0.15 * schema_score
        + 0.15 * answer_score
        + 0.05 * distractor_proxy
        + 0.15 * learning_score
        + 0.10 * graph_support
        + 0.10 * semantic_support
    ) * (0.60 + 0.40 * score)))


def _claim_status(triple, q_score, schema_entry, schema, semantic_result=None):
    thresholds = schema.get("claim_thresholds", {}) or {}
    accepted_threshold = float(thresholds.get("accepted", 0.35))
    uncertain_threshold = float(thresholds.get("uncertain", 0.25))
    reasons = []
    if not normalize_space(triple.get("evidence", "")):
        reasons.append("missing_evidence_span")
    if not normalize_space(triple.get("subject", "")):
        reasons.append("missing_head")
    if not normalize_space(triple.get("object", "")):
        reasons.append("missing_tail")
    if not normalize_space(triple.get("predicate", "")):
        reasons.append("missing_predicate")
    if schema_entry and not schema_entry.get("mcq_enabled", True) and not schema_entry.get("open_relation"):
        reasons.append("relation_not_mcq_enabled")
    if semantic_result is None:
        from .semantic_validation import relation_evidence_support

        semantic_result = relation_evidence_support(triple)
    semantic_supported, semantic_reason, _ = semantic_result
    if not semantic_supported:
        reasons.append(semantic_reason or "relation_argument_not_supported")
    if q_score < accepted_threshold:
        reasons.append("low_questionability_score")
    if reasons:
        hard_rejection = any(reason in reasons for reason in {
            "missing_evidence_span",
            "missing_head",
            "missing_tail",
            "missing_predicate",
            "unresolved_deictic_argument",
            "trailing_function_argument",
            "argument_not_verbatim_in_evidence",
            "incomplete_or_spurious_relation",
            "relation_marker_missing",
            "generic_relation_object",
            "agent_argument_not_supported",
            "completion_value_not_supported",
            "alias_argument_not_supported",
            "adornment_marker_missing",
            "adornment_subject_incomplete",
            "adornment_object_incomplete",
            "relation_domain_type_mismatch",
            "relation_range_type_mismatch",
            "instance_type_not_concept",
            "instance_argument_not_supported",
            "birth_argument_not_supported",
            "occupation_argument_not_supported",
            "stars_in_argument_not_supported",
            "plays_for_argument_not_supported",
            "houses_argument_not_supported",
            "headquartered_in_argument_not_supported",
            "origin_location_argument_not_supported",
            "founded_in_argument_not_supported",
        }) or any(
            reason.endswith("_argument_not_supported")
            for reason in reasons
        )
        return ("rejected" if hard_rejection or q_score < uncertain_threshold else "uncertain"), reasons
    return "accepted", []


SUPPORT_ONLY_CLAIM_REASONS = {
    "relation_not_mcq_enabled",
    "low_questionability_score",
}


def _claim_eligibility(status, reasons, schema_entry, semantic_result):
    """Separate evidence retention from permission to become an MCQ target."""
    semantic_supported = bool(semantic_result and semantic_result[0])
    support_blockers = set(reasons or []) - SUPPORT_ONLY_CLAIM_REASONS
    graph_support_eligible = bool(
        status != "rejected"
        and semantic_supported
        and not support_blockers
    )
    mcq_target_eligible = bool(
        status == "accepted"
        and schema_entry.get("mcq_enabled")
        and not schema_entry.get("open_relation")
    )
    return graph_support_eligible, mcq_target_eligible


def build_claim_store(triples, focus_keyphrases=None, doc_id=""):
    from .semantic_validation import relation_evidence_support
    from .provenance import merge_evidence_records, provenance_fields

    schema = load_claim_schema()
    merged = {}
    order = []
    for index, triple in enumerate(triples):
        triple = dict(triple)
        schema_entry = _relation_schema_entry(triple.get("predicate", ""), schema)
        semantic_result = relation_evidence_support(triple)
        q_score = questionability_score(
            triple,
            schema_entry=schema_entry,
            focus_keyphrases=focus_keyphrases,
            semantic_result=semantic_result,
        )
        status, reasons = _claim_status(
            triple, q_score, schema_entry, schema, semantic_result=semantic_result
        )
        graph_support_eligible, mcq_target_eligible = _claim_eligibility(
            status,
            reasons,
            schema_entry,
            semantic_result,
        )
        key = claim_semantic_key(triple)
        if key not in merged:
            claim_id = f"claim_{len(order) + 1:04d}"
            order.append(key)
            sources = [source for source in str(triple.get("source", "")).split("+") if source]
            triple["claim_id"] = claim_id
            triple["claim_status"] = status
            triple["questionability_score"] = round(float(q_score), 4)
            triple["claim_reasons"] = list(reasons)
            triple["graph_support_eligible"] = graph_support_eligible
            triple["mcq_target_eligible"] = mcq_target_eligible
            merged[key] = Claim(
                claim_id=claim_id,
                head_text=triple.get("subject", ""),
                predicate=triple.get("predicate", ""),
                tail_text=triple.get("object", ""),
                evidence=evidence_span_from_triple(triple, doc_id=doc_id, sentence_id=f"s{index + 1}"),
                status=status,
                score=float(triple.get("score", triple.get("confidence", 0.0)) or 0.0),
                questionability_score=float(q_score),
                source=triple.get("source", ""),
                confidence=float(triple.get("confidence", 0.0) or 0.0),
                reasons=list(reasons),
                triple=triple,
                extractor_agreement=sources,
                graph_support_eligible=graph_support_eligible,
                mcq_target_eligible=mcq_target_eligible,
            )
            continue
        current = merged[key]
        combined_evidence_records = merge_evidence_records(
            current.triple.get("evidence_records", []) or [],
            triple.get("evidence_records", []) or [],
        )
        current.evidence.text = current.evidence.text or normalize_space(triple.get("evidence", ""))
        current.score = max(current.score, float(triple.get("score", triple.get("confidence", 0.0)) or 0.0))
        current.confidence = max(current.confidence, float(triple.get("confidence", 0.0) or 0.0))
        current.questionability_score = max(current.questionability_score, float(q_score))
        current.graph_support_eligible = bool(
            current.graph_support_eligible or graph_support_eligible
        )
        current.mcq_target_eligible = bool(
            current.mcq_target_eligible or mcq_target_eligible
        )
        current.extractor_agreement = sorted(set(current.extractor_agreement) | set(str(triple.get("source", "")).split("+")))
        if status == "accepted" and current.status != "accepted":
            current.status = "accepted"
            current.reasons = []
            current.triple = dict(triple)
        current.triple.update(provenance_fields({
            **current.triple,
            "evidence_records": combined_evidence_records,
        }))
        current.triple["evidence_list"] = list(dict.fromkeys(
            list(current.triple.get("evidence_list", [current.triple.get("evidence", "")]))
            + [triple.get("evidence", "")]
        ))
        current.triple["duplicate_count"] = int(current.triple.get("duplicate_count", 1)) + 1
        current.triple["questionability_score"] = round(float(current.questionability_score), 4)
        current.triple["claim_status"] = current.status
        current.triple["claim_reasons"] = list(current.reasons)
        current.triple["graph_support_eligible"] = current.graph_support_eligible
        current.triple["mcq_target_eligible"] = current.mcq_target_eligible
    return [merged[key] for key in order]


def accepted_claim_triples(claims):
    triples = []
    for claim in claims:
        if claim.status != "accepted":
            continue
        triple = dict(claim.triple)
        triple["claim_id"] = claim.claim_id
        triple["claim_status"] = claim.status
        triple["claim_reasons"] = list(claim.reasons)
        triple["questionability_score"] = round(float(claim.questionability_score), 4)
        triple["extractor_agreement"] = list(claim.extractor_agreement)
        triples.append(triple)
    return triples


def graph_support_claim_triples(claims):
    """Return grounded graph facts, including support-only non-target relations."""
    triples = []
    for claim in claims:
        if not claim.graph_support_eligible:
            continue
        triple = dict(claim.triple)
        triple["claim_id"] = claim.claim_id
        triple["claim_status"] = claim.status
        triple["claim_reasons"] = list(claim.reasons)
        triple["questionability_score"] = round(float(claim.questionability_score), 4)
        triple["extractor_agreement"] = list(claim.extractor_agreement)
        triple["graph_support_eligible"] = True
        triple["mcq_target_eligible"] = bool(claim.mcq_target_eligible)
        triples.append(triple)
    return triples


def claim_store_stats(claims):
    counts = {}
    reason_counts = {}
    for claim in claims:
        counts[claim.status] = counts.get(claim.status, 0) + 1
        for reason in claim.reasons:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
    return {
        "claims_total": len(claims),
        "accepted_claims": counts.get("accepted", 0),
        "uncertain_claims": counts.get("uncertain", 0),
        "rejected_claims": counts.get("rejected", 0),
        "graph_support_claims": sum(
            bool(claim.graph_support_eligible) for claim in claims
        ),
        "support_only_claims": sum(
            bool(claim.graph_support_eligible and not claim.mcq_target_eligible)
            for claim in claims
        ),
        "mcq_target_eligible_claims": sum(
            bool(claim.mcq_target_eligible) for claim in claims
        ),
        "claim_rejection_reasons": reason_counts,
        "schema_version": load_claim_schema().get("version", ""),
    }


def claims_to_dicts(claims):
    output = []
    for claim in claims:
        row = asdict(claim)
        row["questionability_score"] = round(float(claim.questionability_score), 4)
        row["score"] = round(float(claim.score), 4)
        row["confidence"] = round(float(claim.confidence), 4)
        output.append(row)
    return output
