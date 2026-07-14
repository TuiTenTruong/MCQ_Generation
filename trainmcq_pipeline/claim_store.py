"""Claim-first staging between extraction and graph materialization."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path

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


def load_claim_schema():
    try:
        with open(SCHEMA_PATH, "r", encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError:
        return {
            "version": "inline_fallback",
            "relations": {},
            "literal_types": ["DATE_TIME", "FREQUENCY", "NUMBER"],
            "claim_thresholds": {"accepted": 0.35, "uncertain": 0.25},
        }


def _canonical_key(text):
    from . import graph_builder as gb

    return gb.canonical_phrase(text)


def _predicate_schema_key(predicate):
    return normalize_space(predicate).replace(" ", "_").upper()


def _relation_schema_entry(predicate, schema):
    relations = schema.get("relations", {}) or {}
    key = _predicate_schema_key(predicate)
    if key in relations:
        return relations[key]
    alias_map = {
        "INSTANCE_OF": "IS_A",
        "SUBCLASS_OF": "IS_A",
        "CREATED_BY": "USES",
        "CREATOR": "USES",
        "HOUSES": "PART_OF",
        "COMPLETED_IN": "ACHIEVES",
        "KNOWN_AS": "DEFINES",
        "ALIAS_OF": "DEFINES",
        "DIVIDED_BETWEEN": "PART_OF",
        "INCEPTION": "ACHIEVES",
        "PUBLICATION_FREQUENCY": "ACHIEVES",
    }
    mapped = alias_map.get(key)
    return relations.get(mapped, {"mcq_enabled": True, "base_weight": 0.75})


def evidence_span_from_triple(triple, doc_id="", sentence_id=""):
    evidence = normalize_space(triple.get("evidence", ""))
    return EvidenceSpan(
        text=evidence,
        char_start=0,
        char_end=len(evidence),
        doc_id=doc_id,
        sentence_id=sentence_id,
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


def questionability_score(triple, schema_entry=None, focus_keyphrases=None):
    score = max(0.0, min(1.0, float(triple.get("score", triple.get("confidence", 0.0)) or 0.0)))
    evidence_score = _span_grounding_score(triple)
    schema_score = 1.0 if (schema_entry or {}).get("mcq_enabled", True) else 0.15
    if triple.get("negated") or triple.get("modal") or triple.get("attribution") or triple.get("attributed"):
        schema_score = min(schema_score, 0.55)
    answer_score = _answer_uniqueness_score(triple)
    distractor_proxy = 0.75 if normalize_space(triple.get("object", "")) else 0.0
    learning_score = _learning_relevance_score(triple, focus_keyphrases)
    graph_support = max(_source_agreement_score(triple), min(1.0, 0.25 * int(triple.get("duplicate_count", 1))))
    return max(0.0, min(1.0, (
        0.25 * evidence_score
        + 0.20 * schema_score
        + 0.15 * answer_score
        + 0.15 * distractor_proxy
        + 0.15 * learning_score
        + 0.10 * graph_support
    ) * (0.60 + 0.40 * score)))


def _claim_status(triple, q_score, schema_entry, schema):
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
    if schema_entry and not schema_entry.get("mcq_enabled", True):
        reasons.append("relation_not_mcq_enabled")
    if q_score < accepted_threshold:
        reasons.append("low_questionability_score")
    if reasons:
        return ("uncertain" if q_score >= uncertain_threshold and "missing_evidence_span" not in reasons else "rejected"), reasons
    return "accepted", []


def build_claim_store(triples, focus_keyphrases=None, doc_id=""):
    schema = load_claim_schema()
    merged = {}
    order = []
    for index, triple in enumerate(triples):
        triple = dict(triple)
        schema_entry = _relation_schema_entry(triple.get("predicate", ""), schema)
        q_score = questionability_score(triple, schema_entry=schema_entry, focus_keyphrases=focus_keyphrases)
        status, reasons = _claim_status(triple, q_score, schema_entry, schema)
        key = claim_semantic_key(triple)
        if key not in merged:
            claim_id = f"claim_{len(order) + 1:04d}"
            order.append(key)
            sources = [source for source in str(triple.get("source", "")).split("+") if source]
            triple["claim_id"] = claim_id
            triple["claim_status"] = status
            triple["questionability_score"] = round(float(q_score), 4)
            triple["claim_reasons"] = list(reasons)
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
            )
            continue
        current = merged[key]
        current.evidence.text = current.evidence.text or normalize_space(triple.get("evidence", ""))
        current.score = max(current.score, float(triple.get("score", triple.get("confidence", 0.0)) or 0.0))
        current.confidence = max(current.confidence, float(triple.get("confidence", 0.0) or 0.0))
        current.questionability_score = max(current.questionability_score, float(q_score))
        current.extractor_agreement = sorted(set(current.extractor_agreement) | set(str(triple.get("source", "")).split("+")))
        if status == "accepted" and current.status != "accepted":
            current.status = "accepted"
            current.reasons = []
            current.triple = dict(triple)
        current.triple["evidence_list"] = list(dict.fromkeys(
            list(current.triple.get("evidence_list", [current.triple.get("evidence", "")]))
            + [triple.get("evidence", "")]
        ))
        current.triple["duplicate_count"] = int(current.triple.get("duplicate_count", 1)) + 1
        current.triple["questionability_score"] = round(float(current.questionability_score), 4)
        current.triple["claim_status"] = current.status
        current.triple["claim_reasons"] = list(current.reasons)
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
