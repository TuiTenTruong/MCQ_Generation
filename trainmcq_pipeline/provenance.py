"""Evidence provenance helpers shared by extraction, graph assembly, and MCQ planning.

The graph extractor historically received one flattened context string.  These
helpers keep that compatibility path while providing stable document/sentence
identities for structured datasets such as HotpotQA.
"""

from __future__ import annotations

import hashlib
import re
from typing import Iterable


def normalize_space(value) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _stable_suffix(value: str, length: int = 12) -> str:
    return hashlib.sha1(str(value or "").encode("utf-8")).hexdigest()[:length]


def _as_sentence_records(sentences) -> list[dict]:
    output = []
    for index, sentence in enumerate(sentences or []):
        if isinstance(sentence, dict):
            row = dict(sentence)
            text = normalize_space(row.get("text", row.get("sentence", "")))
        else:
            row = {}
            text = normalize_space(sentence)
        if not text:
            continue
        row["text"] = text
        row.setdefault("sentence_id", row.get("sentence_index", index))
        output.append(row)
    return output


def normalize_documents(documents, *, context_id: str = "") -> list[dict]:
    """Return a stable, serializable document/evidence representation."""

    normalized_context_id = normalize_space(context_id) or "context"
    output = []
    for document_index, document in enumerate(documents or []):
        if not isinstance(document, dict):
            continue
        title = normalize_space(document.get("title", ""))
        document_id = normalize_space(document.get("document_id", document.get("doc_id", "")))
        if not document_id:
            identity = f"{normalized_context_id}\n{document_index}\n{title}"
            document_id = f"{normalized_context_id}:doc_{document_index}_{_stable_suffix(identity, 8)}"
        sentence_rows = _as_sentence_records(document.get("sentences", []))
        normalized_sentences = []
        for local_index, sentence in enumerate(sentence_rows):
            sentence_id = sentence.get("sentence_id", local_index)
            sentence_id = normalize_space(sentence_id)
            if not sentence_id:
                sentence_id = str(local_index)
            evidence_id = normalize_space(sentence.get("evidence_id", ""))
            if not evidence_id:
                evidence_id = f"{document_id}:sent_{sentence_id}"
            normalized_sentences.append({
                **sentence,
                "evidence_id": evidence_id,
                "context_id": normalized_context_id,
                "document_id": document_id,
                "title": title,
                "sentence_id": sentence_id,
                "text": normalize_space(sentence.get("text", "")),
                "is_supporting": bool(sentence.get("is_supporting", False)),
            })
        output.append({
            **document,
            "document_id": document_id,
            "title": title,
            "sentences": normalized_sentences,
        })
    return output


def flatten_evidence_records(documents, *, context_id: str = "") -> list[dict]:
    records = []
    for document in normalize_documents(documents, context_id=context_id):
        records.extend(dict(sentence) for sentence in document.get("sentences", []))
    return records


def merge_evidence_records(*record_groups: Iterable[dict]) -> list[dict]:
    """Merge evidence records by stable ID without losing distinct documents."""

    merged = {}
    order = []
    for records in record_groups:
        for record in records or []:
            if not isinstance(record, dict):
                continue
            row = dict(record)
            evidence_id = normalize_space(row.get("evidence_id", ""))
            if not evidence_id:
                identity = "\n".join([
                    normalize_space(row.get("document_id", row.get("doc_id", ""))),
                    normalize_space(row.get("sentence_id", row.get("sentence_index", ""))),
                    normalize_space(row.get("text", row.get("sentence", ""))),
                ])
                evidence_id = f"evidence:{_stable_suffix(identity)}"
                row["evidence_id"] = evidence_id
            if evidence_id not in merged:
                merged[evidence_id] = row
                order.append(evidence_id)
                continue
            current = merged[evidence_id]
            for key, value in row.items():
                if key == "is_supporting":
                    current[key] = bool(current.get(key) or value)
                elif current.get(key) in (None, "", []):
                    current[key] = value
    return [merged[evidence_id] for evidence_id in order]


def _lookup_keys(value: str) -> list[str]:
    text = normalize_space(value)
    if not text:
        return []
    keys = [text.casefold()]
    punctuation_light = re.sub(r"[^\w]+", " ", text.casefold(), flags=re.UNICODE)
    punctuation_light = normalize_space(punctuation_light)
    if punctuation_light and punctuation_light not in keys:
        keys.append(punctuation_light)
    return keys


def _record_lookup(segment_records) -> dict[str, list[dict]]:
    lookup: dict[str, list[dict]] = {}
    for record in segment_records or []:
        if not isinstance(record, dict):
            continue
        for value in (
            record.get("resolved_text", ""),
            record.get("segment_text", ""),
            record.get("text", ""),
            record.get("source_text", ""),
        ):
            for key in _lookup_keys(value):
                lookup.setdefault(key, []).append(record)
    return lookup


def provenance_for_evidence(evidence_values, segment_records) -> list[dict]:
    """Resolve extractor evidence strings back to source sentence records."""

    lookup = _record_lookup(segment_records)
    resolved = []
    for evidence in evidence_values or []:
        matches = []
        for key in _lookup_keys(evidence):
            matches.extend(lookup.get(key, []))
        resolved.extend(matches)
    return merge_evidence_records(resolved)


def attach_provenance_to_triples(triples, segment_records) -> list[dict]:
    """Attach document/sentence provenance after triple deduplication."""

    output = []
    for triple in triples or []:
        row = dict(triple)
        evidence_values = list(row.get("evidence_list", []) or [])
        primary_evidence = normalize_space(row.get("evidence", ""))
        if primary_evidence and primary_evidence not in evidence_values:
            evidence_values.insert(0, primary_evidence)
        records = merge_evidence_records(
            row.get("evidence_records", []) or [],
            provenance_for_evidence(evidence_values, segment_records),
        )
        row["evidence_records"] = records
        row["evidence_ids"] = list(dict.fromkeys(
            normalize_space(record.get("evidence_id", ""))
            for record in records
            if normalize_space(record.get("evidence_id", ""))
        ))
        row["document_ids"] = list(dict.fromkeys(
            normalize_space(record.get("document_id", record.get("doc_id", "")))
            for record in records
            if normalize_space(record.get("document_id", record.get("doc_id", "")))
        ))
        row["document_titles"] = list(dict.fromkeys(
            normalize_space(record.get("title", ""))
            for record in records
            if normalize_space(record.get("title", ""))
        ))
        row["supporting_evidence_ids"] = list(dict.fromkeys(
            normalize_space(record.get("evidence_id", ""))
            for record in records
            if record.get("is_supporting") and normalize_space(record.get("evidence_id", ""))
        ))
        row["evidence_document_count"] = len(row["document_ids"])
        output.append(row)
    return output


def provenance_fields(payload) -> dict:
    """Return normalized provenance fields suitable for a claim or graph edge."""

    payload = payload if isinstance(payload, dict) else {}
    records = merge_evidence_records(payload.get("evidence_records", []) or [])
    evidence_ids = list(dict.fromkeys(
        [normalize_space(value) for value in payload.get("evidence_ids", []) or [] if normalize_space(value)]
        + [normalize_space(row.get("evidence_id", "")) for row in records if normalize_space(row.get("evidence_id", ""))]
    ))
    document_ids = list(dict.fromkeys(
        [normalize_space(value) for value in payload.get("document_ids", []) or [] if normalize_space(value)]
        + [
            normalize_space(row.get("document_id", row.get("doc_id", "")))
            for row in records
            if normalize_space(row.get("document_id", row.get("doc_id", "")))
        ]
    ))
    document_titles = list(dict.fromkeys(
        [normalize_space(value) for value in payload.get("document_titles", []) or [] if normalize_space(value)]
        + [normalize_space(row.get("title", "")) for row in records if normalize_space(row.get("title", ""))]
    ))
    supporting_ids = list(dict.fromkeys(
        [
            normalize_space(value)
            for value in payload.get("supporting_evidence_ids", []) or []
            if normalize_space(value)
        ]
        + [
            normalize_space(row.get("evidence_id", ""))
            for row in records
            if row.get("is_supporting") and normalize_space(row.get("evidence_id", ""))
        ]
    ))
    return {
        "evidence_records": records,
        "evidence_ids": evidence_ids,
        "document_ids": document_ids,
        "document_titles": document_titles,
        "supporting_evidence_ids": supporting_ids,
        "evidence_document_count": len(document_ids),
    }
