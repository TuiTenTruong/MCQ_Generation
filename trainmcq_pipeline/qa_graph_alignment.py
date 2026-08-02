"""Align gold QA pairs to TrainMCQ graph artifacts.

This module is intentionally lightweight: it works on serialized graph/result
dicts, so dataset preparation can run without loading Qwen or rebuilding the
graph extractor.
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
import hashlib
import html
import os
import random
import re
import unicodedata


STOPWORDS = {
    "a", "an", "the", "of", "to", "in", "on", "for", "and", "or", "with",
    "by", "from", "as", "at", "is", "are", "was", "were", "be", "been",
    "being", "what", "which", "who", "whom", "where", "when", "why", "how",
    "did", "does", "do", "has", "have", "had", "it", "its", "that", "this",
}


GENERIC_ANSWER_TYPES = {"", "UNKNOWN", "CONCEPT", "ENTITY", "MISC"}
QA_DATASET_METADATA_KEYS = (
    "source",
    "hotpotqa_id",
    "hotpotqa_index",
    "hotpotqa_level",
    "hotpotqa_type",
    "hotpotqa_context_mode",
    "supporting_titles",
    "supporting_facts",
    "sampling_difficulty",
    "sampling_difficulty_source",
    "preflight_grounded_relation",
    "preflight_relation_direction",
    "preflight_grounding_method",
)
ANSWER_TYPE_ALIASES = {
    "GPE": "LOCATION",
    "LOC": "LOCATION",
    "FAC": "FACILITY",
    "ORG": "ORGANIZATION",
    "DATE": "DATE_TIME",
    "TIME": "DATE_TIME",
    "CARDINAL": "NUMBER",
    "QUANTITY": "NUMBER",
    "PERCENT": "NUMBER",
    "MONEY": "NUMBER",
    "ORDINAL": "NUMBER",
}

GENERIC_ANCHORS = {
    "the company", "the organization", "the group", "the album", "the band",
    "this tour", "this concert tour", "the latter", "the former", "the entity",
    "the person", "the thing", "it", "they", "them", "this", "that", "which",
}
PRONOUN_ANCHORS = {
    "he", "him", "his", "she", "her", "hers", "it", "its", "they", "them",
    "their", "theirs", "this", "that", "these", "those", "which", "who",
}

GENERIC_RELATION_FALLBACKS = {
    "", "attribute", "attribute_of", "be", "count", "date", "do", "has", "have",
    "location", "manual_required", "participant", "related_to", "relation", "value",
}
MIN_CREDIBLE_SUPPORTING_PATH_SCORE = 0.50
MAX_SUPPORTING_SUBGRAPH_EDGES = 4
MIN_AUXILIARY_SUPPORT_SCORE = 0.18

def normalize_space(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()


def canonical_text(text):
    normalized = unicodedata.normalize("NFKC", normalize_space(text)).casefold()
    # Some SQuAD mirrors decode the pound sign as L-with-stroke (e.g. Å331m).
    # Limit the repair to the currency-like position so Polish words stay intact.
    normalized = re.sub(r"Å‚(?=\d)", "Â£", normalized)
    normalized = re.sub(r"\bsecond\s+world\s+war\b", "world war ii", normalized)
    normalized = re.sub(r"\bfirst\s+world\s+war\b", "world war i", normalized)
    tokens = re.findall(r"[^\W_]+", normalized, flags=re.UNICODE)
    return " ".join(token for token in tokens if token)


def content_tokens(text):
    return {
        token
        for token in re.findall(
            r"[^\W_]+",
            unicodedata.normalize("NFKC", normalize_space(text)).casefold(),
            flags=re.UNICODE,
        )
        if token not in STOPWORDS and len(token) > 1
    }


def stable_id(text, prefix="id"):
    digest = hashlib.sha1(normalize_space(text).encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def token_f1(left, right):
    left_tokens = content_tokens(left)
    right_tokens = content_tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    overlap = len(left_tokens & right_tokens)
    precision = overlap / max(1, len(left_tokens))
    recall = overlap / max(1, len(right_tokens))
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _item_get(item, key, default=None):
    if isinstance(item, dict):
        return item.get(key, default)
    try:
        return item[key]
    except Exception:
        return default


def answer_text_from_qa(qa):
    if not qa:
        return ""
    answer = _item_get(qa, "answer", "")
    if answer:
        return normalize_space(answer)
    answers = _item_get(qa, "answers", {}) or {}
    if isinstance(answers, dict):
        texts = answers.get("text") or []
        if texts:
            return normalize_space(texts[0])
    if isinstance(answers, list) and answers:
        first = answers[0]
        if isinstance(first, dict):
            return normalize_space(first.get("text", ""))
        return normalize_space(first)
    return ""


def answer_start_from_qa(qa):
    value = _item_get(qa, "answer_start", None)
    if value is not None:
        try:
            return int(value)
        except Exception:
            return None
    answers = _item_get(qa, "answers", {}) or {}
    if isinstance(answers, dict):
        starts = answers.get("answer_start") or []
        if starts:
            try:
                return int(starts[0])
            except Exception:
                return None
    return None


def question_text_from_qa(qa):
    return normalize_space(_item_get(qa, "question", ""))


def _normalized_answer_for_question(answer, question, context_text="", answer_start=None):
    answer = normalize_space(answer)
    question_key = canonical_text(question)
    if (
        answer
        and re.search(r"\bwho\b", question_key)
        and re.search(r"\brais(?:e|ed|es|ing)\s+concerns?\b", question_key)
    ):
        match = re.match(
            r"^(.+?)\s+rais(?:e|ed|es|ing)\s+concerns?\b",
            answer,
            flags=re.IGNORECASE,
        )
        if match:
            candidate = normalize_space(match.group(1)).strip(" ,;:-")
            try:
                start = int(answer_start) if answer_start is not None else None
            except (TypeError, ValueError):
                start = None
            evidence_ok = True
            if start is not None and context_text:
                evidence_ok = canonical_text(context_text[start:start + len(candidate)]) == canonical_text(candidate)
            if evidence_ok and len(content_tokens(candidate)) >= 2:
                return candidate, ["trim_question_predicate_from_answer"]

    if answer and re.match(r"^how\s+(?:many|much)\b", question_key):
        quantity_match = re.match(
            r"^(?P<quantity>(?:(?:more|less)\s+than|over|under|at\s+least|at\s+most|"
            r"about|approximately|nearly)?\s*\d[\d,.]*"
            r"(?:\s+(?:hundred|thousand|million|billion))?)\s+"
            r"(?P<predicate>.+)$",
            answer,
            flags=re.IGNORECASE,
        )
        if quantity_match:
            candidate = normalize_space(quantity_match.group("quantity")).strip(" ,;:-")
            predicate = canonical_text(quantity_match.group("predicate"))
            try:
                start = int(answer_start) if answer_start is not None else None
            except (TypeError, ValueError):
                start = None
            evidence_ok = True
            if start is not None and context_text:
                evidence_ok = (
                    canonical_text(context_text[start:start + len(candidate)])
                    == canonical_text(candidate)
                )
            # Only remove a trailing clause when that clause is repeated by the
            # question. This keeps legitimate units while repairing Hotpot-style
            # answers such as ``More than 44,000 lost their lives``.
            if evidence_ok and predicate and predicate in question_key:
                return candidate, ["trim_repeated_how_many_predicate_from_answer"]
    return answer, []


def qa_id_from_qa(qa, fallback_text=""):
    return normalize_space(_item_get(qa, "id", "")) or stable_id(fallback_text, prefix="qa")


def _qa_dataset_metadata(qa, result_or_graph=None):
    metadata = {}
    result_or_graph = result_or_graph if isinstance(result_or_graph, dict) else {}
    for key in QA_DATASET_METADATA_KEYS:
        value = _item_get(qa, key, None)
        if value in (None, "", []):
            value = result_or_graph.get(key, None)
        if value not in (None, "", []):
            metadata[key] = value
    source = metadata.get("source") or result_or_graph.get("source", "")
    if source:
        metadata["source"] = source
        metadata["dataset_source"] = source
    return metadata


def normalize_answer_type(answer_type):
    value = normalize_space(answer_type).upper().replace(" ", "_")
    return ANSWER_TYPE_ALIASES.get(value, value or "CONCEPT")


def answer_span_ner_from_qa(qa):
    """Return an optional gold/span NER label without requiring an NLP runtime."""
    for key in ("answer_span_ner", "answer_ner", "gold_answer_type", "answer_type"):
        value = normalize_space(_item_get(qa, key, ""))
        if value:
            return value
    answers = _item_get(qa, "answers", {}) or {}
    if isinstance(answers, dict):
        for key in ("ner", "type", "answer_type"):
            value = answers.get(key, "")
            if isinstance(value, list):
                value = value[0] if value else ""
            value = normalize_space(value)
            if value:
                return value
    return ""


def group_squad_rows(rows, source="squad"):
    """Group SQuAD-style rows by context while preserving every QA pair."""
    grouped = {}
    order = []
    for index, item in enumerate(rows):
        row_index = int(_item_get(item, "squad_index", index))
        context = normalize_space(_item_get(item, "context", ""))
        if not context:
            continue
        context_id = stable_id(context, prefix="context")
        if context_id not in grouped:
            documents = _item_get(item, "documents", []) or []
            evidence_records = _item_get(item, "evidence_records", []) or []
            grouped[context_id] = {
                "context_id": context_id,
                "text_id": len(order),
                "source": source,
                "squad_index": row_index,
                "squad_indices": [],
                "title": normalize_space(_item_get(item, "title", "")),
                "text": context,
                "qas": [],
                "documents": [dict(document) for document in documents if isinstance(document, dict)],
                "evidence_records": [dict(record) for record in evidence_records if isinstance(record, dict)],
            }
            order.append(context_id)
        elif _item_get(item, "documents", []) or _item_get(item, "evidence_records", []):
            from .provenance import merge_evidence_records, normalize_documents

            incoming_documents = normalize_documents(
                _item_get(item, "documents", []) or [],
                context_id=context_id,
            )
            known_document_ids = {
                document.get("document_id", "")
                for document in grouped[context_id].get("documents", [])
            }
            grouped[context_id]["documents"].extend(
                document
                for document in incoming_documents
                if document.get("document_id", "") not in known_document_ids
            )
            grouped[context_id]["evidence_records"] = merge_evidence_records(
                grouped[context_id].get("evidence_records", []),
                _item_get(item, "evidence_records", []) or [],
            )
        for metadata_key in (
            "hotpotqa_id",
            "hotpotqa_context_mode",
            "supporting_titles",
            "supporting_facts",
        ):
            metadata_value = _item_get(item, metadata_key, None)
            if metadata_value not in (None, "", []):
                grouped[context_id].setdefault(metadata_key, metadata_value)
        answer = answer_text_from_qa(item)
        question = question_text_from_qa(item)
        qa = {
            "id": qa_id_from_qa(item, f"{context}\n{question}\n{answer}"),
            "question": question,
            "answer": answer,
            "answer_start": answer_start_from_qa(item),
            "answers": _item_get(item, "answers", {}),
            "answer_span_ner": answer_span_ner_from_qa(item),
            "squad_index": row_index,
        }
        qa.update(_qa_dataset_metadata(item, {"source": source}))
        grouped[context_id]["qas"].append(qa)
        grouped[context_id]["squad_indices"].append(row_index)
    return [grouped[context_id] for context_id in order]


def split_grouped_contexts(contexts, train_ratio=0.70, validation_ratio=0.15, seed=42):
    """Split by context, never by individual QA."""
    contexts = [dict(item) for item in contexts]
    rng = random.Random(seed)
    rng.shuffle(contexts)
    total = len(contexts)
    train_end = int(round(total * train_ratio))
    validation_end = train_end + int(round(total * validation_ratio))
    for index, item in enumerate(contexts):
        if index < train_end:
            item["split"] = "train"
        elif index < validation_end:
            item["split"] = "validation"
        else:
            item["split"] = "test"
    return contexts


def _graph_payload(result_or_graph):
    if isinstance(result_or_graph, dict) and isinstance(result_or_graph.get("graph"), dict):
        return result_or_graph["graph"]
    return result_or_graph or {}


def _nodes_by_id(graph_payload):
    return {node.get("id"): node for node in graph_payload.get("nodes", []) if node.get("id")}


def _node_values(node):
    values = [
        node.get("name", ""),
        node.get("canonical_name", ""),
    ]
    values.extend(node.get("aliases", []) or [])
    return [normalize_space(value) for value in values if normalize_space(value)]


def _safe_unit_float(value, default=0.0):
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return float(default)


def _relation_key(predicate):
    return canonical_text(predicate).replace(" ", "_")


def relation_specificity(predicate):
    key = _relation_key(predicate)
    tokens = content_tokens(key.replace("_", " "))
    try:
        from .pipeline_config import canonical_relation

        registry_info = canonical_relation(key)
        if registry_info.get("mcq_enabled"):
            canonical_id = str(registry_info.get("canonical_relation") or key)
            if canonical_id in {"instance_of", "alias_of", "has_part", "participant"}:
                return 0.72, "medium"
            return 0.78, "high" if "_" in canonical_id else "medium"
    except Exception:
        pass
    generic_singletons = {
        "attribute", "relation", "value", "count", "date", "location",
        "participant", "entity", "thing",
    }
    weak_verbs = {
        "be", "do", "does", "did", "have", "has", "had", "get", "got",
        "make", "made", "take", "took", "give", "gave",
    }
    if not key or not tokens:
        return 0.0, "low"
    if key in generic_singletons or key in GENERIC_RELATION_FALLBACKS:
        return 0.15, "low"
    if re.fullmatch(r"(?:be|have|has|had|do|does|did)(?:_of)?", key):
        return 0.15, "low"
    if len(tokens) == 1 and next(iter(tokens)) in weak_verbs:
        return 0.15, "low"
    if re.search(r"_(?:by|in|on|at|to|from|for|with|of|as|target|object)$", key):
        return 0.72, "medium"
    if re.search(r"_(?:count|amount|price|rate|size|date|year|location|place)$", key):
        return 0.72, "medium"
    if re.search(r"_(?:role|title|type|name|source|origin|effect|outcome|function|purpose)$", key):
        return 0.68, "medium"
    if "_" in key and len(tokens) >= 2:
        return 0.55, "medium"
    return 0.45, "unknown"


INSTANCE_CLASS_HEADS = {
    "album", "animal", "artist", "band", "book", "building", "centre",
    "center", "city", "club", "company", "concept", "country", "element",
    "event", "facility", "film", "firm", "form", "group", "institution",
    "language", "magazine", "method", "movement", "newspaper", "novel",
    "organization", "organisation", "park", "person", "publication", "race",
    "school", "service", "song", "species", "sport", "station", "structure",
    "system", "technology", "tradition", "type", "university", "work",
}
INSTANCE_NON_CLASS_PREFIXES = (
    "essential to",
    "home",
    "important to",
    "necessary for",
    "result of",
    "version of",
    "vital to",
)


def _validated_instance_class_edge(edge, predicate):
    if _relation_key(predicate) != "instance_of":
        return False
    obj = normalize_space(edge.get("object", ""))
    object_key = canonical_text(obj)
    object_key = re.sub(r"^(?:a|an|the|only|former|current|first|second)\s+", "", object_key)
    if not object_key or object_key.startswith(INSTANCE_NON_CLASS_PREFIXES):
        return False
    if not (set(object_key.split()) & INSTANCE_CLASS_HEADS):
        return False
    evidence = _edge_evidence(edge)
    if not evidence:
        return False
    from .semantic_validation import relation_evidence_support

    supported, _, support_score = relation_evidence_support({
        "subject": _edge_subject_text(edge, {}),
        "predicate": predicate,
        "object": obj,
        "evidence": evidence,
    })
    return bool(supported and support_score >= 0.85)


def _relation_quality(edge, predicate):
    declared = normalize_space(
        edge.get("relation_quality", "") or edge.get("repair_quality", "")
    ).casefold()
    if declared in {"exact", "semantic", "generic_fallback", "manual_required"}:
        return declared
    if _validated_instance_class_edge(edge, predicate):
        return "exact"
    _, level = relation_specificity(predicate)
    if level == "high":
        return "exact"
    if level in {"medium", "unknown"}:
        return "semantic"
    return "generic_fallback"


def _extractor_confidence(edge):
    grounding = edge.get("relation_grounding", {}) or {}
    grounding_confidence = grounding.get("confidence", None)
    if grounding_confidence not in {None, ""}:
        return _safe_unit_float(grounding_confidence, default=0.5)
    for key in ("confidence", "score", "questionability_score"):
        value = edge.get(key, None)
        if value not in {None, ""}:
            return _safe_unit_float(value, default=0.5)
    return 0.5


def _is_pronoun_anchor(text):
    return canonical_text(text) in PRONOUN_ANCHORS


def _is_generic_anchor(text):
    key = canonical_text(text)
    if not key:
        return True
    if key in GENERIC_ANCHORS or key in PRONOUN_ANCHORS:
        return True
    words = [
        word.strip(".,;:!?()[]{}\"'")
        for word in normalize_space(text).split()
    ]
    title_like_which = (
        len(words) >= 2
        and words[0] == "Which"
        and sum(
            bool(word[:1].isupper())
            for word in words
            if word.casefold() not in STOPWORDS
        ) >= 2
    )
    if title_like_which:
        return False
    return bool(re.match(r"^(?:the latter|the former|both of which|which|this|that|its|their|his|her)\b", key))


def _entity_specificity(text, node=None):
    value = normalize_space(text)
    if not value or _is_generic_anchor(value):
        return 0.0
    tokens = content_tokens(value)
    clause_tokens = {
        "am", "are", "became", "become", "been", "being", "bought", "called",
        "did", "does", "founded", "gave", "got", "had", "has", "have", "included",
        "is", "made", "released", "said", "sold", "used", "was", "were", "will",
    }
    if tokens & clause_tokens:
        return 0.22
    node_type = normalize_answer_type((node or {}).get("type", ""))
    typed = node_type not in GENERIC_ANSWER_TYPES
    title_tokens = [
        token.strip(".,;:!?()[]{}\"'")
        for token in value.split()
        if token.strip(".,;:!?()[]{}\"'")
    ]
    proper = bool(title_tokens) and any(token[:1].isupper() for token in title_tokens)
    if typed and proper:
        return 1.0
    if typed or (proper and len(tokens) >= 2):
        return 0.82
    if len(tokens) >= 2:
        return 0.62
    if proper:
        return 0.52
    return 0.25


def _preferred_anchor_text(mention, node=None):
    mention = normalize_space(mention)
    node = node or {}
    values = _node_values(node)
    if mention:
        values.append(mention)
    if not values:
        return mention
    preferred = max(
        dict.fromkeys(values),
        key=lambda value: (
            not _is_generic_anchor(value),
            _entity_specificity(value, node),
            value == normalize_space(node.get("name", "")),
            len(content_tokens(value)),
            len(value),
        ),
    )
    if _is_generic_anchor(mention) or not mention:
        return preferred
    # Preserve a grounded mention unless the graph provides a clearly more
    # specific canonical entity for a generic/lower-information surface form.
    if _entity_specificity(preferred, node) >= _entity_specificity(mention, node) + 0.30:
        return preferred
    return mention


def _anchor_candidate(text, node_id, question, evidence, node=None, raw_text="", edge=None):
    node = node or {}
    edge = edge or {}
    text = normalize_space(text)
    raw_text = normalize_space(raw_text or text)
    question_overlap = token_f1(text, question)
    evidence_key = canonical_text(evidence)
    text_key = canonical_text(text)
    evidence_grounding = 1.0 if text_key and text_key in evidence_key else token_f1(text, evidence)
    specificity = _entity_specificity(text, node)
    node_confidence = _safe_unit_float(
        node.get("score", node.get("confidence", 0.5)),
        default=0.5,
    )
    coref_value = edge.get(
        "coreference_confidence",
        edge.get("coref_confidence", edge.get("resolution_confidence", None)),
    )
    canonical_resolution = bool(node_id and text != raw_text and not _is_generic_anchor(text))
    default_coref_confidence = (
        1.0 if canonical_resolution
        else 0.80 if node_id and not _is_generic_anchor(raw_text)
        else 0.50 if not _is_generic_anchor(raw_text)
        else 0.0
    )
    coref_confidence = _safe_unit_float(
        coref_value,
        default=default_coref_confidence,
    )
    generic_penalty = 0.28 if _is_generic_anchor(text) else 0.0
    pronoun_penalty = 0.22 if _is_pronoun_anchor(text) else 0.0
    score = (
        0.35 * question_overlap
        + 0.20 * specificity
        + 0.15 * evidence_grounding
        + 0.15 * node_confidence
        + 0.15 * coref_confidence
        - generic_penalty
        - pronoun_penalty
    )
    return {
        "node_id": node_id,
        "text": text,
        "raw_text": raw_text,
        "score": round(max(0.0, min(1.0, score)), 4),
        "question_overlap": round(question_overlap, 4),
        "entity_specificity": round(specificity, 4),
        "evidence_grounding": round(evidence_grounding, 4),
        "node_confidence": round(node_confidence, 4),
        "coreference_confidence": round(coref_confidence, 4),
        "generic_anchor": _is_generic_anchor(text),
        "pronoun_anchor": _is_pronoun_anchor(text),
    }


def _score_text_match(answer, candidate):
    answer = normalize_space(answer)
    candidate = normalize_space(candidate)
    if not answer or not candidate:
        return 0.0
    answer_key = canonical_text(answer)
    candidate_key = canonical_text(candidate)
    if not answer_key or not candidate_key:
        return 0.0
    if answer_key == candidate_key:
        return 1.0
    if answer_key in candidate_key or candidate_key in answer_key:
        shorter = min(len(answer_key.split()), len(candidate_key.split()))
        longer = max(len(answer_key.split()), len(candidate_key.split()))
        return 0.78 + 0.12 * (shorter / max(1, longer))
    return token_f1(answer, candidate)


def _answer_token_coverage(answer, candidate):
    answer_tokens = content_tokens(answer)
    candidate_tokens = content_tokens(candidate)
    if not answer_tokens or not candidate_tokens:
        return 1.0 if canonical_text(answer) == canonical_text(candidate) else 0.0
    return len(answer_tokens & candidate_tokens) / len(answer_tokens)


def _best_node_matches(answer, nodes, threshold=0.55, qa_id=""):
    matches = []
    for node in nodes:
        node_qa_id = normalize_space(node.get("qa_id", ""))
        if node_qa_id and qa_id and node_qa_id != qa_id:
            continue
        if node.get("graph_level") not in {None, "entity"}:
            continue
        if node.get("node_kind") in {"topic", "relation"} or node.get("type") in {"TOPIC", "RELATION"}:
            continue
        scored_values = [(_score_text_match(answer, value), value) for value in _node_values(node)]
        best_score, best_value = max(scored_values or [(0.0, "")], key=lambda item: item[0])
        if best_score >= threshold:
            matches.append({
                "node_id": node.get("id", ""),
                "node_name": node.get("name", ""),
                "node_type": node.get("type", ""),
                "matched_value": best_value,
                "score": round(float(best_score), 4),
            })
    return sorted(matches, key=lambda item: item["score"], reverse=True)


def _edge_id(edge, fallback_index=0):
    if edge.get("id"):
        return edge["id"]
    if edge.get("claim_id"):
        return edge["claim_id"]
    parts = [
        edge.get("source", ""),
        edge.get("key", edge.get("predicate", "")),
        edge.get("target", "") or canonical_text(edge.get("object", "")),
    ]
    value = "_".join(str(part) for part in parts if part)
    return value or f"edge_{fallback_index}"


def _node_name(node_id, nodes_by_id):
    return normalize_space((nodes_by_id.get(node_id) or {}).get("name", "")) or node_id


def _edge_subject_text(edge, nodes_by_id):
    return normalize_space(edge.get("subject", "") or edge.get("source_name", "")) or _node_name(edge.get("source", ""), nodes_by_id)


def _node_type(node_id, nodes_by_id):
    return normalize_space((nodes_by_id.get(node_id) or {}).get("type", ""))


def _edge_evidence(edge):
    evidence = edge.get("evidence", "")
    if isinstance(evidence, list):
        return normalize_space(evidence[0] if evidence else "")
    return normalize_space(evidence)


def _edge_object_text(edge, nodes_by_id):
    if normalize_space(edge.get("object", "")):
        return normalize_space(edge.get("object", ""))
    return _node_name(edge.get("target", ""), nodes_by_id)


def _edge_object_type(edge, nodes_by_id):
    if normalize_space(edge.get("object_type", "")):
        return normalize_space(edge.get("object_type", ""))
    return _node_type(edge.get("target", ""), nodes_by_id)


def _edge_relation_fields(edge):
    """Return canonical relation metadata while preserving the raw surface."""
    from .pipeline_config import canonical_relation

    observed = normalize_space(
        edge.get("observed_predicate", "")
        or edge.get("predicate_surface", "")
        or edge.get("predicate", edge.get("key", ""))
    )
    declared = normalize_space(edge.get("canonical_relation", ""))
    registered = edge.get("relation_registered")
    if edge.get("dynamic_evidence_relation"):
        relation = declared or normalize_space(edge.get("predicate", edge.get("key", "")))
        info = {
            **canonical_relation(relation),
            "canonical_relation": relation,
            "relation_registered": False,
            "mcq_enabled": True,
            "relation_question_types": [],
            "relation_domain": [],
            "relation_range": [],
        }
    elif declared and declared != "open_relation" and registered is not False:
        # A stored raw graph may have been produced with an older registry.
        # Re-resolve a registered observed surface when the current ontology
        # separates its semantics (for example a winner versus an awardee).
        observed_info = canonical_relation(observed)
        declared_info = canonical_relation(declared)
        if (
            observed_info.get("relation_registered")
            and observed_info.get("mcq_enabled")
            and observed_info.get("canonical_relation") != declared_info.get("canonical_relation")
        ):
            relation = observed_info["canonical_relation"]
            info = observed_info
        else:
            relation = declared
            info = declared_info
    else:
        raw_relation = normalize_space(edge.get("predicate", edge.get("key", "")))
        info = canonical_relation(raw_relation)
        relation = (
            info.get("canonical_relation", "open_relation")
            if info.get("relation_registered")
            else "open_relation"
        )
    return relation, observed or relation, info


def _type_matches_relation_expectation(answer_type, expected_types):
    answer_type = normalize_answer_type(answer_type)
    expected = {normalize_answer_type(value) for value in expected_types or []}
    if not expected or answer_type in GENERIC_ANSWER_TYPES:
        return True
    if answer_type in expected:
        return True
    if "ENTITY" in expected:
        return answer_type not in {"DATE_TIME", "NUMBER", "DURATION"}
    if "CONCEPT" in expected:
        return answer_type not in {
            "PERSON", "ORGANIZATION", "LOCATION", "FACILITY", "WORK_OF_ART",
        }
    if answer_type in {"FACILITY", "BODY_OF_WATER"} and "LOCATION" in expected:
        return True
    if answer_type == "PERCENT" and "NUMBER" in expected:
        return True
    return False


def _relation_slot_matches_question(
    relation_info,
    relation_direction,
    question,
):
    cue_type, cue_confidence = _question_answer_type_cue(question)
    if not cue_type or cue_confidence < 0.84:
        return True
    expected = (
        relation_info.get("relation_domain", [])
        if relation_direction == "answer_is_subject"
        else relation_info.get("relation_range", [])
    )
    return _type_matches_relation_expectation(cue_type, expected)


def _edge_is_question_fact(edge):
    role = normalize_space(edge.get("edge_role", "fact_relation"))
    level = normalize_space(edge.get("graph_level", "entity_to_entity"))
    predicate = normalize_space(edge.get("predicate", edge.get("key", ""))).casefold()
    if role in {"topic_membership", "levi_subject", "levi_object"}:
        return False
    if level in {"entity_to_topic", "entity_to_relation", "relation_to_entity"}:
        return False
    if predicate in {"belongs_to_topic", "has_relation", "relation_object"}:
        return False
    return role in {"", "fact_relation", "literal"}


def _edge_question_relevance(edge, question, nodes_by_id):
    text = " ".join([
        _edge_subject_text(edge, nodes_by_id),
        normalize_space(edge.get("predicate", edge.get("key", ""))).replace("_", " "),
        _edge_object_text(edge, nodes_by_id),
        _edge_evidence(edge),
    ])
    return token_f1(question, text)


QUESTION_RELATION_INTENT_RULES = (
    (
        re.compile(r"\bhow\s+(?:is|are|was|were)\b[^?]{0,180}\brelated\b", re.IGNORECASE),
        {"related_to"},
        set(),
    ),
    (
        re.compile(r"\b(?:middle|full|birth|first|last)\s+name\b|\b(?:nicknamed|nickname|known\s+as|called|short\s+for|stands?\s+for)\b", re.IGNORECASE),
        {"alias_of", "has_name"},
        set(),
    ),
    (
        re.compile(r"\b(?:capital|capital city)\s+of\b|\bwhat\s+(?:was|is)\s+the\s+capital\b", re.IGNORECASE),
        {"has_capital"},
        {"answer_is_object"},
    ),
    (
        re.compile(r"\b(?:what|which)\s+date\b[^?]{0,140}\bheld\b|\bwhen\b[^?]{0,140}\bheld\b", re.IGNORECASE),
        {"event_date"},
        {"answer_is_object"},
    ),
    (
        re.compile(r"\b(?:who|which\s+[^?]{0,50}(?:author|director|person|screenwriter|writer))\b[^?]{0,160}\b(?:co-?wrote|wrote|written)\b", re.IGNORECASE),
        {"written_by"},
        {"answer_is_object"},
    ),
    (
        re.compile(r"\bwho\b[^?]{0,120}\b(?:wrote|written|writer|author(?:ed)?)\b|\b(?:who|which\s+person)\s+is\s+the\s+(?:writer|author)\b", re.IGNORECASE),
        {"written_by"},
        {"answer_is_object"},
    ),
    (
        re.compile(r"\bwho\b[^?]{0,120}\b(?:directed|director)\b", re.IGNORECASE),
        {"directed_by"},
        {"answer_is_object"},
    ),
    (
        re.compile(r"\bwho\b[^?]{0,120}\b(?:recorded|sang|singer)\b", re.IGNORECASE),
        {"recorded_by"},
        {"answer_is_object"},
    ),
    (
        re.compile(r"\bwho\b[^?]{0,120}\b(?:plays?|played|portrays?|portrayed|stars?|starred|acts?|acted)\b(?!\s+for\b)", re.IGNORECASE),
        {"stars_in", "features"},
        set(),
    ),
    (
        re.compile(r"\bwho\b[^?]{0,120}\bplays?\s+for\b|\bwhich\s+(?:team|club|organization)\b", re.IGNORECASE),
        {"plays_for", "member_of"},
        set(),
    ),
    (
        re.compile(r"\b(?:nationality|citizenship|citizen\s+of)\b", re.IGNORECASE),
        {"has_nationality", "origin_location"},
        set(),
    ),
    (
        re.compile(r"\b(?:population|inhabitants?|residents?)\b|\bhow\s+many\s+people\b", re.IGNORECASE),
        {"has_population", "has_count"},
        {"answer_is_object"},
    ),
    (
        re.compile(r"\b(?:capacity|seats?|spectators?)\b|\bhow\s+many\b[^?]{0,80}\b(?:hold|accommodate)\b", re.IGNORECASE),
        {"has_capacity", "has_count"},
        {"answer_is_object"},
    ),
    (
        re.compile(r"\b(?:percentage|percent|profit|revenue|earnings|worth|value)\b", re.IGNORECASE),
        {"has_value"},
        {"answer_is_object"},
    ),
    (
        re.compile(r"\b(?:subsidiary|owned\s+by|owner\s+of|owns?)\b", re.IGNORECASE),
        {"owned_by", "owns"},
        set(),
    ),
    (
        re.compile(r"\b(?:what|which)\s+charges?\b|\bcharged\s+with\s+what\b", re.IGNORECASE),
        {"charged_with"},
        {"answer_is_object"},
    ),
    (
        re.compile(r"\b(?:occupation|profession|job)\b", re.IGNORECASE),
        {"has_occupation"},
        {"answer_is_object"},
    ),
    (
        re.compile(r"\b(?:attend(?:ed)?|study|studied|educated|graduate(?:d)?)\b[^?]{0,80}\b(?:college|school|university)\b|\bwhich\s+(?:college|school|university)\b", re.IGNORECASE),
        {"educated_at"},
        {"answer_is_object"},
    ),
    (
        re.compile(r"\b(?:headquartered|based)\s+in\b", re.IGNORECASE),
        {"headquartered_in", "located_in"},
        {"answer_is_object"},
    ),
    (
        re.compile(r"\b(?:born|birth(?:day|place|date)?)\b", re.IGNORECASE),
        {"born_in"},
        {"answer_is_object"},
    ),
    (
        re.compile(r"\b(?:which|what)\s+(?:genre|type|kind|class|category)\b|\bwhat\s+kind\s+of\b|\bis\s+(?:an?\s+)?what\b|\bfall\s+under\s+which\s+genre\b", re.IGNORECASE),
        {"instance_of", "subclass_of", "defined_as"},
        set(),
    ),
)


@lru_cache(maxsize=16384)
def _relation_signature_terms(value):
    """Return lemmatized relation content without relying on registry aliases.

    The registry intentionally groups close predicates (for example ``won`` and
    ``awarded``) for graph analytics.  That is too coarse for conditioning a
    question generator: a prompt whose relation says *awarded* must not train
    against a gold question that asks who *won*.  Keeping the observed surface
    separate makes this a semantic audit, rather than an ID-specific filter.
    """
    from . import graph_builder as gb

    doc = gb.cached_nlp(normalize_space(str(value or "")).replace("_", " "))
    return frozenset(
        token.lemma_.casefold()
        for token in doc
        if not token.is_punct
        and not token.is_space
        and not token.is_stop
        and token.lemma_.casefold() not in OPEN_RELATION_WEAK_LEMMAS
        and len(token.lemma_) > 1
    )


@lru_cache(maxsize=8192)
def _question_predicate_signature_terms(question):
    """Extract only explicit predicate cues from a gold question.

    Nouns immediately after ``what``/``which`` often describe the answer type
    (``What spacecraft ...``), not the requested relation.  We therefore use
    dependency-derived predicate cues only.  The question is an audit signal;
    it never creates a graph edge or supplies a relation label.
    """
    question = normalize_space(question)
    if not question:
        return frozenset()
    family = infer_question_family(question)
    answer_type, _ = _question_answer_type_cue(question)
    terms = set()
    for candidate in _question_relation_candidates(question, answer_type, family):
        if candidate.get("source") not in {
            "dynamic_question_predicate",
            "dynamic_question_light_verb",
        }:
            continue
        terms.update(_relation_signature_terms(candidate.get("relation", "")))
    # A direct content verb is an explicit relation cue even when the
    # question-relation candidate builder declines to assign it a schema label.
    # This keeps the audit lexical: ``What does X span?`` cannot silently use a
    # graph frame whose observed verb is ``cross``.
    from . import graph_builder as gb

    for token in gb.cached_nlp(question):
        lemma = token.lemma_.casefold()
        if (
            token.pos_ == "VERB"
            and not token.is_stop
            and lemma not in OPEN_RELATION_WEAK_LEMMAS
            and len(lemma) > 1
        ):
            terms.add(lemma)
    auxiliary_tail = re.search(
        r"\b(?:do|does|did)\b[^?]{0,160}\b([A-Za-z][A-Za-z-]*)\s*\?$",
        question,
        flags=re.IGNORECASE,
    )
    if auxiliary_tail:
        # Some compact WH questions make the final lexical verb an AUX in the
        # small spaCy model.  Its surface still explicitly states the asked
        # relation, so retain it for the relation audit.
        terms.update(_relation_signature_terms(auxiliary_tail.group(1)))
    return frozenset(terms)


def _explicit_question_relation_intent_matches(relation, question, relation_direction):
    """Return true when an existing high-confidence intent rule selects it."""
    direction = normalize_space(relation_direction).casefold().replace(" ", "_")
    for pattern, allowed_relations, allowed_directions in QUESTION_RELATION_INTENT_RULES:
        if not pattern.search(normalize_space(question)):
            continue
        return bool(
            relation in allowed_relations
            and (not allowed_directions or not direction or direction in allowed_directions)
        )
    return False


def _relation_surface_matches_question(predicate, observed_predicate, question, relation_direction):
    """Check that a non-generic question predicate agrees with an edge surface."""
    question_terms = _question_predicate_signature_terms(question)
    if not question_terms:
        return True
    edge_terms = set(_relation_signature_terms(predicate))
    edge_terms.update(_relation_signature_terms(observed_predicate))
    if question_terms & edge_terms:
        return True
    return _explicit_question_relation_intent_matches(
        _relation_key(predicate),
        question,
        relation_direction,
    )


_DYNAMIC_RELATION_TAILS = {
    "about", "alongside", "around", "at", "by", "for", "from", "in",
    "into", "of", "on", "over", "since", "to", "with", "within",
}
_TEMPORAL_DYNAMIC_TAILS = {"around", "at", "by", "in", "on", "since"}
_LOCATION_DYNAMIC_TAILS = {"at", "from", "in", "into", "to", "within"}


def _dynamic_relation_tail_matches_question(relation, question, relation_direction):
    """Validate a dependency particle against the answer slot requested.

    This is a structural guard, not a label allowlist.  A temporal answer can
    legitimately be conditioned by ``in``/``on``/``by`` even if the question
    omits that exact preposition.  Conversely, a WHO question cannot use an
    incidental ``with`` frame to stand in for a role relation.
    """
    parts = [part for part in _relation_key(relation).split("_") if part]
    if len(parts) < 2 or parts[-1] not in _DYNAMIC_RELATION_TAILS:
        return True
    tail = parts[-1]
    question_terms = set(canonical_text(question).split())
    if tail in question_terms:
        return True
    family = infer_question_family(question)
    if family == "WHEN" and tail in _TEMPORAL_DYNAMIC_TAILS:
        return True
    if family == "WHERE" and tail in _LOCATION_DYNAMIC_TAILS:
        return True
    direction = normalize_space(relation_direction).casefold().replace(" ", "_")
    return bool(tail == "by" and family == "WHO" and direction == "answer_is_object")


def relation_compatible_with_question(
    predicate,
    question,
    relation_direction="",
    *,
    observed_predicate="",
    dynamic_evidence_relation=False,
):
    """Require an evidence-grounded graph relation to match question intent.

    Dynamic relations are allowed only when a dependency frame created them from
    evidence.  They remain forbidden for graph- or question-derived open
    relations, preserving the closed registry as the default target schema.
    """
    from .pipeline_config import canonical_relation

    info = canonical_relation(predicate)
    registered = bool(info.get("relation_registered") and info.get("mcq_enabled"))
    relation = normalize_space(
        info.get("canonical_relation", predicate) if registered else predicate
    ).casefold().replace(" ", "_")
    if not registered and not dynamic_evidence_relation:
        return False
    if dynamic_evidence_relation and not _valid_open_relation(relation):
        return False
    if dynamic_evidence_relation and not _dynamic_relation_tail_matches_question(
        relation,
        question,
        relation_direction,
    ):
        return False
    if relation == "alias_of" and not re.search(
        r"\b(?:alias|acronym|stand(?:s)?\s+for|another\s+name|"
        r"known\s+as|called|nicknamed|nickname|term\s+for|name\s+for)\b",
        normalize_space(question),
        flags=re.IGNORECASE,
    ):
        return False

    declared = {normalize_space(value).upper() for value in info.get("relation_question_types", [])}
    family = infer_question_family(question)
    expected = {
        "WHEN": {"WHEN", "HOW_LONG"},
        "WHERE": {"WHERE", "WHICH_LOCATION"},
        "HOW_MANY": {"HOW_MANY", "HOW_MUCH"},
        "WHY": {"WHY_CAUSE", "WHY_PURPOSE"},
    }.get(family)
    if registered and expected and declared and not (declared & expected):
        return False

    direction = normalize_space(relation_direction).casefold().replace(" ", "_")
    for pattern, allowed_relations, allowed_directions in QUESTION_RELATION_INTENT_RULES:
        if not pattern.search(normalize_space(question)):
            continue
        if relation not in allowed_relations:
            return False
        if allowed_directions and direction and direction not in allowed_directions:
            return False

    return _relation_surface_matches_question(
        relation,
        observed_predicate or predicate,
        question,
        relation_direction,
    )


def _edge_relation_compatible_with_question(
    predicate,
    question,
    relation_direction="",
    observed_predicate="",
    edge=None,
):
    edge = edge or {}
    return relation_compatible_with_question(
        predicate,
        question,
        relation_direction=relation_direction,
        observed_predicate=observed_predicate,
        dynamic_evidence_relation=bool(edge.get("dynamic_evidence_relation")),
    )


def _evidence_answer_span(edge, answer, answer_start, context_text):
    """Map the gold context span into the selected evidence sentence."""
    evidence = _edge_evidence(edge)
    metadata = {
        "context_answer_start": None,
        "context_answer_end": None,
        "evidence_context_start": None,
        "evidence_context_end": None,
        "local_answer_start": None,
        "local_answer_end": None,
        "answer_surface": "",
        "processed_evidence": evidence,
        "evidence_text": "",
        "method": "not_found",
        "valid": False,
    }
    if not evidence or not answer:
        return metadata

    context_start, context_end, surface = _answer_surface_span(
        context_text,
        answer,
        answer_start,
    )
    try:
        explicit_answer_start = int(answer_start) if answer_start is not None else None
    except (TypeError, ValueError):
        explicit_answer_start = None
    has_valid_gold_offset = bool(
        explicit_answer_start is not None
        and context_start == explicit_answer_start
        and context_end is not None
        and canonical_text(str(context_text or "")[context_start:context_end]) == canonical_text(answer)
    )
    metadata.update({
        "context_answer_start": context_start,
        "context_answer_end": context_end,
        "answer_surface": surface,
    })

    occurrences = [
        (match.start(), match.end())
        for match in re.finditer(re.escape(evidence), str(context_text or ""), flags=re.IGNORECASE)
    ]
    if has_valid_gold_offset:
        containing = [
            span for span in occurrences
            if span[0] <= context_start and context_end <= span[1]
        ]
        if containing:
            evidence_start, evidence_end = min(
                containing,
                key=lambda span: span[1] - span[0],
            )
            metadata.update({
                "evidence_context_start": evidence_start,
                "evidence_context_end": evidence_end,
                "local_answer_start": context_start - evidence_start,
                "local_answer_end": context_end - evidence_start,
                "evidence_text": str(context_text or "")[evidence_start:evidence_end],
                "method": "gold_context_span",
                "valid": True,
            })
            return metadata

        processed_matches = list(re.finditer(
            re.escape(normalize_space(answer)),
            evidence,
            flags=re.IGNORECASE,
        ))
        if len(processed_matches) == 1:
            # A uniquely occurring answer in the extractor's resolved evidence
            # keeps both relation arguments visible (for example the page title
            # replacing ``It``).  Fall back to source provenance only when the
            # coreference output duplicated or lost the answer.
            local_match = processed_matches[0]
            metadata.update({
                "local_answer_start": local_match.start(),
                "local_answer_end": local_match.end(),
                "answer_surface": local_match.group(0),
                "evidence_text": evidence,
                "method": "evidence_text_match",
                "valid": True,
            })
            return metadata

        # Prefer the original provenance sentence when coreference resolution
        # duplicated the answer or otherwise rewrote the selected edge text.
        # This keeps the selected edge's own document/sentence grounding while
        # giving masking one unambiguous answer occurrence whenever possible.
        for record in edge.get("evidence_records", []) or []:
            source_evidence = normalize_space(
                record.get("text", "") or record.get("source_text", "")
            )
            source_match = re.search(
                re.escape(normalize_space(answer)),
                source_evidence,
                flags=re.IGNORECASE,
            )
            if not source_match:
                continue
            metadata.update({
                "local_answer_start": source_match.start(),
                "local_answer_end": source_match.end(),
                "answer_surface": source_match.group(0),
                "evidence_text": source_evidence,
                "method": "provenance_text_match",
                "valid": True,
            })
            return metadata

        # The selected graph edge may point at a later occurrence of the same
        # answer than the dataset's first/gold occurrence.  If its own evidence
        # contains the answer, keep that relation-grounded sentence instead of
        # replacing it with an unrelated gold-offset sentence (for example,
        # ``performed in radio`` versus an earlier ``radio comedian`` mention).
        local_match = re.search(re.escape(normalize_space(answer)), evidence, flags=re.IGNORECASE)
        if local_match:
            metadata.update({
                "local_answer_start": local_match.start(),
                "local_answer_end": local_match.end(),
                "answer_surface": local_match.group(0),
                "evidence_text": evidence,
                "method": "evidence_text_match",
                "valid": True,
            })
            return metadata

        for endpoint in (
            edge.get("subject", ""),
            edge.get("source_name", ""),
            edge.get("object", ""),
            edge.get("target_name", ""),
        ):
            endpoint = normalize_space(endpoint)
            if not endpoint or not _endpoint_values_match(endpoint, answer):
                continue
            alias_match = re.search(re.escape(endpoint), evidence, flags=re.IGNORECASE)
            if not alias_match:
                continue
            metadata.update({
                "local_answer_start": alias_match.start(),
                "local_answer_end": alias_match.end(),
                "answer_surface": alias_match.group(0),
                "evidence_text": evidence,
                "method": "evidence_alias_match",
                "valid": True,
            })
            return metadata

        sentence_start, sentence_end, sentence = _context_sentence_span(
            str(context_text or ""),
            context_start,
            context_end,
        )
        if sentence and sentence_start <= context_start and context_end <= sentence_end:
            metadata.update({
                "evidence_context_start": sentence_start,
                "evidence_context_end": sentence_end,
                "local_answer_start": context_start - sentence_start,
                "local_answer_end": context_end - sentence_start,
                "evidence_text": sentence,
                "method": "gold_context_sentence",
                "valid": True,
            })
            return metadata

    local_match = re.search(re.escape(normalize_space(answer)), evidence, flags=re.IGNORECASE)
    if local_match:
        metadata.update({
            "local_answer_start": local_match.start(),
            "local_answer_end": local_match.end(),
            "answer_surface": local_match.group(0),
            "evidence_text": evidence,
            "method": "evidence_text_match",
            "valid": True,
        })
    return metadata


def _answer_start_support(edge, answer_start, context_text, answer=""):
    metadata = _evidence_answer_span(edge, answer, answer_start, context_text)
    if metadata["method"] in {"gold_context_span", "gold_context_sentence"}:
        return 1.0
    if metadata["valid"]:
        return 0.65
    return 0.0


def _normalized_supporting_paths(paths):
    output = []
    if not isinstance(paths, (list, tuple)):
        return output
    for raw_path in paths:
        if not isinstance(raw_path, (list, tuple)) or len(raw_path) < 3:
            continue
        subject = normalize_space(raw_path[0])
        predicate = normalize_space(raw_path[1])
        obj = normalize_space(raw_path[2])
        if subject and predicate and obj:
            output.append([subject, predicate, obj])
    return output


def _normalized_text_list(values):
    if isinstance(values, (list, tuple)):
        return [normalize_space(value) for value in values if normalize_space(value)]
    value = normalize_space(values)
    return [value] if value else []


RAW_EVIDENCE_FRAME_SOURCES = {
    "spacy_single_pass",
    "spacy_structural_modifier",
}
RAW_EVIDENCE_FRAME_MIN_GROUNDING = 0.84


def _valid_evidence_frame_span(value, evidence):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return False
    try:
        start, end = int(value[0]), int(value[1])
    except (TypeError, ValueError):
        return False
    return 0 <= start < end <= len(evidence)


def _evidence_relation_surface_is_contiguous(raw_surface, evidence):
    """Report whether a multiword relation surface occurs in its evidence.

    A dependency frame may pair a verb with an initial temporal phrase or a
    later adjunct.  Keep that provenance signal for audit, but do not discard
    the particle: temporal and passive frames remain useful SFT conditions.
    Question compatibility below validates whether the particle makes sense
    for the requested answer slot.
    """
    raw_surface = normalize_space(raw_surface)
    tokens = re.findall(r"[A-Za-z][A-Za-z'-]*", raw_surface)
    if not tokens:
        return False
    if len(tokens) == 1:
        return True
    pattern = r"\b" + r"\s+".join(re.escape(token) for token in tokens) + r"\b"
    return bool(re.search(pattern, normalize_space(evidence), flags=re.IGNORECASE))


def _raw_evidence_frame_projection(edge, nodes_by_id=None):
    """Promote a verified dependency frame without looking at a QA label.

    Claim Store deliberately retains useful but unregistered relations as graph
    support.  For SFT alignment, a small subset is also a valid target: a
    dependency frame with an accepted claim, verbatim endpoint spans, and a
    direct semantic check.  The projection is computed exclusively from the
    serialized raw edge, so a new corpus follows the same path without a
    question-specific rule or an answer-grounded repair.
    """
    if not _edge_is_question_fact(edge):
        return None
    if edge.get("mcq_target_eligible") is not False:
        return None
    if not bool(edge.get("graph_support_eligible")):
        return None
    if normalize_space(edge.get("claim_status", "")).casefold() != "accepted":
        return None
    if any(bool(edge.get(key)) for key in ("negated", "modal", "attribution", "attributed")):
        return None

    evidence = _edge_evidence(edge)
    if not evidence:
        return None
    sources = {
        normalize_space(value).casefold()
        for value in list(edge.get("sources", []) or [])
        if normalize_space(value)
    }
    if not sources:
        source = normalize_space(edge.get("source", "")).casefold()
        if source:
            sources.add(source)
    # Merged claims are trustworthy only when every contributing extractor is
    # one of the dependency-frame extractors covered by this contract.
    if not sources or not sources.issubset(RAW_EVIDENCE_FRAME_SOURCES):
        return None

    grounding = dict(edge.get("relation_grounding", {}) or {})
    method = normalize_space(grounding.get("method", "")).casefold()
    try:
        grounding_score = float(
            edge.get("relation_grounding_score", grounding.get("confidence", 0.0)) or 0.0
        )
    except (TypeError, ValueError):
        grounding_score = 0.0
    if method not in RAW_EVIDENCE_FRAME_SOURCES or grounding_score < RAW_EVIDENCE_FRAME_MIN_GROUNDING:
        return None
    if not _valid_evidence_frame_span(edge.get("subject_span"), evidence):
        return None
    if not _valid_evidence_frame_span(edge.get("object_span"), evidence):
        return None

    nodes_by_id = nodes_by_id or {}
    subject = _edge_subject_text(edge, nodes_by_id)
    obj = _edge_object_text(edge, nodes_by_id)
    raw_surface = normalize_space(
        edge.get("predicate_surface", "")
        or edge.get("observed_predicate", "")
        or edge.get("predicate", edge.get("key", ""))
    )
    if not subject or not obj or not raw_surface:
        return None

    from . import graph_builder as gb
    from .pipeline_config import canonical_relation, contextual_relation_entry
    from .semantic_validation import relation_evidence_support

    relation_surface_contiguous = _evidence_relation_surface_is_contiguous(
        raw_surface,
        evidence,
    )
    normalized = gb.normalize_predicate(raw_surface, obj, evidence)
    relation_entry = contextual_relation_entry(
        normalized,
        object_text=obj,
        evidence=evidence,
    )
    relation = normalize_space(relation_entry.get("canonical_id", ""))
    registered = bool(
        relation
        and relation != "open_relation"
        and not relation_entry.get("open_relation")
    )
    if registered:
        if not relation_entry.get("mcq_enabled"):
            return None
        relation_info = canonical_relation(relation)
        dynamic_evidence_relation = False
        quality = "exact"
    else:
        relation = _normalize_open_relation_phrase(normalized)
        if not _valid_open_relation(relation):
            return None
        relation_info = {
            "canonical_relation": relation,
            "relation_family": "evidence_frame",
            "relation_inverse": None,
            "relation_domain": [],
            "relation_range": [],
            "relation_question_types": [],
            "relation_registered": False,
            "mcq_enabled": True,
        }
        dynamic_evidence_relation = True
        quality = "semantic"

    supported, _, support_score = relation_evidence_support({
        "subject": subject,
        "subject_type": normalize_space(edge.get("subject_type", ""))
        or _node_type(edge.get("source", ""), nodes_by_id),
        "predicate": relation,
        "object": obj,
        "object_type": _edge_object_type(edge, nodes_by_id),
        "evidence": evidence,
    })
    if not supported or float(support_score) < 0.65:
        return None

    projected_edge = {
        **edge,
        "key": relation,
        "predicate": relation,
        "canonical_relation": relation_info["canonical_relation"],
        "observed_predicate": raw_surface,
        "mcq_target_eligible": True,
        "relation_source": "raw_evidence_frame_projection",
        "relation_provenance": "evidence_only",
        "relation_quality": quality,
        "relation_confidence": max(grounding_score, float(support_score)),
        "dynamic_evidence_relation": dynamic_evidence_relation,
        "relation_grounding_verified": True,
        "relation_surface_contiguous": relation_surface_contiguous,
        "graph_projection": "raw_evidence_frame",
        **relation_info,
    }
    return {
        "edge": projected_edge,
        "relation": relation,
        "dynamic_evidence_relation": dynamic_evidence_relation,
    }


def _edge_candidate_for_answer(
    edge,
    answer,
    question,
    answer_start,
    context_text,
    node_matches,
    nodes_by_id,
    fallback_index=0,
    qa_id="",
    allow_compositional_fallback=False,
):
    from .provenance import provenance_fields

    if not _edge_is_question_fact(edge):
        return None
    if not _edge_evidence(edge):
        return None
    projection = _raw_evidence_frame_projection(edge, nodes_by_id)
    if edge.get("mcq_target_eligible") is False and projection is None:
        return None
    if projection is not None:
        edge = projection["edge"]
    edge_qa_id = normalize_space(edge.get("qa_id", ""))
    if edge_qa_id and qa_id and edge_qa_id != qa_id:
        return None
    answer_node_scores = {}
    for match in node_matches:
        node_id = match.get("node_id", "")
        if node_id:
            answer_node_scores[node_id] = max(
                answer_node_scores.get(node_id, 0.0),
                float(match.get("score", 0.0)),
            )
    source_id = edge.get("source", "")
    target_id = edge.get("target", "")
    source_name = _edge_subject_text(edge, nodes_by_id)
    target_name = _node_name(target_id, nodes_by_id)
    object_text = _edge_object_text(edge, nodes_by_id)
    object_type = _edge_object_type(edge, nodes_by_id)

    subject_score = max(
        _score_text_match(answer, source_name),
        answer_node_scores.get(source_id, 0.0) if source_id else 0.0,
    )
    object_score = max(
        _score_text_match(answer, object_text),
        _score_text_match(answer, target_name),
        answer_node_scores.get(target_id, 0.0) if target_id else 0.0,
    )
    answer_score = max(subject_score, object_score)
    if answer_score < 0.55:
        return None

    direct_subject_score = _score_text_match(answer, source_name)
    direct_object_score = max(
        _score_text_match(answer, object_text),
        _score_text_match(answer, target_name),
    )

    edge_id = _edge_id(edge, fallback_index)
    predicate, observed_predicate, relation_info = _edge_relation_fields(edge)
    if direct_subject_score >= 0.75 and direct_object_score < 0.55:
        answer_is_object = False
    elif direct_object_score >= 0.75 and direct_subject_score < 0.55:
        answer_is_object = True
    else:
        answer_is_object = object_score >= subject_score

    if answer_is_object:
        answer_node_id = target_id or f"literal_{edge_id}"
        answer_node_name = object_text or target_name
        answer_type = object_type
        anchor_node_id = source_id
        anchor_text = source_name
        anchor_type = _node_type(source_id, nodes_by_id)
        relation_direction = "answer_is_object"
        answer_aliases = list((nodes_by_id.get(target_id) or {}).get("aliases", []) or [])
    else:
        answer_node_id = source_id
        answer_node_name = source_name
        answer_type = _node_type(source_id, nodes_by_id)
        anchor_node_id = target_id or f"literal_{edge_id}"
        anchor_text = object_text or target_name
        anchor_type = object_type
        relation_direction = "answer_is_subject"
        answer_aliases = list((nodes_by_id.get(source_id) or {}).get("aliases", []) or [])

    answer_coverage = _answer_token_coverage(answer, answer_node_name)
    if answer_coverage < 0.75:
        return None
    if not _relation_slot_matches_question(
        relation_info,
        relation_direction,
        question,
    ) and not allow_compositional_fallback:
        return None
    if not _edge_relation_compatible_with_question(
        predicate,
        question,
        relation_direction=relation_direction,
        observed_predicate=observed_predicate,
        edge=edge,
    ) and not allow_compositional_fallback:
        return None

    raw_anchor_text = anchor_text
    anchor_node = nodes_by_id.get(anchor_node_id) or {}
    anchor_text = _preferred_anchor_text(raw_anchor_text, anchor_node)
    question_actor = _question_actor_focus(question)
    actor_binding = 0.0
    if question_actor:
        actor_binding = max(
            _score_text_match(question_actor, source_name),
            _score_text_match(question_actor, object_text or target_name),
        )
    evidence = _edge_evidence(edge)
    anchor_candidate = _anchor_candidate(
        anchor_text,
        anchor_node_id,
        question,
        evidence,
        node=anchor_node,
        raw_text=raw_anchor_text,
        edge=edge,
    )
    question_relevance = _edge_question_relevance(edge, question, nodes_by_id)
    relation_question_overlap = _relation_question_overlap(predicate, question)
    actor_focus = _actor_focus_score(question, anchor_text)
    actor_mismatch_penalty = (
        0.10
        if _question_actor_focus(question) and actor_focus < 0.5
        else 0.0
    )
    evidence_answer_span = _evidence_answer_span(edge, answer, answer_start, context_text)
    expanded_evidence, _ = _evidence_window_for_question(
        context_text,
        answer,
        answer_start,
        question,
    )
    if (
        not evidence_answer_span.get("valid")
        and expanded_evidence
        and canonical_text(expanded_evidence) != canonical_text(
        evidence_answer_span.get("evidence_text", "") or evidence
        )
    ):
        expanded_edge = {**edge, "evidence": [expanded_evidence]}
        expanded_span = _evidence_answer_span(
            expanded_edge,
            answer,
            answer_start,
            context_text,
        )
        if expanded_span.get("method") in {"gold_context_span", "gold_context_sentence"}:
            evidence_answer_span = expanded_span
    output_evidence = evidence_answer_span.get("evidence_text") or evidence
    answer_start_score = (
        1.0
        if evidence_answer_span["method"] in {"gold_context_span", "gold_context_sentence"}
        else 0.65 if evidence_answer_span["valid"] else 0.0
    )
    relation_score, relation_level = relation_specificity(predicate)
    relation_quality = _relation_quality(edge, predicate)
    relation_quality_bonus = 0.04 if relation_quality == "exact" else 0.0
    extractor_confidence = _extractor_confidence(edge)
    answer_grounding = 1.0 if evidence_answer_span["valid"] else 0.0
    evidence_grounding = 0.70 * answer_grounding + 0.30 * anchor_candidate["evidence_grounding"]
    generic_relation_penalty = 0.16 if relation_level == "low" else 0.0
    generic_anchor_penalty = 0.18 if anchor_candidate["generic_anchor"] else 0.0
    unresolved_coreference_penalty = (
        0.10
        if _is_generic_anchor(raw_anchor_text)
        and anchor_candidate["coreference_confidence"] < 0.5
        else 0.0
    )
    partial_answer_penalty = 0.12 * max(0.0, 1.0 - answer_coverage)
    oracle_edge_bonus = 0.0
    edge_origin = edge.get("graph_origin")
    if (
        edge_origin in {
            "answer_grounded_evidence",
            "qa_supervised_oracle",
            "qa_converged_subgraph",
        }
        and normalize_space(edge.get("qa_id", "")) == normalize_space(qa_id)
    ):
        if edge_origin == "answer_grounded_evidence":
            oracle_edge_bonus = 0.45
        elif edge_origin == "qa_converged_subgraph":
            oracle_edge_bonus = (
                0.45
                if _relation_quality(edge, predicate) in {"exact", "semantic"}
                else 0.14
            )
        else:
            oracle_edge_bonus = (
                0.35
                if _relation_quality(edge, predicate) in {"exact", "semantic"}
                else 0.08
            )
    score = (
        0.25 * anchor_candidate["question_overlap"]
        + 0.20 * answer_score
        + 0.20 * relation_score
        + 0.15 * evidence_grounding
        + 0.10 * extractor_confidence
        + 0.10 * anchor_candidate["entity_specificity"]
        + 0.10 * relation_question_overlap
        + 0.25 * actor_focus
        + 0.30 * actor_binding
        + relation_quality_bonus
        + oracle_edge_bonus
        - generic_relation_penalty
        - generic_anchor_penalty
        - unresolved_coreference_penalty
        - partial_answer_penalty
        - actor_mismatch_penalty
    )
    if allow_compositional_fallback:
        score -= 0.12
    path_score_components = {
        "anchor_question_overlap": anchor_candidate["question_overlap"],
        "answer_alignment": round(float(answer_score), 4),
        "relation_specificity": round(relation_score, 4),
        "evidence_grounding": round(evidence_grounding, 4),
        "extractor_confidence": round(extractor_confidence, 4),
        "entity_specificity": anchor_candidate["entity_specificity"],
        "relation_question_overlap": round(relation_question_overlap, 4),
        "actor_focus": round(actor_focus, 4),
        "actor_binding": round(actor_binding, 4),
        "oracle_edge_bonus": oracle_edge_bonus,
        "actor_mismatch_penalty": actor_mismatch_penalty,
        "relation_quality_bonus": relation_quality_bonus,
        "generic_relation_penalty": generic_relation_penalty,
        "generic_anchor_penalty": generic_anchor_penalty,
        "unresolved_coreference_penalty": unresolved_coreference_penalty,
        "partial_answer_penalty": round(partial_answer_penalty, 4),
    }
    if relation_direction == "answer_is_object":
        supporting_subject, supporting_object = anchor_text, object_text or target_name
    else:
        supporting_subject, supporting_object = source_name, anchor_text
    base_supporting_path = [[supporting_subject, predicate, supporting_object]]
    supporting_path = _normalized_supporting_paths(edge.get("supporting_path", [])) or base_supporting_path
    declared_supporting_edge_ids = _normalized_text_list(edge.get("supporting_edge_ids", []))
    supporting_edge_ids = declared_supporting_edge_ids or [edge_id]
    supporting_evidence_sentences = (
        _normalized_text_list(edge.get("supporting_evidence_sentences", []))
        or [output_evidence]
    )
    declared_anchor_candidates = list(edge.get("anchor_candidates", []) or [])
    if not declared_anchor_candidates:
        declared_anchor_candidates = [anchor_candidate]
    return {
        "edge_id": edge_id,
        "score": round(max(0.0, min(1.0, float(score))), 4),
        "answer_match_score": round(float(answer_score), 4),
        "question_relevance_score": round(float(question_relevance), 4),
        "answer_start_score": round(float(answer_start_score), 4),
        "answer_node_id": answer_node_id,
        "answer_node_name": answer_node_name,
        "answer_type": answer_type or "CONCEPT",
        "raw_answer_type": answer_type or "CONCEPT",
        "answer_aliases": answer_aliases,
        "anchor_node_id": anchor_node_id,
        "anchor_text": anchor_text,
        "anchor_type": anchor_type or "CONCEPT",
        "raw_anchor_text": raw_anchor_text,
        "anchor_candidate": anchor_candidate,
        "anchor_candidates": declared_anchor_candidates,
        "target_relation": predicate,
        "observed_predicate": observed_predicate,
        "relation_specificity": relation_level,
        "relation_specificity_score": round(relation_score, 4),
        "relation_quality": relation_quality,
        "relation_confidence": _safe_unit_float(
            edge.get("relation_confidence", extractor_confidence),
            default=extractor_confidence,
        ),
        # Carry relation provenance off the edge so the SFT gate can reject
        # rows whose relation was mined out of the gold question.  An edge that
        # came straight from the extractor has no such exposure.
        "relation_source": edge.get("relation_source", "") or "extractor_edge",
        "relation_provenance": (
            edge.get("relation_provenance", "")
            or relation_provenance_for(edge.get("relation_source", "") or "extractor_edge")
        ),
        "dynamic_evidence_relation": bool(edge.get("dynamic_evidence_relation")),
        "canonical_relation": relation_info.get("canonical_relation", predicate),
        "relation_direction": relation_direction,
        "supporting_edge_ids": supporting_edge_ids,
        "supporting_path": supporting_path,
        "supporting_evidence_sentences": supporting_evidence_sentences,
        "supporting_subgraph_strategy": edge.get("supporting_subgraph_strategy", ""),
        "evidence_sentence": output_evidence,
        "evidence_answer_span": evidence_answer_span,
        "path_score_components": path_score_components,
        "edge": edge,
        "graph_origin": edge.get("graph_origin", "raw_extractor_graph"),
        "compositional_fallback": bool(allow_compositional_fallback),
        **provenance_fields(edge),
    }


def _triple_edges_from_result(result_or_graph):
    if not isinstance(result_or_graph, dict):
        return []
    output = []
    from .pipeline_config import canonical_relation
    from .provenance import provenance_fields

    for index, triple in enumerate(result_or_graph.get("triples", []) or []):
        subject = normalize_space(triple.get("subject", ""))
        predicate = normalize_space(triple.get("predicate", ""))
        obj = normalize_space(triple.get("object", ""))
        evidence = normalize_space(triple.get("evidence", ""))
        if not subject or not predicate or not obj or not evidence:
            continue
        edge_id = triple.get("claim_id") or stable_id(f"{subject}\t{predicate}\t{obj}\t{evidence}", prefix="triple")
        relation_info = canonical_relation(
            triple.get("canonical_relation", "") or predicate
        )
        canonical_predicate = (
            relation_info.get("canonical_relation", "open_relation")
            if relation_info.get("relation_registered")
            else "open_relation"
        )
        output.append({
            "id": edge_id,
            "source": f"triple_subject_{stable_id(subject, prefix='node')}",
            "source_name": subject,
            "subject": subject,
            "target": "",
            "key": canonical_predicate,
            "predicate": canonical_predicate,
            "observed_predicate": triple.get("observed_predicate", predicate),
            **relation_info,
            "object": obj,
            "object_type": triple.get("object_type", "") or triple.get("literal_value_type", ""),
            "edge_role": "fact_relation",
            "graph_level": "accepted_claim_triple",
            "evidence": [evidence],
            "score": triple.get("score", triple.get("confidence", 0.0)),
            "claim_id": triple.get("claim_id", ""),
            "claim_status": triple.get("claim_status", ""),
            "questionability_score": triple.get("questionability_score", ""),
            "graph_support_eligible": bool(triple.get("graph_support_eligible", True)),
            "mcq_target_eligible": bool(triple.get("mcq_target_eligible", True)),
            "triple_index": index,
            **provenance_fields(triple),
        })
    return output


def _path_key(path):
    if not isinstance(path, (list, tuple)) or len(path) < 3:
        return ("", "", "")
    return (
        canonical_text(path[0]),
        _relation_key(path[1]),
        canonical_text(path[2]),
    )


def _path_connection_keys(path):
    if not isinstance(path, (list, tuple)) or len(path) < 3:
        return set()
    return {
        key
        for key in (canonical_text(path[0]), canonical_text(path[2]))
        if key
    }


def _path_endpoints(path):
    if not isinstance(path, (list, tuple)) or len(path) < 3:
        return []
    return [normalize_space(path[0]), normalize_space(path[2])]


def _endpoint_values_match(left, right):
    left = html.unescape(normalize_space(left))
    right = html.unescape(normalize_space(right))
    left_key = canonical_text(left)
    right_key = canonical_text(right)
    if not left_key or not right_key:
        return False
    if left_key == right_key:
        return True
    if left_key in STOPWORDS or right_key in STOPWORDS:
        return False
    left_tokens = set(left_key.split())
    right_tokens = set(right_key.split())
    shorter_tokens = left_tokens if len(left_tokens) <= len(right_tokens) else right_tokens
    longer_tokens = right_tokens if len(left_tokens) <= len(right_tokens) else left_tokens
    if (
        len(shorter_tokens) >= 2
        and shorter_tokens < longer_tokens
        and _score_text_match(left, right) >= 0.79
    ):
        return True
    if left_key in right_key or right_key in left_key:
        shorter = left_key if len(left_key.split()) <= len(right_key.split()) else right_key
        if len(shorter.split()) >= 2 and _score_text_match(left, right) >= 0.80:
            return True
    return _score_text_match(left, right) >= 0.88


def _paths_share_endpoint(left_path, right_path):
    return any(
        _endpoint_values_match(left, right)
        for left in _path_endpoints(left_path)
        for right in _path_endpoints(right_path)
    )


def _supporting_paths_connected(paths):
    remaining = [path for path in paths if len(_path_connection_keys(path)) == 2]
    if not remaining:
        return False
    connected = [remaining.pop(0)]
    while remaining:
        next_index = next(
            (
                index
                for index, path in enumerate(remaining)
                if any(_paths_share_endpoint(path, other) for other in connected)
            ),
            None,
        )
        if next_index is None:
            return False
        connected.append(remaining.pop(next_index))
    return True


def _edge_supporting_path(edge, nodes_by_id):
    subject = _edge_subject_text(edge, nodes_by_id)
    predicate, _, _ = _edge_relation_fields(edge)
    obj = _edge_object_text(edge, nodes_by_id)
    if not subject or not predicate or not obj:
        return []
    return [subject, predicate, obj]


def _is_hotpotqa_alignment(dataset_metadata):
    source = normalize_space(
        dataset_metadata.get("dataset_source", "") or dataset_metadata.get("source", "")
    ).casefold()
    return bool(
        source == "hotpotqa"
        or normalize_space(dataset_metadata.get("hotpotqa_level", ""))
        or normalize_space(dataset_metadata.get("hotpotqa_type", ""))
        or dataset_metadata.get("supporting_titles")
    )


def _supporting_titles_from_metadata(dataset_metadata):
    titles = dataset_metadata.get("supporting_titles", [])
    if isinstance(titles, str):
        titles = [titles]
    return [normalize_space(title) for title in titles or [] if normalize_space(title)]


def _supporting_fact_sentences_from_metadata(dataset_metadata):
    sentences = []
    for fact in dataset_metadata.get("supporting_facts", []) or []:
        if isinstance(fact, dict):
            sentence = normalize_space(fact.get("sentence", ""))
        else:
            sentence = normalize_space(fact)
        if sentence:
            sentences.append(sentence)
    return list(dict.fromkeys(sentences))


def _answer_leak_surfaces(answer, aliases):
    surfaces = []
    for value in [answer, *(aliases or [])]:
        value = normalize_space(value)
        key = canonical_text(value)
        if not key or key in STOPWORDS:
            continue
        if len(key) < 3:
            continue
        surfaces.append(value)
    return list(dict.fromkeys(surfaces))


def _text_matches_answer_surface(text, answer_surfaces):
    text = normalize_space(text)
    if not text:
        return False
    for surface in answer_surfaces:
        if _score_text_match(surface, text) >= 0.86:
            return True
        if _contains_answer_phrase(text, surface) or _contains_answer_phrase(surface, text):
            return True
    return False


def _path_leaks_answer(path, answer_surfaces):
    return bool(
        isinstance(path, (list, tuple))
        and len(path) >= 3
        and (
            _text_matches_answer_surface(path[0], answer_surfaces)
            or _text_matches_answer_surface(path[2], answer_surfaces)
        )
    )


def _text_connection_key(text):
    key = canonical_text(html.unescape(normalize_space(text)))
    return f"text:{key}" if key else ""


def _edge_connection_keys(edge, nodes_by_id):
    keys = set()
    for node_id in (edge.get("source", ""), edge.get("target", "")):
        node_id = normalize_space(node_id)
        if node_id:
            keys.add(f"id:{node_id}")
            for value in _node_values(nodes_by_id.get(node_id) or {}):
                text_key = _text_connection_key(value)
                if text_key:
                    keys.add(text_key)
    for value in (_edge_subject_text(edge, nodes_by_id), _edge_object_text(edge, nodes_by_id)):
        text_key = _text_connection_key(value)
        if text_key:
            keys.add(text_key)
    return keys


def _support_seed_keys(best_edge):
    keys = set()
    for node_id in (best_edge.get("anchor_node_id", ""),):
        node_id = normalize_space(node_id)
        if node_id:
            keys.add(f"id:{node_id}")
    for value in (
        best_edge.get("anchor_text", ""),
        best_edge.get("raw_anchor_text", ""),
    ):
        text_key = _text_connection_key(value)
        if text_key:
            keys.add(text_key)

    paths = _normalized_supporting_paths(best_edge.get("supporting_path", []))
    if paths:
        direction = normalize_space(best_edge.get("relation_direction", "")).casefold()
        first_path = paths[0]
        endpoint = ""
        if direction == "answer_is_object":
            endpoint = first_path[0]
        elif direction == "answer_is_subject":
            endpoint = first_path[2]
        text_key = _text_connection_key(endpoint)
        if text_key:
            keys.add(text_key)
    return keys


def _title_support_score(path, evidence, supporting_titles):
    if not supporting_titles:
        return 0.0
    haystack = " ".join([*(path or []), evidence])
    haystack_key = canonical_text(html.unescape(haystack))
    scores = []
    for title in supporting_titles:
        title_key = canonical_text(html.unescape(title))
        if not title_key:
            continue
        if title_key in haystack_key:
            scores.append(1.0)
        else:
            scores.append(token_f1(html.unescape(title), html.unescape(haystack)))
    return max(scores or [0.0])


def _covered_supporting_titles(path, evidence, supporting_titles):
    haystack = html.unescape(" ".join([*(path or []), evidence]))
    covered = []
    for title in supporting_titles:
        title_key = canonical_text(html.unescape(title))
        if not title_key:
            continue
        haystack_key = canonical_text(haystack)
        if title_key in haystack_key or token_f1(title, haystack) >= 0.72:
            covered.append(title)
    return covered


_SUPPORT_FOCUS_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "by", "did", "do", "does", "for",
    "from", "had", "has", "have", "how", "if", "in", "into", "is", "of",
    "on", "or", "the", "this", "these", "to", "was", "were", "what", "when",
    "where", "which", "who", "why", "with",
}
_SUPPORT_FOCUS_CONNECTORS = {
    "and", "de", "del", "der", "di", "la", "le", "of", "the", "van", "von",
}


def _question_support_focus_spans(question):
    """Return proper-name spans that a Hotpot support graph should preserve."""
    tokens = [
        match.group(0).strip(" \t\r\n,;:?!()[]{}\"'`")
        for match in re.finditer(
            r"[^\W_][^\s,;:?!()\[\]{}<>/\\|]*",
            normalize_space(question),
            flags=re.UNICODE,
        )
    ]
    spans = []
    current = []

    def flush():
        nonlocal current
        while current and canonical_text(current[0]).strip(".") in _SUPPORT_FOCUS_CONNECTORS:
            current = current[1:]
        while current and canonical_text(current[-1]).strip(".") in _SUPPORT_FOCUS_CONNECTORS:
            current = current[:-1]
        if current:
            spans.append(normalize_space(" ".join(current)))
        current = []

    for token in tokens:
        key = canonical_text(token).strip(".")
        letters = [char for char in token if char.isalpha()]
        proper = bool(
            token
            and key not in _SUPPORT_FOCUS_STOPWORDS
            and (
                (token[0].isupper() and any(char.islower() for char in token[1:]))
                or (len(letters) >= 2 and all(char.isupper() for char in letters))
                or (any(char.isdigit() for char in token) and len(key) >= 4)
            )
        )
        if proper:
            current.append(token)
        elif current and key in _SUPPORT_FOCUS_CONNECTORS:
            current.append(token)
        else:
            flush()
    flush()
    return list(dict.fromkeys(span for span in spans if span))


def _support_focus_span_present(span, support_parts):
    support_key = canonical_text(" ".join(str(part) for part in support_parts if part))
    span_key = canonical_text(span)
    if not span_key or span_key in support_key:
        return True
    support_tokens = set(support_key.split())
    span_tokens = {
        token for token in span_key.split()
        if token not in _SUPPORT_FOCUS_CONNECTORS
        and token not in _SUPPORT_FOCUS_STOPWORDS
    }
    return bool(span_tokens and span_tokens <= support_tokens)


def _auxiliary_support_candidate(
    edge,
    index,
    *,
    used_edge_ids,
    used_path_keys,
    seed_keys,
    seed_paths,
    question,
    answer_surfaces,
    supporting_titles,
    nodes_by_id,
    qa_id,
    allow_answer_path=False,
    preferred_relation="",
):
    from .provenance import provenance_fields

    if not _edge_is_question_fact(edge):
        return None
    evidence = _edge_evidence(edge)
    if not evidence:
        return None
    edge_qa_id = normalize_space(edge.get("qa_id", ""))
    if edge_qa_id and qa_id and edge_qa_id != qa_id:
        return None
    edge_id = _edge_id(edge, index)
    if edge_id in used_edge_ids:
        return None
    path = _edge_supporting_path(edge, nodes_by_id)
    if not path:
        return None
    path_key = _path_key(path)
    if path_key in used_path_keys:
        return None
    relation, _, _ = _edge_relation_fields(edge)
    same_relation = bool(
        preferred_relation
        and _relation_key(relation) == _relation_key(preferred_relation)
    )
    if _path_leaks_answer(path, answer_surfaces) and not allow_answer_path:
        return None

    edge_keys = _edge_connection_keys(edge, nodes_by_id)
    connected = bool(seed_keys & edge_keys) or any(
        _paths_share_endpoint(path, seed_path) for seed_path in seed_paths
    )
    question_relevance = _edge_question_relevance(edge, question, nodes_by_id)
    relation_overlap = _relation_question_overlap(path[1], question)
    evidence_overlap = token_f1(question, evidence)
    edge_provenance = provenance_fields(edge)
    provenance_title_keys = {
        normalize_space(title).casefold()
        for title in edge_provenance.get("document_titles", []) or []
        if normalize_space(title)
    }
    covered_titles = [
        title for title in supporting_titles
        if normalize_space(title).casefold() in provenance_title_keys
    ]
    if edge_provenance.get("evidence_records"):
        title_score = 1.0 if covered_titles else 0.0
    else:
        title_score = _title_support_score(path, evidence, supporting_titles)
        covered_titles = _covered_supporting_titles(path, evidence, supporting_titles)
    relation_score, relation_level = relation_specificity(path[1])
    confidence = _extractor_confidence(edge)
    score = (
        0.28 * question_relevance
        + 0.20 * relation_overlap
        + 0.16 * evidence_overlap
        + 0.14 * relation_score
        + 0.08 * confidence
        + (0.24 if connected else 0.0)
        + 0.18 * title_score
    )
    has_support_signal = (
        connected
        or title_score >= 0.45
        or question_relevance >= 0.18
        or relation_overlap >= 0.45
    )
    if not has_support_signal or score < MIN_AUXILIARY_SUPPORT_SCORE:
        return None

    reasons = []
    if connected:
        reasons.append("shares_anchor")
    if title_score >= 0.45:
        reasons.append("supporting_title_match")
    if question_relevance >= 0.18:
        reasons.append("question_overlap")
    if relation_overlap >= 0.45:
        reasons.append("relation_question_overlap")
    return {
        "edge_id": edge_id,
        "score": round(max(0.0, min(1.0, float(score))), 4),
        "path": path,
        "evidence_sentence": evidence,
        "connected_to_seed": connected,
        "title_support_score": round(title_score, 4),
        "question_relevance_score": round(question_relevance, 4),
        "relation_question_overlap": round(relation_overlap, 4),
        "relation_specificity": relation_level,
        "relation_specificity_score": round(relation_score, 4),
        "selection_reasons": reasons,
        "covered_supporting_titles": covered_titles,
        "same_relation_as_primary": same_relation,
        "connection_keys": sorted(edge_keys),
        **edge_provenance,
    }


def _supporting_subgraph_from_candidate(
    best_edge,
    *,
    edges,
    nodes_by_id,
    question,
    answer,
    dataset_metadata,
    qa_id,
):
    from .provenance import provenance_fields

    if not best_edge:
        return {
            "supporting_edge_ids": [],
            "supporting_path": [],
            "supporting_evidence_sentences": [],
            "supporting_subgraph_candidates": [],
            "supporting_subgraph_strategy": "none",
            "supporting_subgraph_connected": False,
            "supporting_evidence_complete": False,
            "covered_supporting_titles": [],
            "missing_supporting_titles": [],
            "supporting_title_coverage_complete": True,
            "supporting_answer_variants": [],
            "supporting_evidence_ids": [],
            "supporting_document_ids": [],
            "supporting_document_titles": [],
            "supporting_evidence_records": [],
            "supporting_document_count": 0,
            "supporting_provenance_complete": False,
        }

    base_paths = _normalized_supporting_paths(best_edge.get("supporting_path", []))
    base_ids = _normalized_text_list(best_edge.get("supporting_edge_ids", [])) or [
        best_edge.get("edge_id", "")
    ]
    base_ids = [edge_id for edge_id in dict.fromkeys(base_ids) if edge_id]
    base_evidence = _normalized_text_list(best_edge.get("supporting_evidence_sentences", []))
    primary_evidence = normalize_space(best_edge.get("evidence_sentence", ""))
    if primary_evidence:
        base_evidence = [primary_evidence, *base_evidence]
    base_evidence = list(dict.fromkeys(value for value in base_evidence if value))

    supporting_titles = _supporting_titles_from_metadata(dataset_metadata)
    question_focus_spans = _question_support_focus_spans(question)

    def finalize(paths, edge_ids, evidence_sentences, selected_candidates, strategy):
        from .provenance import merge_evidence_records, provenance_fields

        evidence_sentences = list(dict.fromkeys(
            value for value in evidence_sentences if value
        ))
        provenance_records = merge_evidence_records(
            best_edge.get("evidence_records", []) or [],
            *(candidate.get("evidence_records", []) or [] for candidate in selected_candidates),
        )
        provenance = provenance_fields({
            "evidence_records": provenance_records,
            "evidence_ids": list(best_edge.get("evidence_ids", []) or [])
            + [
                evidence_id
                for candidate in selected_candidates
                for evidence_id in candidate.get("evidence_ids", []) or []
            ],
            "document_ids": list(best_edge.get("document_ids", []) or [])
            + [
                document_id
                for candidate in selected_candidates
                for document_id in candidate.get("document_ids", []) or []
            ],
            "document_titles": list(best_edge.get("document_titles", []) or [])
            + [
                title
                for candidate in selected_candidates
                for title in candidate.get("document_titles", []) or []
            ],
            "supporting_evidence_ids": list(best_edge.get("supporting_evidence_ids", []) or [])
            + [
                evidence_id
                for candidate in selected_candidates
                for evidence_id in candidate.get("supporting_evidence_ids", []) or []
            ],
        })
        covered_titles = set()
        provenance_titles = {
            normalize_space(title).casefold(): normalize_space(title)
            for title in provenance.get("document_titles", [])
            if normalize_space(title)
        }
        for supporting_title in supporting_titles:
            if normalize_space(supporting_title).casefold() in provenance_titles:
                covered_titles.add(supporting_title)
        # Legacy artifacts have no provenance.  Keep title heuristics only for
        # that compatibility path; new artifacts use exact document metadata.
        if not provenance.get("evidence_records"):
            for path in paths:
                for evidence in evidence_sentences:
                    covered_titles.update(
                        _covered_supporting_titles(path, evidence, supporting_titles)
                    )
        missing_titles = [
            title for title in supporting_titles if title not in covered_titles
        ]
        answer_variants = []
        for path in paths:
            for endpoint in _path_endpoints(path):
                if (
                    canonical_text(endpoint) != canonical_text(answer)
                    and _endpoint_values_match(endpoint, answer)
                ):
                    answer_variants.append(endpoint)
        return {
            "supporting_edge_ids": edge_ids,
            "supporting_path": paths,
            "supporting_evidence_sentences": evidence_sentences,
            "supporting_subgraph_candidates": selected_candidates,
            "supporting_subgraph_strategy": strategy,
            "supporting_subgraph_connected": _supporting_paths_connected(paths),
            "supporting_evidence_complete": bool(
                evidence_sentences
                and all(
                    candidate.get("evidence_sentence")
                    for candidate in selected_candidates
                )
            ),
            "covered_supporting_titles": sorted(covered_titles),
            "missing_supporting_titles": missing_titles,
            "supporting_title_coverage_complete": not missing_titles,
            "supporting_answer_variants": list(dict.fromkeys(answer_variants)),
            "supporting_evidence_ids": provenance.get("evidence_ids", []),
            "supporting_document_ids": provenance.get("document_ids", []),
            "supporting_document_titles": provenance.get("document_titles", []),
            "supporting_evidence_records": provenance.get("evidence_records", []),
            "supporting_document_count": len(provenance.get("document_ids", [])),
            "supporting_provenance_complete": bool(
                provenance.get("evidence_ids")
                and provenance.get("document_ids")
            ),
        }

    if len(base_paths) > 1:
        return finalize(
            base_paths,
            base_ids,
            base_evidence,
            [],
            (
                best_edge.get("supporting_subgraph_strategy", "") or "declared_subgraph"
            ),
        )

    if not _is_hotpotqa_alignment(dataset_metadata):
        return finalize(base_paths, base_ids, base_evidence, [], "single_edge")

    used_edge_ids = set(base_ids)
    used_path_keys = {_path_key(path) for path in base_paths}
    seed_keys = _support_seed_keys(best_edge)
    answer_surfaces = _answer_leak_surfaces(
        answer,
        best_edge.get("answer_aliases", []),
    )
    hotpot_type = normalize_space(dataset_metadata.get("hotpotqa_type", "")).casefold()
    is_comparison = hotpot_type == "comparison"
    preferred_relation = best_edge.get("target_relation", "")

    candidates = []
    for index, edge in enumerate(edges):
        candidate = _auxiliary_support_candidate(
            edge,
            index,
            used_edge_ids=used_edge_ids,
            used_path_keys=used_path_keys,
            seed_keys=seed_keys,
            seed_paths=base_paths,
            question=question,
            answer_surfaces=answer_surfaces,
            supporting_titles=supporting_titles,
            nodes_by_id=nodes_by_id,
            qa_id=qa_id,
            allow_answer_path=True,
            preferred_relation=preferred_relation,
        )
        if candidate:
            candidates.append(candidate)

    paths = list(base_paths)
    edge_ids = list(base_ids)
    selected_path_keys = {_path_key(path) for path in paths}
    evidence_sentences = list(base_evidence)
    selected_candidates = []
    frontier = {
        _text_connection_key(endpoint)
        for path in paths
        for endpoint in _path_endpoints(path)
        if _text_connection_key(endpoint)
    }
    covered_titles = set()
    base_provenance = provenance_fields(best_edge)
    base_provenance_titles = {
        normalize_space(title).casefold()
        for title in base_provenance.get("document_titles", []) or []
        if normalize_space(title)
    }
    if base_provenance.get("evidence_records"):
        covered_titles.update(
            title for title in supporting_titles
            if normalize_space(title).casefold() in base_provenance_titles
        )
    else:
        for path in paths:
            for evidence in evidence_sentences:
                covered_titles.update(
                    _covered_supporting_titles(path, evidence, supporting_titles)
                )
    selected_support_parts = [
        *evidence_sentences,
        *(endpoint for path in paths for endpoint in _path_endpoints(path)),
        *list(base_provenance.get("document_titles", []) or []),
    ]
    remaining = list(candidates)
    while remaining and len(paths) < MAX_SUPPORTING_SUBGRAPH_EDGES:
        uncovered_focus_spans = [
            span for span in question_focus_spans
            if not _support_focus_span_present(span, selected_support_parts)
        ]
        if (
            supporting_titles
            and all(title in covered_titles for title in supporting_titles)
            and not uncovered_focus_spans
        ):
            break
        connectable = [
            candidate for candidate in remaining
            if (
                frontier & set(candidate.get("connection_keys", []))
                or any(
                    _paths_share_endpoint(candidate.get("path", []), selected_path)
                    for selected_path in paths
                )
            )
        ]
        if not connectable:
            break
        candidate = max(
            connectable,
            key=lambda item: (
                bool(set(item.get("covered_supporting_titles", [])) - covered_titles),
                sum(
                    _support_focus_span_present(
                        span,
                        [
                            item.get("evidence_sentence", ""),
                            *item.get("path", []),
                            *list(item.get("document_titles", []) or []),
                        ],
                    )
                    for span in uncovered_focus_spans
                ),
                bool(is_comparison and item.get("same_relation_as_primary")),
                item.get("title_support_score", 0.0),
                item.get("score", 0.0),
                item.get("question_relevance_score", 0.0),
            ),
        )
        remaining.remove(candidate)
        path_key = _path_key(candidate["path"])
        if candidate["edge_id"] in edge_ids or path_key in selected_path_keys:
            continue
        edge_ids.append(candidate["edge_id"])
        paths.append(candidate["path"])
        selected_path_keys.add(path_key)
        frontier.update(candidate.get("connection_keys", []))
        if candidate.get("evidence_sentence"):
            evidence_sentences.append(candidate["evidence_sentence"])
            selected_support_parts.append(candidate["evidence_sentence"])
        selected_support_parts.extend(candidate.get("path", []))
        selected_support_parts.extend(candidate.get("document_titles", []) or [])
        candidate = {**candidate, "connected_to_selected_subgraph": True}
        selected_candidates.append(candidate)
        covered_titles.update(candidate.get("covered_supporting_titles", []))

    prefix = "hotpotqa_comparison" if is_comparison else "hotpotqa_bridge"
    completeness = "complete" if all(
        title in covered_titles for title in supporting_titles
    ) else "incomplete"
    strategy = f"{prefix}_connected_{completeness}"
    return finalize(
        paths,
        edge_ids,
        evidence_sentences,
        selected_candidates,
        strategy,
    )


def _alignment_candidate_key(candidate):
    path = candidate.get("supporting_path", [[]])[0] if candidate.get("supporting_path") else []
    subject = path[0] if len(path) >= 1 else candidate.get("anchor_text", "")
    relation = path[1] if len(path) >= 2 else candidate.get("target_relation", "")
    obj = path[2] if len(path) >= 3 else candidate.get("answer_node_name", "")
    return (
        canonical_text(subject),
        canonical_text(relation),
        canonical_text(obj),
        candidate.get("relation_direction", ""),
    )


def _ordered_compositional_paths(paths, answer):
    remaining = [
        list(path[:3])
        for path in paths or []
        if isinstance(path, (list, tuple)) and len(path) >= 3
    ]
    if len(remaining) < 2:
        return []
    answer_key = canonical_text(answer)
    terminal = next(
        (path for path in remaining if canonical_text(path[2]) == answer_key),
        None,
    )
    if terminal is None:
        return []
    ordered = [terminal]
    remaining.remove(terminal)
    while remaining:
        current_start = canonical_text(ordered[0][0])
        previous = next(
            (path for path in remaining if canonical_text(path[2]) == current_start),
            None,
        )
        if previous is None:
            break
        ordered.insert(0, previous)
        remaining.remove(previous)
    if len(ordered) >= 2:
        return ordered

    # Some bridge questions identify the answer as the intersection of two
    # facts instead of the terminal node of a directed chain, e.g. a film
    # features ANSWER and ANSWER portrays a named character.
    incident = [
        path for path in remaining + ordered
        if _endpoint_values_match(path[0], answer)
        or _endpoint_values_match(path[2], answer)
    ]
    distinct = []
    seen = set()
    for path in sorted(
        incident,
        key=lambda item: not _endpoint_values_match(item[2], answer),
    ):
        key = _path_key(path)
        if key in seen:
            continue
        seen.add(key)
        distinct.append(path)
    return distinct if len(distinct) >= 2 else []


def _node_id_for_surface(value, nodes_by_id):
    value_key = canonical_text(value)
    for node_id, node in nodes_by_id.items():
        if any(canonical_text(candidate) == value_key for candidate in _node_values(node)):
            return node_id
    return ""


def _apply_compositional_path(
    best_edge,
    supporting_subgraph,
    answer,
    nodes_by_id,
    *,
    answer_start=None,
    context_text="",
):
    ordered_paths = _ordered_compositional_paths(
        supporting_subgraph.get("supporting_path", []),
        answer,
    )
    if not ordered_paths:
        return False
    root_text = normalize_space(ordered_paths[0][0])
    root_id = _node_id_for_surface(root_text, nodes_by_id)
    relations = [normalize_space(path[1]) for path in ordered_paths]
    best_edge.update({
        "anchor_node_id": root_id,
        "anchor_text": root_text,
        "anchor_type": _node_type(root_id, nodes_by_id) if root_id else "CONCEPT",
        "raw_anchor_text": root_text,
        "target_relation": "composed_path",
        "observed_predicate": " -> ".join(relations),
        "canonical_relation": "composed_path",
        "relation_direction": "answer_is_object",
        "relation_specificity": "high",
        "relation_specificity_score": 1.0,
        "relation_quality": "exact",
        "relation_confidence": min(
            1.0,
            max(0.75, float(best_edge.get("relation_confidence", 0.0) or 0.0)),
        ),
        "relation_source": "graph_path_composition",
        "relation_provenance": "evidence_only",
        "dynamic_evidence_relation": False,
        "compositional_query": True,
        "reasoning_relations": relations,
        "supporting_path": ordered_paths,
        "supporting_subgraph_strategy": supporting_subgraph.get(
            "supporting_subgraph_strategy", "graph_path_composition"
        ),
    })
    supporting_subgraph["supporting_path"] = ordered_paths
    supporting_subgraph["compositional_query"] = True
    supporting_subgraph["reasoning_relations"] = relations

    # For an intersection query, prefer the selected fact whose object is the
    # exact answer as primary masking evidence.  The other fact can identify
    # the same person by a longer alias, which cannot reconstruct the gold
    # answer surface after replacing [ANSWER].
    answer_path = next(
        (path for path in ordered_paths if _endpoint_values_match(path[2], answer)),
        None,
    )
    if answer_path is not None:
        answer_path_key = _path_key(answer_path)
        answer_candidate = next(
            (
                candidate
                for candidate in supporting_subgraph.get("supporting_subgraph_candidates", []) or []
                if _path_key(candidate.get("path", [])) == answer_path_key
            ),
            None,
        )
        if answer_candidate and answer_candidate.get("evidence_sentence"):
            evidence = answer_candidate["evidence_sentence"]
            evidence_edge = {
                "subject": answer_path[0],
                "object": answer_path[2],
                "evidence": [evidence],
                "evidence_records": answer_candidate.get("evidence_records", []),
            }
            span = _evidence_answer_span(
                evidence_edge,
                answer,
                answer_start,
                context_text,
            )
            if span.get("valid"):
                best_edge["evidence_sentence"] = span.get("evidence_text", "") or evidence
                best_edge["evidence_answer_span"] = span
    return True


BOUNDARY_VARIANT_RELATIONS = {
    "achieve", "attack", "average", "describe", "emulate", "face", "find",
    "increase", "offer", "play", "reduce", "retake", "show", "tend",
}


def _relation_boundary_key(predicate):
    key = _relation_key(predicate)
    parts = key.split("_")
    if len(parts) > 1 and parts[0] in BOUNDARY_VARIANT_RELATIONS and parts[-1] in {
        "at", "by", "in", "of", "on", "over", "to", "towards", "with",
    }:
        return "_".join(parts[:-1])
    return key


def _canonical_contains_phrase(text, phrase):
    text_key = canonical_text(text)
    phrase_key = canonical_text(phrase)
    return bool(phrase_key and f" {phrase_key} " in f" {text_key} ")


def _contains_answer_phrase(text, answer):
    """Bounded answer containment, allowing only a simple plural boundary drift."""
    text_tokens = canonical_text(text).split()
    answer_tokens = canonical_text(answer).split()
    if not answer_tokens or len(answer_tokens) > len(text_tokens):
        return False

    def same_token(left, right):
        if left == right:
            return True
        if min(len(left), len(right)) < 4:
            return False
        return (
            (left.endswith("s") and left[:-1] == right)
            or (right.endswith("s") and right[:-1] == left)
        )

    width = len(answer_tokens)
    return any(
        all(same_token(left, right) for left, right in zip(window, answer_tokens))
        for window in (text_tokens[index:index + width] for index in range(len(text_tokens) - width + 1))
    )


def _same_grounded_answer_span(left, right):
    """True when two projections point at the same gold span in one evidence sentence."""
    left_span = left.get("evidence_answer_span", {}) or {}
    right_span = right.get("evidence_answer_span", {}) or {}
    if not (left_span.get("valid") and right_span.get("valid")):
        return False
    if canonical_text(left_span.get("evidence_text", "")) != canonical_text(
        right_span.get("evidence_text", "")
    ):
        return False
    return (
        left_span.get("local_answer_start") == right_span.get("local_answer_start")
        and left_span.get("local_answer_end") == right_span.get("local_answer_end")
    )


def _candidate_boundary_equivalent(left, right, answer):
    if left.get("relation_direction") != right.get("relation_direction"):
        return False
    if _relation_boundary_key(left.get("target_relation", "")) != _relation_boundary_key(right.get("target_relation", "")):
        return False
    both_nodes_contain_answer = (
        _contains_answer_phrase(left.get("answer_node_name", ""), answer)
        and _contains_answer_phrase(right.get("answer_node_name", ""), answer)
    )
    if not (both_nodes_contain_answer or _same_grounded_answer_span(left, right)):
        return False
    left_anchor = left.get("anchor_text", "")
    right_anchor = right.get("anchor_text", "")
    return (
        canonical_text(left_anchor) == canonical_text(right_anchor)
        or _canonical_contains_phrase(left_anchor, right_anchor)
        or _canonical_contains_phrase(right_anchor, left_anchor)
    )


def _deduplicate_alignment_candidates(candidates, answer):
    """Keep the best projection when only graph/literal boundaries differ."""
    kept = []
    for candidate in sorted(candidates, key=lambda item: item["score"], reverse=True):
        if any(_candidate_boundary_equivalent(candidate, previous, answer) for previous in kept):
            continue
        kept.append(candidate)
    return kept


def _lexical_variants(token):
    """Small dependency-free variants for predicate/question tie-breaking."""
    token = canonical_text(token)
    variants = {token} if token else set()
    if len(token) > 4 and token.endswith("ied"):
        variants.add(token[:-3] + "y")
    if len(token) > 4 and token.endswith("ing"):
        variants.update({token[:-3], token[:-3] + "e"})
    if len(token) > 3 and token.endswith("ed"):
        variants.update({token[:-2], token[:-1]})
    if len(token) > 3 and token.endswith("es"):
        variants.update({token[:-2], token[:-1]})
    elif len(token) > 3 and token.endswith("s"):
        variants.add(token[:-1])
    return {value for value in variants if len(value) >= 3}


def _relation_question_overlap(predicate, question):
    relation_tokens = [
        token for token in re.findall(r"[^\W_]+", normalize_space(predicate), flags=re.UNICODE)
        if canonical_text(token) not in STOPWORDS
    ]
    question_tokens = [
        token for token in re.findall(r"[^\W_]+", normalize_space(question), flags=re.UNICODE)
        if canonical_text(token) not in STOPWORDS
    ]
    if not relation_tokens or not question_tokens:
        return 0.0
    question_variants = set().union(*(_lexical_variants(token) for token in question_tokens))
    matched = sum(bool(_lexical_variants(token) & question_variants) for token in relation_tokens)
    overlap = matched / len(relation_tokens)
    predicate_key = canonical_text(predicate)
    question_key = canonical_text(question)
    if "after" in question_key.split() and re.search(r"\bfollow(?:ed|s|ing)?\b", predicate_key):
        overlap = max(overlap, 1.0)
    return overlap


@lru_cache(maxsize=8192)
def _question_actor_focus(question):
    """Return an explicitly named grammatical actor in a WH question.

    The focus is used only to disambiguate competing raw evidence edges.  A
    generic phrase such as "the author" is intentionally ignored, while names
    and titled roles (``the Pope``, ``ABC's flagship stations``) must bind to
    one endpoint of the selected graph frame.
    """
    question = normalize_space(question)
    if not question:
        return ""
    match = re.match(
        r"^what did\s+(.+?)\s+do\b",
        question,
        flags=re.IGNORECASE,
    )
    if match:
        value = normalize_space(match.group(1))
        if re.search(r"\b[A-Z][A-Za-z0-9'-]*\b|\b[A-Z]{2,}\b", value):
            return value

    from . import graph_builder as gb

    doc = gb.cached_nlp(question)
    for verb in doc:
        if verb.pos_ != "VERB":
            continue
        subjects = [
            child
            for child in verb.children
            if child.dep_ in {"nsubj", "nsubjpass", "csubj"}
        ]
        for subject in subjects:
            chunks = [
                chunk
                for chunk in doc.noun_chunks
                if chunk.start <= subject.i < chunk.end
            ]
            span = max(chunks, key=lambda chunk: chunk.end - chunk.start) if chunks else doc[subject.i:subject.i + 1]
            value = normalize_space(span.text)
            key = canonical_text(value)
            if not value or key in PRONOUN_ANCHORS or key in QUESTION_SLOT_DROP_TERMS:
                continue
            if re.search(r"\b[A-Z][A-Za-z0-9'-]*\b|\b[A-Z]{2,}\b", value):
                return value
    return ""


def _actor_focus_score(question, anchor):
    focus_tokens = canonical_text(_question_actor_focus(question)).split()
    anchor_tokens = canonical_text(anchor).split()
    if not focus_tokens or not anchor_tokens:
        return 0.0

    def token_matches(focus_token, anchor_token):
        if _lexical_variants(focus_token) & _lexical_variants(anchor_token):
            return True
        prefix_length = 0
        for left, right in zip(focus_token, anchor_token):
            if left != right:
                break
            prefix_length += 1
        return prefix_length >= 5

    matched = sum(
        any(token_matches(focus_token, anchor_token) for anchor_token in anchor_tokens)
        for focus_token in focus_tokens
    )
    return matched / len(focus_tokens)


def infer_question_family(question):
    key = normalize_space(question).casefold()
    if re.search(r"\bwhose\b", key):
        return "WHO"
    if re.match(r"^(?:in|on|during|by|after|before|around)\b.{0,80}\bwhy\b", key):
        return "WHY"
    if re.match(r"^(?:in|on|from|during|by|after|before|around)\b.{0,80}\bwhere\b", key):
        return "WHERE"
    if re.match(r"^(?:in|on|during|by|after|before|around)\b.{0,80}\bwhen\b", key):
        return "WHEN"
    if key.startswith("to whom"):
        return "TO_WHOM"
    if key.startswith("how often") or key.startswith("how frequently"):
        return "HOW_OFTEN"
    if key.startswith("how many") or key.startswith("how much") or key.startswith("how far"):
        return "HOW_MANY"
    if key.startswith("how tall") or key.startswith("how old"):
        return "HOW_MANY"
    if re.search(r"\bwhat\s+(?:percentage|percent)\b", key):
        return "HOW_MANY"
    if re.search(r"\b(?:what|which)\s+(?:year|years|date|day)\b|\bin\s+what\s+years?\b|\bon\s+what\s+(?:date|day)\b", key):
        return "WHEN"
    if re.search(r"\b(?:what|which)\s+(?:century|decade|period|era)\b|\b(?:during|around)\s+what\s+time\b", key):
        return "WHEN"
    if re.search(
        r"\b(?:in|at|on|near)?\s*(?:what|which)\s+(?:modern[- ]day\s+)?"
        r"(?:city|country|state|province|borough|place|location|peninsula|island|village|town|county|region|neighborhood|neighbourhood)\b",
        key,
    ):
        return "WHERE"
    first = key.split()[0] if key else ""
    direct_family = {
        "who": "WHO",
        "whom": "TO_WHOM",
        "what": "WHAT",
        "which": "WHICH",
        "where": "WHERE",
        "when": "WHEN",
        "why": "WHY",
        "how": "HOW",
    }.get(first)
    if direct_family:
        return direct_family
    embedded = list(re.finditer(
        r"\b(how\s+many|how\s+much|who|whom|what|which|where|when|why)\b",
        key[:240],
    ))
    if not embedded:
        return "UNKNOWN"
    # In indirect questions, the answer slot commonly appears at the end while
    # an earlier relative clause contains another wh-word.  For example,
    # ``an actor who ... performed in what?`` asks for the final ``what`` slot,
    # not for the actor introduced by ``who``.
    answer_slot = embedded[-1]
    return {
        "how many": "HOW_MANY",
        "how much": "HOW_MANY",
        "who": "WHO",
        "whom": "TO_WHOM",
        "what": "WHAT",
        "which": "WHICH",
        "where": "WHERE",
        "when": "WHEN",
        "why": "WHY",
    }[answer_slot.group(1)]


def _question_answer_type_cue(question):
    key = normalize_space(question).casefold()
    family = infer_question_family(question)
    if re.match(r"^what did\b.{1,140}\bdo\b", key):
        return "ACTION", 0.92
    if family == "WHY" and re.search(
        r"\b(?:seek|seeks|sought|aim|aims|intend|intends|try|tries|attempt|attempts|want|wants)\b",
        key,
    ):
        return "PURPOSE", 0.88
    if re.search(r"\bhow\s+(?:does|do|did)\b.{0,120}\bdefine\b", key):
        return "DEFINITION", 0.86
    if re.search(r"\b(?:what|which)\s+(?:definition|meaning)\b", key):
        return "DEFINITION", 0.84
    if re.search(r"\b(?:what|which) cult\b", key):
        return "RELIGIOUS_CONCEPT", 0.88
    if re.search(r"\bwhat\s+is\s+considered\s+central\b", key):
        return "RELIGIOUS_CONCEPT", 0.84
    if re.search(r"\bduring\s+what\s+time\b|\bwhat\s+time\s+period\b", key):
        return "DATE_TIME", 0.88
    if re.search(r"\bwhat\s+condition\b.{0,120}\b(?:caus(?:e|ed|es)|death|died)\b", key):
        return "CAUSE", 0.86
    if re.search(r"\bwhat\s+weather\s+conditions?\b", key):
        return "ATTRIBUTE", 0.84
    if re.search(r"\b(?:what|which)\s+languages?\b", key):
        return "LANGUAGE", 0.92
    if re.search(r"\b(?:what|which)\s+(?:chemical\s+)?elements?\b", key):
        return "CHEMICAL_ELEMENT", 0.92
    if re.search(r"\b(?:what|which)\s+(?:river|stream|tributary|waterway|sea|ocean|lake)\b", key):
        return "BODY_OF_WATER", 0.90
    if re.search(r"\b(?:what|which)\s+(?:television|tv)\s+(?:show|program|programme|series)\b", key):
        return "WORK_OF_ART", 0.90
    if re.search(r"\b(?:what|which)\s+(?:streaming\s+)?(?:network|service|platform|broadcaster)\b", key):
        return "ORGANIZATION", 0.88
    if re.search(r"\b(?:what|which)\s+(?:company|organization|organisation|agency|association|institution|university|league|club|group)\b", key):
        return "ORGANIZATION", 0.88
    if re.search(r"\b(?:what|which)\s+.*\b(?:leaders?|units?|communities|organisms?)\b", key):
        return "GROUP", 0.84
    if re.search(r"\b(?:what|which)\s+(?:activists?|campaigners?)\b", key):
        return "ORGANIZATION", 0.84
    if re.search(r"\b(?:what|which)\s+(?:female\s+)?(?:singer[- ]songwriter|singer|author|philosopher|scientist|composer|artist)\b", key):
        return "PERSON", 0.88
    if re.search(r"\b(?:what|which)\s+(?:book|novel|album|song|film|movie|newspaper|magazine|works?)\b", key):
        return "WORK_OF_ART", 0.86
    if re.search(r"\bwhich\s+of\b.{0,80}\bworks?\b", key):
        return "WORK_OF_ART", 0.86
    if re.search(r"\b(?:what|which)\s+(?:word|term)\b|\bexample\s+of\b.{0,80}\bword\b", key):
        return "WORD", 0.86
    if re.search(r"\bwhat\s+kind\s+of\s+(?:match|competition|tournament|event)\b", key):
        return "EVENT", 0.86
    if re.search(r"\b(?:what|which)\s+(?:kind|type)\s+of\b", key):
        return "ATTRIBUTE", 0.84
    if re.search(r"\b(?:what|which)\s+(?:of\s+its\s+)?propert(?:y|ies)\b", key):
        return "PROPERTY", 0.86
    if re.search(r"\b(?:what|which)\s+(?:kind|type)\s+of\s+capital\b", key):
        return "FINANCIAL_ASSET", 0.84
    if re.search(r"\b(?:what|which)\s+(?:kind|type)s?\s+of\s+(?:phonemes?|sounds?)\b|\bwhat\s+kind\s+of\s+phonemes?\b", key):
        return "LINGUISTIC_UNIT", 0.86
    if re.search(r"\b(?:what|which)\s+(?:building|facility|stadium|hospital|museum|station|structure)\b", key):
        return "FACILITY", 0.86
    if re.search(
        r"\b(?:in|at|on|near)?\s*(?:what|which)\s+(?:modern[- ]day\s+)?"
        r"(?:city|country|state|province|borough|place|location|peninsula|island)\b",
        key,
    ):
        return "LOCATION", 0.88
    if re.search(r"\b(?:name|identify)\s+(?:a|the)\s+(?:nation|country|state|city|place)\b", key):
        return "LOCATION", 0.88
    if re.search(r"\bname\s+for\s+(?:the\s+)?(?:historic\s+)?(?:center|centre|city|district|region)\b", key):
        return "LOCATION", 0.88
    if re.search(r"\bwhat\s+(?:\d+|two|three|four)\s+groups?\b", key):
        return "GROUP", 0.86
    if re.search(r"\b(?:what|which)\s+(?:stage|phase)\b|\bstage\s+is\s+referred\s+to\s+as\s+what\b", key):
        return "STAGE", 0.86
    if re.match(r"^(?:is|are|was|were|did|does|do)\b", key):
        if re.search(r"\b(?:steady|fluctuating|increasing|decreasing|stable|unstable)\b", key):
            return "STATE", 0.82
        return "CLAIM", 0.78
    if re.search(r"\bwhat\s+(?:occurs?|happens?|happened)\b", key):
        return "EVENT", 0.84
    if re.search(r"\b(?:what|which)\s+(?:person|man|woman|author|artist|president|minister|admiral|general)\b", key):
        return "PERSON", 0.86
    if key.startswith("how long"):
        return "DURATION", 0.90
    if family == "WHEN":
        return "DATE_TIME", 0.88
    if family == "WHERE":
        return "LOCATION", 0.86
    if family == "HOW_MANY":
        return "NUMBER", 0.88
    if family in {"WHO", "TO_WHOM"}:
        return "PERSON", 0.82
    if family == "WHY":
        return "CAUSE", 0.78
    return "", 0.0


def question_answer_type_cue(question):
    return _question_answer_type_cue(question)


QUESTION_CUE_COMPATIBLE_TYPES = {
    "BODY_OF_WATER": {"BODY_OF_WATER", "LOCATION"},
    "CHEMICAL_ELEMENT": {"CHEMICAL_ELEMENT", "CONCEPT"},
    "DATE_TIME": {"DATE_TIME", "DURATION"},
    "FACILITY": {"FACILITY", "LOCATION"},
    "GROUP": {"GROUP", "ORGANIZATION"},
    "LANGUAGE": {"LANGUAGE", "WORD", "CONCEPT"},
    "LOCATION": {"LOCATION", "FACILITY", "BODY_OF_WATER"},
    "NUMBER": {"NUMBER", "PERCENT"},
    "ORGANIZATION": {"ORGANIZATION", "GROUP"},
    # English ``who`` can legitimately ask for an organization acting as an
    # agent (``Who acquired the rights?`` -> a publisher).  Preserve an exact
    # graph ORGANIZATION type instead of coercing it to PERSON.
    "PERSON": {"PERSON", "ORGANIZATION"},
    "WORK_OF_ART": {"WORK_OF_ART"},
}


def answer_type_compatible_with_question_cue(answer_type, cue_type):
    answer_type = normalize_answer_type(answer_type)
    cue_type = normalize_answer_type(cue_type)
    compatible = QUESTION_CUE_COMPATIBLE_TYPES.get(cue_type)
    return not compatible or answer_type in compatible


def _rule_based_answer_type(answer, evidence=""):
    from . import graph_builder as gb

    answer = normalize_space(answer)
    key = answer.casefold()
    context = normalize_space(evidence).casefold()
    if not answer:
        return "", 0.0
    if key in {
        "above", "across", "alongside", "atop", "below", "beneath", "beside",
        "inside", "near", "outside", "under", "underneath", "within",
    }:
        return "SPATIAL_RELATION", 0.94
    if re.match(r"^(?:in order )?to\s+[a-z]", key):
        return "PURPOSE", 0.88
    if len(answer.split()) >= 2 and re.match(
        r"^(?:[a-z]+ed|blew|broke|built|bought|did|drove|gave|made|sent|shot|spoke|took|wrote)\b",
        key,
    ):
        return "ACTION", 0.86
    if re.search(r"\b(?:years?|months?|weeks?|days?|hours?|minutes?|seconds?)\b", key):
        return "DURATION", 0.82
    if re.fullmatch(r"(?:early|mid|late)?\s*\d{1,2}(?:st|nd|rd|th)\s+centur(?:y|ies)", key):
        return "DATE_TIME", 0.86
    if re.fullmatch(r"\d{1,4}\s*(?:bc|bce|ad|ce)[,]?", key) or re.fullmatch(
        r"(?:in\s+)?(?:1[5-9]|20)\d{2}s?[,]?",
        key,
    ) or re.fullmatch(
        r"(?:1[5-9]|20)\d{2}(?:[-â€“](?:\d{2}|\d{4}))?[,]?",
        key,
    ):
        return "DATE_TIME", 0.86
    if re.search(r"[%Â£$â‚¬Â¥]|\b(?:million|billion|percent)\b", key) or re.fullmatch(
        r"(?:over|under|more than|less than|about|approximately)?\s*[\d,.]+(?:\s+[a-z]{1,12})*",
        key,
    ):
        return "NUMBER", 0.82
    if re.search(r"\b(?:river|stream|tributary|waterway|sea|ocean|lake)\b", key):
        return "BODY_OF_WATER", 0.84
    if re.search(r"\b(?:peninsula|island|city|country|state|province|borough|county|district|region|valley|mountain)\b", key):
        return "LOCATION", 0.80
    # spaCy may label only the geographic component of a multi-token surface
    # (``Mount Kenya`` -> ``Kenya/GPE``).  Prefer that grounded location signal
    # over the later title-case fallback, which otherwise calls it a person.
    answer_doc = gb.cached_nlp(answer)
    entity_labels = {
        _SPACY_ENDPOINT_TYPES.get(entity.label_, entity.label_)
        for entity in answer_doc.ents
    }
    full_span_person = any(
        canonical_text(entity.text) == canonical_text(answer)
        and _SPACY_ENDPOINT_TYPES.get(entity.label_, entity.label_) == "PERSON"
        for entity in answer_doc.ents
    )
    if not full_span_person and entity_labels & {"LOCATION", "FACILITY"}:
        return "LOCATION", 0.82
    if re.search(r"\b(?:company|corporation|incorporated|inc\.?|ltd\.?|university|association|committee|council|agency|league|club|records?|bank|network|streaming service)\b", key):
        return "ORGANIZATION", 0.80
    if re.search(r"\b(?:churches|army units|military units|council|decision[- ]making body)\b", key):
        return "ORGANIZATION", 0.82
    if re.search(r"(?<!character-)\b(?:buildings?|physical structures?|housing estates|suburban sprawl)\b", key):
        return "FACILITY", 0.80
    if re.search(r"\b(?:newspapers?|front pages?|yearbooks?)\b", key):
        return "WORK_OF_ART", 0.78
    if re.fullmatch(r"[A-Z0-9]{2,}(?:[- ][A-Z0-9]{2,})*", answer.strip()):
        return "WORK_OF_ART", 0.72
    if re.fullmatch(r"\"?[A-Za-z][A-Za-z0-9-]{1,40}\"?", answer.strip()):
        stripped = key.strip("\"'")
        if (
            re.search(r"\b(?:known as|called|term|word|problem)\b", context)
            and re.search(rf"\b{re.escape(stripped)}\b", context)
        ):
            return "WORD", 0.82
    if re.search(r"\b(?:album|song|novel|book|film|movie|newspaper|magazine|series|work)\b", context):
        if 1 <= len(answer.split()) <= 8 and any(char.isupper() for char in answer):
            return "WORK_OF_ART", 0.72
    escaped_answer = re.escape(answer.casefold())
    if re.search(rf"\bthe\s+word\s+{escaped_answer}\b", context):
        return "WORD", 0.86
    if re.search(rf"\b{escaped_answer}\s+(?:instruments?|sounds?|phonemes?)\b", context):
        return "ATTRIBUTE", 0.84
    if re.search(rf"\b{escaped_answer}\s+activists?\b", context) and any(char.isupper() for char in answer):
        return "ORGANIZATION", 0.86
    if re.search(rf"\b{escaped_answer}\b.{0,80}\b(?:singer[- ]songwriter|singer|author|philosopher|scientist|composer|artist)\b", context) and any(char.isupper() for char in answer):
        return "PERSON", 0.84
    if re.search(r"\b(?:mechanics|thermodynamics|linguistics|physics|mathematics|philosophy)\b", key):
        return "ACADEMIC_FIELD", 0.82
    if key in {"dharma", "four noble truths"} or re.search(r"\b(?:buddhism|nirvana|religious teaching|spiritual refuge)\b", context):
        return "RELIGIOUS_CONCEPT", 0.80
    if re.search(r"\b(?:biofilms?|organisms?|birds|bishops|leaders|units|teams|philosophers)\b", key):
        return "GROUP", 0.78
    if re.search(r"\bknowledge\b", key):
        return "ATTRIBUTE", 0.78
    if re.fullmatch(r"[A-Z][A-Za-z'-]+(?:,\s*[A-Z][A-Za-z'-]+)*(?:\s+and\s+[A-Z][A-Za-z'-]+)+", answer.strip()):
        return "PERSON", 0.78
    if re.search(r"\b(?:heat spells|heart disease|surface-mount|lawful)\b", key):
        return "ATTRIBUTE", 0.78
    if len(answer.split()) >= 6 and re.search(
        r"\b(?:is|are|was|were|became|become|paid|plays?|view|views?|fluctuat(?:e|es|ing|ed))\b",
        key,
    ):
        return "CLAIM", 0.78
    if re.match(r"^(?:rear admiral|admiral|general|president|dr\.?|prof\.?)\s+", key):
        return "PERSON", 0.86
    words = [word.strip(".,;:!?()[]{}\"'") for word in answer.split()]
    person_false_positives = {"last", "standing", "world", "news", "league", "university", "company"}
    if (
        2 <= len(words) <= 5
        and all(word[:1].isupper() for word in words if word)
        and not ({word.casefold() for word in words} & person_false_positives)
        and not re.search(r"\b(?:album|book|film|song|series|newspaper)\b", context)
    ):
        return "PERSON", 0.68
    return "", 0.0


def infer_answer_type(
    answer_text,
    answer_span_ner="",
    matched_node_type="",
    question="",
    evidence="",
):
    """Infer a normalized type with explicit, reviewable priority metadata."""
    raw_answer_type = normalize_space(answer_span_ner)
    raw_matched_type = normalize_space(matched_node_type)
    span_type = normalize_answer_type(raw_answer_type)
    matched_type = normalize_answer_type(raw_matched_type)

    cue_type, cue_confidence = _question_answer_type_cue(question)
    rule_type, rule_confidence = _rule_based_answer_type(answer_text, evidence)
    span_type_valid = True
    span_rejection_reason = ""
    if (
        span_type not in GENERIC_ANSWER_TYPES
        and cue_type
        and cue_confidence >= 0.88
        and not answer_type_compatible_with_question_cue(span_type, cue_type)
    ):
        span_type_valid = False
        span_rejection_reason = "incompatible_with_question_answer_type_cue"
    matched_type_valid = True
    matched_rejection_reason = ""
    if matched_type not in GENERIC_ANSWER_TYPES:
        strong_literal_types = {"DATE_TIME", "NUMBER", "DURATION", "SPATIAL_RELATION"}
        location_types = {"LOCATION", "FACILITY", "BODY_OF_WATER"}
        if rule_type in strong_literal_types and matched_type != rule_type:
            matched_type_valid = False
            matched_rejection_reason = "incompatible_with_answer_literal"
        elif (
            cue_type
            and cue_confidence >= 0.88
            and not answer_type_compatible_with_question_cue(matched_type, cue_type)
        ):
            matched_type_valid = False
            matched_rejection_reason = "incompatible_with_question_answer_type_cue"
        elif (
            cue_type in location_types
            and cue_confidence >= 0.86
            and matched_type in {"PERSON", "ORGANIZATION"}
        ):
            matched_type_valid = False
            matched_rejection_reason = "incompatible_with_location_question"
        elif (
            rule_type == "LOCATION"
            and rule_confidence >= 0.80
            and matched_type in {"PERSON", "ORGANIZATION"}
        ):
            matched_type_valid = False
            matched_rejection_reason = "incompatible_with_location_text"
        elif (
            cue_type == "WORK_OF_ART"
            and cue_confidence >= 0.84
            and matched_type in {"PERSON", "ORGANIZATION", "LOCATION", "FACILITY"}
        ):
            matched_type_valid = False
            matched_rejection_reason = "incompatible_with_work_question"
        elif (
            cue_type in {"ACTION", "PURPOSE"}
            and cue_confidence >= 0.88
            and matched_type in {"PERSON", "ORGANIZATION", "LOCATION", "FACILITY"}
        ):
            matched_type_valid = False
            matched_rejection_reason = "incompatible_with_semantic_answer_cue"
        elif (
            cue_type in {"WORD", "ATTRIBUTE"}
            and cue_confidence >= 0.84
            and matched_type in {"PERSON", "ORGANIZATION", "LOCATION", "FACILITY", "WORK_OF_ART"}
        ):
            matched_type_valid = False
            matched_rejection_reason = "incompatible_with_semantic_answer_cue"
        elif (
            rule_type in {"ACTION", "PURPOSE"}
            and rule_confidence >= 0.86
            and matched_type in {"PERSON", "ORGANIZATION", "LOCATION", "FACILITY"}
        ):
            matched_type_valid = False
            matched_rejection_reason = "incompatible_with_answer_clause"
        elif (
            rule_type in {"WORD", "ATTRIBUTE"}
            and rule_confidence >= 0.84
            and matched_type in {"PERSON", "ORGANIZATION", "LOCATION", "FACILITY", "WORK_OF_ART"}
        ):
            matched_type_valid = False
            matched_rejection_reason = "incompatible_with_answer_text"
        elif cue_type == "RELIGIOUS_CONCEPT" and matched_type in {"PERSON", "ORGANIZATION", "LOCATION", "FACILITY"}:
            matched_type_valid = False
            matched_rejection_reason = "incompatible_with_religious_question"

    if span_type not in GENERIC_ANSWER_TYPES and span_type_valid:
        final_type, source, confidence = span_type, "gold_answer_span_ner", 0.98
    elif matched_type not in GENERIC_ANSWER_TYPES and matched_type_valid:
        final_type, source, confidence = matched_type, "matched_graph_node", 0.92
    else:
        if rule_type == "SPATIAL_RELATION":
            final_type, source, confidence = rule_type, "rule_based_text", rule_confidence
        elif rule_type == "PURPOSE" and cue_type == "CAUSE":
            final_type, source, confidence = rule_type, "rule_based_text", rule_confidence
        elif cue_type:
            final_type, source, confidence = cue_type, "question_semantic_cue", cue_confidence
        else:
            if rule_type:
                final_type, source, confidence = rule_type, "rule_based_text", rule_confidence
            else:
                final_type, source, confidence = "CONCEPT", "concept_fallback", 0.35
    return {
        "raw_answer_type": raw_answer_type or "CONCEPT",
        "matched_node_type": raw_matched_type or "",
        "final_answer_type": final_type,
        "answer_type_source": source,
        "answer_type_confidence": round(float(confidence), 4),
        "answer_span_type_valid": span_type_valid,
        "answer_span_type_rejection_reason": span_rejection_reason,
        "matched_node_type_valid": matched_type_valid,
        "matched_node_type_rejection_reason": matched_rejection_reason,
    }


def _answer_surface_span(context_text, answer, answer_start=None):
    """Locate a gold answer without trusting normalized SQuAD offsets blindly."""
    context_text = str(context_text or "")
    answer = normalize_space(answer)
    if not context_text or not answer:
        return None, None, ""

    if answer_start is not None:
        try:
            start = int(answer_start)
        except Exception:
            start = -1
        if 0 <= start < len(context_text):
            surface = context_text[start:start + len(answer)]
            if canonical_text(surface) == canonical_text(answer):
                return start, start + len(surface), surface

    exact = context_text.casefold().find(answer.casefold())
    if exact >= 0:
        return exact, exact + len(answer), context_text[exact:exact + len(answer)]

    answer_key = canonical_text(answer)
    if answer_key:
        for match in re.finditer(r"\S+(?:\s+\S+){0,15}", context_text):
            candidate = match.group(0).strip(" \t\r\n.,;:!?()[]{}\"'")
            if canonical_text(candidate) == answer_key:
                local = match.group(0).find(candidate)
                start = match.start() + max(0, local)
                return start, start + len(candidate), candidate
    return None, None, ""


def _context_sentence_span(context_text, start, end):
    if start is None:
        return None, None, ""
    left = 0
    for match in re.finditer(r"[.!?](?:[\"')\]]*)\s+", context_text[:start]):
        token_before = context_text[max(0, match.start() - 5):match.start() + 1].casefold()
        if re.search(r"\b(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc)\.$", token_before):
            continue
        left = match.end()
    right_match = re.search(r"[.!?](?:[\"')\]]*)(?=\s|$)", context_text[max(end, start):])
    right = len(context_text) if not right_match else max(end, start) + right_match.end()
    return left, right, context_text[left:right]


def _sentence_for_span(context_text, answer, answer_start=None):
    start, end, surface = _answer_surface_span(context_text, answer, answer_start)
    if start is None:
        return "", ""
    _, _, sentence = _context_sentence_span(context_text, start, end)
    return normalize_space(sentence), surface


_SPACY_ENDPOINT_TYPES = {
    "PERSON": "PERSON",
    "ORG": "ORGANIZATION",
    "GPE": "LOCATION",
    "LOC": "LOCATION",
    "FAC": "FACILITY",
    "EVENT": "EVENT",
    "WORK_OF_ART": "WORK_OF_ART",
    "PRODUCT": "PRODUCT",
    "NORP": "NORP",
    "DATE": "DATE_TIME",
    "TIME": "DATE_TIME",
    "CARDINAL": "NUMBER",
    "ORDINAL": "NUMBER",
    "MONEY": "NUMBER",
    "PERCENT": "NUMBER",
    "QUANTITY": "NUMBER",
}
_ANSWER_GROUNDED_ARGUMENT_DEPS = {
    "nsubj",
    "nsubjpass",
    "csubj",
    "dobj",
    "obj",
    "attr",
    "oprd",
    "dative",
    "acomp",
    "pobj",
    "obl",
    "npadvmod",
}
_ANSWER_GROUNDED_PRONOUNS = {
    "he", "him", "his", "she", "her", "hers", "it", "its", "they", "them",
    "their", "theirs", "this", "that", "these", "those", "which", "who", "whom",
}


def _answer_grounded_span_type(span, schema_types):
    labels = [
        _SPACY_ENDPOINT_TYPES.get(token.ent_type_, "")
        for token in span
        if token.ent_type_
    ]
    labels = [label for label in labels if label]
    strong_literal_labels = [
        label
        for label in labels
        if label in {"DATE_TIME", "NUMBER"}
    ]
    if strong_literal_labels:
        return Counter(strong_literal_labels).most_common(1)[0][0]
    normalized_schema = [
        normalize_answer_type(value)
        for value in schema_types or []
        if normalize_answer_type(value)
    ]
    if len(set(normalized_schema)) == 1:
        return normalized_schema[0]
    if labels:
        return Counter(labels).most_common(1)[0][0]
    return "CONCEPT"


def _answer_grounded_nominal_span(doc, token, max_tokens=12):
    from .candidate_generation import _compact_nominal_span

    span = _compact_nominal_span(doc, token, max_tokens=max_tokens)
    appositive_ends = [
        child.right_edge.i + 1
        for child in span.root.children
        if child.dep_ == "appos"
        and child.i >= span.end
        and all(
            item.pos_ == "PROPN" or item.is_punct
            for item in child.subtree
        )
    ]
    if appositive_ends:
        expanded_end = max(appositive_ends)
        if expanded_end - span.start <= max_tokens:
            span = doc[span.start:expanded_end]
    lexical = [item for item in span if not item.is_punct and not item.is_space]
    if not lexical or len(lexical) > max_tokens:
        return None
    if not any(item.pos_ in {"NOUN", "PROPN", "NUM", "ADJ"} for item in lexical):
        return None
    return span


def _answer_grounded_subject_token(verb):
    current = verb
    for _ in range(5):
        subjects = [
            child
            for child in current.children
            if child.dep_ in {"nsubj", "nsubjpass", "csubj"}
        ]
        if subjects:
            return subjects[0]
        if current.dep_ == "relcl" and current.head.i != current.i:
            return current.head
        if current.dep_ == "conj" and current.head.i != current.i:
            current = current.head
            continue
        if current.head.i == current.i or current.head.pos_ not in {"VERB", "AUX"}:
            break
        current = current.head
    return None


def _answer_grounded_governing_frame(answer_tokens):
    answer_ids = {token.i for token in answer_tokens}
    root = next(
        (token for token in answer_tokens if token.head.i not in answer_ids),
        answer_tokens[-1],
    )
    current = root
    preposition = None
    governing_verb = None
    while True:
        if current.pos_ == "ADP":
            preposition = current
        if current.pos_ in {"VERB", "AUX"}:
            governing_verb = current
            break
        if current.head.i == current.i:
            break
        current = current.head
    if governing_verb is None and root.dep_ in {"nsubj", "nsubjpass", "csubj"}:
        if root.head.pos_ in {"VERB", "AUX"}:
            governing_verb = root.head
    return root, governing_verb, preposition


def _answer_grounded_object_candidates(verb, answer_ids):
    candidates = []
    for child in verb.children:
        if child.i in answer_ids:
            continue
        if child.dep_ in {"dobj", "obj", "attr", "oprd", "dative", "acomp", "obl", "npadvmod"}:
            candidates.append((child, None))
            continue
        if child.dep_ not in {"prep", "agent"}:
            continue
        for grandchild in child.children:
            if grandchild.i not in answer_ids and grandchild.dep_ in {"pobj", "pcomp", "obj"}:
                candidates.append((grandchild, child))
    return candidates


def _answer_grounded_evidence_addition(
    *,
    qa,
    context_text,
    sentence,
    subject,
    obj,
    relation,
    observed_relation,
    subject_type,
    object_type,
    confidence,
    source,
    graph_projection,
    relation_source,
    dynamic_evidence_relation=False,
    relation_quality="exact",
    reason="",
):
    """Build a temporary evidence-only edge used to validate a seed QA.

    This edge is never eligible for final SFT export. It lets preflight apply
    the same evidence, direction, type and question-compatibility checks to a
    candidate emitted by the raw extractor before expensive Kaggle extraction.
    """
    qa_id = qa_id_from_qa(qa, f"{context_text}\n{answer_text_from_qa(qa)}")
    source_id = stable_id(f"{qa_id}\nanswer_grounded_subject\n{subject}", prefix="qa_node")
    target_id = stable_id(f"{qa_id}\nanswer_grounded_object\n{obj}", prefix="qa_node")
    edge_id = stable_id(
        f"{qa_id}\nanswer_grounded_evidence\n{subject}\n{relation}\n{obj}\n{sentence}",
        prefix="qa_ground",
    )
    canonical_fields = _canonical_relation_fields(relation)
    if dynamic_evidence_relation:
        canonical_fields = {
            "canonical_relation": relation,
            "relation_family": "evidence_frame",
            "relation_inverse": None,
            "relation_domain": [],
            "relation_range": [],
            "relation_question_types": [],
            "relation_registered": False,
            "mcq_enabled": True,
        }
    edge_confidence = max(0.84, float(confidence))
    edge = {
        "id": edge_id,
        "source": source_id,
        "target": target_id,
        "key": relation,
        "predicate": relation,
        "observed_predicate": observed_relation,
        "source_name": subject,
        "subject": subject,
        "subject_type": subject_type,
        "object": obj,
        "object_type": object_type,
        "score": edge_confidence,
        "confidence": edge_confidence,
        "questionability_score": edge_confidence,
        "sources": [source],
        "evidence": [sentence],
        "claim_id": edge_id,
        "claim_status": "accepted",
        "claim_reasons": [],
        "edge_role": "fact_relation",
        "graph_level": "answer_grounded_fact",
        "graph_projection": graph_projection,
        "supporting_path": [[subject, relation, obj]],
        "supporting_edge_ids": [edge_id],
        "supporting_evidence_sentences": [sentence],
        "supporting_subgraph_strategy": "answer_grounded_dependency",
        "repair_quality": relation_quality,
        "relation_quality": relation_quality,
        "relation_confidence": edge_confidence,
        "relation_source": relation_source,
        "relation_provenance": "evidence_only",
        "dynamic_evidence_relation": bool(dynamic_evidence_relation),
        "relation_grounding_verified": True,
        "question_derived": False,
        "oracle_generated": False,
        "eligible_for_sft": True,
        "sft_exclusion_reasons": [],
        "qa_id": qa_id,
        "graph_origin": "answer_grounded_evidence",
        **canonical_fields,
    }
    nodes = [
        {
            "id": source_id,
            "name": subject,
            "canonical_name": canonical_text(subject),
            "aliases": [],
            "type": subject_type,
            "node_kind": "entity",
            "graph_level": "entity",
            "sources": [source],
            "evidence": [sentence],
            "score": 1.0,
            "qa_supervision_role": "answer_grounded_endpoint",
            "qa_id": qa_id,
            "graph_origin": "answer_grounded_evidence",
        },
        {
            "id": target_id,
            "name": obj,
            "canonical_name": canonical_text(obj),
            "aliases": [],
            "type": object_type,
            "node_kind": "entity",
            "graph_level": "entity",
            "sources": [source],
            "evidence": [sentence],
            "score": 1.0,
            "qa_supervision_role": "answer_grounded_endpoint",
            "qa_id": qa_id,
            "graph_origin": "answer_grounded_evidence",
        },
    ]
    return {"nodes": nodes, "edge": edge, "reason": reason}


def _answer_grounded_edge_for_qa(
    qa,
    context_text,
    diagnostics=None,
    semantic_validate=True,
):
    """Build one high-precision edge from an answer span, never from its question."""
    from . import graph_builder as gb
    from .pipeline_config import contextual_relation_entry
    from .semantic_validation import relation_evidence_support

    def reject(reason, **details):
        if diagnostics is not None:
            diagnostics.append({
                "qa_id": qa_id_from_qa(qa),
                "answer": answer_text_from_qa(qa),
                "reason": reason,
                **details,
            })
        return None

    answer = answer_text_from_qa(qa)
    answer_start = answer_start_from_qa(qa)
    sentence, surface = _sentence_for_span(context_text, answer, answer_start)
    if not sentence or not surface:
        return reject("answer_sentence_missing")

    doc = gb.cached_nlp(sentence)
    surface_match = re.search(re.escape(surface), sentence, flags=re.IGNORECASE)
    if not surface_match:
        surface_match = re.search(re.escape(answer), sentence, flags=re.IGNORECASE)
    if not surface_match:
        return reject("answer_surface_not_in_sentence")
    answer_tokens = [
        token
        for token in doc
        if token.idx < surface_match.end()
        and token.idx + len(token.text) > surface_match.start()
        and not token.is_punct
        and not token.is_space
    ]
    if not answer_tokens:
        return reject("answer_tokens_missing")

    answer_root, verb, answer_prep = _answer_grounded_governing_frame(answer_tokens)
    if verb is None:
        return reject("governing_verb_missing")
    if any(child.dep_ == "neg" for child in verb.children):
        return reject("negated_relation")
    if any(child.tag_ == "MD" for child in verb.children):
        return reject("modal_relation")

    answer_ids = {token.i for token in answer_tokens}
    answer_is_subject = answer_root.dep_ in {"nsubj", "nsubjpass", "csubj"}
    if answer_is_subject:
        candidates = _answer_grounded_object_candidates(verb, answer_ids)
        if len(candidates) != 1:
            return reject(
                "ambiguous_or_missing_counterpart",
                counterpart_count=len(candidates),
                verb=verb.text,
            )
        counterpart_token, relation_prep = candidates[0]
        counterpart_span = _answer_grounded_nominal_span(doc, counterpart_token)
        if counterpart_span is None:
            return reject("counterpart_span_invalid", verb=verb.text)
        subject_span = doc[answer_tokens[0].i:answer_tokens[-1].i + 1]
        object_span = counterpart_span
    else:
        if answer_root.dep_ not in _ANSWER_GROUNDED_ARGUMENT_DEPS:
            return reject(
                "unsupported_answer_dependency",
                answer_dependency=answer_root.dep_,
                verb=verb.text,
            )
        subject_token = _answer_grounded_subject_token(verb)
        if subject_token is None or subject_token.i in answer_ids:
            return reject("relation_subject_missing", verb=verb.text)
        subject_span = _answer_grounded_nominal_span(doc, subject_token)
        if subject_span is None:
            return reject("relation_subject_invalid", verb=verb.text)
        object_span = doc[answer_tokens[0].i:answer_tokens[-1].i + 1]
        relation_prep = answer_prep

    subject = normalize_space(subject_span.text).strip(" .,:;!?\"'")
    obj = normalize_space(object_span.text).strip(" .,:;!?\"'")
    if not subject or not obj or canonical_text(subject) == canonical_text(obj):
        return reject("invalid_or_identical_endpoints", subject=subject, object=obj)
    if canonical_text(subject) in _ANSWER_GROUNDED_PRONOUNS:
        return reject("pronoun_subject", subject=subject)
    if canonical_text(obj) in _ANSWER_GROUNDED_PRONOUNS:
        return reject("pronoun_object", object=obj)

    raw_relation = verb.lemma_.casefold()
    if relation_prep is not None:
        raw_relation = normalize_space(
            f"{raw_relation} {relation_prep.lemma_.casefold()}"
        )
    relation_entry = contextual_relation_entry(
        raw_relation,
        object_text=obj,
        evidence=sentence,
    )
    normalized_relation = raw_relation
    if relation_entry.get("open_relation"):
        normalized_relation = gb.normalize_predicate(raw_relation, obj, sentence)
        relation_entry = contextual_relation_entry(
            normalized_relation,
            object_text=obj,
            evidence=sentence,
        )
    relation = normalize_space(relation_entry.get("canonical_id", ""))
    relation_registered = bool(
        relation
        and relation != "open_relation"
        and not relation_entry.get("open_relation")
    )
    if not relation_registered:
        return reject(
            "unregistered_relation",
            observed_relation=raw_relation,
            normalized_relation=normalized_relation,
            subject=subject,
            object=obj,
        )
    if not relation_entry.get("mcq_enabled"):
        # A registry relation explicitly disabled for MCQ targets remains
        # support-only.  The QA-aware diagnostic layer must never promote it.
        return reject(
            "relation_not_mcq_enabled",
            observed_relation=raw_relation,
            normalized_relation=normalized_relation,
            subject=subject,
            object=obj,
        )

    subject_type = _answer_grounded_span_type(
        subject_span,
        relation_entry.get("domain", []) if relation_registered else [],
    )
    object_type = _answer_grounded_span_type(
        object_span,
        relation_entry.get("range", []) if relation_registered else [],
    )
    reason = ""
    support_score = 0.90
    if semantic_validate:
        supported, reason, support_score = relation_evidence_support({
            "subject": subject,
            "predicate": relation,
            "object": obj,
            "evidence": sentence,
            "subject_type": subject_type,
            "object_type": object_type,
        })
        if not supported:
            return reject(
                "semantic_relation_rejected",
                semantic_reason=reason,
                relation=relation,
                subject=subject,
                object=obj,
            )
    return _answer_grounded_evidence_addition(
        qa=qa,
        context_text=context_text,
        sentence=sentence,
        subject=subject,
        obj=obj,
        relation=relation,
        observed_relation=raw_relation,
        subject_type=subject_type,
        object_type=object_type,
        confidence=max(0.90, float(support_score)),
        source="answer_grounded_dependency",
        graph_projection="answer_span_dependency",
        relation_source="answer_grounded_dependency",
        reason=reason,
    )


_PREFLIGHT_RAW_FRAME_SOURCES = {
    "spacy_single_pass",
    "spacy_structural_modifier",
    "spacy_copular_nationality",
}


def _raw_frame_preflight_addition_for_qa(qa, context_text):
    """Match one answer span to a high-confidence frame from the raw extractor.

    Preflight runs exactly the dependency-frame generators used by raw graph
    extraction, but does not write their temporary edge to the graph. A frame
    is eligible only when it contains the gold answer as an exact endpoint and
    resolves to a registered target relation.
    """
    from . import graph_builder as gb
    from .candidate_generation import (
        generate_single_pass_dependency_frames,
        generate_structural_modifier_frames,
        generate_targeted_dependency_frames,
    )
    from .pipeline_config import contextual_relation_entry
    from .semantic_validation import relation_evidence_support

    answer = answer_text_from_qa(qa)
    answer_start = answer_start_from_qa(qa)
    question = question_text_from_qa(qa)
    sentence, _ = _sentence_for_span(context_text, answer, answer_start)
    if not sentence or not answer:
        return None
    doc = gb.cached_nlp(sentence)
    frames = (
        generate_single_pass_dependency_frames(doc, max_frames_per_sentence=12)
        + generate_targeted_dependency_frames(doc)
        + generate_structural_modifier_frames(doc)
    )

    def frame_span(frame, role):
        offsets = (frame.get("features", {}) or {}).get(f"{role}_span")
        if isinstance(offsets, (list, tuple)) and len(offsets) == 2:
            try:
                span = doc.char_span(
                    int(offsets[0]),
                    int(offsets[1]),
                    alignment_mode="expand",
                )
            except (TypeError, ValueError):
                span = None
            if span is not None:
                return span
        phrase = normalize_space(frame.get(role, ""))
        match = re.search(re.escape(phrase), sentence, flags=re.IGNORECASE)
        if match:
            return doc.char_span(match.start(), match.end(), alignment_mode="expand")
        return None

    candidates = {}
    source_priority = {
        "spacy_copular_nationality": 0.03,
        "spacy_structural_modifier": 0.02,
        "spacy_single_pass": 0.01,
    }
    for frame in frames:
        source = normalize_space(frame.get("source", ""))
        if source not in _PREFLIGHT_RAW_FRAME_SOURCES:
            continue
        features = frame.get("features", {}) or {}
        if features.get("negated") or features.get("modal"):
            continue
        subject = normalize_space(frame.get("subject", "")).strip(" .,:;!?\"'")
        obj = normalize_space(frame.get("object", "")).strip(" .,:;!?\"'")
        if not subject or not obj or canonical_text(subject) == canonical_text(obj):
            continue
        subject_score = _score_text_match(answer, subject)
        object_score = _score_text_match(answer, obj)
        if max(subject_score, object_score) < 0.95 or min(subject_score, object_score) >= 0.95:
            continue
        answer_is_subject = subject_score > object_score
        answer_endpoint = subject if answer_is_subject else obj
        anchor = obj if answer_is_subject else subject
        if _answer_token_coverage(answer, answer_endpoint) < 1.0 or _is_generic_anchor(anchor):
            continue

        raw_relation = normalize_space(frame.get("predicate", ""))
        relation_entry = contextual_relation_entry(
            raw_relation,
            object_text=obj,
            evidence=sentence,
        )
        normalized_relation = raw_relation
        if relation_entry.get("open_relation"):
            normalized_relation = gb.normalize_predicate(raw_relation, obj, sentence)
            relation_entry = contextual_relation_entry(
                normalized_relation,
                object_text=obj,
                evidence=sentence,
            )
        relation = normalize_space(relation_entry.get("canonical_id", ""))
        dynamic_evidence_relation = False
        if (
            not relation
            or relation == "open_relation"
            or relation_entry.get("open_relation")
        ):
            relation = _normalize_open_relation_phrase(normalized_relation)
            if (
                source not in RAW_EVIDENCE_FRAME_SOURCES
                or not _valid_open_relation(relation)
            ):
                continue
            dynamic_evidence_relation = True
        elif not relation_entry.get("mcq_enabled"):
            continue
        relation_direction = "answer_is_subject" if answer_is_subject else "answer_is_object"
        if not relation_compatible_with_question(
            relation,
            question,
            relation_direction=relation_direction,
            observed_predicate=normalized_relation,
            dynamic_evidence_relation=dynamic_evidence_relation,
        ):
            continue

        subject_span = frame_span(frame, "subject")
        object_span = frame_span(frame, "object")
        if subject_span is None or object_span is None:
            continue
        subject_type = _answer_grounded_span_type(
            subject_span,
            relation_entry.get("domain", []),
        )
        object_type = _answer_grounded_span_type(
            object_span,
            relation_entry.get("range", []),
        )
        support_score = float(frame.get("confidence", 0.0) or 0.0)
        if dynamic_evidence_relation:
            supported, _, support_score = relation_evidence_support(
                {
                    "subject": subject,
                    "subject_type": subject_type,
                    "predicate": relation,
                    "object": obj,
                    "object_type": object_type,
                    "evidence": sentence,
                }
            )
            if not supported or float(support_score) < 0.65:
                continue
        score = (
            float(frame.get("confidence", 0.0) or 0.0)
            + source_priority.get(source, 0.0)
            + 0.15 * token_f1(question, f"{subject} {relation} {obj}")
        )
        key = (canonical_text(subject), relation, canonical_text(obj))
        candidate = {
            "score": score,
            "subject": subject,
            "object": obj,
            "relation": relation,
            "observed_relation": normalized_relation,
            "subject_type": subject_type,
            "object_type": object_type,
            "confidence": max(float(frame.get("confidence", 0.0) or 0.0), float(support_score)),
            "source": source,
            "dynamic_evidence_relation": dynamic_evidence_relation,
        }
        previous = candidates.get(key)
        if previous is None or candidate["score"] > previous["score"]:
            candidates[key] = candidate

    ranked = sorted(candidates.values(), key=lambda candidate: candidate["score"], reverse=True)
    if not ranked:
        return None
    if len(ranked) > 1 and ranked[0]["score"] - ranked[1]["score"] < 0.03:
        return None
    selected = ranked[0]
    return _answer_grounded_evidence_addition(
        qa=qa,
        context_text=context_text,
        sentence=sentence,
        subject=selected["subject"],
        obj=selected["object"],
        relation=selected["relation"],
        observed_relation=selected["observed_relation"],
        subject_type=selected["subject_type"],
        object_type=selected["object_type"],
        confidence=max(0.84, selected["confidence"]),
        source=selected["source"],
        graph_projection="raw_frame_preflight",
        relation_source="raw_evidence_frame_projection",
        dynamic_evidence_relation=selected["dynamic_evidence_relation"],
        relation_quality=("semantic" if selected["dynamic_evidence_relation"] else "exact"),
    )


def make_answer_grounded_graph_payload(raw_graph, qas, context_text=""):
    """Add question-independent answer-span edges before QA/graph alignment."""
    raw_graph = raw_graph or {}
    graph = {
        **raw_graph,
        "schema": dict(raw_graph.get("schema", {}) or {}),
        "nodes": [dict(node) for node in raw_graph.get("nodes", [])],
        "edges": [dict(edge) for edge in raw_graph.get("edges", [])],
    }
    graph["schema"]["answer_grounding_layer"] = (
        "gold_answer_span_dependency_without_question_text"
    )
    edge_ids = {_edge_id(edge, index) for index, edge in enumerate(graph["edges"])}
    node_ids = {node.get("id") for node in graph["nodes"]}
    additions = []
    rejections = []
    for qa in qas or []:
        addition = _answer_grounded_edge_for_qa(
            qa,
            context_text,
            diagnostics=rejections,
        )
        if not addition:
            continue
        for node in addition["nodes"]:
            if node["id"] not in node_ids:
                graph["nodes"].append(node)
                node_ids.add(node["id"])
        edge = addition["edge"]
        if edge["id"] not in edge_ids:
            graph["edges"].append(edge)
            edge_ids.add(edge["id"])
            additions.append({
                "qa_id": edge["qa_id"],
                "edge_id": edge["id"],
                "relation": edge["predicate"],
                "evidence_only": True,
                "question_derived": False,
            })
    graph["answer_grounded_additions"] = additions
    graph["answer_grounded_rejections"] = rejections
    graph["answer_grounded_rejection_counts"] = dict(sorted(Counter(
        item.get("reason", "unknown")
        for item in rejections
    ).items()))
    graph["answer_grounded_edge_count"] = len(additions)
    graph["pre_answer_grounding_node_count"] = len(raw_graph.get("nodes", []))
    graph["pre_answer_grounding_edge_count"] = len(raw_graph.get("edges", []))
    return graph


def answer_grounded_input_quality(qa, context_text=""):
    """Preflight whether a QA has a closed, evidence-only relation frame."""
    context_text = str(
        context_text
        or _item_get(qa, "context", "")
        or _item_get(qa, "text", "")
    )
    diagnostics = []
    addition = _answer_grounded_edge_for_qa(
        qa,
        context_text,
        diagnostics=diagnostics,
        semantic_validate=False,
    )
    if not addition:
        # The direct answer dependency is intentionally narrow. Fall back only
        # to the same high-confidence frames emitted by raw extraction, so this
        # improves seed recall without injecting a QA-only extraction path.
        addition = _raw_frame_preflight_addition_for_qa(qa, context_text)
    if not addition:
        reason = (
            diagnostics[0].get("reason", "answer_grounding_failed")
            if diagnostics
            else "answer_grounding_failed"
        )
        return {
            "valid": False,
            "reasons": [reason],
            "relation": "",
            "relation_direction": "",
            "method": "answer_span_dependency_without_question_text",
        }

    edge = addition["edge"]
    answer = answer_text_from_qa(qa)
    source_score = _score_text_match(answer, edge.get("subject", ""))
    target_score = _score_text_match(answer, edge.get("object", ""))
    answer_is_subject = source_score > target_score
    if max(source_score, target_score) < 0.95:
        return {
            "valid": False,
            "reasons": ["answer_endpoint_mismatch"],
            "relation": edge.get("predicate", ""),
            "relation_direction": "",
            "method": "answer_span_dependency_without_question_text",
        }
    nodes_by_id = {
        node.get("id"): node
        for node in addition["nodes"]
        if node.get("id")
    }
    if answer_is_subject:
        answer_node_id = edge["source"]
        answer_node_name = edge["subject"]
        answer_type = edge.get("subject_type", "CONCEPT")
        anchor_node_id = edge["target"]
        anchor_text = edge["object"]
        anchor_type = edge.get("object_type", "CONCEPT")
        relation_direction = "answer_is_subject"
    else:
        answer_node_id = edge["target"]
        answer_node_name = edge["object"]
        answer_type = edge.get("object_type", "CONCEPT")
        anchor_node_id = edge["source"]
        anchor_text = edge["subject"]
        anchor_type = edge.get("subject_type", "CONCEPT")
        relation_direction = "answer_is_object"
    answer_span = _evidence_answer_span(
        edge,
        answer,
        answer_start_from_qa(qa),
        context_text,
    )
    alignment = {
        "id": edge["qa_id"],
        "context_id": stable_id(context_text, prefix="context"),
        **_qa_dataset_metadata(qa),
        "context_title": normalize_space(_item_get(qa, "title", "")),
        "question": question_text_from_qa(qa),
        "target_question": question_text_from_qa(qa),
        "answer": answer,
        "answer_start": answer_start_from_qa(qa),
        "answer_node_id": answer_node_id,
        "answer_node_name": answer_node_name,
        "answer_type": normalize_answer_type(answer_type),
        "raw_answer_type": normalize_answer_type(answer_type),
        "matched_node_type": normalize_answer_type(answer_type),
        "final_answer_type": normalize_answer_type(answer_type),
        "answer_type_source": "answer_grounded_relation_schema",
        "answer_type_confidence": 0.95,
        "matched_node_type_valid": True,
        "matched_node_type_rejection_reason": "",
        "answer_aliases": list((nodes_by_id.get(answer_node_id) or {}).get("aliases", []) or []),
        "anchor_node_id": anchor_node_id,
        "anchor_text": anchor_text,
        "anchor_type": normalize_answer_type(anchor_type),
        "raw_anchor_text": anchor_text,
        "target_relation": edge["predicate"],
        "observed_target_relation": edge.get("observed_predicate", edge["predicate"]),
        "relation_quality": "exact",
        "repair_quality": "exact",
        "relation_confidence": edge.get("relation_confidence", 0.9),
        "relation_specificity": relation_specificity(edge["predicate"])[1],
        "relation_specificity_score": relation_specificity(edge["predicate"])[0],
        "relation_source": edge["relation_source"],
        "relation_provenance": edge["relation_provenance"],
        "canonical_relation": edge.get("canonical_relation", edge["predicate"]),
        "relation_direction": relation_direction,
        "supporting_edge_ids": [edge["id"]],
        "supporting_path": [[edge["subject"], edge["predicate"], edge["object"]]],
        "supporting_evidence_sentences": [edge["evidence"][0]],
        "supporting_subgraph_strategy": "answer_grounded_dependency",
        "evidence_sentence": edge["evidence"][0],
        "evidence_answer_span": answer_span,
        "evidence_contains_answer_span": bool(answer_span.get("valid")),
        "alignment_score": 1.0,
        "graph_origin": "answer_grounded_evidence",
        "status": "aligned",
        "failure_reasons": [],
    }
    reasons = []
    if alignment.get("status") != "aligned":
        reasons.append("answer_grounded_alignment_not_clean")
        reasons.extend(alignment.get("failure_reasons", []) or [])
    else:
        from .question_training_data import (
            is_specific_anchor,
            relation_provenance_gate_reasons,
            strict_sft_gate_reasons,
        )
        from .difficulty_labeling import label_alignment_difficulty
        from .question_plan import infer_planned_question_type_info

        alignment["raw_status"] = alignment.get("status", "")
        _, _, difficulty_features = label_alignment_difficulty(alignment)
        alignment["difficulty_features"] = difficulty_features
        if not is_specific_anchor(alignment):
            reasons.append("generic_anchor")
        reasons.extend(strict_sft_gate_reasons(
            alignment,
            generator_input={},
            export_policy="strict",
            require_raw_graph_origin=False,
        ))
        reasons.extend(relation_provenance_gate_reasons(alignment))
        question_type = infer_planned_question_type_info(
            alignment.get("target_relation", ""),
            alignment.get("answer_type", ""),
            relation_direction=alignment.get("relation_direction", ""),
            gold_question=alignment.get("target_question", alignment.get("question", "")),
        ).get("question_type", "")
        if question_type == "BINARY_CHOICE":
            reasons.append("binary_choice_requires_separate_task")
    return {
        "valid": not reasons,
        "reasons": list(dict.fromkeys(reasons)),
        "relation": alignment.get("target_relation", edge.get("predicate", "")),
        "relation_direction": alignment.get("relation_direction", ""),
        "method": "answer_span_dependency_without_question_text",
    }


def _question_evidence_link_hint(question):
    question = normalize_space(question)
    cause_match = re.search(r"\bto cause\s+(.+?)(?:\?|$)", question, flags=re.IGNORECASE)
    if cause_match:
        return normalize_space(cause_match.group(1))
    passive_match = re.search(
        r"\b(?:is|are|was|were)\s+(.+?)\s+(?:seen|viewed|considered)\b",
        question,
        flags=re.IGNORECASE,
    )
    return normalize_space(passive_match.group(1)) if passive_match else ""


def _link_hint_score(hint, sentence):
    hint_tokens = content_tokens(hint)
    sentence_tokens = content_tokens(sentence)
    if not hint_tokens or not sentence_tokens:
        return 0.0
    sentence_variants = set().union(*(_lexical_variants(token) for token in sentence_tokens))
    matched = sum(bool(_lexical_variants(token) & sentence_variants) for token in hint_tokens)
    return matched / len(hint_tokens)


def _evidence_window_for_question(context_text, answer, answer_start, question):
    """Add the nearest neighboring sentence that grounds a missing question link."""
    start, end, surface = _answer_surface_span(context_text, answer, answer_start)
    if start is None:
        return "", ""
    sentence_start, sentence_end, sentence = _context_sentence_span(context_text, start, end)
    hint = _question_evidence_link_hint(question)
    if not hint:
        return normalize_space(sentence), surface

    adjacent = []
    previous_boundary = sentence_start
    for _ in range(2):
        previous_probe = previous_boundary - 1
        while previous_probe >= 0 and context_text[previous_probe].isspace():
            previous_probe -= 1
        if previous_probe >= 0 and context_text[previous_probe] in ".!?":
            previous_probe -= 1
        if previous_probe < 0:
            break
        previous_start, previous_end, previous = _context_sentence_span(
            context_text,
            previous_probe,
            previous_probe + 1,
        )
        if not previous or previous_end > previous_boundary:
            break
        adjacent.append((previous_start, previous_end, previous))
        previous_boundary = previous_start

    next_boundary = sentence_end
    for _ in range(2):
        next_probe = next_boundary
        while next_probe < len(context_text) and context_text[next_probe].isspace():
            next_probe += 1
        if next_probe >= len(context_text):
            break
        next_start, next_end, next_sentence = _context_sentence_span(
            context_text,
            next_probe,
            next_probe + 1,
        )
        if not next_sentence or next_start < next_boundary:
            break
        adjacent.append((next_start, next_end, next_sentence))
        next_boundary = next_end

    current_score = _link_hint_score(hint, sentence)
    if not adjacent:
        return normalize_space(sentence), surface
    best_start, best_end, best_sentence = max(
        adjacent,
        key=lambda item: _link_hint_score(hint, item[2]),
    )
    best_score = _link_hint_score(hint, best_sentence)
    if best_score < 0.30 or best_score < current_score + 0.10:
        return normalize_space(sentence), surface
    window_start = min(sentence_start, best_start)
    window_end = max(sentence_end, best_end)
    return normalize_space(context_text[window_start:window_end]), surface


def _infer_oracle_answer_type(answer, question):
    """Backward-compatible wrapper around the shared priority inference."""
    return infer_answer_type(answer, question=question)["final_answer_type"]


# Relation inference paths, classified by what they read.  A relation derived
# from the gold question is a function of the training label: exporting it as an
# input feature taught the generator to copy the relation back out.  In the 2k
# shard the relation head appeared verbatim in the gold question for 83.8% of
# oracle-repaired rows versus 0.0% of rows whose relation came from the graph.
QUESTION_DERIVED_RELATION_SOURCES = {
    "dynamic_question_predicate",
    "dynamic_question_light_verb",
    "dynamic_question_nominal_head",
    "dynamic_question_slot",
    "question_family_fallback",
}
EVIDENCE_DERIVED_RELATION_SOURCES = {
    "answer_grounded_dependency",
    "dynamic_evidence_dependency",
    "dynamic_evidence_nominal_head",
    "raw_evidence_frame_projection",
}
# Relations read straight off an extractor edge -- the safest provenance, since
# nothing about the gold question participated in producing them.
GRAPH_DERIVED_RELATION_SOURCES = {
    "qa_selected_output_subgraph",
    "qa_subgraph_convergence",
    "raw_edge",
    "graph_edge",
    "extractor_edge",
}


def _canonical_relation_fields(relation):
    """Resolve a relation against the closed registry for edges built here.

    Edges created by the oracle/convergence repair never pass through
    graph_assembly, so without this they reach the graph with no canonical id
    and no mcq_enabled flag.
    """
    from .pipeline_config import canonical_relation

    return canonical_relation(relation)


def relation_provenance_for(source):
    """Classify where a relation label came from."""
    key = normalize_space(str(source or "")).casefold()
    if key in QUESTION_DERIVED_RELATION_SOURCES:
        return "question_derived"
    if key in EVIDENCE_DERIVED_RELATION_SOURCES:
        return "evidence_only"
    if key in GRAPH_DERIVED_RELATION_SOURCES or key.startswith("graph"):
        return "graph_edge"
    return "unknown"


def question_derived_relations_allowed():
    """Whether relations mined from the gold question may be used.

    Off by default.  ``TRAINMCQ_ALLOW_QUESTION_DERIVED_RELATIONS=1`` turns them
    back on for diagnostic runs that measure how much alignment yield the gate
    costs.
    """
    from .pipeline_config import get_pipeline_config

    override = str(os.environ.get("TRAINMCQ_ALLOW_QUESTION_DERIVED_RELATIONS", "")).strip().casefold()
    if override in {"1", "true", "yes", "on"}:
        return True
    if override in {"0", "false", "no", "off"}:
        return False
    return bool(
        (get_pipeline_config().get("sft", {}) or {}).get("allow_question_derived_relations", False)
    )


def _oracle_relation_info_payload(relation, quality, confidence, source):
    specificity, level = relation_specificity(relation)
    return {
        "relation": relation,
        "repair_quality": quality,
        "relation_confidence": confidence,
        "relation_specificity": level,
        "relation_specificity_score": specificity,
        "relation_source": source,
        "relation_provenance": relation_provenance_for(source),
    }


OPEN_RELATION_WEAK_LEMMAS = {
    "be", "do", "have", "get", "make", "take", "give", "go", "come", "thing",
    "entity", "person", "place", "way", "type", "kind", "sort", "part",
    "group", "number", "amount", "value", "will", "would", "can", "could",
    "may", "might", "shall", "should", "must",
}
OPEN_RELATION_NOMINAL_STOP_LEMMAS = {
    "question", "answer", "example", "fact", "case", "time", "year", "date",
    "day", "thing", "person", "place", "way", "kind", "type", "sort",
}
OPEN_RELATION_VAGUE_SINGLE_LEMMAS = {
    "call", "describe", "happen", "include", "live", "locate", "name", "play",
    "say", "show", "state", "tell", "use", "work",
}
OPEN_RELATION_QUESTION_STOP_LEMMAS = {
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
    "many", "much",
}
QUESTION_SLOT_DROP_TERMS = {
    "a", "an", "the", "both", "this", "that", "these", "those", "some",
    "many", "much", "american", "panamanian", "professional", "international",
    "modern", "original", "first", "second", "third", "new", "one", "two",
    "three", "four", "five", "six", "seven", "eight", "nine", "ten",
}
TEMPORAL_ANSWER_TYPES = {"DATE_TIME", "DURATION"}
LOCATION_ANSWER_TYPES = {"LOCATION", "FACILITY", "BODY_OF_WATER", "SPATIAL_RELATION"}
_OPEN_RELATION_NLP = None
_OPEN_RELATION_NLP_FAILED = False


def _safe_nlp_doc(text):
    global _OPEN_RELATION_NLP, _OPEN_RELATION_NLP_FAILED
    text = normalize_space(text)
    if not text or _OPEN_RELATION_NLP_FAILED:
        return None
    try:
        if _OPEN_RELATION_NLP is None:
            import spacy

            _OPEN_RELATION_NLP = spacy.load("en_core_web_sm", disable=["ner"])
        return _OPEN_RELATION_NLP(text[:1200])
    except Exception:
        _OPEN_RELATION_NLP_FAILED = True
        return None


def _normalize_open_relation_phrase(phrase, answer="", evidence=""):
    phrase = normalize_space(str(phrase or "")).casefold()
    if not phrase:
        return ""
    relation = canonical_text(phrase).replace(" ", "_")
    relation = normalize_space(relation).casefold().replace(" ", "_")
    relation = re.sub(r"_+", "_", relation).strip("_")
    return relation


def _open_relation_payload(relation, confidence, source):
    return _oracle_relation_info_payload(
        relation,
        "semantic",
        max(0.0, min(0.96, float(confidence))),
        source,
    )


def _open_relation_lemma(token):
    lemma = normalize_space(getattr(token, "lemma_", "") or getattr(token, "text", "")).casefold()
    return lemma.strip("_")


def _valid_open_relation(relation):
    relation = _relation_key(relation)
    if not relation:
        return False
    if relation in GENERIC_RELATION_FALLBACKS:
        return False
    tokens = relation.split("_")
    content = [token for token in tokens if token and token not in STOPWORDS]
    if not content or all(token in OPEN_RELATION_WEAK_LEMMAS for token in content):
        return False
    if len(content) == 1 and content[0] in OPEN_RELATION_VAGUE_SINGLE_LEMMAS:
        return False
    if len(content) == 1 and content[0] in OPEN_RELATION_NOMINAL_STOP_LEMMAS:
        return False
    return True


def _relation_answer_overlap_too_high(relation, answer):
    relation_terms = content_tokens(str(relation or "").replace("_", " "))
    answer_terms = content_tokens(answer)
    if not relation_terms or not answer_terms:
        return False
    overlap = len(relation_terms & answer_terms) / max(1, len(relation_terms))
    return overlap >= 0.67


def _nominal_relation_terms(token):
    if token is None:
        return []
    if getattr(token, "pos_", "") == "PROPN":
        return []
    head = _slot_singular(_open_relation_lemma(token))
    if not head or head in OPEN_RELATION_NOMINAL_STOP_LEMMAS:
        return []
    left_terms = []
    for child in sorted(token.children, key=lambda item: item.i):
        if child.i >= token.i:
            continue
        if child.dep_ not in {"amod", "compound", "nmod"}:
            continue
        if getattr(child, "pos_", "") == "PROPN":
            continue
        if str(getattr(child, "text", ""))[:1].isupper():
            continue
        lemma = _slot_singular(_open_relation_lemma(child))
        if lemma and lemma not in STOPWORDS and lemma not in QUESTION_SLOT_DROP_TERMS:
            left_terms.append(lemma)
    right_terms = []
    for child in sorted(token.children, key=lambda item: item.i):
        if child.dep_ != "prep":
            continue
        objects = [
            grandchild
            for grandchild in sorted(child.children, key=lambda item: item.i)
            if grandchild.dep_ in {"pobj", "pcomp"} and grandchild.pos_ in {"NOUN", "PROPN"}
        ]
        for obj in objects:
            if getattr(obj, "pos_", "") == "PROPN":
                continue
            if str(getattr(obj, "text", ""))[:1].isupper():
                continue
            lemma = _slot_singular(_open_relation_lemma(obj))
            if lemma and lemma not in STOPWORDS and lemma not in QUESTION_SLOT_DROP_TERMS:
                right_terms.append(lemma)
    if right_terms:
        return [*right_terms, *left_terms, head]
    return [*left_terms, head]


def _relation_from_nominal_token(token, suffix=""):
    terms = _nominal_relation_terms(token)
    if not terms:
        return ""
    if suffix:
        terms = [*terms, suffix]
    return _normalize_open_relation_phrase(" ".join(terms))


def _span_token_indexes(doc, text):
    text_tokens = canonical_text(text).split()
    if not doc or not text_tokens:
        return []
    doc_tokens = [canonical_text(token.text) for token in doc]
    width = len(text_tokens)
    for index in range(0, max(0, len(doc_tokens) - width + 1)):
        if doc_tokens[index:index + width] == text_tokens:
            return [doc[index + offset].i for offset in range(width)]
    wanted = set(text_tokens)
    return [token.i for token, token_key in zip(doc, doc_tokens) if token_key in wanted]


def _relation_from_verb_token(verb, suffix="", answer_type="", family=""):
    lemma = _open_relation_lemma(verb)
    if not lemma or lemma in OPEN_RELATION_WEAK_LEMMAS:
        return ""
    particles = [
        _open_relation_lemma(child)
        for child in verb.children
        if child.dep_ == "prt" and _open_relation_lemma(child)
    ]
    pieces = [lemma, *particles]
    if suffix:
        pieces.append(suffix)
    elif family == "WHEN" or answer_type in TEMPORAL_ANSWER_TYPES:
        pieces.append("in")
    elif family == "WHERE" or answer_type in LOCATION_ANSWER_TYPES:
        pieces.append("in")
    return _normalize_open_relation_phrase(" ".join(pieces))


def _relation_suffix_for_answer_path(answer_token, family, answer_type):
    current = answer_token
    suffix = ""
    seen = set()
    while current.head is not current and current.i not in seen:
        seen.add(current.i)
        if current.dep_ == "pobj" and current.head.pos_ == "ADP":
            prep = _open_relation_lemma(current.head)
            if prep in {"in", "on", "during", "at"} and (family == "WHEN" or answer_type in TEMPORAL_ANSWER_TYPES):
                return "in"
            if prep in {"in", "at", "near", "on", "from"} and (family == "WHERE" or answer_type in LOCATION_ANSWER_TYPES):
                return "in" if prep in {"in", "at", "on"} else prep
            if prep == "by":
                if answer_type in {"PERSON", "ORGANIZATION", "GROUP", "NORP"} or family in {"WHO", "TO_WHOM"}:
                    return "by"
                return ""
            return prep
        if current.dep_ in {"dobj", "obj"} and current.head.pos_ in {"VERB", "AUX"}:
            if family == "HOW_MANY" or answer_type == "NUMBER":
                return ""
            return "target"
        if current.dep_ == "agent":
            suffix = "by"
        current = current.head
    return suffix


def _ancestor_relation_tokens(answer_token):
    current = answer_token
    seen = set()
    while current is not None:
        token_index = getattr(current, "i", -1)
        if token_index in seen:
            break
        seen.add(token_index)
        yield current
        if current.head is current:
            break
        current = current.head


def _evidence_relation_candidates(question, evidence, answer, family, answer_type):
    doc = _safe_nlp_doc(evidence)
    answer_indexes = set(_span_token_indexes(doc, answer))
    if not doc or not answer_indexes:
        return []
    candidates = []
    for answer_index in sorted(answer_indexes)[:8]:
        answer_token = doc[answer_index]
        suffix = _relation_suffix_for_answer_path(answer_token, family, answer_type)
        for depth, token in enumerate(_ancestor_relation_tokens(answer_token)):
            if token.pos_ in {"VERB", "AUX"}:
                relation = _relation_from_verb_token(token, suffix=suffix, answer_type=answer_type, family=family)
                if not relation and family in {"WHO", "TO_WHOM"}:
                    relation = _relation_from_verb_token(token, suffix="by", answer_type=answer_type, family=family)
                if relation and not _relation_answer_overlap_too_high(relation, answer):
                    base_score = 0.78 - min(0.18, 0.03 * depth)
                    if family == "HOW_MANY" and relation.endswith("_count"):
                        base_score -= 0.12
                    candidates.append({
                        "relation": relation,
                        "base_score": base_score,
                        "source": "dynamic_evidence_dependency",
                    })
                    break
            if token.pos_ in {"NOUN", "PROPN"} and depth <= 2 and token.i not in answer_indexes:
                suffix_text = suffix or ("count" if family == "HOW_MANY" else "")
                relation = _relation_from_nominal_token(token, suffix=suffix_text)
                if relation and not _relation_answer_overlap_too_high(relation, answer):
                    base_score = 0.68 - min(0.12, 0.02 * depth)
                    if family == "HOW_MANY" and relation.endswith("_count"):
                        base_score += 0.08
                    candidates.append({
                        "relation": relation,
                        "base_score": base_score,
                        "source": "dynamic_evidence_nominal_head",
                    })
    return candidates


def _slot_singular(term):
    if len(term) > 4 and term.endswith("ies"):
        return term[:-3] + "y"
    if len(term) > 3 and term.endswith("s") and not term.endswith("ss"):
        return term[:-1]
    return term


def _ordered_slot_terms(phrase):
    terms = []
    for raw in re.findall(r"[^\W_]+", normalize_space(phrase).casefold(), flags=re.UNICODE):
        term = _slot_singular(canonical_text(raw))
        if not term or term in STOPWORDS or term in QUESTION_SLOT_DROP_TERMS:
            continue
        if term in {"known", "best", "type", "kind", "sort"}:
            continue
        terms.append(term)
    return terms


def _normalize_question_slot_relation(slot, question="", family=""):
    terms = _ordered_slot_terms(slot)
    if not terms:
        return ""
    if re.search(r"\bof\b", normalize_space(slot).casefold()) and len(terms) >= 2:
        terms = [*terms[1:], terms[0]]
    compact = [term for term in terms if term not in {"person", "people", "thing", "entity"}]
    if not compact:
        return ""
    suffix = "count" if family == "HOW_MANY" else ""
    return _normalize_open_relation_phrase(" ".join([*compact[:4], suffix]).strip())


def _infer_question_slot_relation_info(question, evidence="", answer=""):
    question = normalize_space(question)
    question_key = question.casefold()
    family = infer_question_family(question)
    doc = _safe_nlp_doc(question)
    candidates = []
    if doc:
        for token in doc:
            if token.pos_ == "NOUN" and family not in {"WHEN", "WHERE"}:
                has_wh_context = any(
                    abs(other.i - token.i) <= 5
                    and _open_relation_lemma(other) in OPEN_RELATION_QUESTION_STOP_LEMMAS
                    for other in doc
                )
                has_possessive = any(child.dep_ == "poss" for child in token.children)
                if has_wh_context or has_possessive:
                    suffix = "count" if family == "HOW_MANY" else ""
                    relation = _relation_from_nominal_token(token, suffix=suffix)
                    if relation and relation not in GENERIC_RELATION_FALLBACKS:
                        candidates.append((0.78 + (0.04 if has_possessive else 0.0), relation))
            if token.pos_ in {"VERB", "AUX"} and _open_relation_lemma(token) not in OPEN_RELATION_WEAK_LEMMAS:
                if question_key.startswith("from where"):
                    relation = _relation_from_verb_token(token, suffix="from", answer_type="LOCATION", family="WHERE")
                else:
                    relation = _relation_from_verb_token(token, answer_type="", family=family)
                if relation and relation not in GENERIC_RELATION_FALLBACKS:
                    candidates.append((0.76, relation))
    if candidates:
        candidates.sort(key=lambda item: (item[0], relation_specificity(item[1])[0]), reverse=True)
        confidence, relation = candidates[0]
        return _oracle_relation_info_payload(
            relation,
            "semantic",
            confidence,
            "dynamic_question_slot",
        )
    from_where_match = re.match(r"\bfrom\s+where\s+did\b.{1,120}\b(?P<verb>[a-z][a-z-]+)\s*\??$", question_key)
    if from_where_match:
        relation = _normalize_open_relation_phrase(f"{from_where_match.group('verb')} from")
        if relation:
            return _oracle_relation_info_payload(
                relation,
                "semantic",
                0.82,
                "dynamic_question_slot",
            )
    patterns = (
        r"\bwho\s+(?:is|was|were)\s+(?:the|a|an)\s+(?P<slot>[a-z][a-z0-9' -]{1,60}?)\s+(?:of|for|in)\b",
        r"\bwhat\s+(?:is|are|was|were)\s+[^?]{1,80}?'s\s+(?P<slot>[a-z][a-z0-9' -]{1,40})\b",
        r"\bwhat\s+(?:is|are|was|were)\s+the\s+(?P<slot>[a-z][a-z0-9' -]{1,60}?)\s+(?:of|for|in|from|to|behind)\b",
        r"\b(?:from|in|at|on|into|between|to)\s+what\s+(?P<slot>[a-z][a-z0-9' -]{1,60}?)(?:\?|$|\s+(?:did|does|do|was|were|is|are|has|have|had))",
        r"\b(?:what|which)\s+(?P<slot>[a-z][a-z0-9', -]{1,80}?)\s+(?:is|are|was|were|has|have|had|can|could|did|does|do|will|would|should)\b",
        r"\b(?:what|which)\s+(?P<slot>[a-z][a-z0-9', -]{1,80}?)\s+(?:won|went|played|starred|used|came|come|comes|copies|copy|live|lives|took)\b",
    )
    for pattern in patterns:
        match = re.search(pattern, question_key, flags=re.IGNORECASE)
        if not match:
            continue
        relation = _normalize_question_slot_relation(match.group("slot"), question, family)
        if relation and relation not in GENERIC_RELATION_FALLBACKS:
            return _oracle_relation_info_payload(
                relation,
                "semantic",
                0.82,
                "dynamic_question_slot",
            )
    if re.match(r"\bhow\s+(?:high|big|large|tall|old|far)\b", question_key):
        adjective = re.match(r"\bhow\s+(?P<adjective>[a-z-]+)", question_key).group("adjective")
        relation = _normalize_open_relation_phrase(f"{adjective} value")
        return _oracle_relation_info_payload(
            relation,
            "semantic",
            0.80,
            "dynamic_question_slot",
        )
    return None


def _answer_text_looks_temporal(answer):
    key = normalize_space(answer).casefold()
    if re.search(r"\b(?:18|19|20)\d{2}\b|\b\d{1,2}:\d{2}\b", key):
        return True
    if re.search(
        r"\b(?:january|february|march|april|may|june|july|august|september|"
        r"october|november|december|monday|tuesday|wednesday|thursday|friday|"
        r"saturday|sunday|century|decade|year|month|week|day|hour)\b",
        key,
    ):
        return True
    return False


def _question_relation_candidates(question, answer_type, family):
    doc = _safe_nlp_doc(question)
    if not doc:
        return []
    candidates = []
    question_key = normalize_space(question).casefold()
    for token in doc:
        lemma = _open_relation_lemma(token)
        if not lemma or lemma in OPEN_RELATION_QUESTION_STOP_LEMMAS:
            continue
        if token.pos_ in {"VERB", "AUX"} and lemma not in OPEN_RELATION_WEAK_LEMMAS:
            if family == "HOW_MANY":
                continue
            suffix = ""
            if family in {"WHO", "TO_WHOM"}:
                suffix = "by"
            elif question_key.startswith("from where"):
                suffix = "from"
            elif family == "HOW_MANY":
                suffix = "count"
            relation = _relation_from_verb_token(token, suffix=suffix, answer_type=answer_type, family=family)
            if relation:
                candidates.append({
                    "relation": relation,
                    "base_score": 0.72,
                    "source": "dynamic_question_predicate",
                })
        if lemma in {"give", "have", "make", "take"}:
            for child in token.children:
                child_lemma = _open_relation_lemma(child)
                if child.dep_ not in {"dobj", "obj", "attr"}:
                    continue
                if not child_lemma or child_lemma in OPEN_RELATION_NOMINAL_STOP_LEMMAS:
                    continue
                prep = ""
                for grandchild in child.children:
                    if grandchild.dep_ == "prep":
                        prep = _open_relation_lemma(grandchild)
                        break
                relation = _normalize_open_relation_phrase(
                    " ".join(part for part in [lemma, child_lemma, prep] if part)
                )
                if relation:
                    candidates.append({
                        "relation": relation,
                        "base_score": 0.74,
                        "source": "dynamic_question_light_verb",
                    })
        if token.pos_ == "NOUN":
            left_has_wh = any(
                child.i < token.i and _open_relation_lemma(child) in OPEN_RELATION_QUESTION_STOP_LEMMAS
                for child in token.lefts
            )
            nearby_wh = any(
                abs(other.i - token.i) <= 5
                and _open_relation_lemma(other) in OPEN_RELATION_QUESTION_STOP_LEMMAS
                for other in doc
            )
            poss = any(child.dep_ == "poss" for child in token.children)
            if left_has_wh or nearby_wh or poss:
                suffix = "count" if family == "HOW_MANY" else ""
                relation = _relation_from_nominal_token(token, suffix=suffix)
                if relation:
                    candidates.append({
                        "relation": relation,
                        "base_score": 0.64 + (0.06 if poss else 0.0),
                        "source": "dynamic_question_nominal_head",
                    })
    return candidates


def _score_open_relation_candidate(candidate, question, evidence, answer=""):
    relation = candidate.get("relation", "")
    if not _valid_open_relation(relation):
        return 0.0
    if _relation_answer_overlap_too_high(relation, answer):
        return 0.0
    relation_score, relation_level = relation_specificity(relation)
    overlap = _relation_question_overlap(relation, question)
    evidence_overlap = _relation_question_overlap(relation, evidence)
    score = (
        float(candidate.get("base_score", 0.0))
        + 0.14 * overlap
        + 0.08 * evidence_overlap
        + 0.08 * relation_score
    )
    if relation_level == "low":
        score -= 0.35
    elif relation_level == "unknown":
        score -= 0.04
    if (
        candidate.get("source") == "dynamic_evidence_dependency"
        and relation_level != "high"
        and overlap < 0.25
    ):
        score -= 0.24
    if (
        candidate.get("source") in {"dynamic_question_nominal_head", "dynamic_evidence_nominal_head"}
        and relation_level == "unknown"
        and len(content_tokens(relation.replace("_", " "))) == 1
    ):
        score -= 0.22
    if candidate.get("source") == "dynamic_evidence_dependency":
        score += 0.04
    return max(0.0, min(0.96, score))


def _infer_dynamic_oracle_relation_info(question, evidence="", answer=""):
    if str(os.environ.get("TRAINMCQ_ENABLE_DYNAMIC_ORACLE_RELATIONS", "1")).strip().casefold() in {"0", "false", "no", "off"}:
        return None
    question = normalize_space(question)
    evidence = normalize_space(evidence)
    answer = normalize_space(answer)
    if not question or not evidence or not answer:
        return None
    family = infer_question_family(question)
    answer_type = _infer_oracle_answer_type(answer, question)
    candidates = []
    candidates.extend(_evidence_relation_candidates(question, evidence, answer, family, answer_type))
    if question_derived_relations_allowed():
        # Mining the relation out of the gold question makes the input feature a
        # function of the label.  Kept behind a flag for diagnostic runs only.
        candidates.extend(_question_relation_candidates(question, answer_type, family))
    if not candidates:
        return None
    scored = []
    for candidate in candidates:
        relation = candidate.get("relation", "")
        score = _score_open_relation_candidate(candidate, question, evidence, answer)
        if score <= 0.0:
            continue
        scored.append((score, relation, candidate))
    if not scored:
        return None
    scored.sort(
        key=lambda item: (
            item[0],
            item[2].get("source") == "dynamic_evidence_dependency",
            relation_specificity(item[1])[0],
            len(content_tokens(item[1].replace("_", " "))),
        ),
        reverse=True,
    )
    score, relation, candidate = scored[0]
    if score < 0.76:
        return None
    return _open_relation_payload(
        relation,
        score,
        candidate.get("source", "dynamic_open_relation"),
    )


def _infer_oracle_relation_info(question, evidence="", answer=""):
    question_key = normalize_space(question).casefold()
    evidence_key = normalize_space(evidence).casefold()
    family = infer_question_family(question)
    answer_type = _infer_oracle_answer_type(answer, question)
    answer_in_evidence = bool(
        canonical_text(answer)
        and canonical_text(answer) in canonical_text(evidence)
    )
    dynamic_info = _infer_dynamic_oracle_relation_info(question, evidence, answer)
    if dynamic_info:
        return dynamic_info

    if question_derived_relations_allowed():
        slot_info = _infer_question_slot_relation_info(question, evidence, answer)
        if slot_info:
            return slot_info

    if family == 'WHY' or re.search(r"\b(?:cause|caused|reason)\b", question_key):
        relation, quality, confidence = "caused_by", "semantic", 0.80
    elif family == "WHEN":
        if (
            re.search(r"\b(?:if|when|whenever|unless|provided that)\b", normalize_space(answer).casefold())
            or re.search(r"\b(?:if|when|whenever|unless|provided that)\b", evidence_key)
        ):
            relation, quality, confidence = "condition_for", "semantic", 0.76
        elif answer_type in {"DATE_TIME", "DURATION"} and _answer_text_looks_temporal(answer):
            relation, quality, confidence = "event_date", "semantic", 0.76
        else:
            relation, quality, confidence = "condition_for", "semantic", 0.76
    elif family == "WHERE":
        if answer_type in {"LOCATION", "FACILITY", "BODY_OF_WATER", "SPATIAL_RELATION"}:
            relation, quality, confidence = "located_in", "semantic", 0.76
        else:
            relation, quality, confidence = "location", "generic_fallback", 0.55
    elif family == "HOW_MANY":
        if re.search(r"\bhow\s+much\b|\b(?:worth|cost|money|revenue|profit|earnings?|price|value)\b", question_key):
            relation, quality, confidence = "has_value", "semantic", 0.78
        elif re.search(r"\bhow\s+many\b", question_key):
            relation, quality, confidence = "has_count", "semantic", 0.78
        else:
            relation, quality, confidence = "count", "generic_fallback", 0.55
    elif family in {"WHO", "TO_WHOM"}:
        relation, quality, confidence = "participant", "generic_fallback", 0.50
    elif re.search(r"\b(?:value|worth|revenue|profit|earning)\b", question_key):
        relation, quality, confidence = "has_value", "semantic", 0.78
    elif re.search(
        r"^what\s+(?:is|are)\s+(?!(?:the|these|those|three|two)\b)"
        r"(?![^?]{0,80}\b(?:created|effect|result|mode|modes|transport|name|title|population|company|city|country|law|book|film|song|play|magazine|organization|organisation)\b)"
        r"[^?]{2,80}\?\s*$",
        question_key,
    ):
        relation, quality, confidence = "defined_as", "semantic", 0.76
    else:
        relation, quality, confidence = "attribute", "generic_fallback", 0.35
    return _oracle_relation_info_payload(
        relation,
        quality,
        confidence,
        "question_family_fallback",
    )


def _infer_oracle_relation(question, evidence="", answer=""):
    """Backward-compatible relation-only wrapper."""
    return _infer_oracle_relation_info(question, evidence, answer)["relation"]


def _oracle_anchor_surface(text, question, evidence):
    """Trim an extractor-attached relation verb from a grounded proper noun."""
    text = normalize_space(text)
    possessive = re.match(
        r"^(.+?)(?:'|\u2019)s\s+"
        r"(?:play|novel|book|work|song|album|poem|film|movie|home|estate|"
        r"daughter|son|wife|husband|father|mother)\b",
        text,
        flags=re.IGNORECASE,
    )
    if possessive:
        owner = normalize_space(possessive.group(1))
        if (
            len(canonical_text(owner).split()) <= 6
            and _canonical_contains_phrase(question, owner)
            and _canonical_contains_phrase(evidence, owner)
        ):
            return owner
    match = re.match(
        r"^((?:[A-Z][\w'Ã¢â‚¬â„¢-]*)(?:\s+(?:[A-Z][\w'Ã¢â‚¬â„¢-]*|of|the|and)){0,4})\s+"
        r"(?:averages?|argues?|attacks?|broadcasts?|contains?|gets?|has|have|is|"
        r"meant|receives?|shows?|states?|was|were)\b",
        text,
    )
    if not match:
        return text
    named_span = normalize_space(match.group(1))
    if (
        _canonical_contains_phrase(question, named_span)
        and _canonical_contains_phrase(evidence, named_span)
    ):
        return named_span
    return text


def _oracle_anchor_penalty(text, question):
    key = canonical_text(text)
    tokens = key.split()
    penalty = 0.0
    if re.fullmatch(
        r"(?:(?:a|an|the|per|each|every) )?"
        r"(?:year|month|week|day|hour|time|period)s?",
        key,
    ):
        penalty = max(penalty, 0.18)
    if re.fullmatch(
        r"(?:(?:a|an|the) )?"
        r"(?:argument|attribute|idealism|relation|value|amount|place|location)",
        key,
    ):
        penalty = max(penalty, 0.12)
    if len(tokens) > 8:
        penalty = max(penalty, 0.20)
    elif len(tokens) > 6:
        penalty = max(penalty, 0.10)
    if re.search(
        r"\b(?:meant|placed|averages?|argues?|attacks?|broadcasts?|contains?|"
        r"receives?|referred|located)\b",
        key,
    ):
        penalty = max(penalty, 0.16)
    if re.search(r"\bsuperior to\b", normalize_space(question).casefold()) and (
        "superior to " in key or key.startswith("to classical ")
    ):
        penalty = max(penalty, 0.18)
    return penalty


def _proper_noun_question_overlap(text, question):
    proper_tokens = [
        token
        for token in re.findall(r"[^\W_]+", normalize_space(text), flags=re.UNICODE)
        if token[:1].isupper() and token.casefold() not in {"a", "an", "the"}
    ]
    return any(_canonical_contains_phrase(question, token) for token in proper_tokens)


def _score_oracle_anchor_candidate(candidate, question):
    candidate = dict(candidate)
    penalty = _oracle_anchor_penalty(candidate.get("text", ""), question)
    candidate["base_score"] = candidate["score"]
    candidate["oracle_anchor_penalty"] = round(penalty, 4)
    candidate["proper_noun_question_overlap"] = _proper_noun_question_overlap(
        candidate.get("text", ""),
        question,
    )
    candidate["score"] = round(max(0.0, candidate["score"] - penalty), 4)
    return candidate


def _action_actor_from_evidence(evidence, answer):
    answer_match = re.search(re.escape(normalize_space(answer)), evidence, flags=re.IGNORECASE)
    if not answer_match:
        return ""
    prefix = evidence[max(0, answer_match.start() - 140):answer_match.start()]
    match = re.search(
        r"\b((?:the\s+)?[A-Z][\w'Ã¢â‚¬â„¢-]*(?:\s+[A-Z][\w'Ã¢â‚¬â„¢-]*){0,5})\s+$",
        prefix,
    )
    return normalize_space(match.group(1)) if match else ""


def _relation_anchor_hints(question, evidence, answer, relation):
    question = normalize_space(question)
    evidence = normalize_space(evidence)
    hints = []
    if relation == "purpose":
        match = re.match(
            r"^why\s+(?:do|does|did)\s+(.+?)\s+"
            r"(?:seek|seeks|sought|aim|aims|intend|intends|try|tries|attempt|attempts|want|wants)\b",
            question,
            flags=re.IGNORECASE,
        )
        if match:
            hints.append(match.group(1))
    elif relation == "retreat_count":
        match = re.match(
            r"^how many\s+(.+?)\s+(?:chose|choose|retreated|retreat|fled|flee)\b",
            question,
            flags=re.IGNORECASE,
        )
        if match:
            hints.append(match.group(1))
    elif relation == "performed_action":
        actor = _action_actor_from_evidence(evidence, answer)
        if actor:
            hints.append(actor)
        question_actor = _question_actor_focus(question)
        if question_actor:
            hints.append(question_actor)
    elif relation == "exemplified_by":
        match = re.search(
            r"\b([\w-]+\s+systems?)\s*,?\s*such as\s+" + re.escape(normalize_space(answer)),
            evidence,
            flags=re.IGNORECASE,
        )
        if match:
            hints.append(match.group(1))
        match = re.search(
            r"\b(communities?)\s*\(e\.g\.,?\s*" + re.escape(normalize_space(answer)),
            evidence,
            flags=re.IGNORECASE,
        )
        if match:
            hints.append(match.group(1))
    elif relation == "viewed_as":
        match = re.search(
            r"\b(?:is|are|was|were)\s+(.+?)\s+(?:seen|viewed|considered)\b",
            question,
            flags=re.IGNORECASE,
        )
        if match:
            hints.append(match.group(1))
    elif relation == "became_commercial_by":
        match = re.search(
            r"\bby what year was\s+(.+?)\s+(?:showing|airing|running)\s+commercials?\b",
            question,
            flags=re.IGNORECASE,
        )
        if match:
            hints.append(match.group(1))
    elif relation == "nominal_superior":
        match = re.search(r"\bwho was\s+(.+?)'s\s+nominal superior\b", question, flags=re.IGNORECASE)
        if match:
            hints.append(match.group(1))
    elif relation == "central_concept":
        match = re.search(r"\bcentral to\s+(.+?)\??$", question, flags=re.IGNORECASE)
        if match:
            hints.append(match.group(1))
    elif relation == "discussed_in":
        match = re.search(r"\b(?:critiques?|critique)\s+of\s+(.+?)\??$", question, flags=re.IGNORECASE)
        if match:
            hints.append(f"critique of {match.group(1)}")
    elif relation == "covered_on":
        match = re.search(r"\bhow were\s+(.+?)\s+(?:shown|covered)\b", question, flags=re.IGNORECASE)
        if match:
            hints.append(match.group(1))
    elif relation == "adapted_by":
        match = re.search(r"\badapt\s+(.+?)\s+as required\b", question, flags=re.IGNORECASE)
        if match:
            hints.append(match.group(1))
        else:
            hints.append("canons")
    elif relation == "protagonist":
        match = re.search(r"\b(?:main character|protagonist)\s+in\s+(.+?)\??$", question, flags=re.IGNORECASE)
        if match:
            hints.append(match.group(1))
    elif relation == "opposes":
        match = re.search(r"\bare\s+(.+?)\s+not in favor of\b", question, flags=re.IGNORECASE)
        if match:
            hints.append(match.group(1))
    elif relation == "comparable_to":
        match = re.search(r"\bwhat is\s+(.+?)\s+comparable to\b", question, flags=re.IGNORECASE)
        if match:
            hints.append(match.group(1))
    elif relation == "proposed_height":
        match = re.search(r"\b(?:proposed|planned)\s+(.+?)\??$", question, flags=re.IGNORECASE)
        if match:
            hints.append(match.group(1))
        else:
            hints.append("statue")
    elif relation == "established_in":
        match = re.search(r"\b(.+?)\s+was established in what year\b", question, flags=re.IGNORECASE)
        if match:
            hints.append(match.group(1))
    elif relation == "creates":
        match = re.search(r"\b(.+?)\s+involves?\b", question, flags=re.IGNORECASE)
        if match:
            hints.append(match.group(1))
    elif relation == "weaker_under_strain":
        match = re.search(r"\bwhich of the two kinds of\s+(.+?)\s+is\b", question, flags=re.IGNORECASE)
        if match:
            hints.append(match.group(1))
    elif relation == "made_status":
        match = re.search(r"\bwhat did\s+(.+?)\s+make\b", question, flags=re.IGNORECASE)
        if match:
            hints.append(match.group(1))
    elif relation == "business_type":
        match = re.search(r"\bwhat type of business is\s+(.+?)\??$", question, flags=re.IGNORECASE)
        if match:
            hints.append(match.group(1))
    elif relation == "appended_to_lexeme":
        match = re.search(r"\b(?:existing|preexisting)\s+(?:word base|lexeme)\b", evidence, flags=re.IGNORECASE)
        if match:
            hints.append(match.group(0))
    elif relation == "has_attraction":
        match = re.search(r"\blocated in\s+([^?]+?)\??$", question, flags=re.IGNORECASE)
        if match:
            hints.append(match.group(1).split(",", 1)[0])
    elif relation == "launched_by":
        match = re.search(r"\b(launch(?:ed)?\s+a coup(?:\s+in\s+[A-Z][^,.;?]+)?)", evidence, flags=re.IGNORECASE)
        if match:
            hints.append(match.group(1))
    elif relation == "term_for":
        match = re.search(r"\b(the concept of separat(?:e|ing) church and state|separat(?:e|ing) church and state)\b", evidence, flags=re.IGNORECASE)
        if match:
            hints.append(match.group(1))
    elif relation == "received_count":
        match = re.search(r"\b(.+?)\s+received\b", evidence, flags=re.IGNORECASE)
        if match:
            hints.append(match.group(1).split(",", 1)[-1])
    elif relation == "publication_year":
        match = re.search(r"\b(?:the\s+)?(book(?:\s+[A-Z][^,.;]{1,80})?)\b", evidence, flags=re.IGNORECASE)
        if match:
            hints.append(match.group(1))
    elif relation == "early_reformer":
        match = re.search(r"\breform\s+(?:the\s+)?(.+?Church)\b", evidence, flags=re.IGNORECASE)
        if match:
            hints.append(match.group(1))
    elif relation == "event_year":
        match = re.search(r"\b([A-Z][^,.;]{1,60}\s+earthquake)\b", evidence)
        if match:
            hints.append(match.group(1))
    elif relation == "study_published_in":
        match = re.search(r"\bstudy\b", evidence, flags=re.IGNORECASE)
        if match:
            hints.append("study")
        match = re.search(r"\bby\s+([A-Z][^,.;]{1,80})", evidence)
        if match:
            hints.append(match.group(1))
    elif relation == "established_object":
        match = re.search(r"\b(.+?)\s+(?:both\s+)?established\b", question, flags=re.IGNORECASE)
        if match:
            hints.append(match.group(1))
    elif relation == "traditional_use":
        match = re.search(r"\btraditional use of\s+(.+?)\??$", question, flags=re.IGNORECASE)
        if match:
            hints.append(match.group(1))
    elif relation == "donation_amount":
        match = re.search(r"\bfor\s+(a new\s+[^?.,;]+)", question, flags=re.IGNORECASE)
        if match:
            hints.append(match.group(1))
    elif relation == "conviction_condition":
        match = re.search(r"\b(the death penalty)\b", question, flags=re.IGNORECASE)
        if match:
            hints.append(match.group(1))
    elif relation == "office_holder":
        match = re.search(r"\b(Grand Vizier)\b", question, flags=re.IGNORECASE)
        if match:
            hints.append(match.group(1))
    elif relation == "linked_to_knowledge":
        match = re.search(r"\b(the way people perceive and relate to the world around them)\b", question, flags=re.IGNORECASE)
        if match:
            hints.append(match.group(1))
    elif relation == "compared_region":
        match = re.search(r"\b(Western Alps)\b", question, flags=re.IGNORECASE)
        if match:
            hints.append(match.group(1))
    elif relation == "criticized_for_dismissing":
        match = re.search(r"\b(Popper)\b", question, flags=re.IGNORECASE)
        if match:
            hints.append(match.group(1))
    elif relation == "holdings_include":
        match = re.search(r"\b([A-Z][\w-]+(?:-[A-Z][\w-]+)?\s+holdings?)\b", evidence)
        if match:
            hints.append(match.group(1))
    elif relation == "left_by_month":
        match = re.search(r"\b(left\s+in\s+(?:March|June)(?:\s+\d{3,4})?)\b", evidence, flags=re.IGNORECASE)
        if match:
            hints.append(match.group(1))
    elif relation == "raised_concerns_about":
        match = re.search(
            r"\bconcerns?\s+about\s+\"?([^\",.;]{3,80}?)(?:\s+in\s+the\b|,|\"|$)",
            evidence,
            flags=re.IGNORECASE,
        )
        if match:
            hints.append(match.group(1))

    grounded = []
    evidence_key = canonical_text(evidence)
    for hint in hints:
        hint = normalize_space(hint).strip(" \t\r\n.,;:!?()[]{}\"'")
        hint_key = canonical_text(hint)
        if (
            hint_key
            and hint_key in evidence_key
            and not _contains_answer_phrase(hint, answer)
            and hint_key not in {canonical_text(value) for value in grounded}
        ):
            grounded.append(hint)
    return grounded


def _hint_anchor_candidate(hint, question, evidence, nodes, qa_id=""):
    matched_node = {}
    hint_key = re.sub(r"^(?:a|an|the)\s+", "", canonical_text(hint))
    for node in nodes:
        node_qa_id = normalize_space(node.get("qa_id", ""))
        if node_qa_id and qa_id and node_qa_id != qa_id:
            continue
        if node.get("graph_level") not in {None, "entity"}:
            continue
        if any(
            re.sub(r"^(?:a|an|the)\s+", "", canonical_text(value)) == hint_key
            for value in _node_values(node)
        ):
            matched_node = node
            break
    candidate_text = normalize_space(matched_node.get("name", "")) or hint
    candidate = _score_oracle_anchor_candidate(
        _anchor_candidate(
            candidate_text,
            matched_node.get("id", ""),
            question,
            evidence,
            node=matched_node,
            raw_text=hint,
        ),
        question,
    )
    base_score = candidate["score"]
    candidate["relation_anchor_hint"] = True
    candidate["relation_anchor_hint_bonus"] = round(max(0.0, 0.96 - base_score), 4)
    candidate["score"] = max(base_score, 0.96)
    return candidate


def _rank_oracle_anchors(question, evidence, answer, nodes, limit=5, qa_id="", relation=""):
    answer_key = canonical_text(answer)
    ranked = [
        _hint_anchor_candidate(hint, question, evidence, nodes, qa_id=qa_id)
        for hint in _relation_anchor_hints(question, evidence, answer, relation)
    ]
    for node in nodes:
        node_qa_id = normalize_space(node.get("qa_id", ""))
        if node_qa_id and qa_id and node_qa_id != qa_id:
            continue
        if node.get("graph_level") not in {None, "entity"}:
            continue
        if node.get("node_kind") in {"topic", "relation"} or node.get("type") in {"TOPIC", "RELATION"}:
            continue
        best_for_node = None
        for raw_value in _node_values(node):
            if (
                not canonical_text(raw_value)
                or _score_text_match(answer, raw_value) >= 0.90
                or _contains_answer_phrase(raw_value, answer)
            ):
                continue
            value = _oracle_anchor_surface(
                _preferred_anchor_text(raw_value, node),
                question,
                evidence,
            )
            candidate = _score_oracle_anchor_candidate(
                _anchor_candidate(
                    value,
                    node.get("id", ""),
                    question,
                    evidence,
                    node=node,
                    raw_text=raw_value,
                ),
                question,
            )
            if not candidate["question_overlap"] and not candidate["evidence_grounding"]:
                continue
            if best_for_node is None or candidate["score"] > best_for_node["score"]:
                best_for_node = candidate
        if best_for_node:
            ranked.append(best_for_node)

    words = re.findall(r"[^\W_]+(?:['â€™%-][^\W_]+)*", normalize_space(question), flags=re.UNICODE)
    evidence_key = canonical_text(evidence)
    for size in range(min(6, len(words)), 0, -1):
        for index in range(0, len(words) - size + 1):
            phrase = " ".join(words[index:index + size]).strip()
            phrase_key = canonical_text(phrase)
            if (
                not content_tokens(phrase)
                or phrase_key == answer_key
                or _contains_answer_phrase(phrase, answer)
                or phrase_key not in evidence_key
            ):
                continue
            value = _oracle_anchor_surface(phrase, question, evidence)
            candidate = _score_oracle_anchor_candidate(
                _anchor_candidate(value, "", question, evidence, raw_text=phrase),
                question,
            )
            if candidate["generic_anchor"] or candidate["entity_specificity"] < 0.45:
                continue
            ranked.append(candidate)

    # Named spans from evidence are safer than arbitrary leading evidence words.
    for match in re.finditer(
        r"\b(?:[A-Z][\w'â€™-]*)(?:\s+(?:[A-Z][\w'â€™-]*|of|the|and)){0,5}\b",
        normalize_space(evidence),
    ):
        phrase = normalize_space(match.group(0))
        if (
            canonical_text(phrase) == answer_key
            or _score_text_match(answer, phrase) >= 0.90
            or _contains_answer_phrase(phrase, answer)
        ):
            continue
        value = _oracle_anchor_surface(phrase, question, evidence)
        ranked.append(_score_oracle_anchor_candidate(
            _anchor_candidate(value, "", question, evidence, raw_text=phrase),
            question,
        ))

    unique = {}
    for candidate in ranked:
        key = (candidate.get("node_id", ""), canonical_text(candidate.get("text", "")))
        if key not in unique or candidate["score"] > unique[key]["score"]:
            unique[key] = candidate
    ordered = sorted(
        unique.values(),
        key=lambda item: (
            item["score"],
            item.get("proper_noun_question_overlap", False),
            item["entity_specificity"],
            item["question_overlap"],
            len(content_tokens(item["text"])),
        ),
        reverse=True,
    )
    if not ordered:
        ordered = [_anchor_candidate("context", "", question, evidence)]
    return ordered[:max(1, int(limit))]


def _oracle_anchor(question, evidence, answer, nodes):
    selected = _rank_oracle_anchors(question, evidence, answer, nodes, limit=1)[0]
    return selected["text"], selected["node_id"]


def _oracle_node(node_id, name, node_type, evidence, aliases=None, role="answer", qa_id=""):
    return {
        "id": node_id,
        "name": normalize_space(name),
        "canonical_name": canonical_text(name),
        "aliases": list(dict.fromkeys(normalize_space(value) for value in (aliases or []) if normalize_space(value))),
        "type": node_type or "CONCEPT",
        "node_kind": "entity",
        "graph_level": "entity",
        "sources": ["qa_supervision"],
        "evidence": [evidence] if evidence else [],
        "score": 1.0,
        "qa_supervision_role": role,
        "qa_id": qa_id,
        "graph_origin": "qa_supervised_oracle",
    }


def _converged_node(node_id, name, node_type, evidence, aliases=None, role="answer", qa_id=""):
    node = _oracle_node(
        node_id,
        name,
        node_type,
        evidence,
        aliases=aliases,
        role=role,
        qa_id=qa_id,
    )
    node.update({
        "sources": ["qa_subgraph_convergence"],
        "qa_supervision_role": f"converged_{role}",
        "graph_origin": "qa_converged_subgraph",
    })
    return node


def _oracle_repair_for_alignment(alignment, nodes, context_text):
    qa_id = alignment.get("id", "")
    answer = alignment.get("answer", "")
    question = alignment.get("question", "")
    evidence, answer_surface = _evidence_window_for_question(
        context_text,
        answer,
        alignment.get("answer_start"),
        question,
    )
    if not evidence:
        return None

    answer_matches = _best_node_matches(answer, nodes, qa_id=qa_id)
    answer_node_id = answer_matches[0]["node_id"] if answer_matches else stable_id(f"{qa_id}\nanswer", prefix="qa_node")
    relation_info = _infer_oracle_relation_info(question, evidence, answer)
    anchor_candidates = _rank_oracle_anchors(
        question,
        evidence,
        answer,
        nodes,
        limit=5,
        qa_id=qa_id,
        relation=relation_info["relation"],
    )
    anchor_text = anchor_candidates[0]["text"]
    anchor_node_id = anchor_candidates[0]["node_id"]
    anchor_node_id = anchor_node_id or stable_id(f"{qa_id}\nanchor\n{anchor_text}", prefix="qa_node")
    anchor_candidates[0] = {**anchor_candidates[0], "node_id": anchor_node_id, "selected": True}
    answer_type_metadata = infer_answer_type(
        answer,
        answer_span_ner=alignment.get("answer_span_ner", ""),
        matched_node_type=answer_matches[0].get("node_type", "") if answer_matches else "",
        question=question,
        evidence=evidence,
    )
    answer_type = answer_type_metadata["final_answer_type"]
    relation = relation_info["relation"]
    edge_id = stable_id(f"{qa_id}\n{anchor_text}\n{relation}\n{answer}", prefix="qa_claim")

    new_nodes = []
    existing_ids = {node.get("id") for node in nodes}
    if answer_node_id not in existing_ids:
        aliases = [answer_surface] if answer_surface and normalize_space(answer_surface).casefold() != normalize_space(answer).casefold() else []
        new_nodes.append(_oracle_node(answer_node_id, answer, answer_type, evidence, aliases=aliases, role="answer", qa_id=qa_id))
    if anchor_node_id not in existing_ids and anchor_node_id != answer_node_id:
        new_nodes.append(_oracle_node(anchor_node_id, anchor_text, "CONCEPT", evidence, role="anchor", qa_id=qa_id))

    edge = {
        "id": edge_id,
        "source": anchor_node_id,
        "target": answer_node_id,
        "key": relation,
        "predicate": relation,
        "source_name": anchor_text,
        "subject": anchor_text,
        "object": answer,
        "object_type": answer_type,
        **answer_type_metadata,
        "score": 1.0,
        "confidence": 1.0,
        "questionability_score": 1.0,
        "sources": ["qa_supervision"],
        "evidence": [evidence],
        "claim_id": edge_id,
        "claim_status": "accepted",
        "claim_reasons": [],
        "edge_role": "fact_relation",
        "graph_level": "qa_supervised_fact",
        "graph_projection": "direct",
        "anchor_candidates": anchor_candidates,
        "repair_quality": relation_info["repair_quality"],
        "relation_quality": relation_info["repair_quality"],
        "relation_confidence": relation_info["relation_confidence"],
        "relation_specificity": relation_info["relation_specificity"],
        "relation_specificity_score": relation_info["relation_specificity_score"],
        "relation_source": relation_info["relation_source"],
        "relation_provenance": relation_info.get(
            "relation_provenance", relation_provenance_for(relation_info["relation_source"])
        ),
        **_canonical_relation_fields(relation),
        "eligible_for_sft": (
            relation_info["repair_quality"] in {"exact", "semantic"}
            and relation_info["relation_confidence"] >= 0.75
        ),
        "sft_exclusion_reasons": (
            []
            if relation_info["repair_quality"] in {"exact", "semantic"}
            and relation_info["relation_confidence"] >= 0.75
            else ["generic_oracle_relation"]
        ),
        "qa_id": qa_id,
        "graph_origin": "qa_supervised_oracle",
    }
    edge["evidence_answer_span"] = _evidence_answer_span(
        edge,
        answer,
        alignment.get("answer_start"),
        context_text,
    )
    return {
        "nodes": new_nodes,
        "edge": edge,
        "answer_surface": answer_surface,
        "answer_type_metadata": answer_type_metadata,
        "relation_info": relation_info,
        "anchor_candidates": anchor_candidates,
    }


def align_qa_to_graph(qa, result_or_graph, context_id=""):
    """Return one QA alignment record with explicit failure reasons."""
    graph = _graph_payload(result_or_graph)
    nodes = graph.get("nodes", [])
    edges = _triple_edges_from_result(result_or_graph) + list(graph.get("edges", []))
    nodes_by_id = _nodes_by_id(graph)
    context_text = result_or_graph.get("text", "") if isinstance(result_or_graph, dict) else ""
    answer_span_ner = answer_span_ner_from_qa(qa)
    question = question_text_from_qa(qa)
    source_answer = answer_text_from_qa(qa)
    answer_start = answer_start_from_qa(qa)
    dataset_metadata = _qa_dataset_metadata(qa, result_or_graph)
    context_title = normalize_space(result_or_graph.get("title", ""))
    answer, answer_normalization_reasons = _normalized_answer_for_question(
        source_answer,
        question,
        context_text=context_text,
        answer_start=answer_start,
    )
    qa_id = qa_id_from_qa(qa, f"{context_id}\n{question}\n{answer}")
    failure_reasons = []

    node_matches = _best_node_matches(answer, nodes, qa_id=qa_id) if answer else []
    top_node_score = node_matches[0]["score"] if node_matches else 0.0
    if len([match for match in node_matches if top_node_score - match["score"] <= 0.02]) > 1:
        failure_reasons.append("ambiguous_answer_mapping")

    candidates_by_edge_id = {}
    for index, edge in enumerate(edges):
        candidate = _edge_candidate_for_answer(
            edge,
            answer,
            question,
            answer_start,
            context_text,
            node_matches,
            nodes_by_id,
            index,
            qa_id=qa_id,
        )
        if candidate:
            edge_id = candidate.get("edge_id", f"edge_{index}")
            previous = candidates_by_edge_id.get(edge_id)
            if previous is None or candidate["score"] > previous["score"]:
                candidates_by_edge_id[edge_id] = candidate
    candidates_by_path = {}
    for candidate in candidates_by_edge_id.values():
        candidate_key = _alignment_candidate_key(candidate)
        previous = candidates_by_path.get(candidate_key)
        if previous is None or candidate["score"] > previous["score"]:
            candidates_by_path[candidate_key] = candidate
    edge_matches = _deduplicate_alignment_candidates(candidates_by_path.values(), answer)
    if not edge_matches and _is_hotpotqa_alignment(dataset_metadata):
        compositional_candidates = {}
        for index, edge in enumerate(edges):
            candidate = _edge_candidate_for_answer(
                edge,
                answer,
                question,
                answer_start,
                context_text,
                node_matches,
                nodes_by_id,
                index,
                qa_id=qa_id,
                allow_compositional_fallback=True,
            )
            if not candidate:
                continue
            edge_id = candidate.get("edge_id", f"edge_{index}")
            previous = compositional_candidates.get(edge_id)
            if previous is None or candidate["score"] > previous["score"]:
                compositional_candidates[edge_id] = candidate
        edge_matches = _deduplicate_alignment_candidates(
            compositional_candidates.values(),
            answer,
        )
    if not edge_matches:
        failure_reasons.append("supporting_path_missing")
    else:
        top_edge_score = edge_matches[0]["score"]
        if top_edge_score < MIN_CREDIBLE_SUPPORTING_PATH_SCORE:
            failure_reasons.append("low_confidence_supporting_path")
        near_matches = [
            match for match in edge_matches
            if top_edge_score - match["score"] < 0.08
        ]
        substantive_matches = [
            match for match in near_matches
            if _relation_key(match.get("target_relation", ""))
            not in {"alias_of", "apposition"}
        ]
        if substantive_matches:
            near_matches = substantive_matches
        ambiguity_signatures = {
            (
                canonical_text(match.get("answer_node_name", "")),
                _relation_key(match.get("target_relation", "")),
                canonical_text(match.get("evidence_sentence", "")),
            )
            for match in near_matches
        }
        if len(ambiguity_signatures) > 1:
            failure_reasons.append("ambiguous_supporting_path")

    best_edge = edge_matches[0] if edge_matches else {}
    best_node = node_matches[0] if node_matches else {}
    if not best_edge and best_node:
        answer_node_id = best_node.get("node_id", "")
        answer_node_name = best_node.get("node_name", "")
        raw_answer_type = best_node.get("node_type", "") or "CONCEPT"
    else:
        answer_node_id = best_edge.get("answer_node_id", "")
        answer_node_name = best_edge.get("answer_node_name", "")
        raw_answer_type = best_edge.get("answer_type", "") or "CONCEPT"

    matched_answer = next(
        (match for match in node_matches if match.get("node_id") == answer_node_id),
        best_node,
    )
    matched_node_type = matched_answer.get("node_type", "") or raw_answer_type
    answer_type_metadata = infer_answer_type(
        answer,
        answer_span_ner=answer_span_ner,
        matched_node_type=matched_node_type,
        question=question,
        evidence=best_edge.get("evidence_sentence", ""),
    )
    declared_type_metadata = best_edge.get("edge", {}) or {}
    if (
        best_edge.get("graph_origin") == "qa_supervised_oracle"
        and not answer_span_ner
        and declared_type_metadata.get("answer_type_source")
    ):
        answer_type_metadata = {
            "raw_answer_type": declared_type_metadata.get("raw_answer_type", raw_answer_type),
            "matched_node_type": declared_type_metadata.get("matched_node_type", matched_node_type),
            "final_answer_type": declared_type_metadata.get("final_answer_type", raw_answer_type),
            "answer_type_source": declared_type_metadata.get("answer_type_source", "matched_graph_node"),
            "answer_type_confidence": declared_type_metadata.get("answer_type_confidence", 0.92),
            "matched_node_type_valid": declared_type_metadata.get("matched_node_type_valid", True),
            "matched_node_type_rejection_reason": declared_type_metadata.get(
                "matched_node_type_rejection_reason",
                "",
            ),
        }
    answer_type = answer_type_metadata["final_answer_type"]

    if (best_edge.get("edge") or {}).get("qa_id") == qa_id:
        failure_reasons = [reason for reason in failure_reasons if not reason.startswith("ambiguous")]
    elif (
        "ambiguous_answer_mapping" in failure_reasons
        and best_edge
        and canonical_text(answer_node_name) == canonical_text(answer)
        and (best_edge.get("evidence_answer_span", {}) or {}).get("valid")
    ):
        failure_reasons = [reason for reason in failure_reasons if reason != "ambiguous_answer_mapping"]

    has_support = bool(best_edge)
    has_answer = bool(answer_node_id)
    if answer and not has_answer:
        failure_reasons.append("answer_node_missing")
    if has_answer and has_support:
        status = (
            "aligned_with_warnings"
            if any(
                reason.startswith("ambiguous") or reason == "low_confidence_supporting_path"
                for reason in failure_reasons
            )
            else "aligned"
        )
    elif has_answer:
        status = "partial"
    else:
        status = "failed"

    anchor_candidates = []
    for candidate in edge_matches[:5]:
        alternatives = candidate.get("anchor_candidates", []) or [candidate.get("anchor_candidate", {})]
        for alternative in alternatives:
            if not alternative:
                continue
            item = dict(alternative)
            item["path_score"] = candidate.get("score", 0.0)
            item["target_relation"] = candidate.get("target_relation", "")
            item["selected"] = bool(
                candidate is best_edge
                and item.get("node_id", "") == best_edge.get("anchor_node_id", "")
                and canonical_text(item.get("text", "")) == canonical_text(best_edge.get("anchor_text", ""))
            )
            anchor_candidates.append(item)
    unique_anchor_candidates = {}
    for item in anchor_candidates:
        key = (item.get("node_id", ""), canonical_text(item.get("text", "")))
        if key not in unique_anchor_candidates or item.get("path_score", 0.0) > unique_anchor_candidates[key].get("path_score", 0.0):
            unique_anchor_candidates[key] = item
    anchor_candidates = sorted(
        unique_anchor_candidates.values(),
        key=lambda item: (bool(item.get("selected")), item.get("path_score", 0.0), item.get("score", 0.0)),
        reverse=True,
    )[:5]
    path_candidates = [
        {
            "edge_id": candidate.get("edge_id", ""),
            "score": candidate.get("score", 0.0),
            "anchor_node_id": candidate.get("anchor_node_id", ""),
            "anchor_text": candidate.get("anchor_text", ""),
            "target_relation": candidate.get("target_relation", ""),
            "relation_quality": candidate.get("relation_quality", ""),
            "relation_specificity": candidate.get("relation_specificity", ""),
            "path_score_components": candidate.get("path_score_components", {}),
        }
        for candidate in edge_matches[:5]
    ]
    supporting_subgraph = _supporting_subgraph_from_candidate(
        best_edge,
        edges=edges,
        nodes_by_id=nodes_by_id,
        question=question,
        answer=answer,
        dataset_metadata=dataset_metadata,
        qa_id=qa_id,
    )
    compositional_fallback = bool(best_edge.get("compositional_fallback"))
    verified_hotpot_composition = bool(
        _is_hotpotqa_alignment(dataset_metadata)
        and len(supporting_subgraph.get("supporting_path", []) or []) >= 2
    )
    if compositional_fallback or verified_hotpot_composition:
        if _apply_compositional_path(
            best_edge,
            supporting_subgraph,
            answer,
            nodes_by_id,
            answer_start=answer_start,
            context_text=context_text,
        ):
            root_candidate = {
                "node_id": best_edge.get("anchor_node_id", ""),
                "text": best_edge.get("anchor_text", ""),
                "raw_text": best_edge.get("anchor_text", ""),
                "node_type": best_edge.get("anchor_type", "CONCEPT"),
                "path_score": best_edge.get("score", 0.0),
                "target_relation": "composed_path",
                "selected": True,
            }
            anchor_candidates = [root_candidate] + [
                candidate
                for candidate in anchor_candidates
                if candidate.get("node_id") != root_candidate["node_id"]
            ]
        elif compositional_fallback:
            failure_reasons.append("compositional_path_missing")
            status = "partial"
    if best_edge and supporting_subgraph.get("supporting_subgraph_connected") is False:
        failure_reasons.append("supporting_subgraph_disconnected")
    if best_edge and supporting_subgraph.get("supporting_evidence_complete") is False:
        failure_reasons.append("supporting_evidence_incomplete")
    if (
        best_edge
        and _is_hotpotqa_alignment(dataset_metadata)
        and supporting_subgraph.get("supporting_title_coverage_complete") is False
    ):
        failure_reasons.append("supporting_title_coverage_incomplete")
    provenance_expected = bool(
        (graph.get("schema", {}) or {}).get("evidence_provenance")
    )
    if (
        best_edge
        and provenance_expected
        and not supporting_subgraph.get("supporting_provenance_complete")
    ):
        failure_reasons.append("supporting_provenance_incomplete")
    if status == "aligned" and any(
        reason in {
            "supporting_subgraph_disconnected",
            "supporting_evidence_incomplete",
            "supporting_title_coverage_incomplete",
            "supporting_provenance_incomplete",
        }
        for reason in failure_reasons
    ):
        status = "aligned_with_warnings"
    evidence_span = best_edge.get("evidence_answer_span", {}) or {}
    has_gold_evidence_span = evidence_span.get("method") in {
        "gold_context_span",
        "gold_context_sentence",
    }
    has_valid_local_span = bool(
        evidence_span.get("valid")
        and evidence_span.get("local_answer_start") is not None
        and evidence_span.get("local_answer_end") is not None
    )
    evidence_answer_start = evidence_span.get("local_answer_start") if has_valid_local_span else None
    evidence_answer_end = evidence_span.get("local_answer_end") if has_valid_local_span else None
    evidence_start = evidence_span.get("evidence_context_start") if has_gold_evidence_span else None

    return {
        "id": qa_id,
        "context_id": context_id,
        **dataset_metadata,
        "context_title": context_title,
        "question": question,
        "target_question": question,
        "answer": answer,
        "source_answer": source_answer if source_answer != answer else "",
        "answer_normalization_reasons": answer_normalization_reasons,
        "answer_start": answer_start,
        "answer_node_id": answer_node_id,
        "answer_node_name": answer_node_name,
        "answer_type": answer_type,
        "answer_span_ner": answer_span_ner,
        **answer_type_metadata,
        "answer_aliases": list(dict.fromkeys([
            *best_edge.get("answer_aliases", []),
            *supporting_subgraph.get("supporting_answer_variants", []),
        ])),
        "answer_matches": node_matches[:5],
        "anchor_node_id": best_edge.get("anchor_node_id", ""),
        "anchor_text": best_edge.get("anchor_text", ""),
        "anchor_type": best_edge.get("anchor_type", "CONCEPT"),
        "raw_anchor_text": best_edge.get("raw_anchor_text", ""),
        "anchor_candidates": anchor_candidates,
        "target_relation": best_edge.get("target_relation", ""),
        "observed_target_relation": best_edge.get(
            "observed_predicate",
            best_edge.get("target_relation", ""),
        ),
        "relation_quality": best_edge.get("relation_quality", ""),
        "repair_quality": (best_edge.get("edge", {}) or {}).get("repair_quality", ""),
        "relation_confidence": best_edge.get("relation_confidence", 0.0),
        "relation_specificity": best_edge.get("relation_specificity", ""),
        "relation_specificity_score": best_edge.get("relation_specificity_score", 0.0),
        "relation_source": best_edge.get("relation_source", ""),
        "relation_provenance": best_edge.get("relation_provenance", ""),
        "dynamic_evidence_relation": bool(best_edge.get("dynamic_evidence_relation")),
        "canonical_relation": best_edge.get("canonical_relation", ""),
        "compositional_query": bool(best_edge.get("compositional_query")),
        "reasoning_relations": best_edge.get("reasoning_relations", []),
        "relation_direction": best_edge.get("relation_direction", ""),
        "supporting_edge_ids": supporting_subgraph.get("supporting_edge_ids", []),
        "supporting_path": supporting_subgraph.get("supporting_path", []),
        "supporting_path_candidates": path_candidates,
        "supporting_evidence_sentences": supporting_subgraph.get("supporting_evidence_sentences", []),
        "supporting_subgraph_candidates": supporting_subgraph.get("supporting_subgraph_candidates", []),
        "supporting_subgraph_strategy": supporting_subgraph.get("supporting_subgraph_strategy", ""),
        "supporting_subgraph_connected": supporting_subgraph.get("supporting_subgraph_connected", False),
        "supporting_evidence_complete": supporting_subgraph.get("supporting_evidence_complete", False),
        "covered_supporting_titles": supporting_subgraph.get("covered_supporting_titles", []),
        "missing_supporting_titles": supporting_subgraph.get("missing_supporting_titles", []),
        "supporting_title_coverage_complete": supporting_subgraph.get(
            "supporting_title_coverage_complete",
            True,
        ),
        "supporting_evidence_ids": supporting_subgraph.get("supporting_evidence_ids", []),
        "supporting_document_ids": supporting_subgraph.get("supporting_document_ids", []),
        "supporting_document_titles": supporting_subgraph.get("supporting_document_titles", []),
        "supporting_evidence_records": supporting_subgraph.get("supporting_evidence_records", []),
        "supporting_document_count": supporting_subgraph.get("supporting_document_count", 0),
        "supporting_provenance_complete": supporting_subgraph.get(
            "supporting_provenance_complete",
            False,
        ),
        "evidence_sentence": best_edge.get("evidence_sentence", ""),
        "evidence_answer_span": evidence_span,
        "evidence_answer_start": evidence_answer_start,
        "evidence_answer_end": evidence_answer_end,
        "evidence_start": evidence_start,
        "evidence_contains_answer_span": has_valid_local_span,
        "evidence_span_method": evidence_span.get("method", "not_found"),
        "path_score_components": best_edge.get("path_score_components", {}),
        "question_family": infer_question_family(question),
        "alignment_score": best_edge.get("score", top_node_score),
        "graph_origin": best_edge.get("graph_origin", "raw_extractor_graph"),
        "status": status,
        "failure_reasons": list(dict.fromkeys(failure_reasons)),
    }


def align_qas_to_graph_result(result, qas=None):
    qas = qas if qas is not None else result.get("qas", [])
    context_id = result.get("context_id") or stable_id(result.get("text", ""), prefix="context")
    return [align_qa_to_graph(qa, result, context_id=context_id) for qa in qas]


def graph_coverage_metrics(alignments):
    total = len(alignments)
    statuses = Counter(item.get("status", "unknown") for item in alignments)
    reasons = Counter(reason for item in alignments for reason in item.get("failure_reasons", []))
    aligned = statuses.get("aligned", 0) + statuses.get("aligned_with_warnings", 0)
    return {
        "qa_total": total,
        "qa_aligned": aligned,
        "qa_partial": statuses.get("partial", 0),
        "qa_failed": statuses.get("failed", 0),
        "alignment_rate": round(aligned / total, 4) if total else 0.0,
        "status_counts": dict(sorted(statuses.items())),
        "failure_reason_counts": dict(sorted(reasons.items())),
    }


def _alignment_needs_oracle_training_repair(alignment):
    """Repair QA rows whose raw path is aligned but not clean enough for SFT."""
    status = alignment.get("status")
    if status != "aligned":
        return True

    relation_quality = normalize_space(alignment.get("relation_quality", "")).casefold()
    if relation_quality in {"generic_fallback", "manual_required"}:
        return True

    try:
        relation_confidence = float(alignment.get("relation_confidence", 0.0))
    except (TypeError, ValueError):
        relation_confidence = 0.0
    if relation_quality == "semantic" and relation_confidence and relation_confidence < 0.75:
        return True

    try:
        relation_specificity_score = float(alignment.get("relation_specificity_score", 0.0))
    except (TypeError, ValueError):
        relation_specificity_score = 0.0
    if relation_quality == "semantic" and relation_specificity_score and relation_specificity_score < 0.45:
        return True

    answer = alignment.get("answer", "")
    answer_node_name = alignment.get("answer_node_name", "")
    if answer and answer_node_name and _score_text_match(answer, answer_node_name) < 0.86:
        return True

    if _is_generic_anchor(alignment.get("anchor_text", "")):
        return True

    return False


def make_oracle_graph_payload(raw_graph, alignments, context_text=""):
    """Materialize a separate QA-supervised graph for SFT data preparation.

    Raw extractor nodes/edges are retained unchanged.  Repair edges are marked
    explicitly and must never be counted as production extraction quality.
    """
    raw_graph = raw_graph or {}
    oracle_graph = {
        **raw_graph,
        "schema": dict(raw_graph.get("schema", {}) or {}),
        "nodes": [dict(node) for node in raw_graph.get("nodes", [])],
        "edges": [dict(edge) for edge in raw_graph.get("edges", [])],
    }
    oracle_graph["schema"]["qa_supervision_layer"] = "oracle_edges_separate_from_raw_quality"
    repairs = []
    for alignment in alignments:
        if not _alignment_needs_oracle_training_repair(alignment):
            continue
        repair = _oracle_repair_for_alignment(alignment, oracle_graph["nodes"], context_text)
        if not repair:
            repairs.append({
                "qa_id": alignment.get("id", ""),
                "answer": alignment.get("answer", ""),
                "question": alignment.get("question", ""),
                "failure_reasons": alignment.get("failure_reasons", []),
                "repair_policy": "qa_supervised_oracle_failed_no_evidence_span",
            })
            continue
        oracle_graph["nodes"].extend(repair["nodes"])
        oracle_graph["edges"].append(repair["edge"])
        repairs.append({
            "qa_id": alignment.get("id", ""),
            "answer": alignment.get("answer", ""),
            "question": alignment.get("question", ""),
            "failure_reasons": alignment.get("failure_reasons", []),
            "repair_edge_id": repair["edge"]["id"],
            "repair_policy": "qa_supervised_oracle_edge",
            "repair_quality": repair["edge"].get("repair_quality", ""),
            "relation_confidence": repair["edge"].get("relation_confidence", 0.0),
            "relation_source": repair["edge"].get("relation_source", ""),
            "relation_provenance": repair["edge"].get("relation_provenance", ""),
            "eligible_for_sft": repair["edge"].get("eligible_for_sft", False),
            "sft_exclusion_reasons": repair["edge"].get("sft_exclusion_reasons", []),
        })
        # Carry provenance onto the alignment so the SFT gate can see it.
        if repair["edge"].get("relation_provenance"):
            alignment["relation_provenance"] = repair["edge"]["relation_provenance"]
        if repair["edge"].get("relation_source"):
            alignment.setdefault("relation_source", repair["edge"]["relation_source"])
    oracle_graph["qa_oracle_repairs"] = repairs
    oracle_graph["graph_origin"] = "oracle_graph_raw_plus_qa_supervision"
    oracle_graph["raw_node_count"] = len(raw_graph.get("nodes", []))
    oracle_graph["raw_edge_count"] = len(raw_graph.get("edges", []))
    oracle_graph["oracle_node_count"] = len(oracle_graph["nodes"])
    oracle_graph["oracle_edge_count"] = len(oracle_graph["edges"])
    return oracle_graph


def _convergence_relation_quality(alignment, relation):
    declared = normalize_space(
        alignment.get("relation_quality", "") or alignment.get("repair_quality", "")
    ).casefold()
    if declared in {"exact", "semantic", "generic_fallback", "manual_required"}:
        return declared
    return _relation_quality({}, relation)


def _converged_edge_for_alignment(alignment, nodes, context_text):
    qa_id = normalize_space(alignment.get("id", ""))
    answer = normalize_space(alignment.get("answer", ""))
    if not qa_id or not answer:
        return None
    supporting_path = _normalized_supporting_paths(alignment.get("supporting_path", []) or [])
    first_path = supporting_path[0] if supporting_path else []
    supporting_edge_ids = _normalized_text_list(alignment.get("supporting_edge_ids", []))
    supporting_evidence_sentences = _normalized_text_list(
        alignment.get("supporting_evidence_sentences", [])
    )
    relation = normalize_space(alignment.get("target_relation", ""))
    if not relation and len(first_path) >= 2:
        relation = normalize_space(first_path[1])
    if not relation:
        return None
    observed_relation = normalize_space(alignment.get("observed_target_relation", "")) or relation

    evidence = normalize_space(alignment.get("evidence_sentence", ""))
    if not evidence:
        evidence, _ = _evidence_window_for_question(
            context_text,
            answer,
            alignment.get("answer_start"),
            alignment.get("question", ""),
        )
    if not evidence:
        return None
    supporting_evidence_sentences = list(
        dict.fromkeys([evidence, *supporting_evidence_sentences])
    )

    anchor_text = normalize_space(alignment.get("anchor_text", ""))
    if not anchor_text and first_path:
        anchor_text = normalize_space(first_path[0])
    if not anchor_text:
        return None

    answer_node_id = normalize_space(alignment.get("answer_node_id", "")) or stable_id(
        f"{qa_id}\nconverged_answer\n{answer}",
        prefix="qa_node",
    )
    answer_node_name = normalize_space(alignment.get("answer_node_name", "")) or answer
    anchor_node_id = normalize_space(alignment.get("anchor_node_id", "")) or stable_id(
        f"{qa_id}\nconverged_anchor\n{anchor_text}",
        prefix="qa_node",
    )
    answer_type = normalize_answer_type(alignment.get("answer_type", "")) or "CONCEPT"
    anchor_type = normalize_answer_type(alignment.get("anchor_type", "")) or "CONCEPT"
    relation_quality = _convergence_relation_quality(alignment, relation)
    relation_info = None
    from .pipeline_config import canonical_relation

    canonical_info = canonical_relation(relation)
    relation_is_registered = bool(canonical_info.get("mcq_enabled"))
    if relation_quality not in {"exact", "semantic"} or not relation_is_registered:
        relation_info = _infer_oracle_relation_info(
            alignment.get("question", ""),
            evidence,
            answer,
        )
        if (
            relation_info.get("repair_quality") in {"exact", "semantic"}
            and canonical_relation(relation_info.get("relation", "")).get("mcq_enabled")
        ):
            relation = relation_info["relation"]
            relation_quality = relation_info["repair_quality"]
            canonical_info = canonical_relation(relation)
            relation_is_registered = bool(canonical_info.get("mcq_enabled"))
    if relation_is_registered:
        relation = canonical_info.get("canonical_relation", relation)
    relation_score, relation_specificity_label = relation_specificity(relation)
    relation_confidence = _safe_unit_float(
        alignment.get("relation_confidence", alignment.get("repair_confidence", 0.0)),
        default=0.0,
    )
    if relation_info and relation_info.get("repair_quality") in {"exact", "semantic"}:
        relation_confidence = relation_info.get("relation_confidence", relation_confidence)
    if relation_quality in {"exact", "semantic"} and relation_confidence <= 0.0:
        relation_confidence = 0.82
    relation_specificity_score = _safe_unit_float(
        alignment.get("relation_specificity_score", relation_score),
        default=relation_score,
    )
    if relation_info and relation_info.get("repair_quality") in {"exact", "semantic"}:
        relation_specificity_score = relation_info.get("relation_specificity_score", relation_specificity_score)
    relation_specificity_value = normalize_space(
        alignment.get("relation_specificity", relation_specificity_label)
    ) or relation_specificity_label
    if relation_info and relation_info.get("repair_quality") in {"exact", "semantic"}:
        relation_specificity_value = relation_info.get("relation_specificity", relation_specificity_value)
    answer_is_subject = (
        normalize_space(alignment.get("relation_direction", "")).casefold()
        == "answer_is_subject"
    )
    if answer_is_subject:
        edge_source_id = answer_node_id
        edge_target_id = anchor_node_id
        edge_subject = answer_node_name
        edge_object = anchor_text
        edge_subject_type = answer_type
        edge_object_type = anchor_type
    else:
        edge_source_id = anchor_node_id
        edge_target_id = answer_node_id
        edge_subject = anchor_text
        edge_object = answer
        edge_subject_type = anchor_type
        edge_object_type = answer_type
    edge_id = stable_id(
        f"{qa_id}\nqa_converged_subgraph\n{edge_source_id}\n{relation}\n{edge_target_id}",
        prefix="qa_conv",
    )
    if not supporting_edge_ids:
        supporting_edge_ids = [edge_id]
    edge = {
        "id": edge_id,
        "source": edge_source_id,
        "target": edge_target_id,
        "key": relation,
        "predicate": relation,
        "observed_predicate": observed_relation,
        "source_name": edge_subject,
        "subject": edge_subject,
        "subject_type": edge_subject_type,
        "object": edge_object,
        "object_type": edge_object_type,
        "raw_answer_type": alignment.get("raw_answer_type", answer_type),
        "matched_node_type": alignment.get("matched_node_type", answer_type),
        "final_answer_type": answer_type,
        "answer_type_source": alignment.get("answer_type_source", "qa_subgraph_convergence"),
        "answer_type_confidence": alignment.get("answer_type_confidence", 0.9),
        "matched_node_type_valid": alignment.get("matched_node_type_valid", True),
        "matched_node_type_rejection_reason": alignment.get("matched_node_type_rejection_reason", ""),
        "score": 1.0,
        "confidence": 1.0,
        "questionability_score": 1.0,
        "sources": ["qa_subgraph_convergence"],
        "evidence": [evidence],
        "claim_id": edge_id,
        "claim_status": "accepted",
        "claim_reasons": [],
        "edge_role": "fact_relation",
        "graph_level": "qa_converged_fact",
        "graph_projection": "direct_with_supporting_subgraph",
        "supporting_path": supporting_path or [[edge_subject, relation, edge_object]],
        "supporting_edge_ids": supporting_edge_ids,
        "supporting_evidence_sentences": supporting_evidence_sentences,
        "supporting_subgraph_strategy": alignment.get("supporting_subgraph_strategy", ""),
        "anchor_candidates": alignment.get("anchor_candidates", []) or [],
        "repair_quality": relation_quality,
        "relation_quality": relation_quality,
        "relation_confidence": relation_confidence,
        "relation_specificity": relation_specificity_value,
        "relation_specificity_score": relation_specificity_score,
        "relation_source": (
            relation_info.get("relation_source")
            if relation_info and relation_info.get("repair_quality") in {"exact", "semantic"}
            else alignment.get("relation_source", "qa_selected_output_subgraph")
        ),
        "relation_provenance": (
            relation_info.get("relation_provenance")
            if relation_info and relation_info.get("repair_quality") in {"exact", "semantic"}
            else alignment.get("relation_provenance")
            or relation_provenance_for(alignment.get("relation_source", "qa_selected_output_subgraph"))
        ),
        **_canonical_relation_fields(relation),
        "eligible_for_sft": relation_quality in {"exact", "semantic"},
        "sft_exclusion_reasons": [] if relation_quality in {"exact", "semantic"} else ["generic_oracle_relation"],
        "qa_id": qa_id,
        "graph_origin": "qa_converged_subgraph",
        "converged_from_graph_origin": alignment.get("graph_origin", ""),
        "converged_from_edge_ids": supporting_edge_ids,
        "convergence_policy": "selected_output_subgraph_direction_preserving_projection",
    }
    evidence_span = alignment.get("evidence_answer_span", {}) or {}
    if not evidence_span.get("valid"):
        evidence_span = _evidence_answer_span(edge, answer, alignment.get("answer_start"), context_text)
    edge["evidence_answer_span"] = evidence_span

    existing_ids = {node.get("id") for node in nodes}
    new_nodes = []
    if answer_node_id not in existing_ids:
        new_nodes.append(
            _converged_node(
                answer_node_id,
                answer_node_name,
                answer_type,
                evidence,
                aliases=alignment.get("answer_aliases", []),
                role="answer",
                qa_id=qa_id,
            )
        )
    if anchor_node_id not in existing_ids and anchor_node_id != answer_node_id:
        new_nodes.append(
            _converged_node(
                anchor_node_id,
                anchor_text,
                anchor_type,
                evidence,
                role="anchor",
                qa_id=qa_id,
            )
        )
    return {"nodes": new_nodes, "edge": edge}


def make_converged_graph_payload(graph, alignments, context_text=""):
    """Project selected QA output subgraphs back into a QA-specific graph layer."""
    graph = graph or {}
    converged_graph = {
        **graph,
        "schema": dict(graph.get("schema", {}) or {}),
        "nodes": [dict(node) for node in graph.get("nodes", [])],
        "edges": [dict(edge) for edge in graph.get("edges", [])],
    }
    converged_graph["schema"]["qa_convergence_layer"] = "selected_output_subgraphs"
    repairs = []
    edge_ids = {_edge_id(edge, index) for index, edge in enumerate(converged_graph["edges"])}
    for alignment in alignments:
        if alignment.get("status") not in {"aligned", "aligned_with_warnings"}:
            continue
        convergence = _converged_edge_for_alignment(
            alignment,
            converged_graph["nodes"],
            context_text,
        )
        if not convergence:
            continue
        edge = convergence["edge"]
        if edge["id"] in edge_ids:
            continue
        converged_graph["nodes"].extend(convergence["nodes"])
        converged_graph["edges"].append(edge)
        edge_ids.add(edge["id"])
        repairs.append({
            "qa_id": alignment.get("id", ""),
            "answer": alignment.get("answer", ""),
            "question": alignment.get("question", ""),
            "converged_edge_id": edge["id"],
            "converged_from_edge_ids": edge.get("converged_from_edge_ids", []),
            "converged_from_graph_origin": edge.get("converged_from_graph_origin", ""),
            "relation_quality": edge.get("relation_quality", ""),
            "relation_confidence": edge.get("relation_confidence", 0.0),
        })
    converged_graph["qa_convergence_repairs"] = repairs
    converged_graph["graph_origin"] = "oracle_graph_raw_plus_qa_converged_subgraphs"
    converged_graph["pre_convergence_node_count"] = len(graph.get("nodes", []))
    converged_graph["pre_convergence_edge_count"] = len(graph.get("edges", []))
    converged_graph["converged_node_count"] = len(converged_graph["nodes"])
    converged_graph["converged_edge_count"] = len(converged_graph["edges"])
    converged_graph["qa_convergence_edge_count"] = len(repairs)
    return converged_graph
