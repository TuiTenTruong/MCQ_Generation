from .runtime import nlp, random, re
from .preprocess import normalize_space, is_deictic_nominal_mention
from .graph_builder import canonical_phrase, rank_edges
from .question_generator import (
    answer_type_satisfies_expected,
    expected_answer_type_from_question,
    generate_question,
    infer_fine_answer_type,
)
from .distractor_generator import (
    effective_answer_type,
    emergency_qwen_distractor_candidates,
    generate_distractors,
    hard_distractor_rejection_reason,
    rank_candidates,
    select_ranked_distractors,
    token_overlap_ratio,
)
from .semantic_validation import relation_evidence_support, question_relation_supported

BAD_EDGE_OBJECTS = {
    "bias liberal newspaper", "observer independent", "independent publication does",
    "does faculty advisor", "students notre dame", "conservative paper irish",
    "production", "paper", "news", "conservative bias", "liberal bias",
}
BAD_ANCHORS = BAD_EDGE_OBJECTS | {
    "university", "organization", "organisation", "faculty", "school",
}
BAD_PREDICATE_PARTS = {
    "begin show", "began show", "go in", "go into", "went into", "be unlike",
    "show", "report",
}
PUBLICATION_TYPES = {"PUBLICATION", "NEWSPAPER", "MAGAZINE", "JOURNAL", "YEARBOOK"}


def text_supported_by_evidence(text, evidence):
    text = normalize_space(text)
    evidence = normalize_space(evidence)
    if not text or not evidence:
        return False
    if text.casefold() in evidence.casefold():
        return True
    text_tokens = set(canonical_phrase(text).split())
    evidence_tokens = set(canonical_phrase(evidence).split())
    return bool(text_tokens) and len(text_tokens & evidence_tokens) / max(1, len(text_tokens)) >= 0.75


def looks_like_supported_anchor_phrase(text):
    text = normalize_space(text)
    words = text.split()
    if not text:
        return False
    if 2 <= len(words) <= 8 and all(word[:1].isupper() or word.casefold() in {"of", "the", "and", "for", "in", "on"} for word in words):
        return True
    doc = nlp(text)
    content = [token for token in doc if not token.is_stop and not token.is_punct and not token.is_space]
    if not content:
        return False
    if any(token.pos_ in {"VERB", "AUX"} for token in content):
        return False
    nounish = sum(token.pos_ in {"NOUN", "PROPN", "ADJ", "NUM"} for token in content)
    return len(words) <= 10 and nounish >= max(1, len(content) - 1)


def is_bad_anchor_text(text):
    key = normalize_space(text).casefold()
    if not key:
        return True
    if key in BAD_ANCHORS:
        return True
    if any(token in key.split() for token in {"does", "do", "did", "began", "begin", "went"}):
        return True
    if len(key.split()) >= 4 and not re.search(r"\b(literature|artwork|faculty advisor)\b", key) and not looks_like_supported_anchor_phrase(text):
        return True
    return False


def validate_edge_for_question(edge):
    subject = normalize_space(edge.get("subject", "")).casefold()
    predicate = normalize_space(edge.get("predicate", "")).casefold()
    obj = normalize_space(edge.get("object", "")).casefold()
    evidence = edge.get("evidence", "")

    if edge.get("modal"):
        return False, "modal_fact"
    if edge.get("attribution") or edge.get("attributed"):
        return False, "attributed_fact"
    if obj in BAD_EDGE_OBJECTS or subject in BAD_EDGE_OBJECTS:
        return False, "bad_edge_endpoint"
    if any(part in predicate for part in BAD_PREDICATE_PARTS):
        return False, "bad_predicate"
    if any(token in obj.split() for token in {"does", "began", "begin", "went"}):
        return False, "bad_object_tokens"
    relation_supported, relation_reason, _ = relation_evidence_support(edge)
    if not relation_supported:
        return False, relation_reason or "relation_argument_not_supported"
    if not text_supported_by_evidence(edge.get("object", ""), evidence):
        return False, "object_not_supported_by_evidence"
    if predicate in {"instance of", "subclass of", "inception"}:
        return True, ""
    if not text_supported_by_evidence(edge.get("subject", ""), evidence):
        return False, "subject_not_supported_by_evidence"
    return True, ""


def validate_anchor_for_question(question_data):
    anchor = normalize_space(question_data.get("anchor", ""))
    evidence = question_data.get("evidence", "")
    fine = question_data.get("anchor_fine_type") or effective_answer_type(question_data)
    expected = question_data.get("expected_answer_type") or expected_answer_type_from_question(question_data.get("question", ""))
    if is_bad_anchor_text(anchor):
        return False, "bad_anchor_text"
    if is_deictic_nominal_mention(anchor):
        return False, "unresolved_deictic_anchor"
    if not text_supported_by_evidence(anchor, evidence):
        return False, "anchor_not_supported_by_evidence"
    if expected and not answer_type_satisfies_expected(fine, expected):
        return False, "answer_type_mismatch"
    if fine == "PERSON" and re.search(r"\b(newspaper|magazine|journal|yearbook|publication|paper)\b", evidence.casefold()):
        return False, "probable_publication_typed_as_person"
    return True, ""


def verify_mcq(mcq, question_data, distractors):
    evidence = question_data.get("evidence", "")
    anchor = question_data.get("anchor", "")
    answer_type = effective_answer_type(question_data)
    fine = question_data.get("anchor_fine_type") or infer_fine_answer_type(
        anchor,
        question_data.get("anchor_ner", "CONCEPT"),
        question_data.get("question", ""),
        evidence,
    )
    expected = question_data.get("expected_answer_type") or expected_answer_type_from_question(question_data.get("question", ""))
    options = mcq.get("options", {}) if isinstance(mcq, dict) else {}
    option_values = [normalize_space(value) for value in options.values()] if isinstance(options, dict) else []
    if len(option_values) != 4 or len({value.casefold() for value in option_values if value}) != 4:
        return False, "missing_four_unique_options"
    if expected and not answer_type_satisfies_expected(fine, expected):
        return False, "answer_type_mismatch"
    if not text_supported_by_evidence(anchor, evidence):
        return False, "correct_answer_not_supported"
    if normalize_space(anchor).casefold() in normalize_space(question_data.get("question", "")).casefold():
        return False, "answer_leaks_in_question"
    relation_supported, relation_reason = question_relation_supported(question_data)
    if not relation_supported:
        return False, relation_reason
    hard_distractor_reasons = []
    for item in distractors:
        value = normalize_space(item.get("text", ""))
        if not value:
            return False, "empty_distractor"
        if value.casefold() == anchor.casefold() or token_overlap_ratio(value, anchor) >= 0.82:
            return False, "distractor_too_close_to_answer"
        if answer_type in PUBLICATION_TYPES:
            d_type = infer_fine_answer_type(value, answer_type, question_data.get("question", ""), evidence)
            if d_type not in PUBLICATION_TYPES and not value[:1].isupper():
                return False, "publication_distractor_type_mismatch"
        if normalize_space(question_data.get("requested_difficulty", "")).upper() == "HARD":
            hard_reason = item.get("hard_rejection_reason") or hard_distractor_rejection_reason(question_data, item)
            if hard_reason:
                hard_distractor_reasons.append(hard_reason)
    if hard_distractor_reasons:
        return False, f"hard_distractor_failed:{hard_distractor_reasons[0]}"
    return True, ""

def assemble_mcq(question_data, distractors):
    options = [question_data["anchor"]] + [item["text"] for item in distractors]
    options = list(dict.fromkeys(options))
    random.shuffle(options)
    labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    option_map = {labels[i]: value for i, value in enumerate(options)}
    correct_option = next(label for label, value in option_map.items() if value.casefold() == question_data["anchor"].casefold())
    return {
        "question": question_data["question"],
        "options": option_map,
        "correct_option": correct_option,
        "anchor": question_data["anchor"],
        "anchor_ner": question_data["anchor_ner"],
        "anchor_fine_type": question_data.get("anchor_fine_type"),
        "expected_answer_type": question_data.get("expected_answer_type"),
        "effective_answer_type": effective_answer_type(question_data),
        "domain": question_data.get("domain", ""),
        "evidence": question_data["evidence"],
        "predicate": question_data.get("predicate", ""),
        "subject": question_data.get("subject", ""),
        "object": question_data.get("object", ""),
        "edge_score": question_data["edge_score"],
        "claim_id": question_data.get("claim_id", ""),
        "claim_status": question_data.get("claim_status", ""),
        "questionability_score": question_data.get("questionability_score", ""),
        "claim_reasons": question_data.get("claim_reasons", []),
        "focus_score": question_data.get("focus_score", ""),
        "centrality_score": question_data.get("centrality_score", ""),
        "keyword_overlap": question_data.get("keyword_overlap", ""),
        "focus_penalty": question_data.get("focus_penalty", ""),
        "focus_keyphrases": question_data.get("focus_keyphrases", []),
        "supporting_edge_ids": question_data.get("supporting_edge_ids", []),
        "supporting_path": question_data.get("supporting_path", []),
        "supporting_evidence_sentences": question_data.get("supporting_evidence_sentences", []),
        "supporting_subgraph_strategy": question_data.get("supporting_subgraph_strategy", ""),
        "supporting_edge_count": question_data.get("supporting_edge_count", 0),
        "relation_direction": question_data.get("relation_direction", ""),
        "question_source": question_data.get("question_source", "unknown"),
        "qwen_failure_reason": question_data.get("qwen_failure_reason", ""),
        "distractor_metadata": distractors,
        "hard_distractor_count": sum(1 for item in distractors if item.get("hard_distractor")),
        "distractor_hardness": [item.get("distractor_hardness", "") for item in distractors],
        "distractor_hard_rejection_reasons": [item.get("hard_rejection_reason", "") for item in distractors],
        "question_validity": "auto_pass",
        "answer_correctness": "auto_pass",
        "distractor_type_consistency": "auto_pass",
        "overall_quality": "auto_pass",
        "review_note": "Automatic evidence, relation, answer-type, and distractor gates passed; human review pending.",
    }


def triple_fact_key(edge, question_data):
    return (
        canonical_phrase(edge.get("subject", "")),
        canonical_phrase(edge.get("predicate", "")),
        canonical_phrase(edge.get("object", "")),
        question_data.get("anchor", "").casefold(),
    )


def anchor_evidence_relation_key(edge, question_data):
    return (
        canonical_phrase(question_data.get("anchor", "")),
        canonical_phrase(edge.get("predicate", "")),
        canonical_phrase(edge.get("evidence", "")),
    )


def diversify_ranked_edges(edges):
    buckets = {}
    order = []
    for edge in edges:
        relation = canonical_phrase(edge.get("predicate", "")) or "unknown"
        if relation not in buckets:
            buckets[relation] = []
            order.append(relation)
        buckets[relation].append(edge)

    output = []
    while True:
        progressed = False
        for relation in order:
            bucket = buckets.get(relation, [])
            if not bucket:
                continue
            output.append(bucket.pop(0))
            progressed = True
        if not progressed:
            break
    return output


def default_answer_type_quota(limit):
    return {
        "DATE_TIME": max(1, int(round(limit * 0.30))),
        "NUMBER": max(1, int(round(limit * 0.20))),
    }


def _history_or_architecture_context(text):
    text = normalize_space(text or "").casefold()
    if not text:
        return False
    year_hits = len(re.findall(r"\b(?:1[5-9]\d{2}|20\d{2})\b", text))
    date_terms = len(re.findall(r"\b(?:century|decade|year|completed|built|founded|inception|opened|constructed|renovated|designed)\b", text))
    architecture_terms = len(re.findall(r"\b(?:library|stadium|building|mural|chapel|hall|campus|architecture|architectural|tower|basilica)\b", text))
    return year_hits >= 2 or (year_hits >= 1 and date_terms >= 1) or (date_terms >= 2 and architecture_terms >= 1)


def context_sensitive_answer_type_quota(limit, context_text=None):
    quota = default_answer_type_quota(limit)
    if _history_or_architecture_context(context_text):
        desired = 4 if limit >= 8 else 3
        quota["DATE_TIME"] = min(limit, max(quota.get("DATE_TIME", 0), desired))
    return quota


def quota_allows_type(type_counts, answer_type, limit, type_quota):
    if not type_quota:
        return True
    quota = type_quota.get(answer_type)
    if quota is None:
        return True
    if sum(type_counts.values()) < max(1, limit // 2):
        return True
    return type_counts.get(answer_type, 0) < quota


def generate_mcqs(graph, limit=10, min_distractors=3, context_text=None, focus_keyphrases=None, type_quota="auto"):
    mcqs = []
    skipped = []
    diagnostics = []
    used_fact_anchors = set()
    used_anchor_relation_evidence = set()
    used_questions = set()
    type_counts = {}
    if type_quota == "auto":
        type_quota = context_sensitive_answer_type_quota(limit, context_text)

    ranked_edges = diversify_ranked_edges(rank_edges(graph, context_text=context_text, focus_keyphrases=focus_keyphrases))
    for edge in ranked_edges:
        if normalize_space(edge.get("subject", "")).casefold() in {"-", "unknown", ""} or normalize_space(edge.get("object", "")).casefold() in {"-", "unknown", ""}:
            skipped.append({
                "edge": edge,
                "stage": "trash_edge_filter",
                "reason": "B? qua edge c? subject/object r?c ho?c r?ng.",
            })
            continue
        edge_valid, edge_reason = validate_edge_for_question(edge)
        if not edge_valid:
            skipped.append({
                "edge": edge,
                "stage": "edge_validation",
                "reason": edge_reason,
            })
            continue
        try:
            question_data = generate_question(edge)
            for key in ["focus_score", "centrality_score", "keyword_overlap", "focus_penalty", "focus_keyphrases", "claim_id", "claim_status", "questionability_score", "claim_reasons"]:
                if key in edge:
                    question_data[key] = edge[key]
            anchor_valid, anchor_reason = validate_anchor_for_question(question_data)
            if not anchor_valid:
                skipped.append({
                    "edge": edge,
                    "stage": "anchor_validation",
                    "answer": question_data.get("anchor", ""),
                    "reason": anchor_reason,
                })
                continue
            answer_type = effective_answer_type(question_data)
            if not quota_allows_type(type_counts, answer_type, limit, type_quota):
                skipped.append({
                    "edge": edge,
                    "stage": "type_quota",
                    "answer_type": answer_type,
                    "reason": f"V??t quota lo?i c?u h?i {answer_type}.",
                })
                continue

            fact_anchor_key = triple_fact_key(edge, question_data)
            anchor_relation_key = anchor_evidence_relation_key(edge, question_data)
            question_key = re.sub(
                r"[^a-z0-9]+", " ", question_data["question"].casefold()
            ).strip()
            if (
                fact_anchor_key in used_fact_anchors
                or anchor_relation_key in used_anchor_relation_evidence
                or question_key in used_questions
            ):
                skipped.append({
                    "edge": edge,
                    "stage": "question_dedup",
                    "reason": "Tr?ng anchor-evidence-relation, triple-anchor, ho?c c?u h?i ?? sinh.",
                })
                continue

            selected, all_candidates = generate_distractors(question_data, graph, count=3)
            emergency_candidates = []
            if len(selected) < 3:
                emergency_candidates = emergency_qwen_distractor_candidates(
                    question_data,
                    previous_candidates=all_candidates,
                    count=7,
                )
                all_candidates = rank_candidates(question_data, all_candidates + emergency_candidates)
                selected = select_ranked_distractors(question_data, all_candidates, 3)

            diagnostics.append({
                "question_data": question_data,
                "candidates": all_candidates,
                "emergency_candidates": emergency_candidates,
                "used_emergency_fallback": bool(emergency_candidates),
                "option_count": len(selected) + 1,
                "focus_score": question_data.get("focus_score"),
                "keyword_overlap": question_data.get("keyword_overlap"),
                "centrality_score": question_data.get("centrality_score"),
            })
            if len(selected) < max(3, min_distractors):
                skipped.append({
                    "edge": edge,
                    "stage": "distractor_count",
                    "reason": "Khong du 3 distractor hop le de tao 4 lua chon.",
                })
                continue

            mcq = assemble_mcq(question_data, selected)
            verified, verify_reason = verify_mcq(mcq, question_data, selected)
            if not verified:
                skipped.append({
                    "edge": edge,
                    "stage": "final_verifier",
                    "answer": question_data.get("anchor", ""),
                    "reason": verify_reason,
                })
                diagnostics.append({
                    "stage": "final_verifier_failed",
                    "question_data": question_data,
                    "selected": selected,
                    "reason": verify_reason,
                })
                continue

            mcqs.append(mcq)
            type_counts[answer_type] = type_counts.get(answer_type, 0) + 1
            used_fact_anchors.add(fact_anchor_key)
            used_anchor_relation_evidence.add(anchor_relation_key)
            used_questions.add(question_key)
            if len(mcqs) >= limit:
                break
        except ValueError as error:
            diagnostics.append({
                "stage": "question_generation_failed",
                "edge": edge,
                "error_type": type(error).__name__,
                "error": str(error),
            })
            skipped.append({
                "edge": edge,
                "stage": "question_generation",
                "error_type": type(error).__name__,
                "reason": str(error),
            })
        except Exception as error:
            diagnostics.append({
                "stage": "pipeline_error",
                "edge": edge,
                "error_type": type(error).__name__,
                "error": str(error),
            })
            skipped.append({
                "edge": edge,
                "stage": "pipeline_error",
                "error_type": type(error).__name__,
                "reason": str(error),
            })
    return mcqs, skipped, diagnostics
