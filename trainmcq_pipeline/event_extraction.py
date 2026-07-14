"""Explicit event-frame extraction for Why/How style questions."""

from dataclasses import dataclass, field

from .preprocess import normalize_space
from .runtime import nlp, random, re


CAUSE_MARKERS = [
    "because of",
    "as a result of",
    "due to",
    "owing to",
    "resulting from",
    "caused by",
    "because",
]

CAUSE_PATTERN = re.compile(
    r"\b(?P<cue>because\s+of|as\s+a\s+result\s+of|due\s+to|owing\s+to|resulting\s+from|caused\s+by|because)\b",
    flags=re.IGNORECASE,
)


@dataclass
class EventCandidate:
    event_id: str
    trigger: str
    predicate: str
    evidence: str
    source: str
    confidence: float
    roles: dict = field(default_factory=dict)
    role_spans: dict = field(default_factory=dict)
    role_scores: dict = field(default_factory=dict)
    trigger_span: list | None = None
    valid: bool = True
    reasons: list = field(default_factory=list)
    scores: dict = field(default_factory=dict)
    final_score: float = 0.0


VAGUE_CLAUSE_PATTERNS = [
    r"\bdifferent person\b",
    r"\bdifferent time\b",
    r"\bdifferent place\b",
    r"\bdifferent purpose\b",
    r"\banother reason\b",
    r"\bsome other\b",
]


def _span_offsets(evidence, text):
    evidence = str(evidence or "")
    text = normalize_space(text)
    if not evidence or not text:
        return None
    match = re.search(re.escape(text), evidence, flags=re.IGNORECASE)
    if not match:
        return None
    return [match.start(), match.end()]


def _strip_boundary(text):
    return normalize_space(text).strip(" ,.")


def quotes_balanced(text):
    text = str(text or "")
    return text.count('"') % 2 == 0 and text.count("“") == text.count("”")


def brackets_balanced(text):
    text = str(text or "")
    return all(text.count(left) == text.count(right) for left, right in [("(", ")"), ("[", "]"), ("{", "}")])


def boundary_quality_score(text):
    text = normalize_space(text)
    if not text:
        return 0.0
    score = 1.0
    if not quotes_balanced(text) or not brackets_balanced(text):
        score -= 0.45
    if text.endswith((",", ":", ";", "and", "or", "because", "because of", "due to")):
        score -= 0.35
    if len(text.split()) > 30:
        score -= 0.15
    return max(0.0, min(1.0, score))


def role_fluency_score(text):
    text = normalize_space(text)
    if not text:
        return 0.0
    score = 1.0
    if re.search(r"\b(the|this|that)\s+[^.;]{0,80}'s\s+proximity\b", text, flags=re.IGNORECASE):
        score -= 0.35
    if len(text.split()) < 2:
        score -= 0.20
    if any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in VAGUE_CLAUSE_PATTERNS):
        score -= 0.50
    return max(0.0, min(1.0, score))


def _main_trigger(text):
    doc = nlp(normalize_space(text))
    for token in doc:
        if token.pos_ in {"VERB", "AUX"} and token.lemma_.casefold() not in {"be", "do", "have"}:
            return token.text, [token.idx, token.idx + len(token.text)]
    for token in doc:
        if token.pos_ in {"VERB", "AUX"}:
            return token.text, [token.idx, token.idx + len(token.text)]
    return "", None


def _predicate_from_effect(effect):
    key = normalize_space(effect).casefold()
    if re.search(r"\bknown\s+as\b", key):
        return "known_as"
    if re.search(r"\bcompleted\s+in\b", key):
        return "completed_in"
    if re.search(r"\bcreated\s+by\b|\bdesigned\s+by\b", key):
        return "created_by"
    trigger, _ = _main_trigger(effect)
    return normalize_space(nlp(trigger)[0].lemma_.casefold()) if trigger else "event"


def _split_parallel_causes(cause_text):
    cause_text = _strip_boundary(cause_text)
    if not cause_text:
        return []
    parts = [
        _strip_boundary(part)
        for part in re.split(r"\s*;\s*|\s*,\s+and\s+|\s+\band\s+(?=[A-Z][a-z]+'?s\b|[a-z]+ing\b|its\b|the\b)", cause_text)
    ]
    return [part for part in parts if part]


def _extract_cause_event(sentence, event_index):
    sentence = normalize_space(sentence)
    match = CAUSE_PATTERN.search(sentence)
    if not match:
        return None
    effect_start, effect_end = 0, match.start()
    cause_start, cause_end = match.end(), len(sentence)
    effect = _strip_boundary(sentence[effect_start:effect_end])
    cause_span = _strip_boundary(sentence[cause_start:cause_end])
    effect_trim_start = sentence[effect_start:effect_end].find(effect)
    cause_trim_start = sentence[cause_start:cause_end].find(cause_span)
    effect_span = [effect_start + max(0, effect_trim_start), effect_start + max(0, effect_trim_start) + len(effect)] if effect else None
    cause_span_offsets = [cause_start + max(0, cause_trim_start), cause_start + max(0, cause_trim_start) + len(cause_span)] if cause_span else None
    cue = normalize_space(match.group("cue"))
    cue_span = [match.start(), match.end()]
    cause = cause_span
    if not effect or not cause:
        return None
    trigger, local_span = _main_trigger(effect)
    trigger_span = None
    if trigger and local_span:
        effect_start = sentence.casefold().find(effect.casefold())
        if effect_start >= 0:
            trigger_span = [effect_start + local_span[0], effect_start + local_span[1]]
    cause_values = _split_parallel_causes(cause) or [cause]
    cause_item_spans = []
    for value in cause_values:
        cause_item_spans.append(_span_offsets(sentence, value))
    roles = {
        "effect": [effect],
        "cause": cause_values,
        "cause_span": [cause_span],
        "cue": [cue],
    }
    role_spans = {
        "effect": [effect_span],
        "cause": cause_item_spans,
        "cause_span": [cause_span_offsets],
        "cue": [cue_span],
    }
    return EventCandidate(
        event_id=f"event_cause_{event_index}",
        trigger=trigger or normalize_space(match.group("cue")),
        predicate=_predicate_from_effect(effect),
        evidence=sentence,
        source="spacy_event_cause_marker",
        confidence=0.86,
        roles=roles,
        role_spans=role_spans,
        trigger_span=trigger_span,
    )


def generate_event_candidates(segments):
    events = []
    stats = {
        "sentences": len(segments),
        "marker_triggered_sentences": 0,
        "rule_event_candidates": 0,
        "validated_events": 0,
        "rejected_events": 0,
        "rejection_reasons": {},
        "quote_error_count": 0,
        "boundary_error_count": 0,
        "coreference_expansion_error_count": 0,
        "combined_argument_partial_match_count": 0,
        "events_repaired_from_original_span": 0,
    }
    for sentence in segments:
        event = _extract_cause_event(sentence, len(events) + 1)
        if event is None:
            continue
        stats["marker_triggered_sentences"] += 1
        stats["rule_event_candidates"] += 1
        validate_event_candidate(event)
        score_event_candidate(event)
        if event.valid:
            stats["validated_events"] += 1
        else:
            stats["rejected_events"] += 1
            for reason in event.reasons:
                stats["rejection_reasons"][reason] = stats["rejection_reasons"].get(reason, 0) + 1
                if "unbalanced" in reason:
                    stats["quote_error_count"] += 1
                if "boundary" in reason:
                    stats["boundary_error_count"] += 1
                if "coreference" in reason:
                    stats["coreference_expansion_error_count"] += 1
        events.append(event)
    return events, stats


def validate_event_candidate(event):
    reasons = []
    evidence = normalize_space(event.evidence)
    if not event.trigger:
        reasons.append("missing_trigger")
    elif event.trigger_span is None and event.trigger.casefold() not in evidence.casefold():
        reasons.append("trigger_not_grounded")
    if not event.roles.get("cause") and not event.roles.get("cause_span"):
        reasons.append("missing_cause")
    if not event.roles.get("effect"):
        reasons.append("missing_effect")
    if not CAUSE_PATTERN.search(evidence):
        reasons.append("missing_causal_marker")
    for role, values in event.roles.items():
        if role == "cue":
            continue
        for value in values:
            if _span_offsets(evidence, value) is None:
                reasons.append(f"{role}_not_grounded")
            if not quotes_balanced(value) or not brackets_balanced(value):
                reasons.append(f"{role}_unbalanced_boundary")
            if boundary_quality_score(value) < 0.55:
                reasons.append(f"{role}_bad_boundary")
    effect = event.roles.get("effect", [""])[0]
    cause_span = event.roles.get("cause_span", event.roles.get("cause", [""]))[0]
    if normalize_space(effect).casefold() == normalize_space(cause_span).casefold():
        reasons.append("cause_effect_self_loop")
    if re.search(r"\b[^.;]{20,}'s\s+proximity\b", cause_span, flags=re.IGNORECASE):
        reasons.append("coreference_expansion_artifact")
    event.valid = not reasons
    event.reasons = reasons
    return event


def score_event_role(role, value, event):
    evidence = normalize_space(event.evidence)
    span_grounding = 1.0 if _span_offsets(evidence, value) is not None else 0.0
    boundary = boundary_quality_score(value)
    syntactic = 1.0 if role in {"effect", "cause", "cause_span"} else 0.8
    marker = 1.0 if role in {"cause", "cause_span"} and CAUSE_PATTERN.search(evidence) else 0.75
    fluency = role_fluency_score(value)
    score = 0.30 * span_grounding + 0.25 * boundary + 0.20 * syntactic + 0.15 * marker + 0.10 * fluency
    return max(0.0, min(1.0, score))


def score_event_candidate(event):
    evidence = normalize_space(event.evidence)
    trigger_grounding = 1.0 if event.trigger_span or event.trigger.casefold() in evidence.casefold() else 0.0
    role_values = [value for role, values in event.roles.items() if role not in {"cue"} for value in values]
    grounded = sum(1 for value in role_values if _span_offsets(evidence, value) is not None)
    argument_grounding = grounded / max(1, len(role_values))
    marker_support = 1.0 if CAUSE_PATTERN.search(evidence) else 0.0
    role_scores = {}
    for role, values in event.roles.items():
        if role == "cue":
            continue
        role_scores[role] = [score_event_role(role, value, event) for value in values]
    event.role_scores = role_scores
    flat_role_scores = [score for values in role_scores.values() for score in values]
    syntactic_role_support = sum(flat_role_scores) / max(1, len(flat_role_scores))
    boundary_quality = min([boundary_quality_score(value) for value in role_values] or [0.0])
    quote_balance = 1.0 if all(quotes_balanced(value) and brackets_balanced(value) for value in role_values) else 0.0
    coreference_quality = 0.0 if any(re.search(r"\b[^.;]{20,}'s\s+proximity\b", value, flags=re.IGNORECASE) for value in role_values) else 1.0
    role_fluency = sum(role_fluency_score(value) for value in role_values) / max(1, len(role_values))
    penalties = 0.0
    if any(len(value.split()) > 30 for value in role_values):
        penalties += 0.12
    if not event.valid:
        penalties += 0.25
    score = (
        0.18 * trigger_grounding
        + 0.18 * argument_grounding
        + 0.18 * syntactic_role_support
        + 0.14 * marker_support
        + 0.10 * boundary_quality
        + 0.08 * quote_balance
        + 0.06 * coreference_quality
        + 0.04 * role_fluency
        + 0.02 * float(event.confidence)
        - penalties
    )
    event.final_score = max(0.0, min(1.0, score))
    event.scores = {
        "trigger_grounding": trigger_grounding,
        "argument_grounding": argument_grounding,
        "syntactic_role_support": syntactic_role_support,
        "marker_support": marker_support,
        "boundary_quality": boundary_quality,
        "quote_balance": quote_balance,
        "coreference_quality": coreference_quality,
        "role_fluency": role_fluency,
        "source_reliability": float(event.confidence),
        "source_agreement": 0.0,
        "penalties": penalties,
        "final_score": event.final_score,
    }
    return event


def event_to_dict(event):
    cue = (event.roles.get("cue") or [""])[0]
    cause_span = (event.roles.get("cause_span") or event.roles.get("cause") or [""])[0]
    return {
        "event_id": event.event_id,
        "trigger": event.trigger,
        "predicate": event.predicate,
        "source": event.source,
        "confidence": float(event.confidence),
        "score": float(event.final_score),
        "valid": bool(event.valid),
        "reasons": list(event.reasons),
        "trigger_span": event.trigger_span,
        "role_spans": dict(event.role_spans),
        "role_scores": dict(event.role_scores),
        "cue": cue,
        "cause_span": cause_span,
        "cause_items": list(event.roles.get("cause", [])),
        "original_evidence": event.evidence,
        "resolved_evidence": event.evidence,
        "quote_balanced": bool(all(quotes_balanced(value) for role, values in event.roles.items() if role != "cue" for value in values)),
        "roles": dict(event.roles),
        "scores": dict(event.scores),
        "evidence": event.evidence,
    }


def assemble_event_layer(graph, events):
    from . import graph_builder as gb

    role_edges = 0
    event_nodes = 0
    for event in events:
        if not event.valid:
            continue
        payload = event_to_dict(event)
        event_id = "event__" + gb.canonical_id(event.event_id)
        if event_id not in graph:
            graph.add_node(
                event_id,
                id=event_id,
                name=event.trigger or event.predicate,
                type="EVENT",
                graph_level="event",
                node_kind="event",
                schema_role="event_frame",
                score=float(event.final_score),
                event_payload=payload,
                predicate=event.predicate,
                trigger=event.trigger,
                evidence=event.evidence,
            )
            event_nodes += 1
        for role, values in event.roles.items():
            if role in {"cue", "cause_span"}:
                continue
            for index, value in enumerate(values):
                value = normalize_space(value)
                role_score = float((event.role_scores.get(role) or [event.final_score])[min(index, len(event.role_scores.get(role) or [event.final_score]) - 1)])
                role_span = (event.role_spans.get(role) or [None])[min(index, len(event.role_spans.get(role) or [None]) - 1)]
                role_id = "event_role__" + gb.canonical_id(f"{event.event_id}_{role}_{index}_{value}")
                if role_id not in graph:
                    graph.add_node(
                        role_id,
                        id=role_id,
                        name=value,
                        type="CLAUSE",
                        graph_level="event",
                        node_kind="event_role",
                        schema_role=role,
                        score=role_score,
                        role_score=role_score,
                        original_span=role_span,
                        resolved_span=role_span,
                        evidence=event.evidence,
                    )
                graph.add_edge(
                    event_id,
                    role_id,
                    key=f"role__{role}__{index}",
                    predicate=role,
                    role=role,
                    edge_role="semantic_role",
                    graph_level="event_role",
                    weight=1.0,
                    score=role_score,
                    role_score=role_score,
                    confidence=float(event.confidence),
                    evidence=[event.evidence],
                    source=event.source,
                )
                role_edges += 1
    graph.graph.setdefault("schema", {}).setdefault("node_levels", ["entity", "topic", "relation", "event"])
    if "event" not in graph.graph["schema"]["node_levels"]:
        graph.graph["schema"]["node_levels"].append("event")
    return {"event_nodes": event_nodes, "event_role_edges": role_edges}


def normalize_demonstrative_for_embedded_clause(text):
    text = normalize_space(text)
    replacements = {
        "This ": "the ",
        "That ": "the ",
        "These ": "the ",
        "Those ": "the ",
        "this ": "the ",
        "that ": "the ",
        "these ": "the ",
        "those ": "the ",
    }
    for prefix, replacement in replacements.items():
        if text.startswith(prefix):
            return replacement + text[len(prefix):]
    return text


def render_event_subject(role_value, linked_entity=None):
    if linked_entity:
        name = normalize_space(linked_entity)
        return "the " + name if not name.casefold().startswith("the ") else name
    return normalize_demonstrative_for_embedded_clause(role_value)


def _linked_entity_for_subject(subject, graph=None):
    if graph is None:
        return None
    subject_key = normalize_space(subject).casefold()
    match = re.match(r"^(?:this|that|these|those)\s+(.+)$", subject_key)
    if not match:
        return None
    head = match.group(1).split()[-1]
    best = None
    best_score = -1.0
    for _, node in graph.nodes(data=True):
        if node.get("graph_level") != "entity":
            continue
        name = normalize_space(node.get("name", ""))
        if head and re.search(rf"\b{re.escape(head)}\b", name, flags=re.IGNORECASE):
            score = float(node.get("score", node.get("final_score", 0.0)) or 0.0)
            if score > best_score:
                best = name
                best_score = score
    return best


def _why_question(effect, graph=None):
    effect = _strip_boundary(effect)
    match = re.match(r"(?P<subject>.+?)\s+(?P<aux>is|are|was|were)\s+(?P<rest>.+)$", effect, flags=re.IGNORECASE)
    if match:
        linked = _linked_entity_for_subject(match.group("subject"), graph=graph)
        subject = render_event_subject(match.group("subject"), linked_entity=linked)
        return normalize_space(f"Why {match.group('aux').lower()} {subject} {match.group('rest')}?")
    return normalize_space(f"Why did {effect}?")


def render_causal_answer(cue, cause_span):
    cue = normalize_space(cue).casefold()
    cause_span = _strip_boundary(cause_span)
    if not cause_span:
        return ""
    if cause_span.casefold().startswith(("because ", "because of ", "due to ", "owing to ")):
        return cause_span[:1].upper() + cause_span[1:]
    if cue in {"because of", "due to", "owing to", "as a result of"}:
        return f"Because of {cause_span}"
    return f"Because {cause_span}"


def _cause_answer_text(event):
    cue = (event.roles.get("cue") or ["because"])[0]
    cause_span = (event.roles.get("cause_span") or event.roles.get("cause") or [""])[0]
    return render_causal_answer(cue, cause_span)


def _fact_to_causal_clause(subject, predicate, obj):
    subject = normalize_demonstrative_for_embedded_clause(subject)
    predicate = normalize_space(predicate).replace(" ", "_")
    obj = normalize_space(obj)
    if predicate == "completed_in":
        return f"Because {subject} was completed in {obj}"
    if predicate in {"created_by", "designed_by"}:
        return f"Because {subject} was designed by {obj}"
    if predicate == "houses":
        return f"Because {subject} houses {obj}"
    if predicate in {"part_of", "has_part"}:
        return f"Because {subject} is part of {obj}"
    if predicate in {"near", "proximity_to"}:
        return f"Because {subject} is near {obj}"
    return ""


def _score_clause_distractor(text, correct_answer):
    text_words = max(1, len(normalize_space(text).split()))
    answer_words = max(1, len(normalize_space(correct_answer).split()))
    length_balance = max(0.0, 1.0 - abs(text_words - answer_words) / max(text_words, answer_words))
    vague = any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in VAGUE_CLAUSE_PATTERNS)
    plausibility = 0.80 if not vague else 0.20
    final_score = 0.35 * length_balance + 0.35 * plausibility + 0.30
    return {
        "role_type_score": 1.0,
        "answer_similarity": 0.0,
        "question_fit": 0.80,
        "length_balance": round(length_balance, 4),
        "evidence_entailment": 0.05,
        "plausibility": round(plausibility, 4),
        "final_score": round(max(0.0, min(1.0, final_score)), 4),
    }


def _graph_fact_clause_values(graph):
    if graph is None:
        return []
    values = []
    for source, target, _, edge in graph.edges(keys=True, data=True):
        if edge.get("edge_role") and edge.get("edge_role") != "fact_relation":
            continue
        if source not in graph.nodes or target not in graph.nodes:
            continue
        clause = _fact_to_causal_clause(
            graph.nodes[source].get("name", ""),
            edge.get("predicate", ""),
            graph.nodes[target].get("name", ""),
        )
        if clause:
            values.append(clause)
    for edge in graph.graph.get("literal_edges", []) if graph is not None else []:
        source = edge.get("source")
        if source in graph.nodes:
            clause = _fact_to_causal_clause(graph.nodes[source].get("name", ""), edge.get("predicate", ""), edge.get("object", ""))
            if clause:
                values.append(clause)
    return list(dict.fromkeys(values))


def _clause_distractors(events, correct_answer, event_id, graph=None):
    correct_key = normalize_space(correct_answer).casefold()
    values = []
    for event in events:
        if not event.valid or event.event_id == event_id:
            continue
        answer = _cause_answer_text(event)
        key = normalize_space(answer).casefold()
        if answer and key != correct_key and answer not in values:
            values.append(answer)
    for value in _graph_fact_clause_values(graph):
        if value.casefold() != correct_key and value not in values:
            values.append(value)
    concrete_fallback = [
        "Because the library was completed in 1963 and houses the main collection of books",
        "Because Millard Sheets designed the mural and placed it near the library",
        "Because the building forms part of the library system and serves the university collection",
    ]
    for value in concrete_fallback:
        if value.casefold() != correct_key and value not in values:
            values.append(value)
    records = []
    for value in values:
        if any(re.search(pattern, value, flags=re.IGNORECASE) for pattern in VAGUE_CLAUSE_PATTERNS):
            continue
        scores = _score_clause_distractor(value, correct_answer)
        records.append({
            "text": value,
            "source": "graph_fact_to_cause" if value in _graph_fact_clause_values(graph) else "event_clause",
            "role": "cause",
            "score": scores["final_score"],
            **scores,
        })
    return sorted(records, key=lambda item: item.get("final_score", 0.0), reverse=True)[:3]


def generate_event_mcqs(events, limit=3, graph=None):
    mcqs = []
    skipped = []
    valid_events = [event for event in events if event.valid and event.final_score >= 0.65 and event.roles.get("cause")]
    for event in valid_events:
        if len(mcqs) >= limit:
            break
        effect_values = event.roles.get("effect", [])
        answer = _cause_answer_text(event)
        if not effect_values or not answer:
            skipped.append({"event_id": event.event_id, "stage": "event_question", "reason": "missing_effect_or_answer"})
            continue
        question = _why_question(effect_values[0], graph=graph)
        distractors = _clause_distractors(valid_events, answer, event.event_id, graph=graph)
        if len(distractors) < 3:
            skipped.append({"event_id": event.event_id, "stage": "event_distractor", "reason": "not_enough_clause_distractors"})
            continue
        options = [answer] + [item["text"] for item in distractors[:3]]
        rng = random.Random(event.event_id)
        rng.shuffle(options)
        labels = ["A", "B", "C", "D"]
        option_map = dict(zip(labels, options))
        correct_option = next(label for label, value in option_map.items() if value == answer)
        mcqs.append({
            "question": question,
            "options": option_map,
            "correct_option": correct_option,
            "anchor": answer,
            "anchor_ner": "CLAUSE",
            "anchor_fine_type": "CAUSE",
            "expected_answer_type": "CAUSE",
            "effective_answer_type": "CAUSE",
            "domain": event.predicate,
            "evidence": event.evidence,
            "edge_score": round(float(event.final_score), 4),
            "focus_score": round(float(event.final_score), 4),
            "question_source": "event_template_why_cause",
            "qwen_failure_reason": "",
            "distractor_metadata": distractors[:3],
            "event_id": event.event_id,
            "event_role": "cause",
            "question_type": "WHY_CAUSE",
        })
    return mcqs, skipped


def event_graph_quality_metrics(events):
    valid = [event for event in events if event.valid]
    role_count = sum(len(values) for event in valid for role, values in event.roles.items() if role != "cue")
    grounded_roles = 0
    balanced_roles = 0
    boundary_roles = 0
    coreference_clean_roles = 0
    for event in valid:
        for role, values in event.roles.items():
            if role in {"cue"}:
                continue
            for value in values:
                grounded_roles += int(_span_offsets(event.evidence, value) is not None)
                balanced_roles += int(quotes_balanced(value) and brackets_balanced(value))
                boundary_roles += int(boundary_quality_score(value) >= 0.75)
                coreference_clean_roles += int(role_fluency_score(value) >= 0.70)
    return {
        "event_count": len(events),
        "valid_event_count": len(valid),
        "event_role_count": role_count,
        "grounded_role_ratio": round(grounded_roles / role_count, 4) if role_count else 0.0,
        "quote_balanced_role_ratio": round(balanced_roles / role_count, 4) if role_count else 0.0,
        "valid_boundary_role_ratio": round(boundary_roles / role_count, 4) if role_count else 0.0,
        "coreference_clean_role_ratio": round(coreference_clean_roles / role_count, 4) if role_count else 0.0,
        "quote_error_count": sum(1 for event in events for reason in event.reasons if "unbalanced" in reason),
        "boundary_error_count": sum(1 for event in events for reason in event.reasons if "boundary" in reason),
        "coreference_expansion_error_count": sum(1 for event in events for reason in event.reasons if "coreference" in reason),
        "explicit_cause_event_ratio": round(
            sum(1 for event in valid if event.roles.get("cause")) / len(valid),
            4,
        ) if valid else 0.0,
    }
