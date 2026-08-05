"""Distractor source selection, validation, and ranking."""

from .runtime import CrossEncoder, HTTP_HEADERS, WIKIDATA_API, WIKIDATA_SPARQL, embedding_model, nlp, os, re, requests, time, torch, util, wn, select_torch_device
from .preprocess import normalize_space
from .graph_builder import canonical_phrase, compact_match_key, normalize_spacy_entity_label, node_quality_score, token_jaccard
from .qwen import call_qwen
from .question_generator import (
    answer_lexical_leakage,
    answer_type_satisfies_expected,
    expected_answer_type_from_question,
    infer_fine_answer_type,
    is_weak_answer_span,
)
from .text_utils import GENERIC_CONCEPTS, PHRASE_STRIP_CHARS, is_title_like_name

wikidata_cache = {}
wordnet_cache = {}
WIKIDATA_TIMEOUT_SECONDS = 8
WIKIDATA_SPARQL_TIMEOUT_SECONDS = 12
WIKIDATA_MAX_ATTEMPTS = 1
LOG_WIKIDATA_FALLBACK = False
WIKIDATA_SUPPORTED_TYPES = {
    "PERSON", "ORG", "LOCATION", "FACILITY", "BODY_OF_WATER", "AWARD",
    "WORK_OF_ART", "PUBLICATION", "NEWSPAPER", "MAGAZINE", "JOURNAL",
    "YEARBOOK", "ARCHITECTURAL_STYLE", "RELIGION", "CONCEPT",
}
PUBLICATION_HINTS = {
    "newspaper", "newspapers", "magazine", "magazines", "journal", "journals",
    "publication", "publications", "paper", "papers", "yearbook", "outlet", "outlets",
}
PUBLICATION_TYPES = {"PUBLICATION", "NEWSPAPER", "MAGAZINE", "JOURNAL", "YEARBOOK"}
GENERIC_PUBLICATION_DISTRACTORS = {
    "journalism", "school newspaper", "newspaper", "paper", "magazine", "publication",
    "journal", "yearbook", "outlet", "media outlet",
}
CONTEXT_DISTRACTOR_SOURCES = {"context_graph", "graph", "corpus_graph", "literal_graph"}
HARD_GENERIC_DISTRACTOR_TERMS = GENERIC_CONCEPTS | {
    "order", "result", "case", "example", "fact", "information", "data", "content",
    "topic", "subject", "object", "relation", "predicate", "edge", "node", "answer",
    "option", "choice", "mechanism", "function", "process", "system", "control",
    "matter", "stuff", "entity", "item", "thing itself", "same thing",
}
HARD_DISTRACTOR_SOURCE_PRIOR = {
    "context_graph": 0.22,
    "wordnet": 0.20,
    "wikidata": 0.20,
    "literal_graph": 0.20,
    "date_offset": 0.20,
    "corpus_graph": 0.18,
    "qwen_person": 0.18,
    "qwen_publication": 0.18,
    "qwen_emergency_person": 0.18,
    "qwen_emergency": 0.17,
    "qwen": 0.15,
    "graph": 0.14,
}
HARD_CONTEXT_STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "with", "by",
    "from", "as", "at", "within", "itself", "these", "those", "this", "that",
    "some", "many", "much", "which", "who", "what", "where", "when", "how",
}
CONCEPT_DEFINITION_HEADS = {
    "algorithm", "approach", "architecture", "cycle", "effect", "field",
    "framework", "law", "mechanism", "method", "model", "phenomenon",
    "principle", "process", "reaction", "system", "task", "technique",
    "theory",
}


def _env_flag(name, default=False):
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    return str(value).strip().casefold() not in {"0", "false", "no", "off", ""}


def qwen_distractor_generation_enabled():
    """Use Qwen only as a fallback when WordNet/Wikidata cannot fill options."""
    if _env_flag("TRAINMCQ_DISABLE_QWEN_DISTRACTORS", False):
        return False
    return _env_flag("TRAINMCQ_USE_QWEN_DISTRACTORS", True)


def normalize_answer_type_label(answer_type):
    """Chuẩn hóa nhãn kiểu trả lời về một bộ nhãn thống nhất."""
    key = normalize_space(answer_type).upper().replace("-", "_").replace(" ", "_")
    aliases = {
        "BODYOFWATER": "BODY_OF_WATER",
        "ORGANIZATION": "ORG",
        "PUBLICATION": "PUBLICATION",
        "NEWSPAPER": "NEWSPAPER",
        "MAGAZINE": "MAGAZINE",
        "JOURNAL": "JOURNAL",
        "YEARBOOK": "YEARBOOK",
        "WORK_OF_ART": "WORK_OF_ART",
        "BODY_WATER": "BODY_OF_WATER",
        "WATER_BODY": "BODY_OF_WATER",
        "WATERBODY": "BODY_OF_WATER",
        "DATE": "DATE_TIME",
        "TIME": "DATE_TIME",
        "DATETIME": "DATE_TIME",
        "DATE_TIME": "DATE_TIME",
        "CARDINAL": "NUMBER",
        "QUANTITY": "NUMBER",
        "PERCENT": "NUMBER",
        "MONEY": "NUMBER",
        "ORDINAL": "NUMBER",
        "FAC": "FACILITY",
        "GPE": "LOCATION",
        "LOC": "LOCATION",
        "NORP": "GROUP",
    }
    return aliases.get(key, key or "CONCEPT")


def effective_answer_type(question_data):
    """Suy ra kiểu trả lời hiệu dụng từ anchor, câu hỏi và evidence."""
    anchor = question_data.get("anchor", "")
    coarse = normalize_answer_type_label(normalize_spacy_entity_label(anchor, question_data.get("anchor_ner", "CONCEPT")))
    question = question_data.get("question", "")
    evidence = question_data.get("evidence", "")
    expected = question_data.get("expected_answer_type") or expected_answer_type_from_question(question)
    expected = normalize_answer_type_label(expected) if expected else None

    raw_fine = question_data.get("anchor_fine_type")
    if raw_fine:
        fine = normalize_answer_type_label(raw_fine)
    else:
        fine = normalize_answer_type_label(infer_fine_answer_type(anchor, coarse, question, evidence))

    water_text = f"{anchor} {question}".casefold()
    if re.search(r"\b(ocean|sea|river|lake|gulf|bay|strait|canal|channel|sound)\b", water_text):
        fine = "BODY_OF_WATER"

    if expected and answer_type_satisfies_expected(fine, expected):
        return expected

    if fine in {"PERSON", "ORG", "LOCATION", "FACILITY"} and evidence_defines_anchor_as_concept(anchor, evidence):
        return "CONCEPT"

    if not fine or fine in {"UNKNOWN", "NONE", "NAN"}:
        return coarse if coarse and coarse not in {"UNKNOWN", "NONE", "NAN"} else "CONCEPT"
    if fine == "CONCEPT" and coarse in {"LOCATION", "FACILITY", "GROUP", "DATE_TIME", "NUMBER", "BODY_OF_WATER", "ORG", "PERSON"}:
        return coarse
    return fine


def semantic_bucket(ner_type):
    """Gộp các nhãn NER tương đương vào một nhóm ngữ nghĩa chung."""
    ner_type = normalize_answer_type_label(ner_type)
    mapping = {
        "PERSON": "PERSON",
        "ORG": "ORG",
        "ORGANIZATION": "ORG",
        "GPE": "LOCATION",
        "LOC": "LOCATION",
        "FAC": "FACILITY",
        "ORG": "ORG",
        "NORP": "GROUP",
        "GROUP": "GROUP",
        "DATE": "DATE_TIME",
        "TIME": "DATE_TIME",
        "DATETIME": "DATE_TIME",
        "DATE_TIME": "DATE_TIME",
        "CARDINAL": "NUMBER",
        "QUANTITY": "NUMBER",
        "PERCENT": "NUMBER",
        "MONEY": "NUMBER",
        "ORDINAL": "NUMBER",
        "BODY_OF_WATER": "BODY_OF_WATER",
        "BODYOFWATER": "BODY_OF_WATER",
        "WATER_BODY": "BODY_OF_WATER",
        "WATERBODY": "BODY_OF_WATER",
        "AWARD": "AWARD",
        "RELIGION": "RELIGION",
        "ARCHITECTURAL_STYLE": "ARCHITECTURAL_STYLE",
        "FACILITY": "FACILITY",
        "LOCATION": "LOCATION",
        "DATE_TIME": "DATE_TIME",
        "DATETIME": "DATE_TIME",
        "NUMBER": "NUMBER",
        "PUBLICATION": "PUBLICATION",
        "NEWSPAPER": "NEWSPAPER",
        "MAGAZINE": "MAGAZINE",
        "JOURNAL": "JOURNAL",
        "YEARBOOK": "YEARBOOK",
        "WORK_OF_ART": "WORK_OF_ART",
    }
    return mapping.get(ner_type, "CONCEPT")


def requested_difficulty(question_data):
    return normalize_space(question_data.get("requested_difficulty", "")).upper()


def evidence_defines_anchor_as_concept(anchor, evidence):
    anchor = normalize_space(anchor)
    evidence = normalize_space(evidence)
    if not anchor or not evidence:
        return False
    heads = "|".join(re.escape(item) for item in sorted(CONCEPT_DEFINITION_HEADS, key=len, reverse=True))
    return bool(re.search(
        rf"\b{re.escape(anchor)}\b\s+(?:is|are|was|were|refers\s+to|means|denotes)\s+"
        rf"(?:described\s+as\s+)?(?:an?\s+|the\s+)?(?:[a-z][a-z-]*\s+){{0,4}}(?:{heads})\b",
        evidence,
        flags=re.IGNORECASE,
    ))


def broad_concept_anchor(anchor):
    key = normalize_space(anchor).casefold()
    if not key or key in GENERIC_CONCEPTS or key in HARD_GENERIC_DISTRACTOR_TERMS:
        return True
    if re.fullmatch(
        r"(?:the\s+|a\s+|an\s+)?(?:approach|area|concept|entity|field|framework|"
        r"idea|item|method|model|process|system|task|technique|thing|topic)",
        key,
    ):
        return True
    return False


def candidate_answer_type(candidate, question_data):
    candidate = normalize_space(candidate)
    candidate_doc = nlp(candidate)
    candidate_coarse = "CONCEPT"
    exact_entities = [
        ent
        for ent in candidate_doc.ents
        if normalize_space(ent.text).casefold() == candidate.casefold()
    ]
    if exact_entities:
        candidate_coarse = normalize_spacy_entity_label(candidate, exact_entities[0].label_, candidate)
    return normalize_answer_type_label(infer_fine_answer_type(
        candidate,
        candidate_coarse,
        question_data.get("question", ""),
        question_data.get("evidence", ""),
    ))


def hard_content_tokens(text):
    doc = nlp(normalize_space(text))
    tokens = []
    for token in doc:
        if token.is_stop or token.is_punct or token.is_space:
            continue
        value = normalize_space(token.lemma_ or token.text).casefold().strip(PHRASE_STRIP_CHARS)
        if len(value) <= 1 or value in HARD_CONTEXT_STOPWORDS:
            continue
        tokens.append(value)
    return tokens


def hard_content_token_set(text):
    return set(hard_content_tokens(text))


def hard_context_text(question_data):
    parts = [
        question_data.get("question", ""),
        question_data.get("evidence", ""),
        question_data.get("domain", ""),
        question_data.get("predicate", ""),
        question_data.get("subject", ""),
        question_data.get("object", ""),
    ]
    parts.extend(question_data.get("supporting_evidence_sentences", []) or [])
    for item in question_data.get("supporting_path", []) or []:
        if isinstance(item, (list, tuple)):
            parts.extend(str(value) for value in item)
        else:
            parts.append(str(item))
    parts.extend(question_data.get("focus_keyphrases", []) or [])
    return " ".join(normalize_space(part) for part in parts if normalize_space(part))


def lexical_context_overlap_score(candidate, question_data):
    candidate_tokens = hard_content_token_set(candidate)
    if not candidate_tokens:
        return 0.0
    context_tokens = hard_content_token_set(hard_context_text(question_data))
    if not context_tokens:
        return 0.0
    return len(candidate_tokens & context_tokens) / max(1, len(candidate_tokens))


def candidate_granularity_score(candidate, answer, answer_type):
    answer_type = normalize_answer_type_label(answer_type)
    if answer_type in {"DATE_TIME", "NUMBER"}:
        return 1.0
    candidate = normalize_space(candidate)
    answer = normalize_space(answer)
    if not candidate or not answer:
        return 0.0
    if is_title_like_name(candidate, normalize_space) and is_title_like_name(answer, normalize_space):
        return 1.0
    answer_count = max(1, len(hard_content_tokens(answer)))
    candidate_count = max(1, len(hard_content_tokens(candidate)))
    ratio = min(answer_count, candidate_count) / max(answer_count, candidate_count)
    if answer_count >= 2 and candidate_count == 1 and answer_type == "CONCEPT":
        ratio = min(ratio, 0.45)
    if answer_count >= 3 and candidate_count <= 1:
        ratio = min(ratio, 0.35)
    return max(0.0, min(1.0, ratio))


def candidate_specificity_score(candidate, answer_type):
    candidate = normalize_space(candidate)
    if not candidate:
        return 0.0
    key = candidate.casefold()
    if key in HARD_GENERIC_DISTRACTOR_TERMS:
        return 0.0
    answer_type = normalize_answer_type_label(answer_type)
    if answer_type in {"DATE_TIME", "NUMBER"}:
        return 1.0
    quality = node_quality_score(candidate, node_type="CONCEPT")
    content = hard_content_tokens(candidate)
    if not content:
        return 0.0
    if len(content) >= 2:
        quality = max(quality, 0.75)
    if is_title_like_name(candidate, normalize_space):
        quality = max(quality, 0.85)
    return max(0.0, min(1.0, float(quality)))


def hard_similarity_score(answer_sim, answer_type, source):
    answer_type = normalize_answer_type_label(answer_type)
    source = str(source or "")
    if answer_type in {"DATE_TIME", "NUMBER"} and source in {"date_offset", "literal_graph"}:
        return 1.0
    value = max(0.0, min(1.0, float(answer_sim or 0.0)))
    if value >= 0.94:
        return 0.15
    if value >= 0.75:
        return 0.45
    if value >= 0.35:
        return 0.85
    if value >= 0.18:
        return 0.65
    if value >= 0.08:
        return 0.35
    return 0.0


def evidence_distractor_allowed(candidate, question_data, record=None):
    """Allow hard near-miss options from the context graph, but keep generated candidates off evidence text."""
    if requested_difficulty(question_data) not in {"HARD", "MEDIUM"}:
        return False
    source = str((record or {}).get("source", ""))
    if source not in CONTEXT_DISTRACTOR_SOURCES:
        return False
    candidate = normalize_space(candidate)
    anchor = normalize_space(question_data.get("anchor", ""))
    if not candidate or token_overlap_ratio(candidate, anchor) >= 0.65:
        return False
    if candidate.casefold() in HARD_GENERIC_DISTRACTOR_TERMS:
        return False
    return distractor_type_compatible(candidate, question_data)


def graph_candidates(question_data, graph):
    """Lấy các nút trong đồ thị có cùng kiểu ngữ nghĩa với đáp án đúng."""
    target_type = effective_answer_type(question_data)
    out = []
    for _, data in graph.nodes(data=True):
        name = data["name"]
        if name.casefold() == question_data["anchor"].casefold():
            continue
        data_type = infer_fine_answer_type(name, data.get("type", "CONCEPT"), question_data.get("question", ""), question_data.get("evidence", ""))
        if data_type == target_type:
            out.append({"text": name, "source": "graph"})
    return out


def literal_graph_candidates(question_data, graph):
    """Use literal edge values, such as dates and frequencies, as same-type distractors."""
    target_type = effective_answer_type(question_data)
    if target_type not in {"DATE_TIME", "NUMBER"}:
        return []

    question_key = normalize_space(question_data.get("question", "")).casefold()
    frequency_question = bool(re.search(r"\bhow\s+often\b|\bhow\s+frequently\b", question_key))
    anchor_key = normalize_space(question_data.get("anchor", "")).casefold()
    evidence_key = normalize_space(question_data.get("evidence", "")).casefold()
    out = []
    seen = set()
    for edge in graph.graph.get("literal_edges", []):
        value = normalize_space(edge.get("object", ""))
        key = value.casefold()
        if not value or key == anchor_key or key in seen:
            continue
        literal_type = edge.get("literal_value_type", "")
        if frequency_question and literal_type != "FREQUENCY":
            continue
        object_type = edge.get("object_type", "DATE_TIME")
        data_type = infer_fine_answer_type(value, object_type, question_data.get("question", ""), question_data.get("evidence", ""))
        if data_type != target_type:
            continue
        evidence_values = edge.get("evidence", []) or []
        out.append({
            "text": value,
            "source": "literal_graph",
            "corpus_context_hit": any(normalize_space(ctx).casefold() != evidence_key for ctx in evidence_values),
        })
        seen.add(key)
    return out


def corpus_entity_candidates(question_data, graph, limit=30):
    """Use entities already present in the context graph as a lightweight corpus source."""
    target_type = semantic_bucket(effective_answer_type(question_data))
    if target_type not in {"PERSON", "ORG", "LOCATION", "FACILITY", "BODY_OF_WATER"}:
        return []

    anchor_key = normalize_space(question_data.get("anchor", "")).casefold()
    evidence_key = normalize_space(question_data.get("evidence", "")).casefold()
    rows = []
    for _, data in graph.nodes(data=True):
        name = normalize_space(data.get("name", ""))
        if not name or name.casefold() == anchor_key:
            continue
        node_type = semantic_bucket(normalize_spacy_entity_label(name, data.get("type", "CONCEPT")))
        if node_type != target_type:
            continue
        contexts = data.get("contexts", [])
        context_hit = any(normalize_space(ctx).casefold() != evidence_key for ctx in contexts)
        rows.append({
            "text": name,
            "source": "corpus_graph",
            "corpus_context_hit": context_hit,
        })
    return rows[:limit]


GRAPH_SAFE_DISTRACTOR_TYPES = {"DATE_TIME", "NUMBER"}


WORDNET_STRIP_CHARS = PHRASE_STRIP_CHARS
WORDNET_PRIMARY_TYPES = {"CONCEPT", "GROUP", "FACILITY", "RELIGION", "AWARD", "ARCHITECTURAL_STYLE", "BODY_OF_WATER"}
WORDNET_EXCLUDED_TYPES = {
    "PERSON", "DATE_TIME", "NUMBER", "ORG", "LOCATION", "WORK_OF_ART",
    "PUBLICATION", "NEWSPAPER", "MAGAZINE", "JOURNAL", "YEARBOOK",
}
WORDNET_RELATION_PRIORS = {
    "co_hyponym": 0.86,
    "co_hyponym_alt_parent": 0.78,
    "sibling_hyponym": 0.68,
    "hyponym": 0.56,
}
WORDNET_RELATION_LIMITS = {
    "co_hyponym": 80,
    "co_hyponym_alt_parent": 40,
    "sibling_hyponym": 40,
    "hyponym": 24,
}


def has_common_noun_head(text):
    doc = nlp(text)
    return any(token.pos_ == "NOUN" and not token.is_stop for token in doc)


def is_proper_noun_phrase(text):
    doc = nlp(text)
    content = [t for t in doc if not t.is_stop and not t.is_punct]
    return bool(content) and all(t.pos_ == "PROPN" for t in content)


def wordnet_supports_answer(question_data):
    """Kiểm tra anchor hiện tại có phù hợp để sinh distractor từ WordNet không."""
    answer_type = effective_answer_type(question_data)
    anchor = normalize_space(question_data.get("anchor", ""))
    if answer_type in WORDNET_EXCLUDED_TYPES:
        return False
    if (
        is_proper_noun_phrase(anchor)
        and not has_common_noun_head(anchor)
        and not evidence_defines_anchor_as_concept(anchor, question_data.get("evidence", ""))
    ):
        return False
    return answer_type in WORDNET_PRIMARY_TYPES or answer_type == "CONCEPT"


def wordnet_query_terms(anchor):
    """Tạo danh sách từ khóa truy vấn WordNet từ anchor."""
    anchor = normalize_space(anchor)
    doc = nlp(anchor)
    terms = []

    phrase_term = canonical_phrase(anchor).replace(" ", "_")
    raw_phrase = anchor.casefold().replace(" ", "_")
    for term in [raw_phrase, phrase_term]:
        term = normalize_space(term.replace("__", "_")).strip("_")
        if term and term not in terms:
            terms.append(term)

    for chunk in doc.noun_chunks:
        chunk_term = canonical_phrase(chunk.text).replace(" ", "_")
        if chunk_term and chunk_term not in terms:
            terms.append(chunk_term)

    noun_heads = [token.lemma_.lower() for token in doc if token.pos_ == "NOUN" and not token.is_stop]
    proper_common_heads = [token.lemma_.lower() for token in doc if token.pos_ in {"NOUN", "PROPN"} and not token.is_stop]
    for term in reversed(noun_heads or proper_common_heads):
        if term and term not in terms:
            terms.append(term)
    return terms


def wordnet_synsets_for_terms(terms):
    """Tìm tất cả synset WordNet ứng với các từ khóa đã cho."""
    out = []
    seen = set()
    for term in terms:
        for synset in wn.synsets(term, pos=wn.NOUN):
            if synset.name() not in seen:
                out.append(synset)
                seen.add(synset.name())
    return out


def rank_wordnet_synsets(synsets, question_data, top_k=3):
    """Xếp hạng synset WordNet theo mức độ phù hợp với ngữ cảnh câu hỏi."""
    if not synsets:
        return []
    context = f"Question: {question_data['question']} Evidence: {question_data['evidence']} Answer: {question_data['anchor']}"
    definitions = [
        f"{s.name()}: {s.definition()} Examples: {'; '.join(s.examples()[:2])} Lemmas: {', '.join(s.lemma_names()[:5])}"
        for s in synsets
    ]
    context_vector = embedding_model.encode(context, convert_to_tensor=True)
    definition_vectors = embedding_model.encode(definitions, convert_to_tensor=True)
    scores = util.cos_sim(context_vector, definition_vectors)[0]
    top_indices = scores.argsort(descending=True)[:min(top_k, len(synsets))]
    return [(synsets[int(idx)], float(scores[int(idx)])) for idx in top_indices]


def lemma_records_from_synset(synset, source="wordnet", relation="related", base_score=0.0, parent_synset=None):
    """Chuyển một synset WordNet thành các bản ghi distractor từ lemma của nó."""
    records = []
    relation_prior = WORDNET_RELATION_PRIORS.get(relation, 0.35)
    for lemma in synset.lemmas():
        value = normalize_space(lemma.name().replace("_", " "))
        if value:
            records.append({
                "text": value,
                "source": source,
                "wordnet_relation": relation,
                "wordnet_synset": synset.name(),
                "wordnet_lexname": synset.lexname(),
                "wordnet_definition": synset.definition(),
                "wordnet_parent_synset": parent_synset.name() if parent_synset is not None else "",
                "wordnet_relation_prior": round(float(relation_prior), 4),
                "wordnet_sense_score": round(float(base_score), 4),
            })
    return records


def _limited_synsets(items, relation):
    limit = WORDNET_RELATION_LIMITS.get(relation, 40)
    return list(items)[:limit]


def expand_wordnet_synset(synset, sense_score=0.0, max_depth=2):
    """Mở rộng một synset WordNet thành các ứng viên distractor từ các quan hệ ngữ nghĩa."""
    output = []

    for hypernym in synset.hypernyms():
        for sibling in hypernym.hyponyms():
            if sibling != synset:
                output.extend(lemma_records_from_synset(sibling, relation="co_hyponym", base_score=sense_score + 0.04))

    for child in synset.hyponyms():
        output.extend(lemma_records_from_synset(child, relation="hyponym", base_score=sense_score + 0.02))
        if max_depth >= 2:
            for grandchild in child.hyponyms():
                output.extend(lemma_records_from_synset(grandchild, relation="hyponym_depth2", base_score=sense_score))

    for hypernym in synset.hypernyms():
        for grandparent in hypernym.hypernyms():
            for cousin_parent in grandparent.hyponyms():
                if cousin_parent not in {synset, hypernym}:
                    output.extend(lemma_records_from_synset(cousin_parent, relation="cousin_parent", base_score=sense_score - 0.01))
                for cousin in cousin_parent.hyponyms()[:25]:
                    if cousin != synset:
                        output.extend(lemma_records_from_synset(cousin, relation="cousin", base_score=sense_score - 0.02))
    return output


def expand_strong_wordnet_synset(synset, sense_score=0.0, max_depth=1):
    """Expand near WordNet neighbors only: direct siblings first, no cousins."""
    output = []
    for parent_index, hypernym in enumerate(synset.hypernyms()):
        relation = "co_hyponym" if parent_index == 0 else "co_hyponym_alt_parent"
        siblings = [item for item in hypernym.hyponyms() if item != synset]
        siblings = sorted(
            siblings,
            key=lambda item: (
                item.lexname() != synset.lexname(),
                item.name().casefold(),
            ),
        )
        for sibling in _limited_synsets(siblings, relation):
            output.extend(lemma_records_from_synset(
                sibling,
                relation=relation,
                base_score=sense_score + WORDNET_RELATION_PRIORS.get(relation, 0.0),
                parent_synset=hypernym,
            ))
            if max_depth >= 2:
                for child in _limited_synsets(sibling.hyponyms(), "sibling_hyponym"):
                    output.extend(lemma_records_from_synset(
                        child,
                        relation="sibling_hyponym",
                        base_score=sense_score + WORDNET_RELATION_PRIORS["sibling_hyponym"],
                        parent_synset=sibling,
                    ))

    for child in _limited_synsets(synset.hyponyms(), "hyponym"):
        output.extend(lemma_records_from_synset(
            child,
            relation="hyponym",
            base_score=sense_score + WORDNET_RELATION_PRIORS["hyponym"],
            parent_synset=synset,
        ))
    return output


def wordnet_candidate_score(item, question_data, anchor, answer_type):
    relation_prior = max(0.0, min(1.0, float(item.get("wordnet_relation_prior", 0.35) or 0.35)))
    sense_score = max(0.0, min(1.0, float(item.get("wordnet_sense_score", 0.0) or 0.0)))
    candidate = normalize_space(item.get("text", ""))
    overlap = token_overlap_ratio(candidate, anchor)
    specificity = candidate_specificity_score(candidate, answer_type)
    granularity = candidate_granularity_score(candidate, anchor, answer_type)
    definition_tokens = hard_content_token_set(item.get("wordnet_definition", ""))
    context_tokens = hard_content_token_set(hard_context_text(question_data))
    definition_overlap = (
        len(definition_tokens & context_tokens) / max(1, len(definition_tokens))
        if definition_tokens else 0.0
    )
    same_lexname = (
        normalize_space(item.get("wordnet_lexname", ""))
        == normalize_space(item.get("wordnet_source_lexname", ""))
    )
    score = (
        0.42 * relation_prior
        + 0.18 * sense_score
        + 0.12 * definition_overlap
        + 0.12 * specificity
        + 0.10 * granularity
        + (0.06 if same_lexname else 0.0)
        - 0.18 * overlap
    )
    if candidate.casefold() in HARD_GENERIC_DISTRACTOR_TERMS:
        score -= 0.35
    if len(hard_content_tokens(candidate)) <= 1 and len(hard_content_tokens(anchor)) >= 3:
        score -= 0.08
    return max(0.0, min(1.0, score))


def wordnet_candidates(question_data, limit=40, top_k_synsets=3, max_depth=2):
    """Sinh các ứng viên distractor từ WordNet rồi lọc theo kiểu trả lời."""
    answer_type = effective_answer_type(question_data)
    anchor = normalize_space(question_data["anchor"])
    cache_key = (
        anchor.casefold(),
        answer_type,
        normalize_space(question_data.get("question", "")).casefold(),
        normalize_space(question_data.get("evidence", ""))[:200].casefold(),
        int(limit),
        int(top_k_synsets),
        int(max_depth),
    )
    if cache_key in wordnet_cache:
        return list(wordnet_cache[cache_key])

    if not wordnet_supports_answer(question_data):
        wordnet_cache[cache_key] = []
        return []

    query_terms = wordnet_query_terms(anchor)
    synsets = wordnet_synsets_for_terms(query_terms)
    if not synsets:
        wordnet_cache[cache_key] = []
        return []

    ranked_synsets = rank_wordnet_synsets(synsets, question_data, top_k=top_k_synsets)
    output = []
    for synset, sense_score in ranked_synsets:
        records = expand_strong_wordnet_synset(synset, sense_score=sense_score, max_depth=max_depth)
        for record in records:
            record["wordnet_source_synset"] = synset.name()
            record["wordnet_source_lexname"] = synset.lexname()
        output.extend(records)

    seen = set()
    cleaned = []
    anchor_key = anchor.casefold()
    for item in output:
        text = normalize_space(item.get("text", "")).strip(WORDNET_STRIP_CHARS)
        key = text.casefold()
        if not text or key == anchor_key or key in seen:
            continue
        
        if token_overlap_ratio(text, anchor) >= 0.75:
            continue
        item = dict(item)
        item["text"] = text
        item["wordnet_candidate_score"] = round(
            wordnet_candidate_score(item, question_data, anchor, answer_type),
            4,
        )
        cleaned.append(item)
        seen.add(key)

    cleaned = sorted(
        cleaned,
        key=lambda item: (
            float(item.get("wordnet_candidate_score", 0.0)),
            float(item.get("wordnet_relation_prior", 0.0)),
            float(item.get("wordnet_sense_score", 0.0)),
        ),
        reverse=True,
    )[:limit]
    wordnet_cache[cache_key] = list(cleaned)
    return cleaned


def resolve_wikidata_qid(anchor):
    """Tìm QID Wikidata gần nhất cho anchor bằng truy vấn search API."""
    response = requests.get(
        WIKIDATA_API,
        params={"action": "wbsearchentities", "search": anchor, "language": "en", "format": "json", "limit": 1},
        headers=HTTP_HEADERS,
        timeout=WIKIDATA_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    results = response.json().get("search", [])
    return results[0]["id"] if results else None


def wikidata_supports_question(question_data):
    """Avoid slow/noisy Wikidata calls for broad or locally contextual anchors."""
    answer_type = effective_answer_type(question_data)
    anchor = normalize_space(question_data.get("anchor", ""))
    if answer_type not in WIKIDATA_SUPPORTED_TYPES:
        return False
    if answer_type in {"PERSON", "ORG"} and is_publication_context(question_data):
        return False
    if answer_type == "CONCEPT":
        if broad_concept_anchor(anchor) or len(anchor.split()) > 6:
            return False
        return (
            evidence_defines_anchor_as_concept(anchor, question_data.get("evidence", ""))
            or is_title_like_name(anchor, normalize_space)
            or bool(re.fullmatch(r"[A-Za-z][A-Za-z-]{3,}", anchor))
        )
    return True


def is_publication_context(question_data):
    context = f"{question_data.get('question', '')} {question_data.get('evidence', '')}".casefold()
    return any(hint in context for hint in PUBLICATION_HINTS)


def wikidata_candidates(question_data, limit=30):
    """Sinh distractor từ Wikidata dựa trên cùng loại thực thể hoặc lớp đối tượng."""
    anchor = question_data["anchor"]
    answer_type = effective_answer_type(question_data)

    if not wikidata_supports_question(question_data):
        return []

    cache_key = (anchor.casefold(), answer_type)
    if cache_key in wikidata_cache:
        return wikidata_cache[cache_key]

    try:
        qid = resolve_wikidata_qid(anchor)
        if not qid:
            return []
        if answer_type == "PERSON":
            relation = f"""
              wd:{qid} wdt:P106 ?occupation .
              OPTIONAL {{ wd:{qid} wdt:P101 ?field . }}
              ?item wdt:P31 wd:Q5 ; wdt:P106 ?occupation .
              FILTER(!BOUND(?field) || EXISTS {{ ?item wdt:P101 ?field . }})
            """
        else:
            relation = f"wd:{qid} wdt:P31 ?type . ?item wdt:P31 ?type ."

        query = f"""
        SELECT DISTINCT ?item ?itemLabel ?sitelinks WHERE {{
          {relation}
          FILTER(?item != wd:{qid})
          ?item wikibase:sitelinks ?sitelinks .
          FILTER(?sitelinks >= 5)
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
        }} ORDER BY DESC(?sitelinks) LIMIT {min(int(limit), 20)}
        """
        response = None
        last_error = None
        for attempt in range(WIKIDATA_MAX_ATTEMPTS):
            try:
                response = requests.get(
                    WIKIDATA_SPARQL,
                    params={"query": query, "format": "json"},
                    headers=HTTP_HEADERS,
                    timeout=WIKIDATA_SPARQL_TIMEOUT_SECONDS,
                )
                response.raise_for_status()
                break
            except requests.RequestException as error:
                last_error = error
                if attempt + 1 < WIKIDATA_MAX_ATTEMPTS:
                    time.sleep(2)
        if response is None or not response.ok:
            raise last_error or RuntimeError("Wikidata request failed")
        output = []
        for row in response.json()["results"]["bindings"]:
            if "itemLabel" not in row:
                continue
            label = normalize_space(row["itemLabel"]["value"])
            if not label or re.fullmatch(r"Q\d+", label, flags=re.IGNORECASE):
                continue
            output.append({"text": label, "source": "wikidata"})
        output = list({item["text"].casefold(): item for item in output}.values())
        wikidata_cache[cache_key] = output
        return output
    except Exception as error:
        wikidata_cache[cache_key] = []
        if LOG_WIKIDATA_FALLBACK:
            print(f"Wikidata unavailable for {anchor}; continuing with other structured distractor sources: {error}")
        return []

DISTRACTOR_SYSTEM_PROMPT = """
Generate plausible but incorrect answer candidates for the supplied MCQ question.
Rules:
- Every candidate must have the same fine-grained semantic type as the correct answer.
- Match the same granularity level as the correct answer: a specific organization needs other specific organizations; a broad concept needs broad sibling concepts; a date needs dates/periods of the same format; an acronym needs acronyms or comparable named entities.
- Do not repeat, paraphrase, or partially copy the correct answer.
- Do not use any phrase that appears in the evidence.
- Avoid generic words such as thing, way, area, group, people, years.
- Prefer candidates from the same domain and same abstraction level as the correct answer.
- If requested_difficulty is HARD, make all candidates near-miss sibling answers: same answer type, same granularity, and plausible under the question wording, but not entailed by the evidence.
- Bad: correct answer 'ESA' -> distractor 'space' or 'organization'. Good: 'NASA', 'JAXA', 'Roscosmos'.
- Bad: correct answer 'supernatural intervention' -> distractor 'commitment'. Good: 'miracle', 'magic', 'divine action'.
- For PERSON: return real person names only.
- For PERSON: prefer complete names with at least two tokens; do not return roles, groups, or organizations.
- For newspapers, magazines, journals, or publications: return plausible publication/outlet names only.
- For LOCATION: return real place names only.
- For BODY_OF_WATER: return oceans, seas, rivers, lakes, gulfs, or bays only.
- For FACILITY: return buildings/facilities of the same kind only.
- For AWARD: return real awards/prizes/medals only.
- For DATE_TIME: return realistic dates, years, or periods only.
Return JSON only: {"distractors": ["...", "...", "..."]}.
"""


def qwen_distractor_candidates(question_data, count=8):
    """Nhờ Qwen tạo thêm distractor khi nguồn cấu trúc không đủ."""
    if not qwen_distractor_generation_enabled():
        return []
    payload = {
        "question": question_data["question"],
        "correct_answer": question_data["anchor"],
        "answer_type": effective_answer_type(question_data),
        "domain": question_data.get("domain", ""),
        "evidence": question_data["evidence"],
        "supporting_evidence": question_data.get("supporting_evidence_sentences", []) or [],
        "requested_difficulty": requested_difficulty(question_data) or "EASY",
        "number_of_candidates": count,
    }
    try:
        result = call_qwen(DISTRACTOR_SYSTEM_PROMPT, payload, generation_profile="distractor_generation")
    except Exception as error:
        print(f"Qwen distractor fallback unavailable: {type(error).__name__}: {error}")
        return []
    return [{"text": value, "source": "qwen"} for value in result.get("distractors", [])]


def candidates_with_source(records, source):
    out = []
    for record in records:
        item = dict(record)
        item["source"] = source
        out.append(item)
    return out


EMERGENCY_DISTRACTOR_SYSTEM_PROMPT = """
The previous distractors failed validation. Generate stronger replacement
distractors for this exact multiple-choice question.

Rules:
- Do NOT repeat the correct answer or any failed/previous candidate.
- Keep the same semantic answer type and granularity as the correct answer.
- Make each distractor difficult and plausible for a student who partly understands the context.
- Each distractor must still be clearly wrong according to the evidence.
- Do NOT copy phrases from the evidence, especially phrases that could be interpreted as correct.
- For PERSON, return full real-looking person names only.
- For PERSON or artist/creator questions, return plausible full person or artist names, not roles, places, groups, or organizations.
- For ORG/LOCATION, return specific named entities of the same kind.
- For CONCEPT, return sibling concepts at the same abstraction level, not generic words.
- Avoid vague alternatives such as "thing", "idea", "group", "people", "place", or "other".
- Return JSON only: {"distractors": ["...", "...", "..."]}.
"""


def emergency_qwen_distractor_candidates(question_data, previous_candidates=None, count=5):
    """Gọi Qwen lần hai với ràng buộc mạnh hơn sau khi bộ trước bị loại."""
    if not qwen_distractor_generation_enabled():
        return []
    previous_candidates = previous_candidates or []
    payload = {
        "question": question_data["question"],
        "correct_answer": question_data["anchor"],
        "answer_type": effective_answer_type(question_data),
        "domain": question_data.get("domain", ""),
        "evidence": question_data["evidence"],
        "supporting_evidence": question_data.get("supporting_evidence_sentences", []) or [],
        "requested_difficulty": requested_difficulty(question_data) or "EASY",
        "failed_or_previous_candidates": [item.get("text", str(item)) if isinstance(item, dict) else str(item) for item in previous_candidates],
        "number_of_candidates": count,
        "instruction": (
            "Generate new hard-but-wrong distractors with the same answer type, "
            "same granularity, and no overlap with the failed candidates."
        ),
    }
    try:
        result = call_qwen(EMERGENCY_DISTRACTOR_SYSTEM_PROMPT, payload, generation_profile="distractor_generation")
    except Exception as error:
        print(f"Qwen emergency distractor fallback unavailable: {type(error).__name__}: {error}")
        return []
    source = "qwen_emergency_person" if effective_answer_type(question_data) == "PERSON" else "qwen_emergency"
    return [{"text": value, "source": source} for value in result.get("distractors", [])]


NUMBER_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
    "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety", "hundred", "thousand",
    "million", "billion",
}
DATE_WORDS = {
    "year", "years", "century", "centuries", "decade", "decades", "month", "months", "day", "days",
    "recent", "today", "yesterday", "tomorrow", "bc", "ad", "bce", "ce",
    "january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december",
}

def is_cardinal_like(text):
    """Kiểm tra xem chuỗi có giống một giá trị số/cardinal hay không."""
    key = normalize_space(text).casefold().replace("-", " ")
    if re.fullmatch(r"[+-]?\d+(?:[,.]\d+)?", key):
        return True
    words = key.split()
    return bool(words) and all(word in NUMBER_WORDS for word in words)


def is_date_like(text):
    """Kiểm tra xem chuỗi có giống một mốc thời gian hay không."""
    key = normalize_space(text).casefold()
    if re.fullmatch(r"\d{5}", key) and 30000 <= int(key) <= 50000:
        return False
    if re.search(r"\b\d{3,4}s?\b", key):
        return True
    if re.search(r"\b\d{1,2}(st|nd|rd|th)[- ]century\b", key):
        return True
    words = set(key.replace("-", " ").split())
    return bool(words & DATE_WORDS)


def token_overlap_ratio(a, b):
    """Tính tỷ lệ giao nhau của tập token giữa hai chuỗi."""
    a_tokens = set(canonical_phrase(a).split())
    b_tokens = set(canonical_phrase(b).split())
    if not a_tokens or not b_tokens:
        return 0.0
    return len(a_tokens & b_tokens) / len(a_tokens | b_tokens)


def is_recoverable_weak_candidate(candidate, answer_type):
    """Allow useful noun phrases that the answer-span filter marks weak too aggressively."""
    doc = nlp(normalize_space(candidate))
    content = [token for token in doc if not token.is_stop and not token.is_punct and not token.is_space]
    if not content:
        return False
    if len(content) > 6:
        return False
    if any(token.pos_ in {"PRON", "AUX"} for token in content):
        return False
    has_nominal = any(token.pos_ in {"NOUN", "PROPN", "ADJ"} for token in content)
    if answer_type in {"CONCEPT", "GROUP", "ORG", "FACILITY"}:
        return has_nominal and (len(content) >= 2 or is_title_like_name(candidate, normalize_space))
    return False


def ordinal_suffix(number):
    """Tạo hậu tố thứ tự chuẩn cho một số nguyên."""
    if 10 <= number % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    return f"{number}{suffix}"


def century_label(number):
    """Biến số thế kỷ thành nhãn dạng '19th century'."""
    return f"{ordinal_suffix(number)} century"


def date_offset_candidates(question_data, limit=8):
    """Sinh các ứng viên distractor bằng cách dịch chuyển mốc thời gian của anchor."""
    if effective_answer_type(question_data) != "DATE_TIME":
        return []

    anchor = normalize_space(question_data.get("anchor", ""))
    anchor_key = anchor.casefold()
    values = []

    century_match = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)[- ]century\b", anchor_key)
    if century_match:
        century = int(century_match.group(1))
        for offset in [-2, -1, 1, 2]:
            candidate_century = century + offset
            if 1 <= candidate_century <= 21:
                values.append(century_label(candidate_century))

    decade_match = re.search(r"\b(\d{3,4})s\b", anchor_key)
    if decade_match:
        decade = int(decade_match.group(1))
        for offset in [-20, -10, 10, 20]:
            candidate_decade = decade + offset
            if 0 <= candidate_decade <= 2100:
                values.append(f"{candidate_decade}s")

    year_match = re.search(r"\b(\d{3,4})\b", anchor_key)
    if year_match:
        year = int(year_match.group(1))
        for offset in [-50, -25, -10, -5, 5, 10, 25, 50]:
            candidate_year = year + offset
            if 1 <= candidate_year <= 2100:
                values.append(str(candidate_year))

    records = []
    seen = set()
    for value in values:
        key = value.casefold()
        if key == anchor_key or key in seen:
            continue
        seen.add(key)
        records.append({"text": value, "source": "date_offset"})
    return records[:limit]


def is_pure_proper_noun_candidate(text):
    """Kiểm tra chuỗi có chỉ gồm danh từ riêng hay không."""
    doc = nlp(text)
    content = [t for t in doc if not t.is_stop and not t.is_punct]
    if not content:
        return False
    return all(t.pos_ == "PROPN" for t in content)


PERSON_NAME_BLOCKLIST = {
    "university", "college", "school", "newspaper", "magazine", "journal", "paper",
    "station", "team", "company", "committee", "students", "faculty",
}


def looks_like_person_name(text):
    doc = nlp(normalize_space(text))
    content = [t for t in doc if not t.is_stop and not t.is_punct and not t.is_space]
    if not (2 <= len(content) <= 5):
        return False
    if any(t.lemma_.casefold() in PERSON_NAME_BLOCKLIST for t in content):
        return False
    if any(t.pos_ in {"VERB", "AUX", "NUM"} for t in content):
        return False
    if any(ent.label_ in {"ORG", "GPE", "LOC", "FAC"} for ent in doc.ents):
        return False
    title_like = all(token.text[:1].isupper() for token in content if token.is_alpha)
    proper_like = sum(1 for token in content if token.pos_ == "PROPN") >= max(1, len(content) - 1)
    return title_like or proper_like


STRICT_DISTRACTOR_TYPES = {
    "DATE_TIME", "NUMBER", "PERSON", "LOCATION", "FACILITY", "BODY_OF_WATER",
    "AWARD", "ARCHITECTURAL_STYLE", "RELIGION", "ORG", "WORK_OF_ART",
}


def distractor_type_compatible(candidate, question_data):
    target_type = normalize_answer_type_label(effective_answer_type(question_data))
    candidate_type = candidate_answer_type(candidate, question_data)
    if target_type in PUBLICATION_TYPES:
        return candidate_type in PUBLICATION_TYPES
    if target_type in STRICT_DISTRACTOR_TYPES:
        return semantic_bucket(candidate_type) == semantic_bucket(target_type)
    if target_type in {"ORG", "GROUP"}:
        if candidate_type in {"PERSON", "DATE_TIME", "NUMBER"}:
            return False
        return semantic_bucket(candidate_type) in {semantic_bucket(target_type), "ORG", "GROUP"}
    return True


def context_graph_candidates(question_data, graph, limit=40):
    """Use sibling entities/topics from the same context as near-miss distractors."""
    target_type = normalize_answer_type_label(effective_answer_type(question_data))
    target_bucket = semantic_bucket(target_type)
    anchor_key = normalize_space(question_data.get("anchor", "")).casefold()
    evidence_key = normalize_space(question_data.get("evidence", "")).casefold()
    rows = []
    seen = set()
    for _, data in graph.nodes(data=True):
        if str(data.get("node_kind", "")).casefold() == "relation":
            continue
        if str(data.get("schema_role", "")).casefold() in {"levi_relation", "relation"}:
            continue
        name = normalize_space(data.get("name", ""))
        key = name.casefold()
        if not name or key == anchor_key or key in seen:
            continue
        node_type = normalize_answer_type_label(infer_fine_answer_type(
            name,
            data.get("type", "CONCEPT"),
            question_data.get("question", ""),
            question_data.get("evidence", ""),
        ))
        if target_type in PUBLICATION_TYPES:
            if node_type not in PUBLICATION_TYPES:
                continue
        elif target_type in STRICT_DISTRACTOR_TYPES:
            if semantic_bucket(node_type) != target_bucket:
                continue
        elif target_bucket != "CONCEPT" and semantic_bucket(node_type) != target_bucket:
            continue
        elif target_bucket == "CONCEPT" and node_type in {"PERSON", "DATE_TIME", "NUMBER"}:
            continue

        contexts = [normalize_space(ctx) for ctx in data.get("contexts", []) or [] if normalize_space(ctx)]
        context_hit = any(ctx.casefold() != evidence_key for ctx in contexts)
        same_evidence_hit = any(ctx.casefold() == evidence_key for ctx in contexts)
        rows.append({
            "text": name,
            "source": "context_graph",
            "candidate_answer_type": node_type,
            "corpus_context_hit": context_hit,
            "same_evidence_hit": same_evidence_hit,
            "node_graph_level": data.get("graph_level", ""),
            "node_kind": data.get("node_kind", ""),
            "node_score": data.get("final_score", data.get("score", 0.0)),
        })
        seen.add(key)
        if len(rows) >= limit:
            break
    return rows


CANDIDATE_STRIP_CHARS = PHRASE_STRIP_CHARS

def valid_candidate(candidate, question_data, record=None):
    """Kiểm tra xem một ứng viên distractor có hợp lệ hay không."""
    candidate = normalize_space(candidate).strip(CANDIDATE_STRIP_CHARS)
    anchor = question_data["anchor"]
    key = candidate.casefold()
    alias_values = [anchor] + list(question_data.get("anchor_aliases", []) or [])
    aliases = {normalize_space(value).casefold() for value in alias_values if normalize_space(value)}
    canonical_aliases = {canonical_phrase(value) for value in alias_values if normalize_space(value)}
    compact_aliases = {compact_match_key(value) for value in alias_values if normalize_space(value)}
    evidence = question_data["evidence"]
    anchor_ner = normalize_answer_type_label(question_data.get("anchor_ner", ""))
    effective_type = effective_answer_type(question_data)
    candidate_key = canonical_phrase(candidate)
    candidate_compact = compact_match_key(candidate)

    if not candidate or re.fullmatch(r"Q\d+", candidate, flags=re.IGNORECASE):
        return False
    if key in aliases or candidate_key in canonical_aliases or candidate_compact in compact_aliases:
        return False
    for alias_key in canonical_aliases:
        if not alias_key:
            continue
        candidate_tokens = set(candidate_key.split())
        alias_tokens = set(alias_key.split())
        if candidate_tokens and alias_tokens and (candidate_tokens <= alias_tokens or alias_tokens <= candidate_tokens):
            if len(candidate_tokens & alias_tokens) >= min(2, len(candidate_tokens), len(alias_tokens)):
                return False
        if token_jaccard(candidate_key, alias_key) >= 0.88:
            return False
    if key in GENERIC_CONCEPTS:
        return False
    if effective_type in PUBLICATION_TYPES and key in GENERIC_PUBLICATION_DISTRACTORS:
        return False
    if not distractor_type_compatible(candidate, question_data):
        return False
    if effective_type == "PERSON" and not looks_like_person_name(candidate):
        inferred_person_type = normalize_answer_type_label(infer_fine_answer_type(
            candidate,
            "PERSON",
            question_data.get("question", ""),
            question_data.get("evidence", ""),
        ))
        if inferred_person_type != "PERSON" or not is_title_like_name(candidate, normalize_space):
            return False
    
    hard_named_anchor = anchor_ner in {"PERSON", "ORG", "LOCATION"} or effective_type in {"PERSON", "ORG", "LOCATION"}
    if hard_named_anchor and is_pure_proper_noun_candidate(anchor) and not is_title_like_name(candidate, normalize_space):
        return False
    weak_candidate = is_weak_answer_span(candidate, "CONCEPT")
    if weak_candidate and not is_recoverable_weak_candidate(candidate, effective_type):
        return False
    overlap = token_overlap_ratio(candidate, anchor)
    anchor_key = canonical_phrase(anchor)
    if overlap >= 0.82:
        return False
    if overlap >= 0.68 and len(anchor.split()) > 2 and (anchor_key in candidate_key or candidate_key in anchor_key):
        return False
    if candidate.casefold() in evidence.casefold() and not evidence_distractor_allowed(candidate, question_data, record):
        return False
    if len(candidate.split()) > 8:
        return False
    return True


def candidate_fluency_prior(text, question_data):
    """Ước lượng độ trôi chảy/độ tự nhiên của ứng viên distractor."""
    text = normalize_space(text)
    if not text:
        return -0.08
    doc = nlp(text)
    content = [t for t in doc if not t.is_space and not t.is_punct]
    if not content:
        return -0.08
    penalty = 0.0
    if len(text.split()) > 6:
        penalty += 0.03
    if any(t.pos_ in {"VERB", "AUX"} for t in content) and effective_answer_type(question_data) not in {"CONCEPT"}:
        penalty += 0.04
    if text[:1].islower() and effective_answer_type(question_data) in {"PERSON", "ORG", "LOCATION", "FACILITY", "BODY_OF_WATER"}:
        penalty += 0.03
    bonus = 0.02 if is_title_like_name(text, normalize_space) else 0.0
    return bonus - penalty

CROSS_ENCODER_MODEL_ID = "cross-encoder/ms-marco-MiniLM-L6-v2"
distractor_cross_encoder = None
cross_encoder_error = None


def load_distractor_cross_encoder():
    """Lazy-load a small CrossEncoder for final distractor reranking."""
    global distractor_cross_encoder, cross_encoder_error
    if distractor_cross_encoder is not None or cross_encoder_error is not None:
        return distractor_cross_encoder
    if CrossEncoder is None:
        cross_encoder_error = "sentence_transformers_cross_encoder_unavailable"
        return None
    try:
        device = select_torch_device(torch, os.environ.get("TRAINMCQ_CROSS_ENCODER_DEVICE"), prefer_cuda=True)
        distractor_cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL_ID, device=device)
    except Exception as error:
        distractor_cross_encoder = None
        cross_encoder_error = str(error)
        print(f"Kh?ng t?i ???c CrossEncoder reranker, fallback MiniLM cosine: {error}")
    return distractor_cross_encoder


def cross_encoder_rerank_scores(question_data, candidate_values):
    """Chấm điểm lại các ứng viên bằng CrossEncoder nếu có thể."""
    model = load_distractor_cross_encoder()
    if model is None or not candidate_values:
        return [0.5] * len(candidate_values)
    query = (
        f"Question: {question_data['question']} "
        f"Correct answer: {question_data['anchor']} "
        f"Answer type: {effective_answer_type(question_data)}"
    )
    pairs = [(query, f"Candidate distractor: {value}") for value in candidate_values]
    try:
        raw_scores = model.predict(pairs)
        tensor_scores = torch.tensor(raw_scores, dtype=torch.float32)
        if tensor_scores.numel() <= 1:
            return [0.5] * len(candidate_values)
        min_score = float(torch.min(tensor_scores).item())
        max_score = float(torch.max(tensor_scores).item())
        if max_score - min_score < 1e-6:
            return [0.5] * len(candidate_values)
        normalized = (tensor_scores - min_score) / (max_score - min_score)
        return (0.15 + 0.80 * normalized).tolist()
    except Exception as error:
        print(f"CrossEncoder rerank l?i, fallback ?i?m trung l?p: {error}")
        return [0.5] * len(candidate_values)


def hard_distractor_profile(question_data, record):
    """Score whether a candidate is a hard but still wrong distractor."""
    candidate = normalize_space(record.get("text", ""))
    answer = normalize_space(question_data.get("anchor", ""))
    answer_type = normalize_answer_type_label(effective_answer_type(question_data))
    source = str(record.get("source", ""))
    candidate_type = normalize_answer_type_label(record.get("candidate_answer_type") or candidate_answer_type(candidate, question_data))
    answer_overlap = token_overlap_ratio(candidate, answer)
    type_match = distractor_type_compatible(candidate, question_data)
    granularity = candidate_granularity_score(candidate, answer, answer_type)
    specificity = candidate_specificity_score(candidate, answer_type)
    context_overlap = lexical_context_overlap_score(candidate, question_data)
    answer_sim = float(record.get("answer_similarity", 0.0) or 0.0)
    question_fit = max(0.0, min(1.0, float(record.get("question_fit_similarity", 0.0) or 0.0)))
    evidence_fit = max(0.0, min(1.0, float(record.get("evidence_similarity", 0.0) or 0.0)))
    source_prior = HARD_DISTRACTOR_SOURCE_PRIOR.get(source, 0.12)
    if record.get("corpus_context_hit"):
        source_prior += 0.04
    if record.get("same_evidence_hit") and requested_difficulty(question_data) == "HARD":
        source_prior += 0.03
    if source == "context_graph":
        node_score = max(0.0, min(1.0, float(record.get("node_score", 0.0) or 0.0)))
        source_prior += 0.04 * node_score

    generic = candidate.casefold() in HARD_GENERIC_DISTRACTOR_TERMS
    if answer_type == "CONCEPT" and len(hard_content_tokens(answer)) >= 2 and len(hard_content_tokens(candidate)) <= 1:
        granularity = min(granularity, 0.42)

    score = (
        (0.18 if type_match else -0.45)
        + source_prior
        + 0.17 * hard_similarity_score(answer_sim, answer_type, source)
        + 0.12 * question_fit
        + 0.07 * evidence_fit
        + 0.11 * context_overlap
        + 0.17 * granularity
        + 0.10 * specificity
        - 0.18 * min(1.0, answer_overlap)
    )
    if generic:
        score -= 0.30
    if answer_overlap >= 0.65:
        score -= 0.22

    threshold = 0.62
    if answer_type in {"DATE_TIME", "NUMBER", "PERSON", "ORG", "LOCATION", "FACILITY"}:
        threshold = 0.58
    if source in {"date_offset", "literal_graph", "wikidata"}:
        threshold -= 0.04

    rejection = ""
    if not type_match:
        rejection = "distractor_type_mismatch"
    elif generic:
        rejection = "generic_hard_distractor"
    elif answer_overlap >= 0.65:
        rejection = "distractor_too_close_to_answer"
    elif granularity < 0.50 and answer_type not in {"DATE_TIME", "NUMBER"}:
        rejection = "distractor_granularity_too_easy"
    elif score < threshold:
        rejection = "distractor_not_plausible_enough"

    hardness_value = max(0.0, min(1.0, score))
    if rejection:
        hardness_value = min(hardness_value, max(0.0, threshold - 0.01))

    return {
        "candidate_answer_type": candidate_type,
        "distractor_hardness": round(float(hardness_value), 4),
        "hard_distractor": rejection == "",
        "hard_rejection_reason": rejection,
        "hard_granularity": round(float(granularity), 4),
        "hard_context_overlap": round(float(context_overlap), 4),
        "hard_specificity": round(float(specificity), 4),
        "hard_threshold": round(float(threshold), 4),
    }


def hard_distractor_rejection_reason(question_data, record):
    profile = hard_distractor_profile(question_data, record)
    return profile.get("hard_rejection_reason", "")


def select_ranked_distractors(question_data, ranked, count):
    difficulty = requested_difficulty(question_data)
    if difficulty == "HARD":
        hard = [item for item in ranked if item.get("hard_distractor")]
        return hard[:count]
    if difficulty == "MEDIUM":
        preferred = sorted(
            ranked,
            key=lambda item: (
                bool(item.get("hard_distractor")),
                float(item.get("distractor_hardness", 0.0)),
                float(item.get("score", 0.0)),
            ),
            reverse=True,
        )
        return preferred[:count]
    return ranked[:count]


def rank_candidates(question_data, records):
    """Lọc trùng, chấm điểm và xếp hạng toàn bộ ứng viên distractor."""
    unique = {}
    for record in records:
        text = normalize_space(record["text"])
        if valid_candidate(text, question_data, record):
            normalized_record = dict(record)
            normalized_record["text"] = text
            unique.setdefault(text.casefold(), normalized_record)
    records = list(unique.values())
    if not records:
        return []

    q = question_data["question"]
    a = question_data["anchor"]
    evidence = question_data["evidence"]
    cand_values = [r["text"] for r in records]

    anchor_vec = embedding_model.encode([a], convert_to_tensor=True)
    cand_vecs = embedding_model.encode(cand_values, convert_to_tensor=True)
    answer_sims = util.cos_sim(anchor_vec, cand_vecs)[0].tolist()

    question_ref = embedding_model.encode([f"Question: {q} Correct answer: {a}"], convert_to_tensor=True)
    question_cands = embedding_model.encode([f"Question: {q} Candidate answer: {value}" for value in cand_values], convert_to_tensor=True)
    question_sims = util.cos_sim(question_ref, question_cands)[0].tolist()

    ev_ref = embedding_model.encode([evidence], convert_to_tensor=True)
    ev_sims = util.cos_sim(ev_ref, cand_vecs)[0].tolist()
    cross_scores = cross_encoder_rerank_scores(question_data, cand_values)

    ranked = []
    target_type = effective_answer_type(question_data)
    for record, answer_sim, question_sim, ev_sim, cross_score in zip(records, answer_sims, question_sims, ev_sims, cross_scores):
        overlap_penalty = min(0.70, token_overlap_ratio(record["text"], a))
        fluency_prior = candidate_fluency_prior(record["text"], question_data)
        source_bonus = {
            "wordnet": 0.13,
            "qwen": 0.015,
            "qwen_person": 0.045,
            "qwen_publication": 0.045,
            "qwen_emergency": 0.015,
            "qwen_emergency_person": 0.045,
            "wikidata": 0.11,
            "context_graph": 0.035,
            "corpus_graph": 0.035,
            "literal_graph": 0.045,
            "date_offset": 0.05,
            "graph": -0.02,
        }.get(record["source"], 0.0)

        min_answer_sim = 0.35
        if target_type in {"DATE_TIME", "NUMBER"}:
            min_answer_sim = 0.25
        if target_type == "PERSON":
            min_answer_sim = 0.18
        if target_type in {"ORG", "LOCATION"}:
            min_answer_sim = 0.22
        if record.get("source") == "wordnet":
            min_answer_sim = 0.12
        if record.get("source") == "context_graph":
            min_answer_sim = 0.08
        if (target_type in {"ORG", "CONCEPT"} or target_type in PUBLICATION_TYPES) and record.get("source") == "qwen_publication":
            min_answer_sim = 0.18
        if answer_sim < min_answer_sim and record.get("source") not in {"date_offset", "wikidata", "literal_graph", "context_graph", "qwen_emergency", "qwen_emergency_person"}:
            continue
        if answer_sim > 0.985 or question_sim > 0.985:
            continue
        score = (
            0.45 * float(cross_score)
            + 0.35 * float(answer_sim)
            + 0.12 * float(question_sim)
            + 0.10 * float(record.get("wordnet_candidate_score", 0.0) or 0.0)
            - 0.05 * float(ev_sim)
            - 0.08 * overlap_penalty
            + fluency_prior
            + source_bonus
        )
        ranked_item = {
            **record,
            "answer_similarity": round(float(answer_sim), 4),
            "question_fit_similarity": round(float(question_sim), 4),
            "cross_encoder_score": round(float(cross_score), 4),
            "evidence_similarity": round(float(ev_sim), 4),
            "overlap_penalty": round(float(overlap_penalty), 4),
            "fluency_prior": round(float(fluency_prior), 4),
            "score": round(score, 4),
        }
        ranked_item.update(hard_distractor_profile(question_data, ranked_item))
        difficulty = requested_difficulty(question_data)
        if difficulty == "HARD":
            final_score = 0.62 * float(ranked_item.get("distractor_hardness", 0.0)) + 0.38 * float(ranked_item["score"])
        elif difficulty == "MEDIUM":
            final_score = 0.35 * float(ranked_item.get("distractor_hardness", 0.0)) + 0.65 * float(ranked_item["score"])
        else:
            final_score = float(ranked_item["score"])
        ranked_item["final_score"] = round(float(final_score), 4)
        ranked.append(ranked_item)

    ranked = sorted(ranked, key=lambda x: x.get("final_score", x["score"]), reverse=True)

    source_count = {}
    diversified = []
    for item in ranked:
        src = item["source"]
        source_limit = {"wordnet": 3, "date_offset": 3, "wikidata": 3, "context_graph": 3, "corpus_graph": 3, "literal_graph": 3, "graph": 3, "qwen": 3, "qwen_person": 3, "qwen_publication": 3, "qwen_emergency": 3, "qwen_emergency_person": 3}.get(src, 2)
        if source_count.get(src, 0) >= source_limit:
            continue
        diversified.append(item)
        source_count[src] = source_count.get(src, 0) + 1
    return diversified

def is_named_entity(question_data):
    """Xác định anchor có phải là thực thể đặt tên hay không."""
    answer_type = effective_answer_type(question_data)
    coarse_type = question_data.get("anchor_ner", "")
    return answer_type in {"PERSON", "ORG"} or (
        answer_type != "CONCEPT" and coarse_type in {"PERSON", "ORG"}
    )


def generate_structured_distractors(question_data, graph, count=3):
    """Primary sources are WordNet and Wikidata; Qwen only fills shortages."""
    records = []
    target_type = effective_answer_type(question_data)
    if target_type not in {"DATE_TIME", "NUMBER"}:
        records.extend(wordnet_candidates(question_data, limit=60, top_k_synsets=3, max_depth=1))
    if wikidata_supports_question(question_data):
        records.extend(wikidata_candidates(question_data, limit=30))

    ranked = rank_candidates(question_data, records)
    selected = select_ranked_distractors(question_data, ranked, count)
    if len(selected) >= count:
        return selected, ranked

    qwen_records = qwen_distractor_candidates(question_data, count=max(18, count * 6))
    if target_type == "PERSON":
        qwen_records = candidates_with_source(qwen_records, "qwen_person")
    elif is_publication_context(question_data):
        qwen_records = candidates_with_source(qwen_records, "qwen_publication")
    records.extend(qwen_records)
    ranked = rank_candidates(question_data, records)
    selected = select_ranked_distractors(question_data, ranked, count)
    return selected, ranked


def generate_distractors(question_data, graph, count=3):
    return generate_structured_distractors(question_data, graph, count=count)
    """Sinh và xếp hạng các distractor cho một câu hỏi."""
    records = []

    target_type = effective_answer_type(question_data)
    publication_context = is_publication_context(question_data)
    frequency_question = bool(re.search(r"\bhow\s+often\b|\bhow\s+frequently\b", normalize_space(question_data.get("question", "")).casefold()))

    if target_type in {"DATE_TIME", "NUMBER"}:
        records.extend(date_offset_candidates(question_data, limit=10))
        literal_records = literal_graph_candidates(question_data, graph)
        records.extend(literal_records)
    else:
        records.extend(wordnet_candidates(question_data, limit=50, top_k_synsets=3, max_depth=2))
        if wikidata_supports_question(question_data):
            records.extend(wikidata_candidates(question_data, limit=30))
        literal_records = literal_graph_candidates(question_data, graph)

    records.extend(context_graph_candidates(question_data, graph, limit=40))

    if target_type in {"PERSON", "ORG", "LOCATION"} or publication_context:
        records.extend(graph_candidates(question_data, graph))

    if target_type in {"PERSON", "ORG", "LOCATION"}:
        records.extend(corpus_entity_candidates(question_data, graph, limit=30))

    if target_type == "PERSON" and len(records) < count * 4:
        records.extend(candidates_with_source(qwen_distractor_candidates(question_data, count=18), "qwen_person"))

    if publication_context and len(records) < count * 4 and not (frequency_question and len(literal_records) >= count):
        records.extend(candidates_with_source(qwen_distractor_candidates(question_data, count=18), "qwen_publication"))

    ranked = rank_candidates(question_data, records)
    selected = select_ranked_distractors(question_data, ranked, count)

    if len(selected) < count:
        records.extend(qwen_distractor_candidates(question_data, count=18))
        ranked = rank_candidates(question_data, records)
        selected = select_ranked_distractors(question_data, ranked, count)

    return selected, ranked
