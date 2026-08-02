from .runtime import nx, os, re, torch, keyword_model, embedding_model, nlp, wn, util, select_torch_device
from functools import lru_cache

from .preprocess import normalize_space, canonical_id, clean_text, is_deictic_nominal_mention
from .text_utils import GENERIC_CONCEPTS, PHRASE_STRIP_CHARS


@lru_cache(maxsize=8192)
def _cached_nlp(normalized_text):
    return nlp(normalized_text)


def cached_nlp(text):
    """Parse repeated phrases once within a context pipeline run."""
    return _cached_nlp(normalize_space(text))


def clear_text_analysis_cache():
    """Bound spaCy/model-derived caches to the current context."""
    _cached_nlp.cache_clear()
    canonical_phrase.cache_clear()
    _predicate_lemma_text.cache_clear()
    normalize_predicate.cache_clear()
    focus_tokens.cache_clear()


@lru_cache(maxsize=16384)
def canonical_phrase(text):
    """Chuẩn hóa cụm từ về dạng lemma gọn để so khớp ổn định."""
    doc = cached_nlp(text)
    lemmas = [t.lemma_.lower() for t in doc if not t.is_punct and not (t.is_stop and t.pos_ == "DET")]
    return normalize_space(" ".join(lemmas)) or normalize_space(text).lower()


def normalize_entity_boundary_text(text, context=""):
    """Trim event/modifier tails so mentions collapse to the base entity."""
    value = normalize_space(text).strip(PHRASE_STRIP_CHARS)
    if not value:
        return ""
    value = re.sub(r"(?i)\s+'s\b", "'s", value)
    value = re.sub(
        r"(?i)^(.+?)'s\s+(?:debut|launch|release|publication|production|founding|inception)\b.*$",
        r"\1",
        value,
    )
    value = re.sub(
        r"(?i)^(.+?)\s+(?:debut|launch|release|publication|production|founding|inception)\b$",
        r"\1",
        value,
    )
    value = re.sub(r"(?i)^in\s+(?:spring|summer|fall|autumn|winter)?\s*\d{3,4}\s+", "", value)
    value = re.sub(r"(?i)^in\s+\d{3,4},?\s+", "", value)
    if value.endswith("'s"):
        value = value[:-2]
    return normalize_space(value).strip(PHRASE_STRIP_CHARS)


def _env_flag(name, default=False):
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    return str(value).strip().casefold() not in {"0", "false", "no", "off", ""}


USE_TRANSFORMER_OPENIE = _env_flag("TRAINMCQ_USE_REBEL", True)
OPENIE_MODEL_ID = os.environ.get("TRAINMCQ_REBEL_MODEL_ID", "Babelscape/rebel-large")
OPENIE_MAX_INPUT_TOKENS = int(os.environ.get("TRAINMCQ_REBEL_MAX_INPUT_TOKENS", "256"))
OPENIE_MAX_NEW_TOKENS = int(os.environ.get("TRAINMCQ_REBEL_MAX_NEW_TOKENS", "128"))
OPENIE_NUM_BEAMS = int(os.environ.get("TRAINMCQ_REBEL_NUM_BEAMS", "3"))
TRANSFORMER_OPENIE = None
OPENIE_ERROR = None


def load_transformer_openie(device=None):
    """Load the optional REBEL OpenIE model once and cache it for the batch."""
    global TRANSFORMER_OPENIE, OPENIE_ERROR
    if not USE_TRANSFORMER_OPENIE:
        OPENIE_ERROR = "disabled"
        return None
    if TRANSFORMER_OPENIE is not None:
        return TRANSFORMER_OPENIE
    if OPENIE_ERROR is not None:
        return None
    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        requested_device = device or os.environ.get("TRAINMCQ_REBEL_DEVICE", "cuda:0")
        selected_device = select_torch_device(torch, requested=requested_device, prefer_cuda=True)
        allow_downloads = os.environ.get("TRAINMCQ_ALLOW_MODEL_DOWNLOADS") == "1"
        tokenizer = AutoTokenizer.from_pretrained(
            OPENIE_MODEL_ID,
            local_files_only=not allow_downloads,
        )
        model = AutoModelForSeq2SeqLM.from_pretrained(
            OPENIE_MODEL_ID,
            local_files_only=not allow_downloads,
        )
        model.to(selected_device)
        model.eval()
        TRANSFORMER_OPENIE = {
            "tokenizer": tokenizer,
            "model": model,
            "device": selected_device,
            "model_id": OPENIE_MODEL_ID,
        }
        print(f"REBEL OpenIE loaded: {OPENIE_MODEL_ID} on {selected_device}", flush=True)
    except Exception as error:
        TRANSFORMER_OPENIE = None
        OPENIE_ERROR = str(error)
        print(f"REBEL OpenIE unavailable; using rule-based triples only: {error}", flush=True)
    return TRANSFORMER_OPENIE


def release_transformer_openie():
    """Release REBEL/OpenIE model memory after triple extraction."""
    global TRANSFORMER_OPENIE
    openie = TRANSFORMER_OPENIE
    TRANSFORMER_OPENIE = None
    if not openie:
        return
    try:
        model = openie.get("model")
        if model is not None:
            model.to("cpu")
    except Exception:
        pass
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    print("REBEL OpenIE model released after triple extraction.", flush=True)


def parse_rebel_triplets(text):
    """Parse REBEL generated text into subject-predicate-object dictionaries."""
    cleaned = (
        str(text or "")
        .replace("<s>", " ")
        .replace("</s>", " ")
        .replace("<pad>", " ")
    )
    triplets = []
    subject = ""
    relation = ""
    object_text = ""
    current = None
    for token in cleaned.split():
        if token == "<triplet>":
            if subject and relation and object_text:
                triplets.append({
                    "subject": normalize_space(subject),
                    "predicate": normalize_space(relation),
                    "object": normalize_space(object_text),
                })
            subject = ""
            relation = ""
            object_text = ""
            current = "subject"
        elif token == "<subj>":
            current = "object"
        elif token == "<obj>":
            current = "relation"
        elif current == "subject":
            subject = normalize_space(f"{subject} {token}")
        elif current == "object":
            object_text = normalize_space(f"{object_text} {token}")
        elif current == "relation":
            relation = normalize_space(f"{relation} {token}")
    if subject and relation and object_text:
        triplets.append({
            "subject": normalize_space(subject),
            "predicate": normalize_space(relation),
            "object": normalize_space(object_text),
        })

    unique = []
    seen = set()
    for triplet in triplets:
        key = (
            triplet["subject"].casefold(),
            triplet["predicate"].casefold(),
            triplet["object"].casefold(),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(triplet)
    return unique


def generate_transformer_openie(sentence, openie=None):
    """Run REBEL on one sentence and return raw extracted triples."""
    openie = openie or load_transformer_openie()
    if openie is None:
        return []
    tokenizer = openie["tokenizer"]
    model = openie["model"]
    device = openie["device"]
    inputs = tokenizer(
        normalize_space(sentence),
        max_length=OPENIE_MAX_INPUT_TOKENS,
        padding=False,
        truncation=True,
        return_tensors="pt",
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=OPENIE_MAX_NEW_TOKENS,
            num_beams=OPENIE_NUM_BEAMS,
            do_sample=False,
        )
    decoded = tokenizer.batch_decode(generated, skip_special_tokens=False)
    triples = []
    for item in decoded:
        triples.extend(parse_rebel_triplets(item))
    return triples

MEASUREMENT_UNITS = {
    "hz", "khz", "mhz", "ghz", "thz", "db",
    "kb", "mb", "gb", "tb",
    "mm", "cm", "m", "km",
    "kg", "g", "mg",
    "mw", "w", "kw",
    "v", "kv", "ma", "a",
    "mol", "nm", "pm", "celsius", "fahrenheit",
}

def content_tokens(doc):
    """Lấy các token mang nội dung thực, bỏ stopword, dấu câu và khoảng trắng."""
    return [t for t in doc if not t.is_stop and not t.is_punct and not t.is_space]

def is_pronominal_or_deictic_phrase(text):
    """Kiểm tra xem cụm từ chỉ gồm đại từ hoặc từ chỉ định hay không."""
    doc = cached_nlp(text)
    if len(doc) == 0:
        return True
    lexical = [t for t in doc if not t.is_punct and not t.is_space]
    return bool(lexical) and all(t.pos_ in {"PRON", "DET"} for t in lexical)

def has_strong_modifier(head):
    """Kiểm tra danh từ đầu cụm có bổ ngữ mạnh để tăng độ cụ thể hay không."""
    return any(child.dep_ in {"amod", "compound", "nummod", "poss"} and not child.is_stop for child in head.children)

def starts_with_unsupported_function_word(text):
    """Phát hiện cụm từ mở đầu bằng từ chức năng nhưng thiếu nội dung thực."""
    doc = cached_nlp(text)
    if len(doc) == 0:
        return False
    first = doc[0]
    content = content_tokens(doc)
    return first.pos_ in {"DET", "PRON"} and not any(t.pos_ in {"NOUN", "PROPN", "ADJ", "NUM"} for t in content)

def noun_head_specificity(head):
    """Đánh giá độ cụ thể của danh từ đầu cụm dựa trên WordNet depth."""
    if head is None or head.pos_ not in {"NOUN", "PROPN"}:
        return 0.5
    if head.pos_ == "PROPN":
        return 1.0
    synsets = wn.synsets(head.lemma_.lower(), pos=wn.NOUN)
    if not synsets:
        return 0.55
    depths = [syn.max_depth() for syn in synsets[:5]]
    return min(1.0, max(depths) / 12.0) if depths else 0.55

def is_vague_noun_phrase(text):
    """Đánh giá cụm danh từ có quá chung chung hay không."""
    doc = cached_nlp(text)
    chunks = list(doc.noun_chunks)
    span = chunks[0] if len(chunks) == 1 else doc[:]
    head = span.root if len(span) else None
    if head is None:
        return False
    useful = [t for t in span if not t.is_stop and not t.is_punct]
    specificity = noun_head_specificity(head)
    return specificity < 0.35 and (len(useful) <= 1 or not has_strong_modifier(head))

def has_trailing_function_word(text):
    """Kiểm tra cụm từ có kết thúc bằng từ chức năng hay không."""
    doc = cached_nlp(text)
    lexical = [t for t in doc if not t.is_punct and not t.is_space]
    return bool(lexical and lexical[-1].pos_ in {"ADP", "DET", "CCONJ", "SCONJ"})


def node_quality_score(text, keybert_score=None, node_type=None):
    """Chấm điểm chất lượng của một nút ứng viên dựa trên hình thức và ngữ nghĩa."""
    text = normalize_space(text)
    if not text:
        return 0.0
    if node_type in {"PERSON", "ORG", "GPE", "LOC", "LOCATION", "DATE", "TIME", "DATE_TIME", "FAC", "PRODUCT", "EVENT", "NEWSPAPER", "MAGAZINE", "JOURNAL", "YEARBOOK", "PUBLICATION"}:
        return 1.0
    doc = cached_nlp(text)
    content = content_tokens(doc)
    content_len = len(content)
    score = 1.0
    if not content:
        score -= 0.9
    if is_pronominal_or_deictic_phrase(text):
        score -= 0.8
    if starts_with_unsupported_function_word(text):
        score -= 0.35
    if is_vague_noun_phrase(text):
        score -= 0.45
    noun_heads = [t for t in content if t.pos_ in {"NOUN", "PROPN"}]
    if noun_heads:
        specificity = max(noun_head_specificity(t) for t in noun_heads)
        if specificity < 0.35 and not any(has_strong_modifier(t) for t in noun_heads):
            score -= 0.25
        else:
            score += 0.10 * specificity
    if has_trailing_function_word(text):
        score -= 0.55
    if content_len > 5 and node_type == "CONCEPT":
        score -= min(0.35, 0.06 * (content_len - 5))
    if any(t.pos_ in {"VERB", "AUX", "PRON"} for t in content):
        score -= 0.35
    if any(t.dep_ in {"ROOT", "relcl", "advcl", "ccomp", "xcomp"} and t.pos_ in {"VERB", "AUX"} for t in doc):
        score -= 0.25
    if re.fullmatch(r"\d{1,4}\s+\w+", text.casefold()) and not any(t.ent_type_ in {"DATE", "TIME", "QUANTITY"} for t in doc):
        score -= 0.30
    if keybert_score is not None:
        score += min(0.20, max(0.0, float(keybert_score)) * 0.25)
    return max(0.0, min(1.0, score))

def is_scientific_unit_like(text):
    """Kiểm tra chuỗi có giống một đơn vị đo khoa học hay không."""
    key = normalize_space(text).casefold().replace(" ", "")
    key = key.replace("?", "")
    if not key:
        return False
    if key in MEASUREMENT_UNITS:
        return True
    match = re.fullmatch(r"\d+(?:\.\d+)?([a-z]+)", key)
    return bool(match and match.group(1) in MEASUREMENT_UNITS)

PUBLICATION_CONTEXT_WORDS = {
    "newspaper", "newspapers", "paper", "papers", "magazine", "magazines",
    "journal", "journals", "yearbook", "publication", "publications",
    "outlet", "outlets",
}
PUBLICATION_TYPES = {"NEWSPAPER", "MAGAZINE", "JOURNAL", "YEARBOOK", "PUBLICATION"}
FACILITY_SUFFIX_RE = re.compile(r"\b(?:librar(?:y|ies)|stadiums?|buildings?)$", re.IGNORECASE)
WORK_OF_ART_NOUN_RE = re.compile(
    r"\b(?:mural|painting|artwork|sculpture|song|album|novel|book|film|movie|poem)\b",
    re.IGNORECASE,
)


def publication_type_from_context(text, context=""):
    """Infer publication fine type from the sentence around a title-like entity."""
    text = normalize_space(text)
    context = normalize_space(context)
    context_key = context.casefold()
    if not text or not context_key:
        return None
    if text.casefold() not in context_key:
        return None
    text_key = text.casefold()
    type_patterns = [
        ("YEARBOOK", r"yearbooks?"),
        ("MAGAZINE", r"magazines?"),
        ("NEWSPAPER", r"newspapers?|papers?"),
        ("JOURNAL", r"journals?"),
        ("PUBLICATION", r"publications?|outlets?"),
    ]

    # Type words inside the mention are direct evidence. Nearby publication
    # vocabulary alone is intentionally insufficient because it used to turn
    # unrelated names such as ``Notre Dame`` into publications.
    for node_type, pattern in type_patterns:
        if re.search(rf"\b(?:{pattern})\b", text_key):
            return node_type
    if not graph_title_like(text):
        return None

    title = re.escape(text)
    connector = r"(?:\s*,?\s*(?:called|named|titled))?\s*,?\s*"
    for node_type, type_pattern in type_patterns:
        patterns = (
            rf"\b(?:{type_pattern})\b{connector}{title}\b",
            rf"\b{title}\b\s*,?\s*(?:is|was|are|were)?\s*(?:an?\s+|the\s+)?(?:{type_pattern})\b",
            rf"\b(?:{type_pattern})\b(?:\s+(?:for|of|on)\s+[\w'-]+(?:\s+[\w'-]+){{0,4}})?,?\s*{title}\b",
        )
        if any(re.search(pattern, context, flags=re.IGNORECASE) for pattern in patterns):
            return node_type
    return None


def facility_type_from_surface(text):
    """Infer facility type from strong surface suffixes that NER often mislabels."""
    key = normalize_space(text).strip(PHRASE_STRIP_CHARS)
    key = re.sub(r"(?:'s|')$", "", key, flags=re.IGNORECASE).strip(PHRASE_STRIP_CHARS)
    if key and FACILITY_SUFFIX_RE.search(key):
        return "FAC"
    return None


def work_of_art_type_from_context(text, context=""):
    """Repair NER labels for titles explicitly attached to an artwork noun."""
    text = normalize_space(text).strip(PHRASE_STRIP_CHARS)
    context = normalize_space(context)
    if not text:
        return None
    if WORK_OF_ART_NOUN_RE.search(text):
        return "WORK_OF_ART"
    if not context or text.casefold() not in context.casefold():
        return None
    title = re.escape(text)
    patterns = (
        rf"\b{title}\b\s+(?:mural|painting|artwork|sculpture|song|album|novel|book|film|movie|poem)\b",
        rf"\b(?:mural|painting|artwork|sculpture|song|album|novel|book|film|movie|poem)\s+(?:called|named|titled)\s+[\"']?{title}\b",
    )
    return "WORK_OF_ART" if any(re.search(pattern, context, flags=re.IGNORECASE) for pattern in patterns) else None


def normalize_spacy_entity_label(text, label, context=""):
    """Hiệu chỉnh nhãn entity để tránh gán sai các chuỗi giống đơn vị hay viết tắt."""
    repaired_publication = publication_type_from_context(text, context)
    if repaired_publication and label in {"PERSON", "NORP", "FAC", "GPE", "ORG", "WORK_OF_ART", "CONCEPT"}:
        return repaired_publication
    repaired_facility = facility_type_from_surface(text)
    if repaired_facility and label in {"PERSON", "NORP", "FAC", "GPE", "LOC", "LOCATION", "ORG", "WORK_OF_ART", "CONCEPT"}:
        return repaired_facility
    repaired_work = work_of_art_type_from_context(text, context)
    if repaired_work and label in {"PERSON", "NORP", "FAC", "GPE", "LOC", "LOCATION", "ORG", "WORK_OF_ART", "CONCEPT", "PRODUCT"}:
        return repaired_work
    # spaCy sometimes expands the CARDINAL entity ``Fifty`` across a complete
    # noun phrase such as ``Fifty Shades of Grey publishing rights``.  A rights
    # or property phrase is an entity/concept, never a numeric answer.
    if label in {"CARDINAL", "ORDINAL", "QUANTITY", "PERCENT"} and re.search(
        r"\b(?:copyrights?|publishing\s+rights?|rights?|property)\b",
        normalize_space(text),
        flags=re.IGNORECASE,
    ):
        return "CONCEPT"
    if label in {"CONCEPT", "ORG", "NORP"} and re.fullmatch(
        r"(?:artist|architect|author|designer|creator)\s+[A-Z][A-Za-z'-]+(?:\s+[A-Z][A-Za-z'-]+){0,3}",
        normalize_space(text),
    ):
        return "PERSON"
    if label == "GPE" and re.search(r"\b(college|university|school|institute)\b", normalize_space(text).casefold()):
        return "ORG"
    if label == "PERSON" and is_scientific_unit_like(text):
        return "CONCEPT"
    if label == "PERSON" and re.fullmatch(r"[A-Z]{1,4}", normalize_space(text)):
        return "CONCEPT"
    return label


SPAN_STRIP_CHARS = PHRASE_STRIP_CHARS

def compact_match_key(text):
    """Rút gọn chuỗi về khóa so khớp chỉ gồm chữ và số."""
    return re.sub(r"[^a-z0-9]+", "", normalize_space(text).casefold())

def token_jaccard(a, b):
    """Tính độ tương đồng Jaccard giữa hai chuỗi theo token."""
    a_tokens = set(re.findall(r"[a-z0-9]+", normalize_space(a).casefold()))
    b_tokens = set(re.findall(r"[a-z0-9]+", normalize_space(b).casefold()))
    if not a_tokens or not b_tokens:
        return 0.0
    return len(a_tokens & b_tokens) / len(a_tokens | b_tokens)


def align_span_to_evidence(span, evidence, fuzzy_threshold=0.82):
    """Căn lại span theo văn bản bằng khớp chính xác hoặc gần đúng."""
    span = normalize_space(span).strip(SPAN_STRIP_CHARS)
    evidence = str(evidence or "")
    if not span or not evidence:
        return None

    exact = re.search(re.escape(span), evidence, flags=re.IGNORECASE)
    if exact:
        return evidence[exact.start():exact.end()]

    span_key = canonical_phrase(span)
    span_compact = compact_match_key(span)
    doc = cached_nlp(evidence)
    candidates = [ent.text for ent in doc.ents] + [chunk.text for chunk in doc.noun_chunks]

    tokens = [token.text for token in doc if not token.is_space]
    span_len = max(1, len([t for t in cached_nlp(span) if not t.is_space]))
    for window in range(max(1, span_len - 1), min(len(tokens), span_len + 2) + 1):
        for idx in range(0, len(tokens) - window + 1):
            candidates.append(" ".join(tokens[idx:idx + window]))

    best_candidate = None
    best_score = 0.0
    for candidate in candidates:
        candidate = normalize_space(candidate).strip(SPAN_STRIP_CHARS)
        if not candidate:
            continue
        if canonical_phrase(candidate) == span_key:
            return candidate
        candidate_compact = compact_match_key(candidate)
        if span_compact and candidate_compact and (span_compact in candidate_compact or candidate_compact in span_compact):
            score = 0.90
        else:
            score = token_jaccard(span, candidate)
        if score > best_score:
            best_candidate = candidate
            best_score = score

    return best_candidate if best_score >= fuzzy_threshold else None

def detect_phrase_type(phrase, sentence_doc):
    """Suy luận loại phrase từ entity trong câu, mặc định là CONCEPT."""
    phrase_key = normalize_space(phrase).casefold()
    for ent in sentence_doc.ents:
        if normalize_space(ent.text).casefold() == phrase_key:
            return normalize_spacy_entity_label(ent.text, ent.label_, sentence_doc.text)
    repaired_publication = publication_type_from_context(phrase, sentence_doc.text)
    if repaired_publication:
        return repaired_publication
    return "CONCEPT"

def has_content_verb(text):
    """Kiểm tra chuỗi có chứa động từ hoặc trợ động từ mang nội dung hay không."""
    doc = cached_nlp(text)
    return any(t.pos_ in {"VERB", "AUX"} for t in doc if not t.is_stop and not t.is_punct)


def has_clause_like_content_verb(text):
    """Reject full clauses while keeping noun phrases with participial modifiers."""
    doc = cached_nlp(text)
    content = content_tokens(doc)
    verbs = [t for t in content if t.pos_ in {"VERB", "AUX"}]
    if not verbs:
        return False

    nounish = any(t.pos_ in {"NOUN", "PROPN", "NUM"} for t in content)
    if nounish and len(content) >= 3:
        modifier_verbs = {
            t
            for t in verbs
            if t.dep_ in {"amod", "compound", "acl"} or (t.tag_ in {"VBN", "VBG"} and t.dep_ in {"amod", "compound", "acl"})
        }
        if len(modifier_verbs) == len(verbs):
            return False

    return any(t.dep_ in {"ROOT", "relcl", "advcl", "ccomp", "xcomp"} for t in verbs)


def is_good_keyword_phrase(phrase):
    """Lọc phrase từ KeyBERT để giữ lại cụm có cấu trúc và độ chất lượng tốt."""
    phrase = normalize_space(phrase)
    if not phrase:
        return False
    doc = cached_nlp(phrase)
    content = content_tokens(doc)
    if not content:
        return False
    if len(content) > 5:
        return False
    if any(t.pos_ in {"VERB", "AUX", "PRON"} for t in content):
        return False
    if node_quality_score(phrase) < 0.35:
        return False
    return any(t.pos_ in {"NOUN", "PROPN", "ADJ", "NUM"} for t in content)


BAD_NODE_TOKENS = {
    "does", "do", "did", "began", "begin", "show", "go", "went",
    "be", "is", "are", "was", "were",
}
BAD_NODE_EXACT = {
    "news", "paper", "production", "observer independent", "bias liberal newspaper",
    "independent publication does", "does faculty advisor", "students notre dame",
    "editorial oversight university", "conservative paper irish",
}


def is_bad_node_candidate(name, node_type, context=""):
    text = normalize_space(name).casefold()
    if not text:
        return True
    if node_type in PUBLICATION_TYPES or node_type in {"DATE", "TIME", "DATE_TIME", "PERSON", "ORG", "GPE", "LOC"}:
        return False
    tokens = set(text.split())
    if text in BAD_NODE_EXACT:
        return True
    if tokens & BAD_NODE_TOKENS:
        return True
    if re.match(r"^\d{3,4}\s+\w+", text) and node_type == "CONCEPT":
        return True
    if len(text.split()) >= 4 and node_type == "CONCEPT":
        return True
    if has_clause_like_content_verb(name):
        return True
    if text.endswith((" does", " do", " did", " began", " begin", " show", " went")):
        return True
    return False


def _legacy_extract_nodes_mixed_phase(segments, keyword_limit=6, min_score=0.32):
    """Trích xuất các nút ứng viên từ câu và từ khóa ngữ nghĩa."""
    nodes = {}

    def add_node(phrase, node_type, score, sentence):
        """Thêm hoặc cập nhật một nút vào bộ đệm kết quả."""
        phrase = normalize_space(phrase)
        if not phrase:
            return
        node_type = normalize_spacy_entity_label(phrase, node_type, sentence)
        if is_bad_node_candidate(phrase, node_type, sentence):
            return
        quality = node_quality_score(phrase, keybert_score=score, node_type=node_type)
        if quality < 0.35:
            return
        canonical = canonical_phrase(phrase)
        node_id = canonical_id(canonical)
        if node_id not in nodes:
            nodes[node_id] = {
                "id": node_id,
                "name": phrase,
                "canonical_name": canonical,
                "type": node_type,
                "score": float(score),
                "quality_score": float(quality),
                "aliases": set(),
                "contexts": [],
            }
        node = nodes[node_id]
        node["score"] = max(node["score"], float(score))
        node["quality_score"] = max(float(node.get("quality_score", 0.0)), float(quality))
        node["aliases"].add(phrase)
        if sentence not in node["contexts"]:
            node["contexts"].append(sentence)
        if node["type"] == "CONCEPT" and node_type != "CONCEPT":
            node["type"] = node_type

    for sentence in segments:
        doc = cached_nlp(sentence)
        for ent in doc.ents:
            if not has_content_verb(ent.text):
                add_node(ent.text, normalize_spacy_entity_label(ent.text, ent.label_, sentence), 1.0, sentence)

        noun_chunks = {normalize_space(chunk.text).casefold() for chunk in doc.noun_chunks}
        keywords = keyword_model.extract_keywords(
            sentence,
            keyphrase_ngram_range=(1, 3),
            stop_words="english",
            use_mmr=True,
            diversity=0.55,
            top_n=keyword_limit,
        )
        for phrase, score in keywords:
            phrase = normalize_space(phrase)
            if score < min_score:
                continue
            if not is_good_keyword_phrase(phrase):
                continue
            if len(phrase.split()) == 1 and phrase.casefold() not in noun_chunks:
                if cached_nlp(phrase)[0].pos_ not in {"NOUN", "PROPN"}:
                    continue
            add_node(phrase, detect_phrase_type(phrase, doc), score, sentence)

    result = []
    for node in nodes.values():
        node["aliases"] = sorted(node["aliases"], key=str.casefold)
        result.append(node)
    return result


LAST_CANDIDATE_PIPELINE_STATS = {}


def _count_candidate_reasons(candidates):
    counts = {}
    for candidate in candidates:
        for reason in getattr(candidate, "reasons", []) or []:
            counts[reason] = counts.get(reason, 0) + 1
    return counts


def _merge_candidate_pipeline_stats(**updates):
    global LAST_CANDIDATE_PIPELINE_STATS
    LAST_CANDIDATE_PIPELINE_STATS = {**LAST_CANDIDATE_PIPELINE_STATS, **updates}


def reset_candidate_pipeline_stats():
    global LAST_CANDIDATE_PIPELINE_STATS
    LAST_CANDIDATE_PIPELINE_STATS = {}


def extract_nodes(segments, triples=None, keyword_limit=6, min_score=0.32):
    """Extract node payloads through generate -> validate -> score -> assemble."""
    from .candidate_generation import generate_node_candidates
    from .candidate_scoring import score_node
    from .candidate_validation import validate_node
    from .graph_assembly import assemble_nodes

    candidates = generate_node_candidates(segments, triples=triples, keyword_limit=keyword_limit)
    validated = [validate_node(candidate) for candidate in candidates]
    scored = [score_node(candidate) for candidate in validated if candidate.valid]
    nodes, assembly_stats = assemble_nodes(scored, min_score=0.35)
    source_counts = {}
    for candidate in candidates:
        source_counts[candidate.source] = source_counts.get(candidate.source, 0) + 1

    _merge_candidate_pipeline_stats(
        generated_nodes=len(candidates),
        generated_node_sources=source_counts,
        node_generation_mode=(
            "triple_endpoint_plus_grounded_mentions"
            if triples is not None
            else "grounded_mentions"
        ),
        validated_nodes=sum(1 for candidate in validated if candidate.valid),
        rejected_nodes=sum(1 for candidate in validated if not candidate.valid),
        node_rejection_reasons=_count_candidate_reasons(validated),
        **assembly_stats,
    )
    return nodes


def entity_or_chunk_span(token):
    """Mở rộng token thành entity hoặc noun chunk phù hợp nhất trong câu."""
    doc = token.doc
    for ent in doc.ents:
        if ent.start <= token.i < ent.end:
            return ent.text
    for chunk in doc.noun_chunks:
        if chunk.start <= token.i < chunk.end:
            return chunk.text
    return token.text


def clean_span_for_answer(token, min_quality=0.25):
    """Làm sạch span để dùng làm đáp án hoặc thực thể trong triple."""
    span = normalize_space(entity_or_chunk_span(token)).strip(" .,:;!?\"'")
    if not span:
        return None

    doc = cached_nlp(span)
    content = content_tokens(doc)
    has_nominal = any(t.pos_ in {"NOUN", "PROPN", "NUM", "ADJ"} for t in content)
    if node_quality_score(span) < min_quality and not (has_nominal and len(content) >= 2):
        return None
    if any(t.pos_ == "PRON" for t in content):
        return None
    if has_clause_like_content_verb(span):
        return None
    if len(doc) <= 3 and any(t.lemma_.casefold() == "year" for t in doc) and not any(t.ent_type_ == "DATE" or t.like_num for t in doc):
        return None
    if all(t.pos_ in {"DET", "ADP", "AUX"} for t in doc):
        return None
    return span

def subject_tokens_for_verb(verb):
    """Lấy các token chủ ngữ gắn với một động từ."""
    subjects = [t for t in verb.children if t.dep_ in {"nsubj", "nsubjpass", "csubj"}]
    if not subjects and verb.dep_ == "conj" and verb.head is not verb:
        subjects = [t for t in verb.head.children if t.dep_ in {"nsubj", "nsubjpass", "csubj"}]
    if not subjects and verb.dep_ == "relcl" and verb.head is not verb:
        subjects = [verb.head]
    return subjects


def relation_for(verb, prep=None):
    """Tạo nhãn quan hệ từ động từ và giới từ đi kèm."""
    aux = [t for t in verb.children if t.dep_ in {"aux", "auxpass", "neg", "prt"}]
    tokens = aux + [verb]
    relation = normalize_space(" ".join(t.lemma_.lower() for t in sorted(tokens, key=lambda x: x.i)))
    if prep is not None:
        relation = normalize_space(f"{relation} {prep.lemma_.lower()}")
    return relation


def verb_is_negated(verb):
    """Detect local negation on a verb or inherited negation for xcomp verbs."""
    negation_terms = {"not", "n't", "never", "no"}
    if any(child.dep_ == "neg" or child.lower_ in negation_terms for child in verb.children):
        return True
    if verb.dep_ == "xcomp" and verb.head is not verb:
        return any(child.dep_ == "neg" or child.lower_ in negation_terms for child in verb.head.children)
    return False


ATTRIBUTION_PREDICATES = {"believe", "claim", "suggest", "report", "allege"}
MONTH_NAMES = {
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
    "spring", "summer", "fall", "autumn", "winter",
}


def _has_clausal_complement(verb):
    return any(child.dep_ in {"ccomp", "xcomp"} for child in verb.children)


def attribution_source_for_verb(verb):
    """Return the attribution verb governing this verb, if any."""
    lemma = verb.lemma_.casefold()
    if lemma in ATTRIBUTION_PREDICATES:
        return lemma if _has_clausal_complement(verb) else ""
    head = verb.head
    while head is not None and head is not verb and getattr(head, "i", -1) != getattr(verb, "i", -2):
        if head.lemma_.casefold() in ATTRIBUTION_PREDICATES and verb.dep_ in {"ccomp", "xcomp"}:
            return head.lemma_.casefold()
        if head.head is head:
            break
        verb = head
        head = head.head
    return ""


def is_temporal_phrase(text):
    """Detect dates, seasons, and simple temporal phrases."""
    text = normalize_space(text)
    if not text:
        return False
    doc = cached_nlp(text)
    if any(token.ent_type_ in {"DATE", "TIME"} for token in doc):
        return True
    lowered = text.casefold()
    if any(month in lowered for month in MONTH_NAMES):
        return True
    return bool(re.search(r"\b(?:18|19|20)\d{2}\b", lowered))


@lru_cache(maxsize=4096)
def _predicate_lemma_text(predicate):
    predicate = normalize_space(str(predicate or "")).casefold().replace("_", " ")
    doc = cached_nlp(predicate)
    lemmas = [
        token.lemma_.casefold()
        for token in doc
        if not token.is_punct and not token.is_space
    ]
    return normalize_space(" ".join(lemmas)) or predicate


@lru_cache(maxsize=32768)
def normalize_predicate(predicate, object_text="", evidence=""):
    """Normalize relation labels before scoring and deduplication."""
    predicate = normalize_space(str(predicate or "")).casefold()
    if not predicate:
        return ""
    # ``found`` is an irregular past form of *find*, while ``founded`` is the
    # establishment relation.  The generic lemmatizer collapses both to
    # ``find`` in some parser contexts, so resolve the unambiguous relational
    # surface before lemmatization.
    predicate_surface = predicate.replace("_", " ")
    if predicate_surface in {"founded by", "established by", "co founded by", "co-founded by"}:
        return "founded_by"
    if predicate_surface in {"founded in", "established in", "formed in"}:
        return "founded_in"
    if predicate.startswith("does_not_"):
        return predicate.replace(" ", "_")
    if predicate.startswith("attributed_"):
        return predicate.replace(" ", "_")
    if predicate in {"founded_by", "disbanded_by", "placed_at"}:
        return predicate

    base = _predicate_lemma_text(predicate)
    object_canonical = canonical_phrase(object_text)

    if base in {"join", "joins", "joined"}:
        from .pipeline_config import contextual_relation_entry

        contextual = contextual_relation_entry(
            base,
            object_text=object_text,
            evidence=evidence,
        )
        if contextual.get("contextual_mapping"):
            return contextual["canonical_id"]
    if base in {"compose in", "composed in", "put together in", "composed_in"}:
        return "composed_in_language"
    if base in {"operate", "operates"}:
        return "operates"
    if base in {"operate by", "operated by"}:
        return "operated_by"

    if base in ATTRIBUTION_PREDICATES:
        return base
    if base == "be" and object_text:
        return "instance_of"
    if base in {"be in", "be at", "locate in", "located in"}:
        return "located_in"
    if base in {"staff by", "be staff by"}:
        return "staffed_by"
    if base in {"focus on", "be focus on"}:
        return "focuses_on"
    if base in {"report on", "be report on"}:
        return "reports_on"
    if base in {"have part", "include", "contain"}:
        return "has_part"
    if base in {"certification count", "certification_count", "platinum count", "platinum_count"}:
        return "certification_count"
    if base in {"contain anthem", "contains anthem", "contained anthem", "contains_anthem", "contained_anthem"}:
        return "contains_anthem"
    if base in {"sell to", "sold to", "sold_to"}:
        return "sold_to"
    if base in {"sell year", "sold year", "sold_year", "sale year"}:
        return "sold_year"
    if base in {"design name", "design named", "name design", "named design", "design_named"}:
        return "design_named"
    if base in {"acquire in", "acquired in", "acquisition date", "acquisition year", "acquired_in"}:
        return "acquired_in"
    if base in {"under command of", "commanded by", "in charge by", "under_command_of"}:
        return "under_command_of"
    if base in {"escape under cover of", "escaped under cover of", "escaped_under_cover_of"}:
        return "escaped_under_cover_of"
    if base in {"give wide currency by", "given wide currency by", "given_wide_currency_by"}:
        return "given_wide_currency_by"
    if base in {"describe as", "described as", "described_as"}:
        return "described_as"
    if base in {"cite concept", "cited concept", "cited_concept"}:
        return "cited_concept"
    if base in {"distance from richmond km", "distance_from_richmond_km"}:
        return "distance_from_richmond_km"
    if base in {"drive time to williamsburg", "drive_time_to_williamsburg"}:
        return "drive_time_to_williamsburg"
    if base in {"airline count", "airline_count"}:
        return "airline_count"
    if base in {"household count", "household_count"}:
        return "household_count"
    if base in {"passenger traffic increase percent", "passenger_traffic_increase_percent"}:
        return "passenger_traffic_increase_percent"
    if base in {"direction from richmond", "direction_from_richmond"}:
        return "direction_from_richmond"
    if base in {"become dominant about", "became dominant about", "became_dominant_about"}:
        return "became_dominant_about"
    if base in {"found in", "founded in", "establish in", "established in", "founded_in", "established_in"}:
        return "founded_in"
    if base in {"cause by", "caused by", "caught fire after", "caused_by"}:
        return "caused_by"
    if base in {"star as in", "starred as in", "starred_as_in"}:
        return "starred_as_in"
    if base in {"never return to", "never returned to", "never_returned_to"}:
        return "never_returned_to"
    if base in {"instrument type", "instrument_type"}:
        return "instrument_type"
    if base in {"renovate as", "renovated as", "renovated_as"}:
        return "renovated_as"
    if base in {"merge from", "merged from", "merged_from"}:
        return "merged_from"
    if base in {"ore reserve million tonnes", "ore_reserve_million_tonnes"}:
        return "ore_reserve_million_tonnes"
    if base in {"become science focus in", "became science focus in", "became_science_focus_in"}:
        return "became_science_focus_in"
    if base in {"breach in", "breached in", "breached_in"}:
        return "breached_in"
    if base in {"use apparatus", "uses apparatus", "uses_apparatus"}:
        return "uses_apparatus"
    if base in {"charge with", "charged with", "charged_with"}:
        return "charged_with"
    if base in {"die in", "died in", "died_in"}:
        return "died_in"
    if base in {"second policy goal", "second_policy_goal"}:
        return "second_policy_goal"
    if base in {"confrontation with", "confront with", "confrontation_with"}:
        return "confrontation_with"
    if base in {"defend by", "defended by", "defended_by"}:
        return "defended_by"
    if base in {"broadcast from", "broadcast_from"}:
        return "broadcast_from"
    if base in {"superior to", "superior_to"}:
        return "superior_to"
    if base in {"inferior to", "inferior_to"}:
        return "inferior_to"
    if base in {"occur in", "occurred in", "occurred_in"}:
        return "occurred_in"
    if base in {"place at", "placed at", "place atop", "placed atop", "be place at", "be placed at", "placed_at"}:
        return "placed_at"
    if base in {"founded by", "be founded by"}:
        return "founded_by"
    if base in {"disband by", "disbanded by", "be disband by", "be disbanded by", "disbanded_by"}:
        return "disbanded_by"
    if base in {"end only by", "ends only by", "ends_only_by"}:
        return "ends_only_by"
    if base in {"end in", "ended in", "ended_in"}:
        return "ended_in"
    if base in {"classify as", "classified as", "classified_as"}:
        return "classified_as"
    if base in {"event period", "event_period"}:
        return "event_period"
    if base in {"win in", "won in", "won_in"}:
        return "won_in"
    if base in {"feature", "featured"}:
        return "features"
    if base in {"cover on", "covered on", "covered_on"}:
        return "covered_on"
    if base in {"commercial free end by", "commercial free ended by", "commercial_free_ended_by"}:
        return "commercial_free_ended_by"
    if base in {"consist of", "consists of", "consists_of"}:
        return "consists_of"
    if base in {"restaurant count", "restaurant_count"}:
        return "restaurant_count"
    if base in {"become ruler in", "became ruler in", "became_ruler_in"}:
        return "became_ruler_in"
    if base in {"close in", "closed in", "closed_in"}:
        return "closed_in"
    if base in {"donate in", "donated in", "donated_in"}:
        return "donated_in"
    if base in {"compatible with", "work with", "worked with", "compatible_with"}:
        return "compatible_with"
    if base in {"loanword percentage", "loanword_percentage"}:
        return "loanword_percentage"
    if base in {"defend against", "defended against", "defended_against"}:
        return "defended_against"
    if base in {"cover area", "covers area", "covers_area"}:
        return "covers_area"
    if base in {"criticize by", "criticized by", "criticised by", "criticized_by"}:
        return "criticized_by"
    if base in {"begin in", "began in", "begun in", "began_in"}:
        return "began_in"
    if base in {"form in", "formed in", "formed_in"}:
        return "formed_in"
    if base in {"approach name", "approach_name"}:
        return "approach_name"
    if base in {"co found with", "co founded with", "co-founded with", "co_founded_with"}:
        return "co_founded_with"
    if base in {"knight in", "knighted in", "knighted_in"}:
        return "knighted_in"
    if base in {"guest star by", "guest starred by", "guest stars by", "guest_starred_by"}:
        return "guest_starred_by"
    if base in {"guest star in", "guest starred in", "guest stars in", "guest_starred_in"}:
        return "guest_starred_in"
    if base in {"origin period", "origin_period"}:
        return "origin_period"
    if base in {"expire in", "expired in", "expired_in"}:
        return "expired_in"
    if base in {"event outcome", "event_outcome"}:
        return "event_outcome"
    if base in {"infringe condition", "infringing condition", "infringing_condition"}:
        return "infringing_condition"
    if base in {"establish in", "established in", "established_in"}:
        return "established_in"
    if base in {"produce by", "produced by", "produced_by"}:
        return "produced_by"
    if base in {"release in", "released in", "released_in"}:
        return "released_in"
    if base in {"open in", "opened in", "opened_in"}:
        return "opened_in"
    if base in {"headquarter in", "headquartered in", "base in", "based in", "headquartered_in"}:
        return "headquartered_in"
    if base in {"refer to", "refers to", "refers_to"}:
        return "refers_to"
    if base in {"exemplify by", "exemplified by", "exemplified_by"}:
        return "exemplified_by"
    if base in {"word example", "word_example"}:
        return "word_example"
    if base in {"retreat count", "retreat_count"}:
        return "retreat_count"
    if base in {"flee count", "flee_count"}:
        return "flee_count"
    if base in {"subclass of", "subclass", "be subclass of"}:
        return "subclass_of"
    if base in {"alias of", "same as", "be same as", "also known as"}:
        return "alias_of"
    if base in {"apposition", "appositive", "appositive of"}:
        return "apposition"

    evidence_key = normalize_space(evidence).casefold()
    if base in {"inception", "debut", "make debut in", "make debut"} and re.search(r"\bcompleted\s+in\b", evidence_key):
        return "completed_in"
    if base in {"inception", "debut", "make debut in", "make debut"}:
        return "inception"
    if base in {"begin", "start"}:
        return "inception" if is_temporal_phrase(object_text) else base
    if base in {"go in", "go into"} and "production" in normalize_space(evidence).casefold() and is_temporal_phrase(object_text):
        return "inception"
    if base in {"start production", "started production", "go into production"}:
        return "inception"
    if base == "go into" and object_canonical == "production":
        return "started_production"
    if base in {"publish in", "be publish in", "published in"}:
        return "inception" if is_temporal_phrase(object_text) else "published_in"
    if base in {"publish", "be publish", "published"}:
        return "published_in" if object_text else "publish"
    if base in {"complete in", "be complete in", "completed in"}:
        return "completed_in"
    if base in {"design by", "be design by", "designed by"}:
        return "designed_by"
    if base in {"create by", "be create by", "created by", "creator"}:
        return "created_by"
    if base in {"know as", "be know as", "known as", "also know as", "also known as", "known_as"}:
        return "alias_of"
    if base in {"near", "be near", "close to", "be close to", "adjacent to", "be adjacent to", "in proximity to", "be in proximity to", "proximity to", "proximity_to"}:
        return "near"
    if base in {"divide between", "be divide between", "divided between", "be divided between", "divided_between"}:
        return "divided_between"
    if base in {"house", "houses", "housed", "design to house", "be design to house", "designed to house"}:
        return "houses"

    # Every relation label leaves this function in snake_case.  The previous
    # allowlist only underscored a hand-maintained subset, so the same relation
    # could enter the graph twice ("direct by" and "direct_by" were distinct
    # predicates covering 9% of all fact edges).
    return normalize_space(base).replace(" ", "_")


def expand_conjunct_tokens(tokens):
    """Return tokens plus direct conjuncts, preserving order."""
    output = []
    seen = set()
    for token in tokens:
        for item in [token] + list(getattr(token, "conjuncts", [])):
            if item.i in seen:
                continue
            seen.add(item.i)
            output.append(item)
    return sorted(output, key=lambda item: item.i)


'''def is_valid_relation_token(verb):
    if verb.pos_ not in {"VERB", "AUX"}:
        return False
    if verb.lemma_.casefold() in {"light"}:
        return False
    return True'''


def is_suspicious_subject_span(text):
    """Phát hiện span chủ ngữ có dấu hiệu là artefact của bộ phân tích cú pháp."""
    text = normalize_space(text)
    if len(text.split()) < 2:
        return False

    # A trailing lower-case ``s`` is not enough evidence: ordinary plural noun
    # phrases such as "Greenpeace activists", "classification schemes", and
    # "statistical mechanics" all satisfy that spelling heuristic.  Reject the
    # span only when the parser confirms that its final lexical token is a
    # finite verb accidentally absorbed into the subject (for example,
    # "the process produces").
    lexical = [token for token in cached_nlp(text) if not token.is_punct and not token.is_space]
    if not lexical:
        return False
    last = lexical[-1]
    return bool(
        last.text[:1].islower()
        and last.pos_ in {"VERB", "AUX"}
        and last.tag_ in {"VBZ", "VBP", "VBD", "MD"}
    )


def add_triple_if_clean(triples, seen, subject_text, predicate, object_text, sentence, confidence=0.85, source="spacy_rule"):
    """Thêm triple nếu subject/object đều sạch, khác nhau và chưa xuất hiện."""
    if not subject_text or not object_text:
        return False
    predicate = normalize_space(predicate).casefold()
    if not predicate:
        return False
    subject_text = align_span_to_evidence(subject_text, sentence)
    object_text = align_span_to_evidence(object_text, sentence)
    if not subject_text or not object_text:
        return False
    subject_quality = node_quality_score(subject_text)
    object_quality = node_quality_score(object_text)
    subject_doc = cached_nlp(subject_text)
    object_doc = cached_nlp(object_text)
    subject_has_nominal = any(t.pos_ in {"NOUN", "PROPN", "NUM"} for t in content_tokens(subject_doc))
    object_has_nominal = any(t.pos_ in {"NOUN", "PROPN", "NUM", "ADJ"} for t in content_tokens(object_doc))
    if subject_quality < 0.25 or object_quality < 0.25:
        return False
    if (subject_quality < 0.35 and not subject_has_nominal) or (object_quality < 0.35 and not object_has_nominal):
        return False
    if is_suspicious_subject_span(subject_text):
        return False
    if subject_text.casefold() == object_text.casefold():
        return False
    if has_clause_like_content_verb(subject_text) or has_clause_like_content_verb(object_text):
        return False
    if canonical_phrase(subject_text) == canonical_phrase(object_text):
        return False
    signature = (subject_text.casefold(), predicate, object_text.casefold(), sentence.casefold())
    if signature in seen:
        return False
    triples.append({
        "subject": subject_text,
        "predicate": predicate,
        "object": object_text,
        "evidence": sentence,
        "confidence": confidence,
        "source": source,
    })
    seen.add(signature)
    return True


LAST_TRIPLE_EXTRACTION_STATS = {}


def object_tokens_for_verb(verb):
    objects = expand_conjunct_tokens([t for t in verb.children if t.dep_ in {"dobj", "obj", "attr", "oprd", "dative", "acomp"}])
    for child in verb.children:
        if child.dep_ == "xcomp" and child.pos_ in {"VERB", "AUX"}:
            objects.extend(expand_conjunct_tokens([t for t in child.children if t.dep_ in {"dobj", "obj", "attr", "oprd", "acomp"}]))
    return expand_conjunct_tokens(objects)


def add_rule_based_triples_for_sentence(sentence, triples, seen):
    accepted = 0
    for sent in cached_nlp(sentence).sents:
        verbs = [t for t in sent if t.pos_ in {"VERB", "AUX"} and t.dep_ in {"ROOT", "conj", "ccomp", "xcomp", "relcl"}]
        for verb in verbs:
            subjects = subject_tokens_for_verb(verb)
            if not subjects:
                continue

            direct_objects = object_tokens_for_verb(verb)
            predicate = relation_for(verb)

            for subject in subjects:
                subject_text = clean_span_for_answer(subject)

                for object_token in direct_objects:
                    object_text = clean_span_for_answer(object_token)
                    if add_triple_if_clean(triples, seen, subject_text, predicate, object_text, sentence, confidence=0.85, source="spacy_rule"):
                        accepted += 1

                for child in [t for t in verb.children if t.dep_ == "xcomp" and t.pos_ in {"VERB", "AUX"}]:
                    xcomp_predicate = normalize_space(f"{relation_for(verb)} {child.lemma_.lower()}")
                    for object_token in object_tokens_for_verb(child):
                        object_text = clean_span_for_answer(object_token)
                        if add_triple_if_clean(triples, seen, subject_text, xcomp_predicate, object_text, sentence, confidence=0.88, source="spacy_xcomp"):
                            accepted += 1

                for prep in [t for t in verb.children if t.dep_ in {"prep", "agent"}]:
                    prep_predicate = relation_for(verb, prep)
                    for object_token in [t for t in prep.children if t.dep_ == "pobj"]:
                        object_text = clean_span_for_answer(object_token)
                        if add_triple_if_clean(triples, seen, subject_text, prep_predicate, object_text, sentence, confidence=0.9, source="spacy_prep"):
                            accepted += 1

                for object_token in direct_objects:
                    if object_token.lemma_.casefold() == "debut":
                        for prep in [t for t in verb.children if t.dep_ == "prep"]:
                            for prep_object in [t for t in prep.children if t.dep_ == "pobj"]:
                                object_text = clean_span_for_answer(prep_object)
                                predicate_text = normalize_space(f"made debut {prep.lemma_.lower()}")
                                if add_triple_if_clean(triples, seen, subject_text, predicate_text, object_text, sentence, confidence=0.9, source="spacy_idiom"):
                                    accepted += 1
    return accepted


def triple_source_priority(source):
    priorities = []
    for value in str(source or "").split("+"):
        if value.startswith("spacy_frequency") or value.startswith("spacy_idiom") or value.startswith("spacy_prep"):
            priorities.append(4)
        elif value.startswith("spacy_xcomp"):
            priorities.append(3)
        elif value.startswith("spacy_rule"):
            priorities.append(2)
        else:
            priorities.append(0)
    return max(priorities or [0])


def predicate_key(predicate):
    """Build a compact relation key that merges auxiliary variants."""
    predicate = normalize_predicate(predicate)
    if predicate in {"inception", "published_in", "started_production"}:
        return "inception"
    doc = cached_nlp(predicate)
    lemmas = [
        token.lemma_.casefold()
        for token in doc
        if not token.is_punct
        and not token.is_space
        and token.lemma_.casefold() not in {"be", "do", "have"}
    ]
    return normalize_space(" ".join(lemmas)) or predicate


def triple_dedup_key(triple):
    subject = normalize_entity_boundary_text(triple.get("subject", ""), triple.get("evidence", ""))
    object_text = normalize_entity_boundary_text(triple.get("object", ""), triple.get("evidence", ""))
    return (
        canonical_phrase(subject),
        predicate_key(normalize_predicate(triple.get("predicate", ""), triple.get("object", ""), triple.get("evidence", ""))),
        canonical_phrase(object_text),
        bool(triple.get("negated")),
        bool(triple.get("attribution") or triple.get("attributed")),
    )


def merge_duplicate_triple(current, incoming):
    current_source = current.get("source", "")
    incoming_source = incoming.get("source", "")
    current_score = float(current.get("score", current.get("confidence", 0.0)) or 0.0)
    incoming_score = float(incoming.get("score", incoming.get("confidence", 0.0)) or 0.0)
    current_priority = triple_source_priority(current_source)
    incoming_priority = triple_source_priority(incoming_source)
    incoming_is_better = (
        incoming_score > current_score
        or (
            abs(incoming_score - current_score) < 1e-9
            and incoming_priority > current_priority
        )
    )

    sources = set(str(current_source).split("+")) | set(str(incoming_source).split("+"))
    sources = {source for source in sources if source}
    evidence_values = list(dict.fromkeys(
        list(current.get("evidence_list", [current.get("evidence", "")]))
        + list(incoming.get("evidence_list", [incoming.get("evidence", "")]))
    ))
    if incoming_is_better:
        for key in [
            "subject",
            "predicate",
            "object",
            "evidence",
            "subject_span",
            "object_span",
            "predicate_surface",
            "predicate_lemma",
            "relation_grounding",
            "score_features",
        ]:
            if key in incoming:
                current[key] = incoming.get(key)
    current["source"] = "+".join(sorted(sources))
    current["evidence_list"] = [value for value in evidence_values if value]
    current["duplicate_count"] = int(current.get("duplicate_count", 1)) + int(incoming.get("duplicate_count", 1))
    current["confidence"] = max(float(current.get("confidence", 0.0)), float(incoming.get("confidence", 0.0)))
    current["score"] = max(current_score, incoming_score)
    score_features = dict(current.get("score_features", {}))
    score_features["source_agreement"] = min(1.0, 0.50 + 0.25 * max(0, len(sources) - 2)) if len(sources) > 1 else 0.0
    score_features["final_score"] = float(current["score"])
    current["score_features"] = score_features
    current["negated"] = bool(current.get("negated") or incoming.get("negated"))
    current["modal"] = bool(current.get("modal") or incoming.get("modal"))
    current["attribution"] = bool(current.get("attribution") or incoming.get("attribution") or incoming.get("attributed"))
    current["attributed"] = bool(current.get("attributed") or incoming.get("attributed") or incoming.get("attribution"))
    current["modal_source"] = current.get("modal_source") or incoming.get("modal_source", "")
    current["attribution_source"] = current.get("attribution_source") or incoming.get("attribution_source", "")
    return current


def deduplicate_triples(triples):
    """Merge equivalent triples from rule-based extraction."""
    merged = {}
    order = []
    for triple in triples:
        key = triple_dedup_key(triple)
        if not key[0] or not key[1] or not key[2]:
            continue
        normalized = dict(triple)
        canonical_relation = normalize_space(normalized.get("canonical_relation", ""))
        if canonical_relation and normalized.get("open_relation") is False:
            # ``normalize_predicate`` lemmatizes canonical IDs such as
            # ``has_capital`` to ``have_capital``.  Once assembly has resolved
            # a registered relation, preserve that closed-schema ID through
            # deduplication; the observed surface remains available separately.
            normalized["predicate"] = canonical_relation
        else:
            normalized["predicate"] = normalize_predicate(
                normalized.get("predicate", ""),
                normalized.get("object", ""),
                normalized.get("evidence", ""),
            )
        normalized["evidence_list"] = list(normalized.get("evidence_list", [normalized.get("evidence", "")]))
        normalized["duplicate_count"] = int(normalized.get("duplicate_count", 1))
        if key not in merged:
            merged[key] = normalized
            order.append(key)
        else:
            merged[key] = merge_duplicate_triple(merged[key], normalized)
    return [merged[key] for key in order]


def _legacy_extract_triples_mixed_phase(segments):
    """Trích xuất các triple quan hệ từ từng câu trong tập đầu vào"""
    triples = []
    seen = set()
    stats = {
        "sentences": 0,
        "rule_accepted": 0,
    }

    for sentence in segments:
        stats["sentences"] += 1
        stats["rule_accepted"] += add_rule_based_triples_for_sentence(sentence, triples, seen)
    global LAST_TRIPLE_EXTRACTION_STATS
    before_dedup = len(triples)
    triples = deduplicate_triples(triples)
    stats["deduplicated_triples"] = before_dedup - len(triples)
    stats["total_triples"] = len(triples)
    LAST_TRIPLE_EXTRACTION_STATS = stats
    return triples


def get_last_triple_extraction_stats():
    return dict(LAST_TRIPLE_EXTRACTION_STATS)


def get_last_candidate_pipeline_stats():
    return dict(LAST_CANDIDATE_PIPELINE_STATS)


def extract_triples(segments, context_title=""):
    """Extract triples through generate -> validate -> score -> assemble."""
    print("Triple extraction: imports begin", flush=True)
    from .candidate_generation import generate_triple_candidates
    from .candidate_scoring import score_triple
    from .candidate_validation import validate_triple
    from .graph_assembly import assemble_triples

    print("Triple extraction: imports done", flush=True)
    print("Triple extraction: candidate generation begin", flush=True)
    candidates, generation_stats = generate_triple_candidates(segments, context_title=context_title)
    print(f"Triple extraction: candidate generation done; candidates={len(candidates)}", flush=True)

    validated = []
    for index, candidate in enumerate(candidates, start=1):
        validated.append(validate_triple(candidate))
        if index % 50 == 0:
            print(f"Triple extraction: validated {index}/{len(candidates)}", flush=True)
    print(f"Triple extraction: validation done; valid={sum(1 for candidate in validated if candidate.valid)}", flush=True)

    scored = []
    valid_candidates = [candidate for candidate in validated if candidate.valid]
    for index, candidate in enumerate(valid_candidates, start=1):
        scored.append(score_triple(candidate))
        if index % 50 == 0:
            print(f"Triple extraction: scored {index}/{len(valid_candidates)}", flush=True)
    print(f"Triple extraction: scoring done; scored={len(scored)}", flush=True)

    print("Triple extraction: assembly begin", flush=True)
    triples, assembly_stats = assemble_triples(scored)
    print(f"Triple extraction: assembly done; triples={len(triples)}", flush=True)

    stats = {
        "sentences": generation_stats.get("sentences", 0),
        "generated_triples": len(candidates),
        "rule_raw": generation_stats.get("rule_raw", 0),
        "rebel_enabled": generation_stats.get("rebel_enabled", False),
        "rebel_raw": generation_stats.get("rebel_raw", 0),
        "rebel_skipped_cpu": generation_stats.get("rebel_skipped_cpu", 0),
        "rebel_postprocess_errors": generation_stats.get("rebel_postprocess_errors", 0),
        "surface_rule_errors": generation_stats.get("surface_rule_errors", 0),
        "sentence_errors": generation_stats.get("sentence_errors", 0),
        "rebel_accepted": sum(1 for triple in triples if any(source.startswith("rebel") for source in str(triple.get("source", "")).split("+"))),
        "rebel_error": generation_stats.get("rebel_error", ""),
        "rebel_model": generation_stats.get("rebel_model", ""),
        "rebel_device": generation_stats.get("rebel_device", ""),
        "rule_accepted": sum(1 for triple in triples if any(source.startswith("spacy") for source in str(triple.get("source", "")).split("+"))),
        "validated_triples": sum(1 for candidate in validated if candidate.valid),
        "rejected_triples": sum(1 for candidate in validated if not candidate.valid),
        "triple_rejection_reasons": _count_candidate_reasons(validated),
        **assembly_stats,
    }

    global LAST_TRIPLE_EXTRACTION_STATS
    LAST_TRIPLE_EXTRACTION_STATS = stats
    _merge_candidate_pipeline_stats(**stats)
    return triples

ENTITY_LINK_SIM_THRESHOLD = 0.86
ENTITY_LINK_TYPE_ALIASES = {
    "GPE": "LOCATION",
    "LOC": "LOCATION",
    "FAC": "FACILITY",
    "DATE": "DATE_TIME",
    "TIME": "DATE_TIME",
    "DATETIME": "DATE_TIME",
    "CARDINAL": "NUMBER",
    "QUANTITY": "NUMBER",
    "ORDINAL": "NUMBER",
    "NORP": "GROUP",
    "NEWSPAPER": "PUBLICATION",
    "MAGAZINE": "PUBLICATION",
    "JOURNAL": "PUBLICATION",
    "YEARBOOK": "PUBLICATION",
}


def graph_type_bucket(label):
    """Chuẩn hóa nhãn entity về các nhóm loại đồ thị chung."""
    label = str(label or "CONCEPT").upper().replace(" ", "_")
    return ENTITY_LINK_TYPE_ALIASES.get(label, label or "CONCEPT")


def node_alias_texts(node):
    """Thu thập các biến thể text đại diện cho cùng một nút."""
    values = [node.get("name", ""), node.get("canonical_name", "")]
    values.extend(node.get("aliases", []))
    output = []
    for value in values:
        value = normalize_space(value)
        if value and value.casefold() not in {item.casefold() for item in output}:
            output.append(value)
    return output


def node_link_text(node):
    """Ghép text đại diện cho nút phục vụ so khớp semantic."""
    aliases = node_alias_texts(node)
    type_hint = graph_type_bucket(node.get("type"))
    parts = [type_hint] + aliases[:6]
    return normalize_space(" ; ".join(parts)) or normalize_space(node.get("name", ""))


def semantic_link_allowed(a, b):
    """Kiểm tra hai nút có được phép gộp theo liên kết semantic hay không."""
    a_type = graph_type_bucket(a.get("type"))
    b_type = graph_type_bucket(b.get("type"))

    if a_type != b_type:
        return False

    if "CONCEPT" in {a_type, b_type}:
        a_can = canonical_phrase(a.get("name", ""))
        b_can = canonical_phrase(b.get("name", ""))
        return bool(a_can and b_can and a_can == b_can)

    return True

def prefer_node_type(current_type, incoming_type):
    """Chọn kiểu nút ổn định hơn khi gộp hai nguồn nhãn khác nhau."""
    current = graph_type_bucket(current_type)
    incoming = graph_type_bucket(incoming_type)
    if current == "CONCEPT" and incoming != "CONCEPT":
        return incoming_type
    if current in {"CARDINAL", "ORDINAL"} and incoming == "DATE_TIME":
        return incoming_type
    return current_type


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
    "DATE_TIME": 0.84,
    "CONCEPT": 0.20,
}


def select_type_from_votes(votes):
    if not votes:
        return "CONCEPT"
    return max(
        votes,
        key=lambda item: (
            float(votes[item]),
            TYPE_VOTE_PRIOR.get(item, 0.50),
            graph_type_bucket(item) != "CONCEPT",
        ),
    )


def merge_type_vote_records(base, other):
    records = dict(base.get("_type_vote_records", {}) or {})
    for key, record in (other.get("_type_vote_records", {}) or {}).items():
        current = records.get(key)
        confidence = float(record.get("confidence", 0.0))
        if current is None or confidence > float(current.get("confidence", 0.0)):
            records[key] = dict(record)
    votes = {}
    if records:
        for record in records.values():
            node_type = record.get("type") or "CONCEPT"
            votes[node_type] = float(votes.get(node_type, 0.0)) + float(record.get("confidence", 0.0))
        for payload in [base, other]:
            if payload.get("_type_vote_records"):
                continue
            for node_type, vote in (payload.get("type_votes", {}) or {}).items():
                votes[node_type] = max(float(votes.get(node_type, 0.0)), float(vote))
    else:
        for payload in [base, other]:
            for node_type, vote in (payload.get("type_votes", {}) or {}).items():
                votes[node_type] = max(float(votes.get(node_type, 0.0)), float(vote))
    return records, votes


def graph_title_like(text):
    """Kiểm tra chuỗi có dáng dấp tiêu đề riêng hay tên thực thể viết hoa."""
    words = [w.strip("'\"?()[]{}.,") for w in normalize_space(text).split()]
    content = [w for w in words if w.casefold() not in {"the", "of", "and", "for", "in", "on", "at", "de", "la"}]
    return bool(content) and all(w[:1].isupper() or w.isupper() for w in content)


def merge_node_payload(base, other):
    """Gộp dữ liệu của hai nút thành một payload thống nhất."""
    merged = dict(base)
    merged["score"] = max(float(base.get("score", 0.0)), float(other.get("score", 0.0)))
    merged["aliases"] = sorted(set(base.get("aliases", [])) | set(other.get("aliases", [])) | {other.get("name", "")}, key=str.casefold)
    merged["contexts"] = list(dict.fromkeys(base.get("contexts", []) + other.get("contexts", [])))
    merged["candidate_sources"] = sorted(set(base.get("candidate_sources", [])) | set(other.get("candidate_sources", [])))
    source_counts = dict(base.get("source_counts", {}) or {})
    for source, count in (other.get("source_counts", {}) or {}).items():
        source_counts[source] = int(source_counts.get(source, 0)) + int(count)
    if source_counts:
        merged["source_counts"] = source_counts
    type_records, type_votes = merge_type_vote_records(base, other)
    if type_records:
        merged["_type_vote_records"] = type_records
    if type_votes:
        merged["type_votes"] = type_votes
        merged["type"] = select_type_from_votes(type_votes)
    else:
        merged["type"] = prefer_node_type(base.get("type"), other.get("type"))
    if len(normalize_space(other.get("name", ""))) > len(normalize_space(merged.get("name", ""))) and graph_title_like(other.get("name", "")):
        merged["name"] = other["name"]
        merged["canonical_name"] = canonical_phrase(other["name"])
        merged["id"] = canonical_id(merged["canonical_name"])
    return merged


def _legacy_entity_link_nodes_mixed_phase(nodes, threshold=ENTITY_LINK_SIM_THRESHOLD):
    """Gộp các nút ứng viên trùng lặp theo liên kết semantic dựa trên embedding."""
    clean_nodes = [dict(node) for node in nodes if normalize_space(node.get("name", ""))]
    if len(clean_nodes) < 2:
        return clean_nodes

    texts = [node_link_text(node) for node in clean_nodes]
    embeddings = embedding_model.encode(texts, convert_to_tensor=True, normalize_embeddings=True)
    sims = util.cos_sim(embeddings, embeddings).cpu().tolist()

    parent = list(range(len(clean_nodes)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    rank = [0] * len(parent)  

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if rank[ra] < rank[rb]:
                parent[ra] = rb
            elif rank[ra] > rank[rb]:
                parent[rb] = ra
            else:
                parent[rb] = ra
                rank[ra] += 1

    for i in range(len(clean_nodes)):
        for j in range(i + 1, len(clean_nodes)):
            if sims[i][j] < threshold:
                continue
            if semantic_link_allowed(clean_nodes[i], clean_nodes[j]):
                union(i, j)

    clusters = {}
    for idx, node in enumerate(clean_nodes):
        clusters.setdefault(find(idx), []).append(node)

    merged_nodes = []
    for cluster in clusters.values():
        cluster = sorted(cluster, key=lambda n: (graph_type_bucket(n.get("type")) == "CONCEPT", -float(n.get("score", 0.0)), len(n.get("name", ""))))
        merged = dict(cluster[0])
        for node in cluster[1:]:
            merged = merge_node_payload(merged, node)
        merged["aliases"] = sorted({normalize_space(a) for a in merged.get("aliases", []) if normalize_space(a)}, key=str.casefold)
        merged["contexts"] = list(dict.fromkeys(merged.get("contexts", [])))
        merged["frequency"] = len(merged["contexts"])
        merged_nodes.append(merged)
    return merged_nodes


def lexical_match_score(phrase_canonical, node):
    """Tính điểm khớp lexical giữa phrase và một nút."""
    phrase_tokens = set(phrase_canonical.split())
    if not phrase_tokens:
        return 0.0
    best_score = 0.0
    for candidate in node_alias_texts(node):
        candidate_canonical = canonical_phrase(candidate)
        node_tokens = set(candidate_canonical.split())
        if not node_tokens:
            continue
        overlap = len(phrase_tokens & node_tokens) / len(phrase_tokens | node_tokens)
        exact = 1.0 if phrase_canonical == candidate_canonical else 0.0
        containment = 0.35 if phrase_canonical in candidate_canonical or candidate_canonical in phrase_canonical else 0.0
        best_score = max(best_score, overlap + exact + containment)
    return best_score


def is_combined_argument(text):
    return bool(re.search(r"\b(?:and|or)\b|,|;", normalize_space(text), flags=re.IGNORECASE))


def exact_node_match(phrase_canonical, node):
    if not phrase_canonical:
        return False
    return any(canonical_phrase(candidate) == phrase_canonical for candidate in node_alias_texts(node))


def semantic_match_score(phrase, node):
    """Tính điểm khớp semantic giữa phrase và một nút bằng embedding."""
    phrase = normalize_space(phrase)
    if not phrase:
        return 0.0
    try:
        pair_embeddings = embedding_model.encode([phrase, node_link_text(node)], convert_to_tensor=True, normalize_embeddings=True)
        return float(util.cos_sim(pair_embeddings[0], pair_embeddings[1]).item())
    except Exception:
        return 0.0


def match_node(phrase, nodes):
    """Tìm nút phù hợp nhất cho phrase bằng khớp lexical rồi đến semantic."""
    phrase = normalize_entity_boundary_text(phrase)
    phrase_canonical = canonical_phrase(phrase)
    if is_combined_argument(phrase):
        for node in nodes:
            if exact_node_match(phrase_canonical, node):
                return node
        return None
    best = None
    best_score = 0.0

    for node in nodes:
        score = lexical_match_score(phrase_canonical, node)
        if score > best_score:
            best = node
            best_score = score
    if best_score >= 0.45:
        return best

    return None


def make_fallback_node(phrase, evidence, score=None, supporting_triple=None):
    """Tạo nút dự phòng khi phrase chưa khớp được với nút nào sẵn có."""
    phrase = normalize_entity_boundary_text(phrase, evidence)
    doc = cached_nlp(phrase)
    canonical = canonical_phrase(phrase)
    label = doc.ents[0].label_ if doc.ents else "CONCEPT"
    label = normalize_spacy_entity_label(phrase, label, evidence)
    triple_payload = supporting_triple or {}
    raw_score = triple_payload.get("score", score if score is not None else triple_payload.get("confidence", 0.60))
    inherited_score = max(0.0, min(1.0, float(raw_score if raw_score is not None else 0.60)))
    quality = node_quality_score(phrase, node_type=label)
    final_score = max(0.0, min(1.0, 0.45 * quality + 0.40 * inherited_score + 0.15))
    return {
        "id": canonical_id(canonical),
        "name": normalize_space(phrase),
        "canonical_name": canonical,
        "type": label,
        "type_votes": {label: inherited_score},
        "score": inherited_score,
        "quality_score": quality,
        "edge_support": inherited_score,
        "final_score": final_score,
        "aliases": [normalize_space(phrase)],
        "contexts": [evidence] if evidence else [],
        "candidate_sources": ["triple_fallback"],
        "source_counts": {"triple_fallback": 1},
    }


def node_payload_merge_key(node):
    """Stable key for idempotent node metadata merging."""
    aliases = tuple(sorted(normalize_space(value) for value in node.get("aliases", []) if normalize_space(value)))
    contexts = tuple(sorted(normalize_space(value) for value in node.get("contexts", []) if normalize_space(value)))
    source_counts = tuple(sorted((str(key), int(value)) for key, value in (node.get("source_counts", {}) or {}).items()))
    type_votes = tuple(sorted((str(key), round(float(value), 6)) for key, value in (node.get("type_votes", {}) or {}).items()))
    type_records = tuple(sorted(str(key) for key in (node.get("_type_vote_records", {}) or {}).keys()))
    return repr((node.get("id", ""), aliases, contexts, source_counts, type_votes, type_records))


def merge_node(graph, node):
    """Thêm hoặc cập nhật một nút vào đồ thị."""
    node_id = node["id"]
    payload_key = node_payload_merge_key(node)
    if node_id not in graph:
        node_data = dict(node)
        node_data["frequency"] = len(node_data.get("contexts", []))
        node_data["_merged_payload_keys"] = [payload_key]
        graph.add_node(node_id, **node_data)
    else:
        current = graph.nodes[node_id]
        merged_keys = set(current.get("_merged_payload_keys", []))
        should_merge_counts = payload_key not in merged_keys
        current["score"] = max(current["score"], node["score"])
        current["aliases"] = sorted(set(current["aliases"]) | set(node.get("aliases", [])), key=str.casefold)
        current["contexts"] = list(dict.fromkeys(current["contexts"] + node.get("contexts", [])))
        current["frequency"] = len(current["contexts"])
        if should_merge_counts:
            type_records, type_votes = merge_type_vote_records(current, node)
            if not type_votes and current.get("type"):
                type_votes[current.get("type")] = 0.50
            if type_records:
                current["_type_vote_records"] = type_records
            if type_votes:
                current["type_votes"] = type_votes
                current["type"] = select_type_from_votes(type_votes)
            else:
                current["type"] = prefer_node_type(current.get("type"), node.get("type"))
        current["candidate_sources"] = sorted(set(current.get("candidate_sources", [])) | set(node.get("candidate_sources", [])))
        if should_merge_counts:
            source_counts = dict(current.get("source_counts", {}) or {})
            for source, count in (node.get("source_counts", {}) or {}).items():
                source_counts[source] = int(source_counts.get(source, 0)) + int(count)
            if source_counts:
                current["source_counts"] = source_counts
            merged_keys.add(payload_key)
            current["_merged_payload_keys"] = sorted(merged_keys)
    return node_id


def _legacy_build_graph_mixed_phase(nodes, triples):
    """Xây đồ thị quan hệ từ danh sách nút và triple đã trích xuất."""
    graph = nx.MultiDiGraph()
    node_pool = entity_link_nodes(nodes)
    for node in node_pool:
        merge_node(graph, node)

    for triple in triples:
        subject_node = match_node(triple["subject"], node_pool)
        object_node = match_node(triple["object"], node_pool)
        if subject_node is None:
            subject_node = make_fallback_node(triple["subject"], triple["evidence"], supporting_triple=triple)
            linked_subject = match_node(subject_node["name"], node_pool)
            if linked_subject is not None:
                subject_node = linked_subject
            else:
                node_pool.append(subject_node)
        if object_node is None:
            object_node = make_fallback_node(triple["object"], triple["evidence"], supporting_triple=triple)
            linked_object = match_node(object_node["name"], node_pool)
            if linked_object is not None:
                object_node = linked_object
            else:
                node_pool.append(object_node)

        source = merge_node(graph, subject_node)
        target = merge_node(graph, object_node)
        edge_key = canonical_id(triple["predicate"])
        evidence_values = list(triple.get("evidence_list", [triple["evidence"]]))
        evidence_values = [value for value in evidence_values if value]
        source_values = [value for value in str(triple.get("source", "unknown")).split("+") if value]
        if source == target:
            continue
        if graph.has_edge(source, target, key=edge_key):
            edge = graph[source][target][edge_key]
            edge["weight"] += 1
            edge["evidence"] = list(dict.fromkeys(edge["evidence"] + evidence_values))
            edge["sources"] = sorted(set(edge.get("sources", [])) | set(source_values or ["unknown"]))
            edge["confidence"] = max(float(edge.get("confidence", 0.0)), float(triple["confidence"]))
        else:
            graph.add_edge(
                source,
                target,
                key=edge_key,
                predicate=triple["predicate"],
                weight=1,
                confidence=triple["confidence"],
                sources=source_values or ["unknown"],
                evidence=evidence_values or [triple["evidence"]],
            )
    return graph


def entity_link_nodes(nodes, threshold=ENTITY_LINK_SIM_THRESHOLD):
    """Cluster nodes through link candidate generation, validation, and scoring."""
    from .graph_assembly import assemble_linked_nodes

    linked_nodes, link_stats = assemble_linked_nodes(nodes, threshold=threshold)
    _merge_candidate_pipeline_stats(**link_stats)
    return linked_nodes


def build_graph(nodes, triples, topics=None):
    """Build graph from already assembled nodes/triples using graph assembly phase."""
    from .graph_assembly import assemble_graph
    from .pipeline_config import config_manifest

    graph, assembly_stats = assemble_graph(nodes, triples, topics=topics)
    graph.graph["schema"] = {
        **dict(graph.graph.get("schema", {}) or {}),
        **config_manifest(),
        "graph_origin": "raw_extractor_graph",
    }
    _merge_candidate_pipeline_stats(**assembly_stats)
    return graph


FOCUS_STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "with", "by", "from", "as",
    "be", "is", "are", "was", "were", "have", "has", "had", "do", "does", "did",
    "this", "that", "these", "those", "there", "their", "its", "also", "such", "more",
}


@lru_cache(maxsize=8192)
def focus_tokens(text):
    """Lấy các token trọng tâm dùng để so khớp với keyphrase."""
    doc = cached_nlp(text)
    return frozenset({
        token.lemma_.casefold()
        for token in doc
        if not token.is_stop
        and not token.is_punct
        and token.lemma_.casefold() not in FOCUS_STOPWORDS
        and len(token.lemma_) > 2
    })


def extract_focus_keyphrases(context_text, top_n=12):
    """Trích xuất các keyphrase trọng tâm từ văn bản ngữ cảnh."""
    context_text = normalize_space(context_text)
    if not context_text:
        return []
    try:
        pairs = keyword_model.extract_keywords(
            context_text,
            keyphrase_ngram_range=(1, 3),
            stop_words="english",
            use_mmr=True,
            diversity=0.55,
            top_n=top_n,
        )
        return [normalize_space(phrase) for phrase, score in pairs if normalize_space(phrase)]
    except Exception:
        doc = cached_nlp(context_text[:5000])
        candidates = []
        for chunk in doc.noun_chunks:
            phrase = normalize_space(chunk.text)
            if 1 <= len(phrase.split()) <= 4 and node_quality_score(phrase) >= 0.35:
                candidates.append(phrase)
        return list(dict.fromkeys(candidates))[:top_n]


def keyword_overlap_score(text, keyphrases):
    """Đo mức chồng lấn giữa text và danh sách keyphrases trọng tâm."""
    if not keyphrases:
        return 0.0
    text_key = normalize_space(text).casefold()
    text_tokens = focus_tokens(text)
    hits = 0.0
    for phrase in keyphrases:
        phrase_key = normalize_space(phrase).casefold()
        phrase_tokens = focus_tokens(phrase)
        if phrase_key and phrase_key in text_key:
            hits += 1.0
        elif phrase_tokens and text_tokens:
            overlap = len(phrase_tokens & text_tokens) / max(1, len(phrase_tokens))
            if overlap >= 0.5:
                hits += overlap
    return round(min(1.0, hits / max(1, min(len(keyphrases), 6))), 4)


def graph_centrality_scores(graph, fact_only=True):
    """Tính điểm trung tâm dựa trên fact graph thay vì topic/Levi edges."""
    if graph.number_of_nodes() == 0:
        return {}
    if fact_only:
        degree = {
            node_id: 0
            for node_id, data in graph.nodes(data=True)
            if data.get("graph_level") in {None, "entity"}
        }
        for source, target, _, edge in graph.edges(keys=True, data=True):
            if edge.get("edge_role") and edge.get("edge_role") != "fact_relation":
                continue
            if source in degree and target in degree:
                degree[source] += 1
                degree[target] += 1
        for edge in graph.graph.get("literal_edges", []):
            source = edge.get("source")
            if source in degree:
                degree[source] += 1
        max_degree = max(degree.values()) if degree else 1
        return {node_id: (value / max_degree if max_degree else 0.0) for node_id, value in degree.items()}
    degree = dict(graph.degree())
    max_degree = max(degree.values()) if degree else 1
    return {node_id: (value / max_degree if max_degree else 0.0) for node_id, value in degree.items()}


def edge_focus_penalty(subject, object_data):
    """Tính mức phạt cho cạnh nếu subject/object quá chung chung hoặc lệch thời gian."""
    penalty = 0.0
    object_type = graph_type_bucket(object_data.get("type"))
    subject_type = graph_type_bucket(subject.get("type"))
    if object_type == "DATE_TIME" or subject_type == "DATE_TIME":
        penalty += 0.18
    for node in [subject, object_data]:
        name = normalize_space(node.get("name", ""))
        quality = float(node.get("quality_score", node_quality_score(name, node_type=node.get("type"))))
        if name.casefold() in GENERIC_CONCEPTS or quality < 0.45:
            penalty += 0.12
    return penalty


def rank_edges(graph, context_text=None, focus_keyphrases=None):
    """Xếp hạng các cạnh theo độ mạnh, độ trung tâm và độ phù hợp ngữ cảnh."""
    from .provenance import provenance_fields

    focus_keyphrases = focus_keyphrases if focus_keyphrases is not None else extract_focus_keyphrases(context_text or "")
    centrality = graph_centrality_scores(graph)
    output = []
    for source, target, key, edge in graph.edges(keys=True, data=True):
        if edge.get("edge_role") and edge.get("edge_role") != "fact_relation":
            continue
        if graph.nodes[source].get("graph_level") != "entity" or graph.nodes[target].get("graph_level") not in {None, "entity"}:
            continue
        if edge.get("mcq_target_eligible") is False:
            continue
        subject = graph.nodes[source]
        object_data = graph.nodes[target]
        edge_quality = max(0.0, min(1.0, float(edge.get("score", edge.get("confidence", 0.0)) or 0.0)))
        claim_questionability = max(0.0, min(1.0, float(edge.get("questionability_score", edge_quality) or 0.0)))
        centrality_score = (centrality.get(source, 0.0) + centrality.get(target, 0.0)) / 2
        source_agreement = min(1.0, max(0.0, (len(edge.get("sources", []) or []) - 1) * 0.35))
        focus_text = " ".join([
            subject.get("name", ""),
            edge.get("predicate", ""),
            object_data.get("name", ""),
            " ".join(edge.get("evidence", [])[:1]),
        ])
        keyword_score = keyword_overlap_score(focus_text, focus_keyphrases)
        penalty = edge_focus_penalty(subject, object_data)
        focus_score = (
            0.45 * claim_questionability
            + 0.25 * edge_quality
            + 0.20 * keyword_score
            + 0.05 * centrality_score
            + 0.05 * source_agreement
            - penalty
        )
        focus_score = max(0.0, min(1.0, focus_score))
        output.append({
            "id": edge.get("id", edge.get("claim_id", "")) or f"{source}__{key}__{target}",
            "source": source,
            "target": target,
            "key": key,
            "subject": subject["name"],
            "subject_type": subject["type"],
            "subject_aliases": subject["aliases"],
            "predicate": edge["predicate"],
            "object": object_data["name"],
            "object_type": object_data["type"],
            "evidence": edge["evidence"][0],
            "sources": edge.get("sources", []),
            "negated": bool(edge.get("negated")),
            "modal": bool(edge.get("modal")),
            "modal_source": edge.get("modal_source", ""),
            "attribution": bool(edge.get("attribution") or edge.get("attributed")),
            "attributed": bool(edge.get("attributed") or edge.get("attribution")),
            "attribution_source": edge.get("attribution_source", ""),
            "predicate_surface": edge.get("predicate_surface", ""),
            "predicate_lemma": edge.get("predicate_lemma", ""),
            "relation_grounding": edge.get("relation_grounding", {}),
            "subject_span": edge.get("subject_span"),
            "object_span": edge.get("object_span"),
            "score": round(edge_quality, 4),
            "claim_id": edge.get("claim_id", ""),
            "claim_status": edge.get("claim_status", ""),
            "questionability_score": round(float(claim_questionability), 4),
            "claim_reasons": edge.get("claim_reasons", []),
            "focus_score": round(focus_score, 4),
            "edge_quality": round(float(edge_quality), 4),
            "source_agreement": round(float(source_agreement), 4),
            "centrality_score": round(float(centrality_score), 4),
            "keyword_overlap": round(float(keyword_score), 4),
            "focus_penalty": round(float(penalty), 4),
            "focus_keyphrases": focus_keyphrases,
            "evidence_list": list(edge.get("evidence", []) or []),
            **provenance_fields(edge),
        })
    for edge in graph.graph.get("literal_edges", []):
        if edge.get("mcq_target_eligible") is False:
            continue
        source = edge.get("source")
        if source not in graph.nodes:
            continue
        subject = graph.nodes[source]
        object_data = {
            "name": edge.get("object", ""),
            "type": edge.get("object_type", "DATE_TIME"),
            "score": float(edge.get("score", edge.get("confidence", 0.0))),
            "quality_score": 1.0,
        }
        edge_quality = max(0.0, min(1.0, float(edge.get("score", edge.get("confidence", 0.0)) or 0.0)))
        claim_questionability = max(0.0, min(1.0, float(edge.get("questionability_score", edge_quality) or 0.0)))
        centrality_score = centrality.get(source, 0.0)
        source_agreement = min(1.0, max(0.0, (len(edge.get("sources", []) or []) - 1) * 0.35))
        focus_text = " ".join([
            subject.get("name", ""),
            edge.get("predicate", ""),
            object_data.get("name", ""),
            " ".join(edge.get("evidence", [])[:1]),
        ])
        keyword_score = keyword_overlap_score(focus_text, focus_keyphrases)
        penalty = edge_focus_penalty(subject, object_data)
        focus_score = (
            0.45 * claim_questionability
            + 0.25 * edge_quality
            + 0.20 * keyword_score
            + 0.05 * centrality_score
            + 0.05 * source_agreement
            - penalty
        )
        focus_score = max(0.0, min(1.0, focus_score))
        output.append({
            "id": edge.get("id", edge.get("claim_id", "")) or f"{source}__{edge.get('key', edge.get('predicate', 'literal'))}",
            "source": source,
            "target": edge.get("target", ""),
            "key": edge.get("key", edge.get("predicate", "")),
            "subject": subject["name"],
            "subject_type": subject["type"],
            "subject_aliases": subject["aliases"],
            "predicate": edge["predicate"],
            "object": object_data["name"],
            "object_type": object_data["type"],
            "literal": True,
            "literal_value_type": edge.get("literal_value_type", ""),
            "evidence": edge["evidence"][0] if edge.get("evidence") else "",
            "sources": edge.get("sources", []),
            "negated": bool(edge.get("negated")),
            "modal": bool(edge.get("modal")),
            "modal_source": edge.get("modal_source", ""),
            "attribution": bool(edge.get("attribution") or edge.get("attributed")),
            "attributed": bool(edge.get("attributed") or edge.get("attribution")),
            "attribution_source": edge.get("attribution_source", ""),
            "predicate_surface": edge.get("predicate_surface", ""),
            "predicate_lemma": edge.get("predicate_lemma", ""),
            "relation_grounding": edge.get("relation_grounding", {}),
            "subject_span": edge.get("subject_span"),
            "object_span": edge.get("object_span"),
            "score": round(edge_quality, 4),
            "claim_id": edge.get("claim_id", ""),
            "claim_status": edge.get("claim_status", ""),
            "questionability_score": round(float(claim_questionability), 4),
            "claim_reasons": edge.get("claim_reasons", []),
            "focus_score": round(focus_score, 4),
            "edge_quality": round(float(edge_quality), 4),
            "source_agreement": round(float(source_agreement), 4),
            "centrality_score": round(float(centrality_score), 4),
            "keyword_overlap": round(float(keyword_score), 4),
            "focus_penalty": round(float(penalty), 4),
            "focus_keyphrases": focus_keyphrases,
            "evidence_list": list(edge.get("evidence", []) or []),
            **provenance_fields(edge),
        })
    return sorted(output, key=lambda item: item.get("focus_score", item["score"]), reverse=True)


def graph_to_dict(graph):
    """Chuyển đồ thị sang cấu trúc dict để serialize dễ dàng.

    Topic membership edges are keyword-derived, carry no evidence, and are
    skipped by every traversal that matters -- yet they made up 72.9% of the
    serialized edge list.  They are emitted as a compact ``topic_index`` instead
    so the edge list holds only edges a question can actually be built from.
    """
    from .pipeline_config import get_pipeline_config

    inline_topics = bool(
        (get_pipeline_config().get("graph", {}) or {}).get("topic_edges_in_main_list", False)
    )

    edges = []
    topic_index = {}
    for source, target, key, data in graph.edges(keys=True, data=True):
        payload = {"source": source, "target": target, "key": key, **data}
        if not inline_topics and data.get("edge_role") == "topic_membership":
            topic_index.setdefault(target, []).append({
                "entity": source,
                "confidence": data.get("confidence"),
                "score": data.get("score"),
            })
            continue
        edges.append(payload)

    return {
        "schema": dict(graph.graph.get("schema", {}) or {}),
        "nodes": [{"id": node_id, **{key: value for key, value in data.items() if not str(key).startswith("_")}} for node_id, data in graph.nodes(data=True)],
        "edges": edges + list(graph.graph.get("literal_edges", [])),
        "topic_index": topic_index,
    }


def predicate_supported_by_evidence(predicate, evidence):
    """Compatibility wrapper around the shared semantic relation registry."""
    from .semantic_validation import predicate_supported_by_evidence as supports

    return supports(predicate, evidence)


def graph_quality_metrics(graph):
    """Return model-free diagnostics that travel with each graph export."""
    structural_edges = list(graph.edges(keys=True, data=True))
    literal_edges = list(graph.graph.get("literal_edges", []))
    fact_structural_edges = [
        edge
        for _, _, _, edge in structural_edges
        if not edge.get("edge_role") or edge.get("edge_role") == "fact_relation"
    ]
    all_edges = fact_structural_edges + literal_edges
    node_count = graph.number_of_nodes()
    edge_count = len(all_edges)
    entity_node_ids = [
        node_id
        for node_id, node in graph.nodes(data=True)
        if node.get("graph_level") in {None, "entity"}
    ]
    entity_node_count = len(entity_node_ids)
    fact_graph = nx.Graph()
    fact_graph.add_nodes_from(entity_node_ids)
    for source, target, _, edge in structural_edges:
        if edge.get("edge_role") and edge.get("edge_role") != "fact_relation":
            continue
        if source in fact_graph and target in fact_graph:
            fact_graph.add_edge(source, target)
    literal_sources = {edge.get("source") for edge in literal_edges if edge.get("source") in fact_graph}

    type_distribution = {}
    node_level_distribution = {}
    for _, node in graph.nodes(data=True):
        node_type = str(node.get("type") or "CONCEPT")
        type_distribution[node_type] = type_distribution.get(node_type, 0) + 1
        node_level = str(node.get("graph_level") or "entity")
        node_level_distribution[node_level] = node_level_distribution.get(node_level, 0) + 1

    relation_distribution = {}
    edge_role_distribution = {}
    suspicious_relations = 0
    low_score_edges = 0
    grounded_edges = 0
    evidence_supported_edges = 0
    edge_scores = []
    for _, _, _, edge in structural_edges:
        role = str(edge.get("edge_role") or "fact_relation")
        edge_role_distribution[role] = edge_role_distribution.get(role, 0) + 1
    if literal_edges:
        edge_role_distribution["literal"] = edge_role_distribution.get("literal", 0) + len(literal_edges)
    suspicious_keys = {
        "be unlike", "unlike", "be similar to", "different from", "compare to", "begin", "start",
    }
    for edge in all_edges:
        evidence = " ".join(edge.get("evidence", []) or [])
        predicate = normalize_predicate(edge.get("predicate", ""), edge.get("object", ""), evidence)
        relation_distribution[predicate] = relation_distribution.get(predicate, 0) + 1
        score = float(edge.get("score", edge.get("confidence", 0.0)) or 0.0)
        edge_scores.append(score)
        if score < 0.50:
            low_score_edges += 1
        if edge.get("subject_span") is not None and (edge.get("object_span") is not None or edge.get("literal")):
            grounded_edges += 1
        from .semantic_validation import relation_evidence_support, relation_frame_rejection_reason

        frame_reason = relation_frame_rejection_reason(
            predicate,
            edge.get("subject", ""),
            edge.get("object", ""),
            evidence,
            source=edge.get("source", ""),
            features=edge,
        )
        predicate_suspicious = canonical_phrase(predicate.replace("_", " ")) in suspicious_keys or bool(frame_reason)
        if predicate_suspicious:
            suspicious_relations += 1
        semantic_supported, _, _ = relation_evidence_support({
            "subject": edge.get("subject", ""),
            "predicate": predicate,
            "object": edge.get("object", ""),
            "evidence": evidence,
        })
        if predicate_supported_by_evidence(predicate, evidence) and semantic_supported:
            evidence_supported_edges += 1
        elif not predicate_suspicious:
            suspicious_relations += 1

    if node_count:
        components = list(nx.connected_components(graph.to_undirected()))
        isolated = sum(1 for node_id in graph.nodes if graph.degree(node_id) == 0 and node_id not in literal_sources)
        largest_component_ratio = max((len(component) for component in components), default=0) / node_count
        typed_ratio = sum(count for node_type, count in type_distribution.items() if node_type != "CONCEPT") / node_count
    else:
        components = []
        isolated = 0
        largest_component_ratio = 0.0
        typed_ratio = 0.0
    if entity_node_count:
        fact_components = list(nx.connected_components(fact_graph))
        fact_component_count = len(fact_components)
        fact_largest_component_ratio = max((len(component) for component in fact_components), default=0) / entity_node_count
        fact_isolated = sum(
            1
            for node_id in entity_node_ids
            if fact_graph.degree(node_id) == 0 and node_id not in literal_sources
        )
        entity_type_distribution = {}
        for node_id in entity_node_ids:
            node_type = str(graph.nodes[node_id].get("type") or "CONCEPT")
            entity_type_distribution[node_type] = entity_type_distribution.get(node_type, 0) + 1
        entity_typed_ratio = sum(count for node_type, count in entity_type_distribution.items() if node_type != "CONCEPT") / entity_node_count
    else:
        fact_component_count = 0
        fact_largest_component_ratio = 0.0
        fact_isolated = 0
        entity_type_distribution = {}
        entity_typed_ratio = 0.0

    reliable_edge_ratio = 1.0 - (low_score_edges / edge_count) if edge_count else 0.0
    clean_relation_ratio = 1.0 - (suspicious_relations / edge_count) if edge_count else 0.0
    endpoint_grounded_ratio = grounded_edges / edge_count if edge_count else 0.0
    relation_evidence_supported_ratio = evidence_supported_edges / edge_count if edge_count else 0.0
    quality_score = (
        0.25 * fact_largest_component_ratio
        + 0.20 * entity_typed_ratio
        + 0.20 * reliable_edge_ratio
        + 0.20 * relation_evidence_supported_ratio
        + 0.15 * endpoint_grounded_ratio
    ) if entity_node_count and edge_count else 0.0

    return {
        "quality_score": round(quality_score, 4),
        "node_count": node_count,
        "entity_node_count": entity_node_count,
        "edge_count": edge_count,
        "fact_edge_count": edge_count,
        "literal_edge_count": len(literal_edges),
        "component_count": len(components),
        "fact_component_count": fact_component_count,
        "largest_component_ratio": round(largest_component_ratio, 4),
        "fact_largest_component_ratio": round(fact_largest_component_ratio, 4),
        "isolated_node_count": isolated,
        "fact_isolated_entity_count": fact_isolated,
        "typed_node_ratio": round(typed_ratio, 4),
        "entity_typed_node_ratio": round(entity_typed_ratio, 4),
        "low_score_edge_count": low_score_edges,
        "suspicious_relation_count": suspicious_relations,
        "endpoint_grounded_ratio": round(endpoint_grounded_ratio, 4),
        "relation_evidence_supported_ratio": round(relation_evidence_supported_ratio, 4),
        "mean_edge_score": round(sum(edge_scores) / len(edge_scores), 4) if edge_scores else 0.0,
        "type_distribution": dict(sorted(type_distribution.items())),
        "entity_type_distribution": dict(sorted(entity_type_distribution.items())),
        "node_level_distribution": dict(sorted(node_level_distribution.items())),
        "edge_role_distribution": dict(sorted(edge_role_distribution.items())),
        "relation_distribution": dict(sorted(relation_distribution.items())),
    }
