"""Question generation and answer-side validation."""

from .runtime import json, nlp, re
from .preprocess import normalize_space
from .graph_builder import (
    align_span_to_evidence,
    canonical_phrase,
    is_scientific_unit_like,
    node_quality_score,
    normalize_spacy_entity_label,
    publication_type_from_context,
    PUBLICATION_TYPES,
)
from .qwen import call_qwen
from .text_utils import PHRASE_STRIP_CHARS, is_title_like_name
from .question_plan import QUESTION_GENERATION_SYSTEM_PROMPT

QUESTION_SYSTEM_PROMPT = QUESTION_GENERATION_SYSTEM_PROMPT

TECHNICAL_LABEL_WORDS = {"ORG", "GPE", "LOC", "FAC", "NORP", "DATE", "TIME", "CARDINAL", "CONCEPT", "PERSON"}
FUNCTION_WORDS = {"the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "with", "by", "from", "as"}
WEAK_ANSWER_WORDS = {
    "it", "itself", "this", "that", "these", "those", "they", "them", "their", "its",
    "he", "she", "him", "her", "who", "which", "what", "where", "when",
}
WEAK_ANSWER_PREFIXES = (
    "this ", "that ", "these ", "those ", "its ", "their ", "some of", "one of", "many of",
    "the same", "a number of", "the absence of anything else",
)
PERSON_FALSE_POSITIVE_WORDS = {
    "selection", "evolution", "science", "philosophy", "theory", "book", "movement",
    "garden", "party", "state", "city", "country", "company", "university", "hospital",
}
FREQUENCY_LITERAL_PATTERN = re.compile(
    r"\b(?:daily|weekly|monthly|quarterly|yearly|annually|biweekly|bimonthly|semiannually|"
    r"twice\s+(?:a\s+)?(?:day|week|month|year)|once\s+(?:a\s+)?(?:day|week|month|year)|"
    r"every\s+(?:day|week|month|year))\b"
)


def contains_technical_label(question):
    """Kiểm tra câu hỏi có chứa nhãn kỹ thuật như ORG, GPE, LOC hay không."""
    if any(re.search(rf"\b{label}\b", question) for label in TECHNICAL_LABEL_WORDS):
        return True
    return bool(re.search(r"\b(?:edge|predicate|relation|graph\s+label)\b", question, flags=re.IGNORECASE))


def is_probable_person_name(text):
    """Ước lượng chuỗi có phải tên người hợp lệ hay không."""
    words = normalize_space(text).split()
    if not (2 <= len(words) <= 5):
        return False
    lowered = {word.casefold().strip(".,;:!?()[]{}") for word in words}
    if lowered & PERSON_FALSE_POSITIVE_WORDS:
        return False
    if any(word.casefold() in {"of", "the", "and", "for", "in", "on", "at"} for word in words):
        return False
    return all(word[:1].isupper() for word in words if word)


def infer_fine_answer_type(answer, coarse_type="CONCEPT", question="", evidence=""):
    """Suy luận kiểu trả lời tinh vi từ câu hỏi, nhãn NER thô, và bằng chứng."""
    answer = normalize_space(answer)
    key = answer.casefold()
    qkey = normalize_space(question).casefold()
    coarse_type = normalize_spacy_entity_label(answer, coarse_type)

    # Graph plans use canonical schema labels while spaCy uses shorter labels.
    # Preserve both vocabularies here; otherwise LOCATION/ORGANIZATION silently
    # fall through to CONCEPT during the post-stem distractor stage.
    coarse_type = {
        "LOCATION": "LOC",
        "ORGANIZATION": "ORG",
        "FACILITY": "FAC",
        "GROUP": "NORP",
        "DATETIME": "DATE_TIME",
        "NUMBER": "CARDINAL",
    }.get(str(coarse_type or "").upper(), coarse_type)

    if is_scientific_unit_like(answer):
        return "CONCEPT"
    if coarse_type in {"DATE", "TIME", "DATE_TIME"} and FREQUENCY_LITERAL_PATTERN.search(key):
        return "DATE_TIME"
    publication_type = publication_type_from_context(answer, evidence or question)
    if publication_type:
        return publication_type
    if is_title_like_name(answer, normalize_space) and re.search(
        r"\b(university|college|institute|academy|school|agency|company|corporation|department)\b",
        key,
    ):
        return "ORG"
    if re.fullmatch(r"\d{3,4}", answer) or coarse_type in {"DATE", "TIME"}:
        return "DATE_TIME"
    if re.fullmatch(r"\d+(?:\.\d+)?", answer) or coarse_type in {"CARDINAL", "QUANTITY", "PERCENT", "MONEY", "ORDINAL"}:
        return "NUMBER"
    if coarse_type == "FAC" or re.search(r"\b(library|building|stadium|hospital|museum|school|hall|center|centre|station)\b", key):
        return "FACILITY"
    if coarse_type in {"WORK_OF_ART", "PRODUCT", "EVENT"}:
        return coarse_type
    if coarse_type == "PERSON" or (
        coarse_type in {"CONCEPT", "NORP", ""} and is_probable_person_name(answer)
    ):
        return "PERSON"

    if re.search(r"\bwhich\s+(body of water|ocean|sea|river|lake)\b", qkey):
        return "BODY_OF_WATER"
    if re.search(r"\bwhich\s+(award|prize|medal|honor)\b", qkey):
        return "AWARD"
    if re.search(r"\bwhich\s+(architectural style|style)\b", qkey):
        return "ARCHITECTURAL_STYLE"
    if re.search(r"\bwhich\s+(religion|faith)\b", qkey):
        return "RELIGION"

    if re.search(r"\b(ocean|sea|river|lake|gulf|bay|strait|canal)\b", key):
        return "BODY_OF_WATER"
    if re.search(r"\b(prizes?|awards?|medals?|honou?rs?|fellowships?)\b", key):
        return "AWARD"
    if re.search(r"\b(gothic|romanesque|baroque|renaissance|modernist|neoclassical|architecture|style|art deco)\b", key):
        return "ARCHITECTURAL_STYLE"
    if re.search(r"\b(islam|christianity|buddhism|hinduism|judaism)\b", key):
        return "RELIGION"
    if re.search(r"\b(hospital|room|hall|palace|chapel|tower|bridge|building|center|centre|library|stadium|museum|school|station)\b", key):
        return "FACILITY"
    if re.search(r"\b(empire|kingdom|dynasty|tribe|people|community|army|group|nation|brethren)\b", key):
        return "GROUP"
    if re.search(r"\b(register|selection|evolution|theory|concept|field|process|phenomenon|energy|system|machine|language)\b", key):
        return "CONCEPT"

    if coarse_type in {"GPE", "LOC"}:
        return "LOCATION"
    if coarse_type == "FAC":
        return "FACILITY"
    if coarse_type == "NORP":
        return "GROUP"
    if coarse_type == "ORG":
        return "ORG"
    return "CONCEPT"

def refine_answer_type(answer, answer_type, evidence):
    """Keep a coarse visible type, but avoid obvious spaCy false positives."""
    fine = infer_fine_answer_type(answer, answer_type, evidence=evidence)
    if fine == "PERSON":
        return "PERSON"
    if fine == "DATE_TIME":
        return "DATE"
    if fine == "NUMBER":
        return "CARDINAL"
    if fine == "BODY_OF_WATER":
        return "BODY_OF_WATER"
    if fine == "AWARD":
        return "AWARD"
    if fine == "ARCHITECTURAL_STYLE":
        return "ARCHITECTURAL_STYLE"
    if fine == "RELIGION":
        return "RELIGION"
    if fine in PUBLICATION_TYPES:
        return fine
    if fine == "FACILITY":
        return "FAC"
    if fine == "GROUP":
        return "GROUP"
    if fine == "LOCATION":
        return "LOC"
    if fine == "CONCEPT" and answer_type in {"ORG", "GPE", "LOC", "FAC"}:
        return "CONCEPT"
    return answer_type


def expected_answer_type_from_question(question):
    """Suy ra kiểu đáp án mà câu hỏi đang yêu cầu."""
    question_key = normalize_space(question).casefold()
    first_word = question_key.split()[0] if question_key else ""

    if first_word == "who" or re.search(r"\bwhich\s+(person|individual|actor|actress|director|scientist|philosopher|author|writer|mathematician|physicist|leader|artist|composer|politician)\b", question_key):
        return "PERSON"
    if re.search(r"\b(?:what|which)\s+(body of water|ocean|sea|river|lake)\b", question_key):
        return "BODY_OF_WATER"
    if first_word == "where" or re.search(r"\b(?:what|which)\s+(city|country|place|location|region|continent|geographical place)\b", question_key):
        return "LOCATION"
    if first_word == "when" or re.search(r"\b(?:what|which)\s+(year|date|period|century|month)\b", question_key):
        return "DATE_TIME"
    if re.search(r"\bhow\s+often\b|\bhow\s+frequently\b", question_key):
        return "DATE_TIME"
    if re.search(r"\b(?:what|which)\s+(award|prize|medal|honou?r)\b", question_key):
        return "AWARD"
    if re.search(r"\bwhich\s+(publication|newspaper|paper|magazine|journal|yearbook|outlet)\b", question_key):
        if "newspaper" in question_key or re.search(r"\bpaper\b", question_key):
            return "NEWSPAPER"
        if "magazine" in question_key:
            return "MAGAZINE"
        if "journal" in question_key:
            return "JOURNAL"
        if "yearbook" in question_key:
            return "YEARBOOK"
        return "PUBLICATION"
    if re.search(r"\bwhich\s+(architectural style|style)\b", question_key):
        return "ARCHITECTURAL_STYLE"
    if re.search(r"\bwhich\s+(religion|faith)\b", question_key):
        return "RELIGION"
    if re.search(r"\b(?:what|which)\s+(hospital|building|facility|landmark|room|hall|bridge)\b", question_key):
        return "FACILITY"
    if re.search(r"\bwhich\s+(group|people|kingdom|empire|dynasty|army|community|nation)\b", question_key):
        return "GROUP"
    if re.search(r"\b(?:what|which)\s+(organization|organisation|company|institution|university|agency|network|studio|band|label|publisher)\b", question_key):
        return "ORG"
    if re.search(r"\bwhich\s+(concept|evolutionary concept|type|object|action|condition|reason|media format|control|register|process|system|field)\b", question_key):
        return "CONCEPT"
    return None


def answer_type_satisfies_expected(fine_type, expected_type):
    """Kiểm tra kiểu trả lời suy ra có phù hợp với kiểu kỳ vọng hay không."""
    if expected_type is None:
        return True
    allowed = {
        "PERSON": {"PERSON"},
        "LOCATION": {"LOCATION", "FACILITY", "BODY_OF_WATER"},
        "BODY_OF_WATER": {"BODY_OF_WATER"},
        "DATE_TIME": {"DATE_TIME"},
        "ORG": {"ORG"},
        "FACILITY": {"FACILITY"},
        "GROUP": {"GROUP", "RELIGION"},
        "RELIGION": {"RELIGION"},
        "AWARD": {"AWARD"},
        "ARCHITECTURAL_STYLE": {"ARCHITECTURAL_STYLE"},
        "PUBLICATION": {"PUBLICATION", "NEWSPAPER", "MAGAZINE", "JOURNAL", "YEARBOOK"},
        "NEWSPAPER": {"NEWSPAPER"},
        "MAGAZINE": {"MAGAZINE"},
        "JOURNAL": {"JOURNAL"},
        "YEARBOOK": {"YEARBOOK"},
        "CONCEPT": {"CONCEPT", "WORK_OF_ART", "PRODUCT", "EVENT"},
    }
    return fine_type in allowed.get(expected_type, {expected_type})


def is_weak_answer_span(text, answer_type="CONCEPT"):
    """Loại các span đáp án quá mơ hồ, chung chung hoặc kém tự nhiên."""
    text = normalize_space(text).strip(" .,:;!?\"'")
    key = text.casefold()
    words = key.split()
    if not text or key in WEAK_ANSWER_WORDS:
        return True
    if node_quality_score(text, node_type=answer_type) < 0.35:
        return True
    if any(key.startswith(prefix) for prefix in WEAK_ANSWER_PREFIXES):
        return True
    if words and (words[0] in FUNCTION_WORDS and len(words) == 1):
        return True
    if words and words[-1] in FUNCTION_WORDS:
        return True

    if answer_type in {"CONCEPT", "FIELD_OR_CONCEPT"}:
        if len(words) > 7:
            return True
        doc = nlp(text)
        content_tokens = [token for token in doc if not token.is_stop and not token.is_punct]
        if not content_tokens:
            return True
        if any(token.pos_ in {"VERB", "AUX", "PRON"} for token in content_tokens):
            return True
        if any(token.text.casefold() in WEAK_ANSWER_WORDS for token in doc):
            return True
    return False

def is_good_answer_candidate(text, answer_type, evidence):
    """Đánh giá sơ bộ một chuỗi có đủ tốt để làm đáp án hay không."""
    fine_type = infer_fine_answer_type(text, answer_type, evidence=evidence)
    if is_weak_answer_span(text, fine_type):
        return False
    doc = nlp(text)
    if fine_type == "CONCEPT":
        if len(text.split()) > 6:
            return False
        if any(t.dep_ == "det" for t in doc[:1]):
            return False
        if sum(t.pos_ in {"NOUN", "PROPN"} for t in doc) == 0:
            return False
    return True


def is_answerable_object(predicate, object_value, object_type, evidence):
    """Kiểm tra object của cạnh có thể dùng làm đáp án hay không."""
    if not is_good_answer_candidate(object_value, object_type, evidence):
        return False
    fine = infer_fine_answer_type(object_value, object_type, evidence=evidence)
    if fine in {"CONCEPT"} and node_quality_score(object_value, node_type=fine) < 0.35:
        return False
    return True


STATIC_CONTEXT_TYPES = {"PERSON", "ORG", "LOCATION", "BODY_OF_WATER", "FACILITY", "DATE_TIME", "NUMBER", "AWARD", "RELIGION", "ARCHITECTURAL_STYLE", "GROUP"}
CLEAR_RELATION_HINTS = {
    "discover", "found", "invent", "create", "write", "win", "develop", "lead", "establish", "build",
    "join", "sign", "rule", "open", "launch", "publish", "argue", "praise", "identify", "define",
    "locate", "situate", "flow", "empty", "consist", "include", "become", "use", "call", "name",
    "publication frequency", "part", "house", "complete", "near", "proximity", "divide", "alias",
}


def relation_is_clear(predicate):
    """Kiểm tra quan hệ có đủ rõ để tạo câu hỏi tự nhiên hay không."""
    pred = canonical_phrase(predicate).casefold()
    return any(pred.startswith(hint) or f" {hint}" in f" {pred}" for hint in CLEAR_RELATION_HINTS)


def context_side_is_informative(value, value_type, evidence):
    """Đánh giá phía ngữ cảnh có đủ thông tin để đặt phía còn lại làm đáp án."""
    fine = infer_fine_answer_type(value, value_type, evidence=evidence)
    if fine in STATIC_CONTEXT_TYPES and is_good_answer_candidate(value, value_type, evidence):
        return True
    words = normalize_space(value).split()
    if 1 <= len(words) <= 10 and node_quality_score(value, node_type=fine) >= 0.35:
        return True
    return 2 <= len(words) <= 12 and not is_weak_answer_span(value, fine)


def answer_side_score(answer, answer_type, context, context_type, predicate, evidence, preferred_object=False):
    """Chấm điểm một phía của cạnh với vai trò ứng viên đáp án."""
    if not is_good_answer_candidate(answer, answer_type, evidence):
        return -1.0
    fine = infer_fine_answer_type(answer, answer_type, evidence=evidence)
    weak_answer = is_weak_answer_span(answer, fine)
    if weak_answer and fine in {"PERSON", "DATE_TIME", "LOCATION", "ORG", "FACILITY"}:
        return -1.0

    score = 0.0
    if context_side_is_informative(context, context_type, evidence):
        score += 0.6
    elif relation_is_clear(predicate):
        score += 0.15
    else:
        return -1.0

    if fine in STATIC_CONTEXT_TYPES:
        score += 1.2
    if fine != "CONCEPT":
        score += 0.4
    if not weak_answer and 1 <= len(normalize_space(answer).split()) <= 6:
        score += 0.3
    if relation_is_clear(predicate):
        score += 0.5
    if preferred_object:
        score += 0.25
    context_fine = infer_fine_answer_type(context, context_type, evidence=evidence)
    if not preferred_object and context_fine in STATIC_CONTEXT_TYPES:
        score += 0.45
    return score


def choose_answer_side(edge):
    locked_answer = normalize_space(edge.get("locked_answer", ""))
    if locked_answer:
        return (
            locked_answer,
            normalize_space(edge.get("locked_answer_type", ""))
            or edge.get("object_type", "CONCEPT"),
            list(edge.get("locked_answer_aliases", []) or []),
        )
    """Chọn phía của cạnh làm đáp án dựa trên chấm điểm và tính khả dụng."""
    subject = edge["subject"]
    object_value = edge["object"]
    subject_type = edge["subject_type"]
    object_type = edge["object_type"]
    predicate = edge.get("predicate", "")
    evidence = edge["evidence"]

    candidates = []
    object_score = answer_side_score(
        object_value, object_type, subject, subject_type, predicate, evidence, preferred_object=True
    )
    if edge.get("literal") and object_score >= 0:
        return object_value, object_type, []
    predicate_key = normalize_space(predicate).casefold().replace(" ", "_")
    if predicate_key in {"instance_of", "subclass_of"} and object_score >= 0:
        object_fine = infer_fine_answer_type(object_value, object_type, evidence=evidence)
        object_doc = nlp(object_value)
        object_has_verb = any(token.pos_ in {"VERB", "AUX"} for token in object_doc if not token.is_stop)
        subject_key = normalize_space(subject).casefold()
        subject_is_descriptor = (
            subject_key.startswith(("the ", "a ", "an "))
            or bool(re.search(r"\b(?:oldest|youngest|first|second|third|fourth|fifth|sixth|another)\b", subject_key))
        )
        if (
            object_fine in STATIC_CONTEXT_TYPES
            and not object_has_verb
            and not is_weak_answer_span(object_value, object_fine)
            and (subject_is_descriptor or is_title_like_name(object_value, normalize_space))
        ):
            return object_value, object_type, []
    if object_score >= 0:
        candidates.append((object_score, object_value, object_type, []))

    subject_score = answer_side_score(
        subject, subject_type, object_value, object_type, predicate, evidence, preferred_object=False
    )
    if subject_score >= 0:
        candidates.append((subject_score, subject, subject_type, edge.get("subject_aliases", [])))

    if not candidates:
        raise ValueError("Edge kh?ng c? answer span t?t ? c? subject/object.")

    candidates.sort(key=lambda item: item[0], reverse=True)
    _, answer, answer_type, aliases = candidates[0]
    return answer, answer_type, aliases

QUESTION_VAGUE_PATTERNS = [
    r"\bsome\s+(?:of\s+the\s+)?\w+",
    r"\bmany\b",
    r"\bthey\b",
    r"\btheir\b",
    r"\bwhich\s+do\b",
    r"\bwhich\s+date\s+did\s+['\"]?many['\"]?",
]
LEAKAGE_SAFE_WORDS = FUNCTION_WORDS | {
    "year", "date", "time", "century", "person", "place", "location", "concept",
    "mechanism", "system", "type", "kind", "part", "group", "law", "area",
    "institution", "university", "college", "institute", "school", "technical",
    "organization", "organisation", "company",
}


def contains_vague_reference(question):
    """Kiểm tra câu hỏi có chứa tham chiếu mơ hồ hay không."""
    question_key = normalize_space(question).casefold()
    return any(re.search(pattern, question_key) for pattern in QUESTION_VAGUE_PATTERNS)


def answer_lexical_leakage(question, anchor):
    """Phát hiện rò rỉ từ vựng giữa câu hỏi và đáp án đúng."""
    question_clean = normalize_space(question).casefold()
    anchor_clean = normalize_space(anchor).casefold()

    if is_title_like_name(anchor, normalize_space) and anchor_clean in question_clean:
        return True

    anchor_doc = nlp(anchor)
    anchor_heads = {t.lemma_.lower() for t in anchor_doc if t.pos_ in {"NOUN", "PROPN"} and not t.is_stop}

    question_doc = nlp(question)
    question_lemmas = {t.lemma_.lower() for t in question_doc}

    leaked_heads = anchor_heads & question_lemmas
    if leaked_heads and len(anchor.split()) <= 2:
        return True

    question_tokens = set(canonical_phrase(question).casefold().split())
    anchor_tokens = [token for token in canonical_phrase(anchor).casefold().split() if token not in LEAKAGE_SAFE_WORDS]
    anchor_tokens = [token for token in anchor_tokens if len(token) > 2]

    if question_tokens and anchor_tokens:
        leaked_tokens = [token for token in anchor_tokens if token in question_tokens]
        if len(leaked_tokens) / max(1, len(anchor_tokens)) >= 0.60:
            return True

    return False

def required_question_style_for_answer(answer, answer_type, fine_type):
    """Sinh hướng dẫn kiểu câu hỏi phù hợp với loại đáp án."""
    fine = fine_type or infer_fine_answer_type(answer, answer_type)
    if fine == "PERSON":
        return "Ask a WHO or WHICH PERSON question."
    if fine in {"LOCATION", "BODY_OF_WATER", "FACILITY"}:
        return "Ask a WHERE or WHICH PLACE/FACILITY question."
    if fine == "DATE_TIME":
        return "Ask a WHEN or WHICH YEAR/DATE/PERIOD question."
    if fine == "NUMBER":
        return "Ask a HOW MANY/HOW MUCH or WHICH NUMBER question only if natural."
    if fine == "ORG":
        return "Ask WHICH ORGANIZATION/COMPANY/INSTITUTION, not WHICH CONCEPT."
    if fine in PUBLICATION_TYPES:
        return "Ask WHICH PUBLICATION/NEWSPAPER/MAGAZINE/JOURNAL/YEARBOOK question, not WHICH PERSON."
    return "Ask a natural WHAT/WHICH question. Do not use the word concept."


def repair_instruction_for_error(reason, question_data):
    """Tạo chỉ dẫn sửa lỗi dựa trên thông báo validation trước đó."""
    base = required_question_style_for_answer(
        question_data.get("anchor", ""),
        question_data.get("anchor_ner", "CONCEPT"),
        question_data.get("anchor_fine_type"),
    )
    reason_key = normalize_space(reason).casefold()
    if "hard_intermediate_leakage" in reason_key:
        return (
            base
            + " Do not name the bridge entity. Describe it through the first relation "
            "from the explicit anchor so both hops are required."
        )
    if "relations_missing_from_question" in reason_key:
        return (
            base
            + " Express every relation listed in REASONING_RELATIONS in natural language; "
            "do not collapse the chain into one hop."
        )
    if (
        "domain_placeholder" in reason_key
        or "domain_missing" in reason_key
        or "domain_hint_mismatch" in reason_key
    ):
        return base + " Copy DOMAIN_HINT exactly into the domain field."
    if "anchor_missing_from_question" in reason_key:
        return base + " Include the supplied ANCHOR phrase verbatim in the question."
    if "ro ri" in reason_key or "leak" in reason_key or "token" in reason_key:
        return base + " Rewrite the question so no content word from target_answer appears in the question."
    if "yeu cau" in reason_key or "who" in reason_key or "where" in reason_key or "when" in reason_key:
        return base + " Fix the WH-word so it matches the target answer type."
    if "anchor" in reason_key and "evidence" in reason_key:
        return base + " Keep anchor exactly equal to target_answer; only rewrite the question text."
    if "tham chieu" in reason_key or "mo ho" in reason_key:
        return base + " Replace vague references such as it/they/some/many with explicit nouns from the evidence."
    if "ky thuat" in reason_key or "technical" in reason_key:
        return base + " Remove technical labels such as ORG, GPE, LOC, DATE, CARDINAL, or CONCEPT."
    return base + " Fix the validation error while preserving target_answer exactly."


def validate_question_answer(question_data):
    """Kiểm tra câu hỏi và anchor có hợp lệ theo các ràng buộc sinh dữ liệu hay không."""
    question = normalize_space(question_data.get("question", ""))
    anchor = normalize_space(question_data.get("anchor", ""))
    anchor_type = question_data.get("anchor_ner", "")
    evidence = question_data.get("evidence", "")
    fine_type = question_data.get("anchor_fine_type") or infer_fine_answer_type(anchor, anchor_type, question, evidence)

    if not question.endswith("?"):
        return False, "Cau hoi khong ket thuc bang dau hoi."
    if contains_technical_label(question):
        return False, "Cau hoi chua nhan ky thuat nhu ORG/GPE/LOC."
    if contains_vague_reference(question):
        return False, "Cau hoi chua tham chieu mo ho nhu some/many/they/which do."
    if not anchor or anchor.casefold() not in evidence.casefold():
        aligned_anchor = align_span_to_evidence(anchor, evidence)
        if not aligned_anchor:
            return False, "Anchor khong canh dung voi evidence."
    if is_weak_answer_span(anchor, fine_type):
        return False, "Anchor qua mo ho hoac la cum khong tu nhien."
    predicate_key = normalize_space(question_data.get("predicate", "")).casefold().replace(" ", "_")
    alias_name_query = predicate_key in {"alias_of", "known_as", "has_name"}
    if anchor.casefold() in question.casefold() or (
        answer_lexical_leakage(question, anchor) and not alias_name_query
    ):
        return False, "Cau hoi ro ri truc tiep token cua anchor."

    first_word = question.split()[0].casefold()
    question_key = question.casefold()
    expected_type = expected_answer_type_from_question(question)
    if not answer_type_satisfies_expected(fine_type, expected_type):
        return False, f"Cau hoi yeu cau {expected_type}, nhung anchor la {fine_type}."
    if re.search(r"\b(how many|how much|how long)\b", question_key):
        if fine_type not in {"NUMBER", "DATE_TIME"}:
            return False, "Cau hoi dinh luong khong phu hop voi kieu anchor."
    if (
        fine_type in {"LOCATION", "BODY_OF_WATER", "FACILITY"}
        and expected_type not in {"LOCATION", "BODY_OF_WATER", "FACILITY"}
        and not alias_name_query
    ):
        return False, "Anchor dia diem yeu cau WHERE hoac WHAT/WHICH PLACE."
    if fine_type == "DATE_TIME" and expected_type != "DATE_TIME":
        return False, "Anchor DATE/TIME yeu cau WHEN hoac WHAT/WHICH DATE."
    if fine_type == "ORG" and expected_type != "ORG" and not alias_name_query:
        return False, "Anchor ORG yeu cau WHAT/WHICH ORGANIZATION."
    person_name_question = (
        predicate_key in {"alias_of", "known_as", "has_name"}
        and bool(re.search(r"\b(?:name|known\s+as|called|alias)\b", question_key))
    )
    if (
        fine_type == "PERSON"
        and first_word != "who"
        and expected_type != "PERSON"
        and not person_name_question
    ):
        return False, "Anchor PERSON yeu cau cau hoi WHO hoac WHICH PERSON."
    if first_word == "who" and fine_type != "PERSON":
        return False, "WHO yeu cau anchor PERSON."
    if first_word == "where" and fine_type not in {"LOCATION", "BODY_OF_WATER", "FACILITY"}:
        return False, "WHERE yeu cau anchor la dia diem."
    if first_word == "when" and fine_type != "DATE_TIME":
        return False, "WHEN yeu cau anchor DATE/TIME."
    from .semantic_validation import question_relation_supported

    relation_supported, relation_reason = question_relation_supported(question_data)
    if not relation_supported:
        return False, relation_reason
    return True, "ok"

TEMPLATE_STRIP_CHARS = PHRASE_STRIP_CHARS

def compact_context_for_template(text, anchor):
    """Rút gọn ngữ cảnh cho câu hỏi mẫu để tránh lộ anchor."""
    text = normalize_space(text).strip(TEMPLATE_STRIP_CHARS)
    if not text or answer_lexical_leakage(text, anchor):
        return "the described fact"
    if len(text.split()) > 10:
        doc = nlp(text)
        chunks = [normalize_space(chunk.text) for chunk in doc.noun_chunks]
        for chunk in chunks:
            if chunk and not answer_lexical_leakage(chunk, anchor) and len(chunk.split()) <= 8:
                return chunk
        return " ".join(text.split()[:10])
    return text


def template_answer_noun(fine_type):
    """Ánh xạ kiểu đáp án sang danh từ hỏi tự nhiên."""
    if fine_type == "PERSON":
        return "person"
    if fine_type in {"LOCATION", "BODY_OF_WATER"}:
        return "place"
    if fine_type == "FACILITY":
        return "facility"
    if fine_type == "DATE_TIME":
        return "date or period"
    if fine_type == "NUMBER":
        return "number"
    if fine_type == "ORG":
        return "organization"
    if fine_type == "GROUP":
        return "group"
    if fine_type == "AWARD":
        return "award"
    if fine_type == "RELIGION":
        return "religion"
    if fine_type == "ARCHITECTURAL_STYLE":
        return "architectural style"
    return "thing"


def template_question_candidates(edge, target_answer, target_type, target_fine_type):
    """Sinh các mẫu câu hỏi dự phòng theo từng kiểu đáp án."""
    subject = normalize_space(edge.get("subject", ""))
    obj = normalize_space(edge.get("object", ""))
    predicate = normalize_space(edge.get("predicate", "")).replace(" ", "_")
    answer_key = target_answer.casefold()
    context = obj if subject.casefold() == answer_key else subject
    context = compact_context_for_template(context, target_answer)
    subject_context = compact_context_for_template(subject, target_answer)
    object_context = compact_context_for_template(obj, target_answer)
    noun = template_answer_noun(target_fine_type)

    questions = []
    if predicate in {"part_of", "partof"}:
        if obj.casefold() == answer_key:
            questions.append(f"What is {subject_context} part of?")
        elif subject.casefold() == answer_key:
            questions.append(f"What is part of {object_context}?")
    if predicate in {"houses", "house"}:
        if obj.casefold() == answer_key:
            questions.append(f"What does {subject_context} house?")
        elif subject.casefold() == answer_key:
            facility_noun = "library" if re.search(r"\blibrary\b", target_answer, flags=re.IGNORECASE) else noun
            questions.append(f"Which {facility_noun} houses {object_context}?")
    if predicate in {"created_by", "creator", "designed_by"}:
        if obj.casefold() == answer_key and target_fine_type == "PERSON":
            questions.append(f"Who created {subject_context}?")
        elif obj.casefold() == answer_key:
            questions.append(f"Which {noun} created {subject_context}?")
        elif subject.casefold() == answer_key:
            questions.append(f"What did {object_context} create?")
    if predicate == "completed_in" and obj.casefold() == answer_key:
        questions.append(f"When was {subject_context} completed?")
        questions.append(f"In which year was {subject_context} completed?")
    if predicate in {"alias_of", "known_as"}:
        if obj.casefold() == answer_key:
            questions.append(f"What is {subject_context} also known as?")
        elif subject.casefold() == answer_key:
            questions.append(f"What is also known as {object_context}?")
    if predicate in {"instance_of", "subclass_of"}:
        if obj.casefold() == answer_key:
            if target_fine_type == "ORG":
                questions.append(f"Which institution is {subject_context}?")
                questions.append(f"Which university is {subject_context}?")
            elif target_fine_type in {"LOCATION", "BODY_OF_WATER", "FACILITY"}:
                questions.append(f"Where is {subject_context}?")
            else:
                questions.append(f"What is {subject_context}?")
        elif subject.casefold() == answer_key:
            questions.append(f"What is described as {object_context}?")
    if predicate in {"near", "proximity_to"}:
        if obj.casefold() == answer_key:
            questions.append(f"Which {noun} is near {subject_context}?")
        elif subject.casefold() == answer_key:
            questions.append(f"What is near {object_context}?")
    if predicate == "divided_between" and obj.casefold() == answer_key:
        questions.append(f"What is {subject_context} divided between?")
    if predicate == "publication_frequency" and target_fine_type == "DATE_TIME":
        questions.append(f"How often is {context} published?")
        questions.append(f"How frequently is {context} published?")
    if target_fine_type == "PERSON":
        questions.append(f"Which person is associated with {context}?")
        questions.append(f"Who is associated with {context}?")
    elif target_fine_type in {"LOCATION", "BODY_OF_WATER", "FACILITY"}:
        questions.append(f"Which {noun} is associated with {context}?")
        questions.append(f"Where is {context} associated with?")
    elif target_fine_type == "DATE_TIME":
        questions.append(f"Which date or period is associated with {context}?")
        questions.append(f"When is {context} mentioned in the evidence?")
    elif target_fine_type == "ORG":
        questions.append(f"Which organization is associated with {context}?")
    elif target_fine_type in PUBLICATION_TYPES:
        publication_noun = {
            "NEWSPAPER": "newspaper",
            "MAGAZINE": "magazine",
            "JOURNAL": "journal",
            "YEARBOOK": "yearbook",
        }.get(target_fine_type, "publication")
        questions.append(f"Which {publication_noun} is associated with {context}?")
    elif target_fine_type == "NUMBER":
        questions.append(f"Which number is associated with {context}?")
    else:
        questions.append(f"What is associated with {context}?")

    # Last-resort generic form; still goes through validation.
    questions.append(f"Which {noun} is associated with the described fact?")
    return list(dict.fromkeys(normalize_space(q) for q in questions if normalize_space(q).endswith("?")))


def generate_template_question(edge, target_answer, target_type, target_aliases, target_fine_type, last_reason):
    if edge.get("planning_strategy") == "verified_two_hop_chain":
        raise ValueError(
            "A verified multi-hop item requires the plan-conditioned question generator; "
            f"template fallback cannot preserve the full reasoning path ({last_reason})."
        )
    """Chọn câu hỏi mẫu đầu tiên vượt qua validation sau khi Qwen thất bại."""
    for question in template_question_candidates(edge, target_answer, target_type, target_fine_type):
        result = {
            "question": question,
            "anchor": target_answer,
            "anchor_ner": target_type,
            "anchor_fine_type": infer_fine_answer_type(target_answer, target_type, question, edge["evidence"]),
            "anchor_aliases": target_aliases,
            "evidence": edge["evidence"],
            "edge_score": edge["score"],
            "expected_answer_type": expected_answer_type_from_question(question),
            "domain": canonical_phrase(edge.get("object", "")),
            "question_source": "template_fallback",
            "qwen_failure_reason": last_reason,
            "predicate": edge.get("predicate", ""),
            "subject": edge.get("subject", ""),
            "object": edge.get("object", ""),
        }
        is_valid, reason = validate_question_answer(result)
        if is_valid:
            return result
    raise ValueError(f"Question-anchor kh?ng h?p l? sau Qwen repair v? template fallback: {last_reason}")


def _runtime_alignment_from_edge(edge, target_answer, target_type, target_aliases):
    from .provenance import provenance_fields

    subject = normalize_space(edge.get("subject", ""))
    obj = normalize_space(edge.get("object", ""))
    answer_is_subject = canonical_phrase(target_answer) == canonical_phrase(subject)
    if answer_is_subject:
        answer_node_id = edge.get("source", "") or f"runtime:{canonical_phrase(subject)}"
        anchor_node_id = edge.get("target", "") or f"runtime:{canonical_phrase(obj)}"
        anchor_text = obj
        anchor_type = edge.get("object_type", "CONCEPT")
        relation_direction = "answer_is_subject"
    else:
        answer_node_id = edge.get("locked_answer_node_id", edge.get("target", "")) or f"runtime:{canonical_phrase(obj)}"
        anchor_node_id = edge.get("locked_anchor_node_id", edge.get("source", "")) or f"runtime:{canonical_phrase(subject)}"
        anchor_text = normalize_space(edge.get("locked_anchor", "")) or subject
        anchor_type = edge.get("subject_type", "CONCEPT")
        relation_direction = "answer_is_object"

    evidence_values = edge.get("supporting_evidence_sentences", []) or edge.get("evidence_list", []) or []
    if not isinstance(evidence_values, (list, tuple)):
        evidence_values = [evidence_values]
    evidence_values = list(dict.fromkeys(
        normalize_space(value) for value in evidence_values if normalize_space(value)
    ))
    if not evidence_values and normalize_space(edge.get("evidence", "")):
        evidence_values = [normalize_space(edge.get("evidence", ""))]
    answer_evidence = next(
        (value for value in evidence_values if canonical_phrase(target_answer) in canonical_phrase(value)),
        normalize_space(edge.get("evidence", "")),
    )
    paths = edge.get("supporting_path", []) or [[subject, edge.get("predicate", ""), obj]]
    supporting_edge_ids = edge.get("supporting_edge_ids", []) or [
        edge.get("id", edge.get("claim_id", "runtime_edge"))
    ]
    provenance = provenance_fields(edge)
    compositional_query = edge.get("planning_strategy") == "verified_two_hop_chain"
    reasoning_relations = list(edge.get("reasoning_relation_sequence", []) or [])
    return {
        "id": edge.get("id", edge.get("claim_id", "runtime_question")),
        "question": "",
        "target_question": "",
        "answer": target_answer,
        "answer_node_id": answer_node_id,
        "answer_node_name": target_answer,
        "answer_type": target_type,
        "answer_aliases": target_aliases,
        "anchor_node_id": anchor_node_id,
        "anchor_text": anchor_text,
        "anchor_type": anchor_type,
        "target_relation": (
            "composed_path"
            if compositional_query
            else edge.get("canonical_relation", edge.get("predicate", ""))
        ),
        "canonical_relation": (
            "composed_path"
            if compositional_query
            else edge.get("canonical_relation", edge.get("predicate", ""))
        ),
        "compositional_query": compositional_query,
        "reasoning_relations": reasoning_relations,
        "relation_source": "graph_path_composition" if compositional_query else "extractor_edge",
        "relation_provenance": "evidence_only" if compositional_query else "raw_extractor",
        "relation_direction": relation_direction,
        "supporting_edge_ids": list(supporting_edge_ids),
        "supporting_path": list(paths),
        "supporting_evidence_sentences": evidence_values,
        "supporting_subgraph_connected": bool(edge.get("supporting_subgraph_connected", True)),
        "supporting_evidence_complete": bool(edge.get("supporting_evidence_complete", evidence_values)),
        "supporting_evidence_ids": provenance.get("evidence_ids", []),
        "supporting_document_ids": provenance.get("document_ids", []),
        "supporting_document_titles": provenance.get("document_titles", []),
        "supporting_evidence_records": provenance.get("evidence_records", []),
        "supporting_document_count": len(provenance.get("document_ids", [])),
        "supporting_provenance_complete": bool(
            provenance.get("evidence_ids") and provenance.get("document_ids")
        ),
        "evidence_sentence": answer_evidence,
        "context_title": normalize_space(edge.get("context_title", "")),
        "dataset_source": edge.get("dataset_source", "runtime"),
        "source": edge.get("dataset_source", "runtime"),
        "hotpotqa_level": "hard" if edge.get("require_multidocument_hard") else "",
        "graph_origin": "raw_extractor_graph",
        "status": "aligned",
    }


def _model_payload(payload):
    """Remove the canonical answer before invoking the question model."""

    prompt = str(payload.get("generator_prompt", "") or "").strip()
    if "validation_error" not in payload:
        return prompt
    previous_raw = payload.get("previous_attempt", {}) or {}
    previous = {
        key: previous_raw.get(key, "")
        for key in ("question", "domain")
        if previous_raw.get(key)
    }
    if not previous and previous_raw.get("raw_output"):
        previous = {"raw_output": str(previous_raw["raw_output"])[:500]}
    return "\n".join([
        prompt,
        "",
        "<REPAIR>",
        f"Previous output: {json.dumps(previous, ensure_ascii=False)}",
        f"Validation error: {payload.get('validation_error', '')}",
        f"Instruction: {payload.get('repair_instruction', '')}",
        "Return corrected JSON only.",
    ])


def build_question_prompt(edge):
    """Build one runtime payload using the same masked contract as SFT."""
    target_answer, target_type, target_aliases = choose_answer_side(edge)
    target_type = refine_answer_type(target_answer, target_type, edge["evidence"])
    target_fine_type = infer_fine_answer_type(target_answer, target_type, evidence=edge["evidence"])
    required_style = required_question_style_for_answer(target_answer, target_type, target_fine_type)
    from .question_plan import (
        build_question_plan,
        generator_input_from_plan,
        serialize_generator_prompt,
    )

    alignment = _runtime_alignment_from_edge(
        edge,
        target_answer,
        target_type,
        target_aliases,
    )
    plan = build_question_plan(
        alignment,
        requested_difficulty=edge.get("requested_difficulty", "EASY"),
    )
    generator_input = generator_input_from_plan(plan, alignment)
    if not plan.plan_valid:
        raise ValueError(
            "QuestionPlan invalid: " + ", ".join(plan.rejection_reasons or ["unknown"])
        )
    if not generator_input.get("masking_valid"):
        raise ValueError(
            "Runtime question masking invalid: "
            + ", ".join(generator_input.get("masking_reasons", []) or ["unknown"])
        )
    return {
        **edge,
        "target_answer": target_answer,
        "target_answer_type": target_type,
        "target_fine_answer_type": target_fine_type,
        "target_aliases": target_aliases,
        "required_question_style": required_style,
        "question_plan": plan.to_dict(),
        "generator_input": generator_input,
        "generator_prompt": serialize_generator_prompt(generator_input),
    }


def _hydrate_question_result(result, edge, payload, source):
    target_answer = payload["target_answer"]
    target_type = payload["target_answer_type"]
    hydrated = dict(result)
    hydrated["anchor"] = target_answer
    hydrated["anchor_ner"] = target_type
    hydrated["anchor_fine_type"] = infer_fine_answer_type(
        target_answer,
        target_type,
        hydrated.get("question", ""),
        edge["evidence"],
    )
    hydrated["anchor_aliases"] = payload.get("target_aliases", [])
    hydrated["evidence"] = edge["evidence"]
    hydrated["edge_score"] = edge["score"]
    hydrated["expected_answer_type"] = expected_answer_type_from_question(hydrated.get("question", ""))
    hydrated["question_source"] = source
    hydrated["question_plan"] = dict(payload.get("question_plan", {}) or {})
    hydrated["generator_contract"] = "masked_question_plan_v3"
    hydrated["compositional_query"] = bool(
        (payload.get("question_plan", {}) or {}).get("compositional_query")
    )
    hydrated["reasoning_relations"] = list(
        (payload.get("question_plan", {}) or {}).get("reasoning_relations", []) or []
    )
    hydrated["predicate"] = edge.get("predicate", "")
    hydrated["subject"] = edge.get("subject", "")
    hydrated["object"] = edge.get("object", "")
    if not hydrated.get("domain") or hydrated["domain"].casefold() == "short topic label":
        hydrated["domain"] = canonical_phrase(edge.get("object", ""))
    return hydrated


def generate_question_candidates(
    edge,
    max_candidates=5,
    max_attempts=4,
    candidate_validator=None,
    include_generation_errors=False,
):
    """Generate and validate multiple candidate questions for an edge."""
    payload = build_question_prompt(edge)
    candidates = []
    last_reason = "unknown"
    for attempt in range(max_attempts):
        try:
            result = call_qwen(
                QUESTION_SYSTEM_PROMPT,
                _model_payload(payload),
                required_keys=("question", "domain"),
            )
        except Exception as error:
            last_reason = str(error)
            raw_output = str(getattr(error, "raw_response", "") or "")
            if attempt + 1 < max_attempts:
                payload["previous_attempt"] = {"raw_output": raw_output[:500]}
                payload["validation_error"] = f"invalid_json_output:{last_reason}"
                payload["repair_instruction"] = (
                    "Return exactly one complete JSON object with string keys question and domain. "
                    "Do not add prose, Markdown, options, or an answer."
                )
                payload["attempt_number"] = attempt + 2
                continue
            if include_generation_errors:
                candidates.append({
                    "question": "",
                    "domain": "",
                    "question_source": "qwen_error",
                    "validation_passed": False,
                    "validation_reason": f"generation_error:{type(error).__name__}:{error}",
                    "generation_error": f"{type(error).__name__}:{error}",
                    "generation_raw_output": raw_output[:1000],
                })
            break
        hydrated = _hydrate_question_result(result, edge, payload, "qwen")
        is_valid, reason = validate_question_answer(hydrated)
        if is_valid and candidate_validator is not None:
            external = candidate_validator(hydrated)
            hydrated["candidate_validation"] = external
            if isinstance(external, dict):
                is_valid = bool(external.get("valid"))
                reason = ";".join(external.get("reasons", []) or []) or "candidate_validator_failed"
            elif isinstance(external, (list, tuple)) and len(external) >= 2:
                is_valid = bool(external[0])
                reason = str(external[1] or "candidate_validator_failed")
            else:
                is_valid = bool(external)
                reason = "ok" if is_valid else "candidate_validator_failed"
        hydrated["validation_passed"] = bool(is_valid)
        hydrated["validation_reason"] = reason
        candidates.append(hydrated)
        if is_valid:
            break
        if len(candidates) >= max_candidates:
            break
        last_reason = reason
        payload["previous_attempt"] = result
        payload["validation_error"] = last_reason
        payload["repair_instruction"] = repair_instruction_for_error(last_reason, {
            "anchor": payload["target_answer"],
            "anchor_ner": payload["target_answer_type"],
            "anchor_fine_type": payload["target_fine_answer_type"],
        })
        payload["attempt_number"] = attempt + 2

    template_candidates = (
        []
        if edge.get("planning_strategy") == "verified_two_hop_chain"
        else template_question_candidates(
            edge,
            payload["target_answer"],
            payload["target_answer_type"],
            payload["target_fine_answer_type"],
        )
    )
    for question in template_candidates:
        if len(candidates) >= max_candidates:
            break
        candidate = _hydrate_question_result(
            {"question": question, "domain": canonical_phrase(edge.get("object", ""))},
            edge,
            payload,
            "template_fallback",
        )
        is_valid, reason = validate_question_answer(candidate)
        if is_valid and candidate_validator is not None:
            external = candidate_validator(candidate)
            candidate["candidate_validation"] = external
            if isinstance(external, dict):
                is_valid = bool(external.get("valid"))
                reason = ";".join(external.get("reasons", []) or []) or "candidate_validator_failed"
            elif isinstance(external, (list, tuple)) and len(external) >= 2:
                is_valid = bool(external[0])
                reason = str(external[1] or "candidate_validator_failed")
            else:
                is_valid = bool(external)
                reason = "ok" if is_valid else "candidate_validator_failed"
        candidate["validation_passed"] = bool(is_valid)
        candidate["validation_reason"] = reason
        candidates.append(candidate)
    return candidates


def select_best_question(candidates):
    """Pick the best generated question, preferring validated Qwen output."""
    valid = [candidate for candidate in candidates if candidate.get("validation_passed")]
    if valid:
        return sorted(
            valid,
            key=lambda item: (item.get("question_source") != "qwen", -len(item.get("question", ""))),
        )[0]
    if candidates:
        return candidates[0]
    raise ValueError("No question candidates were generated.")


def generate_question(edge, max_attempts=4):
    """Sinh một câu hỏi và đáp án đúng từ một cạnh đồ thị."""
    payload = build_question_prompt(edge)
    target_answer = payload["target_answer"]
    target_type = payload["target_answer_type"]
    target_aliases = payload.get("target_aliases", [])
    target_fine_type = payload["target_fine_answer_type"]

    last_reason = "unknown"
    result = {}
    for attempt in range(max_attempts):
        result = call_qwen(
            QUESTION_SYSTEM_PROMPT,
            _model_payload(payload),
            required_keys=("question", "domain"),
        )
        result = _hydrate_question_result(result, edge, payload, "qwen")
        is_valid, reason = validate_question_answer(result)
        if is_valid:
            return result
        last_reason = reason

        payload["previous_attempt"] = result
        payload["validation_error"] = last_reason
        payload["repair_instruction"] = repair_instruction_for_error(last_reason, {
            "anchor": target_answer,
            "anchor_ner": target_type,
            "anchor_fine_type": target_fine_type,
        })
        payload["attempt_number"] = attempt + 2

    return generate_template_question(edge, target_answer, target_type, target_aliases, target_fine_type, last_reason)
