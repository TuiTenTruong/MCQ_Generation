"""Select high-value textbook passages before expensive graph extraction.

The selector is intentionally lightweight: it uses text structure and lexical
cues instead of loading embeddings or LLMs.  Its job is to reduce a long book to
compact, graphable passages that are likely to support factual questions.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import math
import re
from pathlib import Path
from typing import Any

from .qa_graph_alignment import stable_id


WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]*|\d+(?:[.,]\d+)?%?")
SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")
CAPITALIZED_TERM_RE = re.compile(
    r"\b(?:[A-Z][a-z]+|[A-Z]{2,})(?:\s+(?:of|and|for|the|[A-Z][a-z]+|[A-Z]{2,})){0,4}\b"
)
ACRONYM_RE = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)?\b")
NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
REFERENCE_ENTRY_RE = re.compile(r"(?:^|\s)\[\d+\]\.?\s+[A-Z][A-Za-z'`-]+,")
AUTHOR_INITIAL_RE = re.compile(r"\b[A-Z][a-z'`-]+,\s+(?:[A-Z]\.\s*){1,3}")
VISUAL_CAPTION_START_RE = re.compile(
    r"^\s*(?:fig(?:ure)?\.?|table|chart|diagram|image)\s*\d+(?:[.:]\d+)?\s*[:.-]?\s*",
    re.IGNORECASE,
)
VISUAL_ACTION_RE = re.compile(
    r"\b(?:fig(?:ure)?\.?|table|chart|diagram|image)\s*\d*(?:[.:]\d+)?\s+"
    r"(?:illustrates?|shows?|showcases?|depicts?|presents?|provides?|summari[sz]es?|lists?|compares?|reports?)\b",
    re.IGNORECASE,
)
VISUAL_REFERENCE_RE = re.compile(
    r"\b(?:shown|seen|illustrated|presented|reported|displayed)\s+(?:in|by)\s+"
    r"(?:fig(?:ure)?\.?|table|chart|diagram|image)\s*\d+",
    re.IGNORECASE,
)
SUSPICIOUS_MOJIBAKE = (
    "\u00c3",
    "\u00c2",
    "\u00c5",
    "\u00e2\u20ac",
    "\u00e2\u20ac\u2122",
    "\u00e2\u20ac\u0153",
    "\u00e2\u20ac\u009d",
    "\ufffd",
)

STOPWORDS = {
    "a", "an", "the", "of", "to", "in", "on", "for", "and", "or", "with",
    "by", "from", "as", "at", "is", "are", "was", "were", "be", "been",
    "being", "that", "this", "these", "those", "it", "its", "they", "their",
    "he", "she", "his", "her", "we", "you", "your", "our", "not", "can",
    "will", "would", "may", "might", "should", "could", "than", "then",
    "also", "such", "into", "between", "within", "without", "chapter",
    "section", "page", "figure", "table",
}
NOISE_PENALTY_WEIGHTS = {
    "assessment_or_exercise": 0.28,
    "front_or_back_matter": 0.32,
    "navigation_or_caption": 0.18,
    "publisher_or_license_footer": 0.45,
    "editorial_instruction_artifact": 0.38,
    "reference_entry": 0.34,
    "bibliography_like": 0.40,
    "figure_or_table_heavy": 0.24,
    "question_heavy": 0.24,
    "low_alpha_ratio": 0.22,
    "mojibake_or_pdf_encoding_artifact": 0.20,
}

RELATION_CUE_GROUPS = {
    "definition": (
        r"\b(?:is|are|was|were)\s+(?:a|an|the)?\s*(?:type|kind|form|part|example)\s+of\b",
        r"\b(?:refers?|referred)\s+to\b",
        r"\b(?:defined|known|described)\s+as\b",
        r"\b(?:means|called|represents?)\b",
    ),
    "classification": (
        r"\b(?:consists?|comprises?|contains?|includes?|involves?)\b",
        r"\b(?:classified|divided|grouped)\s+(?:as|into|by)\b",
        r"\b(?:belongs?|relates?)\s+to\b",
    ),
    "causal_process": (
        r"\b(?:causes?|leads?\s+to|results?\s+in|produces?|affects?|influences?)\b",
        r"\b(?:because|therefore|thus|hence|due\s+to|as\s+a\s+result)\b",
        r"\b(?:process|step|stage|cycle|mechanism|pathway)\b",
    ),
    "comparison": (
        r"\b(?:however|whereas|unlike|while|although|compared\s+with|differs?\s+from)\b",
        r"\b(?:similar\s+to|more\s+than|less\s+than|greater\s+than)\b",
    ),
    "attribute": (
        r"\b(?:located|founded|developed|invented|created|used|designed)\s+(?:in|by|for|to)\b",
        r"\b(?:responsible\s+for|associated\s+with|characterized\s+by)\b",
    ),
}

NOISE_PATTERNS = {
    "assessment_or_exercise": (
        r"\b(?:exercise|exercises|review\s+questions|multiple\s+choice|true\s+or\s+false|answer\s+key)\b",
        r"\b(?:questions?|problems?)\s+\d+\b",
    ),
    "front_or_back_matter": (
        r"\b(?:table\s+of\s+contents|contents|index|bibliography|references|copyright)\b",
        r"\b(?:acknowledg(?:e)?ments|preface|about\s+the\s+author)\b",
    ),
    "navigation_or_caption": (
        r"^\s*(?:figure|fig\.|table|chapter|section)\s+\d+(?:[.:]\d+)?\b",
        r"\b(?:see\s+figure|shown\s+in\s+figure|shown\s+in\s+table)\b",
    ),
    "publisher_or_license_footer": (
        r"\b(?:ieee\s+xplore|isbn|issn|authorized\s+licensed\s+use|downloaded\s+on|restrictions\s+apply)\b",
        r"\b(?:copyright|all\s+rights\s+reserved|\$\d+(?:\.\d+)?)\b",
    ),
    "editorial_instruction_artifact": (
        r"\b(?:expand|revise|rewrite|insert|add)\s+the\s+(?:caption|figure|table|section)\b",
        r"\b(?:below|above)\s+f?\s*igure\s+\d+\s+to\s+include\b",
        r"\bto\s+include\s+a\s+detailed\s+mapping\b",
        r"\b(?:clearly\s+relate|showcases\s+the\s+correlation)\b",
    ),
    "reference_entry": (
        r"(?:^|\s)\[\d+\]\.?\s+[A-Z][A-Za-z'`-]+,",
        r"\b(?:arxiv\s+preprint|doi|procedia|journal\s+of|conference\s+on|proceedings\s+of)\b",
    ),
}


def normalize_space(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").replace("\u00a0", " ")).strip()


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


@dataclass(frozen=True)
class TextPage:
    text: str
    page_number: int | None = None
    title: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PassageCandidate:
    text: str
    source_order: int
    page_start: int | None = None
    page_end: int | None = None
    paragraph_start: int | None = None
    paragraph_end: int | None = None
    title: str = ""


@dataclass(frozen=True)
class ScoredPassage:
    candidate: PassageCandidate
    score: float
    breakdown: dict[str, float]
    cues: dict[str, int]
    reasons: list[str]
    signature_tokens: frozenset[str]


@dataclass(frozen=True)
class PassageSelectionConfig:
    max_passages: int = 40
    min_chars: int = 350
    target_chars: int = 900
    max_chars: int = 1400
    overlap_units: int = 1
    max_per_page: int = 2
    min_score: float = 0.32
    diversity_threshold: float = 0.72
    drop_visual_blocks: bool = True


def split_sentences(text: str) -> list[str]:
    text = normalize_space(text)
    if not text:
        return []
    parts = [part.strip() for part in SENTENCE_BOUNDARY_RE.split(text) if part.strip()]
    return parts or [text]


def split_paragraphs(text: str) -> list[str]:
    text = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    blocks: list[list[str]] = []
    current: list[str] = []
    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            if current:
                blocks.append(current)
                current = []
            continue
        current.append(line)
    if current:
        blocks.append(current)

    paragraphs = []
    for lines in blocks:
        joined = normalize_space(" ".join(lines))
        if joined:
            paragraphs.append(joined)
    if paragraphs:
        return paragraphs
    text = normalize_space(text)
    return [text] if text else []


def is_visual_sentence(sentence: str) -> bool:
    sentence = normalize_space(sentence)
    if not sentence:
        return True
    if VISUAL_CAPTION_START_RE.match(sentence):
        return True
    if VISUAL_ACTION_RE.search(sentence):
        return True
    if VISUAL_REFERENCE_RE.search(sentence) and len(sentence) <= 280:
        return True
    visual_mentions = len(
        re.findall(
            r"\b(?:fig(?:ure)?\.?|table|chart|diagram|image)\s*\d+",
            sentence,
            flags=re.IGNORECASE,
        )
    )
    return visual_mentions >= 2 and len(sentence) <= 360


def strip_visual_blocks(text: str) -> str:
    """Drop figure/table/caption sentences before passage scoring.

    This intentionally removes text-only descriptions of visuals because the
    current generation system cannot inspect the image itself.  Keeping those
    snippets often teaches the graph extractor relations that depend on a
    missing visual object.
    """
    kept_paragraphs: list[str] = []
    for paragraph in split_paragraphs(text):
        kept_sentences = [
            sentence
            for sentence in split_sentences(paragraph)
            if not is_visual_sentence(sentence)
        ]
        cleaned = normalize_space(" ".join(kept_sentences))
        if cleaned:
            kept_paragraphs.append(cleaned)
    return "\n\n".join(kept_paragraphs)


def _word_windows(text: str, *, target_chars: int, max_chars: int) -> list[str]:
    words = normalize_space(text).split()
    if not words:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = start
        current: list[str] = []
        while end < len(words):
            trial = " ".join([*current, words[end]])
            if current and len(trial) > max_chars:
                break
            current.append(words[end])
            end += 1
            if len(" ".join(current)) >= target_chars:
                break
        if current:
            chunks.append(normalize_space(" ".join(current)))
        if end >= len(words):
            break
        start = max(end - 20, start + 1)
    return chunks


def _sentence_windows(text: str, *, min_chars: int, target_chars: int, max_chars: int) -> list[str]:
    sentences = split_sentences(text)
    if len(sentences) <= 1:
        return _word_windows(text, target_chars=target_chars, max_chars=max_chars)

    chunks: list[str] = []
    start = 0
    while start < len(sentences):
        parts: list[str] = []
        end = start
        while end < len(sentences):
            trial = normalize_space(" ".join([*parts, sentences[end]]))
            if parts and len(trial) > max_chars:
                break
            parts.append(sentences[end])
            end += 1
            if len(trial) >= target_chars:
                break
        chunk = normalize_space(" ".join(parts))
        if len(chunk) >= min_chars:
            chunks.append(chunk)
        if end <= start:
            start += 1
        else:
            start = max(end - 1, start + 1)
    return chunks


def _candidate_units(page_text: str, config: PassageSelectionConfig) -> list[str]:
    if config.drop_visual_blocks:
        page_text = strip_visual_blocks(page_text)
    units: list[str] = []
    for paragraph in split_paragraphs(page_text):
        if len(paragraph) <= config.max_chars:
            units.append(paragraph)
        else:
            units.extend(
                _sentence_windows(
                    paragraph,
                    min_chars=config.min_chars,
                    target_chars=config.target_chars,
                    max_chars=config.max_chars,
                )
            )
    return units


def build_passage_candidates(
    pages: list[TextPage],
    config: PassageSelectionConfig | None = None,
) -> list[PassageCandidate]:
    config = config or PassageSelectionConfig()
    candidates: list[PassageCandidate] = []
    order = 0
    for page in pages:
        units = _candidate_units(page.text, config)
        start = 0
        while start < len(units):
            parts: list[str] = []
            end = start
            while end < len(units):
                trial = normalize_space(" ".join([*parts, units[end]]))
                if parts and len(trial) > config.max_chars:
                    break
                parts.append(units[end])
                end += 1
                if len(trial) >= config.target_chars:
                    break
            text = normalize_space(" ".join(parts))
            if config.min_chars <= len(text) <= config.max_chars:
                candidates.append(
                    PassageCandidate(
                        text=text,
                        source_order=order,
                        page_start=page.page_number,
                        page_end=page.page_number,
                        paragraph_start=start,
                        paragraph_end=max(start, end - 1),
                        title=page.title,
                    )
                )
                order += 1
            if end <= start:
                start += 1
            else:
                start = max(start + 1, end - max(0, config.overlap_units))
    return candidates


def content_tokens(text: str) -> list[str]:
    tokens = []
    for token in WORD_RE.findall(normalize_space(text).casefold()):
        if len(token) < 3 or token in STOPWORDS:
            continue
        tokens.append(token)
    return tokens


def signature_tokens(text: str, limit: int = 80) -> frozenset[str]:
    counts = Counter(content_tokens(text))
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return frozenset(token for token, _count in ranked[:limit])


def jaccard(left: set[str] | frozenset[str], right: set[str] | frozenset[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def relation_cue_counts(text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for group, patterns in RELATION_CUE_GROUPS.items():
        total = 0
        for pattern in patterns:
            total += len(re.findall(pattern, text, flags=re.IGNORECASE))
        counts[group] = total
    return counts


def noise_reasons(text: str) -> list[str]:
    reasons: list[str] = []
    lower = text.casefold()
    for reason, patterns in NOISE_PATTERNS.items():
        if any(re.search(pattern, lower, flags=re.IGNORECASE) for pattern in patterns):
            reasons.append(reason)

    if any(marker in text for marker in SUSPICIOUS_MOJIBAKE):
        reasons.append("mojibake_or_pdf_encoding_artifact")

    reference_markers = len(REFERENCE_ENTRY_RE.findall(text)) + len(AUTHOR_INITIAL_RE.findall(text))
    bibliography_terms = len(
        re.findall(
            r"\b(?:journal|conference|proceedings|arxiv|springer|elsevier|ieee|vol\.|pp\.)\b",
            lower,
            flags=re.IGNORECASE,
        )
    )
    if reference_markers >= 2 or (reference_markers >= 1 and bibliography_terms >= 2):
        reasons.append("bibliography_like")

    figure_mentions = len(re.findall(r"\b(?:fig\.|figure|table)\s*\d*", lower, flags=re.IGNORECASE))
    if figure_mentions >= 3:
        reasons.append("figure_or_table_heavy")

    sentences = split_sentences(text)
    question_marks = text.count("?")
    if question_marks >= 2 and question_marks >= max(1, math.ceil(len(sentences) * 0.35)):
        reasons.append("question_heavy")

    alpha = sum(char.isalpha() for char in text)
    visible = sum(not char.isspace() for char in text)
    if visible and alpha / visible < 0.45:
        reasons.append("low_alpha_ratio")
    return list(dict.fromkeys(reasons))


def _length_score(length: int, *, min_chars: int, target_chars: int, max_chars: int) -> float:
    if length < min_chars:
        return clamp(length / max(1, min_chars))
    if length > max_chars:
        return clamp(max_chars / max(1, length))
    distance = abs(length - target_chars)
    span = max(target_chars - min_chars, max_chars - target_chars, 1)
    return clamp(1.0 - 0.55 * (distance / span))


def _sentence_score(sentence_count: int) -> float:
    if sentence_count <= 1:
        return 0.20
    if 3 <= sentence_count <= 8:
        return 1.0
    if sentence_count == 2 or 9 <= sentence_count <= 11:
        return 0.75
    return 0.45


def score_passage(
    candidate: PassageCandidate,
    config: PassageSelectionConfig | None = None,
) -> ScoredPassage:
    config = config or PassageSelectionConfig()
    text = candidate.text
    tokens = content_tokens(text)
    unique_tokens = set(tokens)
    sentences = split_sentences(text)
    cue_counts = relation_cue_counts(text)
    cue_total = sum(cue_counts.values())
    cap_terms = {
        normalize_space(match.group(0))
        for match in CAPITALIZED_TERM_RE.finditer(text)
        if len(normalize_space(match.group(0))) >= 3
    }
    acronyms = set(ACRONYM_RE.findall(text))
    numbers = set(NUMBER_RE.findall(text))
    noises = noise_reasons(text)

    length_component = _length_score(
        len(text),
        min_chars=config.min_chars,
        target_chars=config.target_chars,
        max_chars=config.max_chars,
    )
    sentence_component = _sentence_score(len(sentences))
    relation_component = clamp(cue_total / 5.0)
    concept_component = clamp(len(unique_tokens) / 65.0)
    answer_component = clamp((len(cap_terms) + len(acronyms) + len(numbers)) / 8.0)
    discourse_component = clamp(
        sum(
            len(re.findall(pattern, text, flags=re.IGNORECASE))
            for pattern in (
                r"\b(?:because|therefore|however|whereas|although|for example|such as)\b",
                r"\b(?:first|second|finally|before|after|during|when|if)\b",
            )
        )
        / 4.0
    )
    specificity_component = clamp((len(unique_tokens) / max(1, len(tokens))) * 2.2)

    score = (
        0.18 * length_component
        + 0.12 * sentence_component
        + 0.25 * relation_component
        + 0.16 * concept_component
        + 0.13 * answer_component
        + 0.08 * discourse_component
        + 0.08 * specificity_component
    )
    penalty = 0.0
    if noises:
        penalty += min(0.75, sum(NOISE_PENALTY_WEIGHTS.get(reason, 0.16) for reason in noises))
    if len(tokens) < 45:
        penalty += 0.10
    final_score = clamp(score - penalty)

    reasons = []
    if relation_component >= 0.4:
        reasons.append("relation_dense")
    if cue_counts.get("definition", 0):
        reasons.append("definition_cues")
    if cue_counts.get("causal_process", 0):
        reasons.append("causal_or_process_cues")
    if answer_component >= 0.4:
        reasons.append("specific_answer_candidates")
    if length_component >= 0.75 and sentence_component >= 0.75:
        reasons.append("good_passage_shape")
    reasons.extend(noises)

    return ScoredPassage(
        candidate=candidate,
        score=round(final_score, 4),
        breakdown={
            "length": round(length_component, 4),
            "sentence_shape": round(sentence_component, 4),
            "relation_cues": round(relation_component, 4),
            "concept_density": round(concept_component, 4),
            "answer_candidates": round(answer_component, 4),
            "discourse": round(discourse_component, 4),
            "specificity": round(specificity_component, 4),
            "penalty": round(penalty, 4),
        },
        cues=cue_counts,
        reasons=list(dict.fromkeys(reasons)),
        signature_tokens=signature_tokens(text),
    )


def select_passages(
    pages: list[TextPage],
    config: PassageSelectionConfig | None = None,
) -> tuple[list[ScoredPassage], list[ScoredPassage], dict[str, Any]]:
    config = config or PassageSelectionConfig()
    candidates = build_passage_candidates(pages, config)
    scored = [score_passage(candidate, config) for candidate in candidates]
    scored.sort(key=lambda item: (-item.score, item.candidate.source_order))

    selected: list[ScoredPassage] = []
    page_counts: Counter[int | None] = Counter()
    skipped_low_score = 0
    skipped_page_limit = 0
    skipped_duplicate = 0

    for item in scored:
        page = item.candidate.page_start
        if item.score < config.min_score:
            skipped_low_score += 1
            continue
        if config.max_per_page > 0 and page is not None and page_counts[page] >= config.max_per_page:
            skipped_page_limit += 1
            continue
        duplicate = any(
            jaccard(item.signature_tokens, chosen.signature_tokens) >= config.diversity_threshold
            for chosen in selected
        )
        if duplicate:
            skipped_duplicate += 1
            continue
        selected.append(item)
        page_counts[page] += 1
        if len(selected) >= config.max_passages:
            break

    if not selected and scored:
        selected = scored[: min(config.max_passages, 5)]

    selected_pages = [
        item.candidate.page_start
        for item in selected
        if item.candidate.page_start is not None
    ]
    summary = {
        "page_count": len(pages),
        "candidate_count": len(candidates),
        "selected_count": len(selected),
        "score_min": min((item.score for item in selected), default=0.0),
        "score_avg": round(sum(item.score for item in selected) / len(selected), 4) if selected else 0.0,
        "score_max": max((item.score for item in selected), default=0.0),
        "selected_page_min": min(selected_pages) if selected_pages else None,
        "selected_page_max": max(selected_pages) if selected_pages else None,
        "skipped_low_score": skipped_low_score,
        "skipped_page_limit": skipped_page_limit,
        "skipped_duplicate": skipped_duplicate,
        "config": config.__dict__,
    }
    return selected, scored, summary


def read_text_pages(path: Path, *, title: str = "") -> list[TextPage]:
    text = Path(path).read_text(encoding="utf-8")
    has_page_breaks = "\f" in text
    raw_pages = text.split("\f") if has_page_breaks else [text]
    pages = []
    for index, page_text in enumerate(raw_pages, start=1):
        cleaned = str(page_text or "").strip()
        if cleaned:
            pages.append(
                TextPage(
                    text=cleaned,
                    page_number=index if has_page_breaks else None,
                    title=title or Path(path).stem,
                )
            )
    return pages


def read_pdf_pages(path: Path, *, title: str = "") -> list[TextPage]:
    try:
        from pypdf import PdfReader
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "PDF input requires the 'pypdf' package. Convert the PDF to text/pages JSONL "
            "or install pypdf in the project environment."
        ) from exc

    reader = PdfReader(str(path))
    pages = []
    for index, page in enumerate(reader.pages, start=1):
        try:
            text = str(page.extract_text() or "").strip()
        except Exception:
            text = ""
        if text:
            pages.append(
                TextPage(
                    text=text,
                    page_number=index,
                    title=title or Path(path).stem,
                    metadata={"pdf_page_index": index - 1},
                )
            )
    return pages


def read_pages_jsonl(path: Path, *, default_title: str = "") -> list[TextPage]:
    pages = []
    with Path(path).open(encoding="utf-8") as file:
        for index, line in enumerate(file, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Page row {index} is not a JSON object.")
            text = str(row.get("text", "") or row.get("page_text", "")).strip()
            if not text:
                continue
            page_number = row.get("page_number", row.get("page", index))
            try:
                page_number = int(page_number)
            except (TypeError, ValueError):
                page_number = index
            title = normalize_space(row.get("title", "") or row.get("chapter", "") or default_title)
            metadata = {key: value for key, value in row.items() if key not in {"text", "page_text"}}
            pages.append(TextPage(text=text, page_number=page_number, title=title, metadata=metadata))
    return pages


def scored_passage_to_dict(item: ScoredPassage, *, rank: int | None = None) -> dict[str, Any]:
    candidate = item.candidate
    row = {
        "rank": rank,
        "score": item.score,
        "page_start": candidate.page_start,
        "page_end": candidate.page_end,
        "paragraph_start": candidate.paragraph_start,
        "paragraph_end": candidate.paragraph_end,
        "title": candidate.title,
        "char_count": len(candidate.text),
        "sentence_count": len(split_sentences(candidate.text)),
        "cue_counts": item.cues,
        "score_breakdown": item.breakdown,
        "selection_reasons": item.reasons,
        "text": candidate.text,
    }
    return row


def passage_to_context(
    item: ScoredPassage,
    *,
    text_id: int,
    book_title: str = "",
    source_id: str = "",
) -> dict[str, Any]:
    candidate = item.candidate
    title_parts = [part for part in [book_title or candidate.title, f"p.{candidate.page_start}" if candidate.page_start else ""] if part]
    title = " - ".join(title_parts) or f"textbook_passage_{text_id}"
    context_id = stable_id(
        f"{source_id or book_title}|{candidate.page_start}|{candidate.source_order}|{candidate.text}",
        prefix="context",
    )
    return {
        "context_id": context_id,
        "text_id": text_id,
        "source": "textbook",
        "squad_index": -1,
        "squad_indices": [],
        "title": title,
        "text": candidate.text,
        "qas": [],
        "qa_count": 0,
        "textbook_metadata": {
            "book_title": book_title or candidate.title,
            "source_id": source_id,
            "page_start": candidate.page_start,
            "page_end": candidate.page_end,
            "paragraph_start": candidate.paragraph_start,
            "paragraph_end": candidate.paragraph_end,
            "selector_score": item.score,
            "selector_breakdown": item.breakdown,
            "selector_cues": item.cues,
            "selector_reasons": item.reasons,
        },
    }
