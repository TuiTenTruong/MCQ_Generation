"""Create mixed QA sets for TrainMCQ experiments and fine-tuning candidates."""

from __future__ import annotations

import json
from pathlib import Path
import random
import re
from collections import Counter

from .qa_graph_alignment import (
    answer_grounded_input_quality,
    group_squad_rows,
    normalize_space,
    stable_id,
)


DIFFICULTY_LABELS = ("EASY", "MEDIUM", "HARD")
STRICT_INPUT_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "had", "has", "have", "how", "if", "in", "into", "is",
    "it", "its", "of", "on", "or", "the", "their", "this", "these", "to",
    "was", "were", "what", "when", "where", "which", "who", "why", "with",
}
MAX_STRICT_ANSWER_TOKENS = 12
MIN_STRICT_QUESTION_CHARS = 12
MAX_STRICT_QUESTION_CHARS = 180
STRICT_INTERROGATIVE_RE = re.compile(
    r"\b(?:what|which|who|whom|whose|when|where|why|how)\b",
    re.IGNORECASE,
)
CLAUSE_LIKE_ANSWER_START_RE = re.compile(
    r"^(?:adding|because|by\s+\w+ing|received|set\s+in|the\s+reason\s+is|"
    r"this\s+(?:is|was)|when\s+|while\s+)",
    re.IGNORECASE,
)


def _item_get(item, key, default=None):
    if isinstance(item, dict):
        return item.get(key, default)
    try:
        return item[key]
    except Exception:
        return default


def _load_split(dataset_name, split, *, dataset_path=None, config_name=None):
    try:
        from datasets import Dataset, load_dataset, load_from_disk
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "The 'datasets' package is required to load SQuAD/HotpotQA. "
            "Run this script with the project environment, for example .venv\\Scripts\\python.exe."
        ) from exc

    path = Path(dataset_path) if dataset_path else None
    if path and path.exists():
        if path.is_file() and path.suffix.casefold() == ".arrow":
            return Dataset.from_file(str(path))
        dataset = load_from_disk(str(path))
        try:
            return dataset[split]
        except Exception:
            if split in ("", None):
                return dataset
            raise KeyError(f"Split {split!r} not found in local dataset {path}.")
    if config_name:
        return load_dataset(dataset_name, config_name, split=split)
    return load_dataset(dataset_name, split=split)


def _iter_rows_by_indices(dataset, indices, batch_size=512):
    """Yield shuffled rows with vectorized Arrow gathers when available."""
    if not hasattr(dataset, "select"):
        for index in indices:
            yield index, dataset[index]
        return
    batch_size = max(1, int(batch_size))
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start:start + batch_size]
        selected = dataset.select(batch_indices)
        for index, row in zip(batch_indices, selected):
            yield index, row


def _find_answer_start(context, answer):
    context = str(context or "")
    answer = normalize_space(answer)
    if not context or not answer:
        return None
    exact = context.find(answer)
    if exact >= 0:
        return exact
    match = re.search(re.escape(answer), context, flags=re.IGNORECASE)
    return match.start() if match else None


def _content_tokens(value):
    tokens = re.findall(r"[A-Za-z0-9]+", normalize_space(value).casefold())
    return [token for token in tokens if len(token) >= 3 and token not in STRICT_INPUT_STOPWORDS]


def _contains_phrase(text, phrase):
    text = normalize_space(text)
    phrase = normalize_space(phrase)
    if not text or not phrase:
        return False
    return bool(re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text, flags=re.IGNORECASE))


def _answer_leaks_in_question(question, answer):
    if _contains_phrase(question, answer):
        return True
    answer_tokens = set(_content_tokens(answer))
    if not answer_tokens:
        return False
    # Choice questions can leak a short target even when the stored answer is
    # longer than the visible option.
    for match in re.finditer(r"\b([A-Za-z][\w'-]{2,})\s+or\s+([A-Za-z][\w'-]{2,})\b", question):
        choices = {_normalize.casefold() for _normalize in match.groups()}
        if choices & answer_tokens:
            return True
    question_tokens = set(_content_tokens(question))
    overlap = answer_tokens & question_tokens
    if (
        len(answer_tokens) >= 3
        and len(overlap) >= 3
        and len(overlap) / max(1, len(answer_tokens)) >= 0.8
    ):
        return True
    return False


def _sentence_spans(text):
    text = str(text or "")
    spans = []
    start = 0
    for match in re.finditer(r"(?<=[.!?])\s+", text):
        end = match.start()
        if normalize_space(text[start:end]):
            spans.append((start, end))
        start = match.end()
    if normalize_space(text[start:]):
        spans.append((start, len(text)))
    return spans or [(0, len(text))]


def answer_sentence_window(context, answer, answer_start, window_sentences=0):
    """Return a sentence-level context window containing the gold answer span."""
    context = normalize_space(context)
    answer = normalize_space(answer)
    if answer_start is None:
        answer_start = _find_answer_start(context, answer)
    if answer_start is None:
        return None
    answer_start = int(answer_start)
    answer_end = answer_start + len(answer)
    spans = _sentence_spans(context)
    sentence_index = None
    for index, (start, end) in enumerate(spans):
        if start <= answer_start < end or start < answer_end <= end:
            sentence_index = index
            break
    if sentence_index is None:
        return None
    window_sentences = max(0, int(window_sentences or 0))
    first = max(0, sentence_index - window_sentences)
    last = min(len(spans) - 1, sentence_index + window_sentences)
    window_start = spans[first][0]
    window_end = spans[last][1]
    window = normalize_space(context[window_start:window_end])
    rebased_start = _find_answer_start(window, answer)
    if rebased_start is None:
        return None
    return {
        "context": window,
        "answer_start": rebased_start,
        "sentence": normalize_space(context[spans[sentence_index][0]:spans[sentence_index][1]]),
        "source_answer_start": answer_start,
        "source_context_length": len(context),
        "window_sentence_count": last - first + 1,
    }


def strict_sft_input_quality(row, *, min_question_overlap=0.20):
    question = normalize_space(row.get("question", ""))
    answer = normalize_space(row.get("answer", ""))
    context = normalize_space(row.get("context", ""))
    reasons = []
    if len(question) < MIN_STRICT_QUESTION_CHARS:
        reasons.append("question_too_short")
    if len(question) > MAX_STRICT_QUESTION_CHARS:
        reasons.append("question_too_long")
    if not question.endswith("?"):
        reasons.append("question_not_interrogative_punctuation")
    if not STRICT_INTERROGATIVE_RE.search(question):
        reasons.append("question_not_wh_form")
    if _answer_leaks_in_question(question, answer):
        reasons.append("answer_leak_in_question")

    question_tokens = set(_content_tokens(question))
    answer_tokens = set(_content_tokens(answer))
    support_tokens = set(_content_tokens(context))
    question_tokens -= answer_tokens
    overlap = len(question_tokens & support_tokens) / len(question_tokens) if question_tokens else 1.0
    if overlap < min_question_overlap:
        reasons.append("low_question_context_overlap")

    first_word = (re.findall(r"[A-Za-z]+", question) or [""])[0].casefold()
    if first_word in {"is", "are", "was", "were", "do", "does", "did"}:
        reasons.append("binary_or_yes_no_question")
    if not _content_tokens(answer):
        reasons.append("weak_answer_surface")
    answer_words = re.findall(r"[^\W_]+", answer, flags=re.UNICODE)
    if len(answer_words) > MAX_STRICT_ANSWER_TOKENS:
        reasons.append("answer_surface_too_long")
    if CLAUSE_LIKE_ANSWER_START_RE.search(answer):
        reasons.append("clause_like_answer_surface")
    if answer.endswith((".", "?", "!")) and len(answer_words) >= 6:
        reasons.append("sentence_like_answer_surface")
    return {
        "valid": not reasons,
        "reasons": list(dict.fromkeys(reasons)),
        "question_context_overlap": round(overlap, 4),
    }


def prepare_strict_sft_input_row(
    row,
    *,
    window_sentences=1,
    min_question_overlap=0.20,
):
    """Crop a QA row to its answer evidence and reject noisy SFT inputs."""
    item = dict(row)
    answer = normalize_space(item.get("answer", ""))
    context = normalize_space(item.get("context", ""))
    answer_start = item.get("answer_start")
    source = normalize_space(
        item.get("dataset_source", "") or item.get("source", "")
    ).casefold()
    if source == "hotpotqa":
        # HotpotQA bridge/comparison labels depend on multiple supporting
        # documents. Cropping to the answer sentence destroys the second side
        # of the reasoning chain and can merge unrelated QA rows that happen
        # to share that sentence.
        resolved_start = _find_answer_start(context, answer)
        if resolved_start is None:
            return None
        try:
            declared_start = int(answer_start)
        except (TypeError, ValueError):
            declared_start = None
        if (
            declared_start is not None
            and context[declared_start:declared_start + len(answer)].casefold()
            == answer.casefold()
        ):
            resolved_start = declared_start
        supporting_titles = [
            normalize_space(title)
            for title in _as_list(item.get("supporting_titles", []))
            if normalize_space(title)
        ]
        context_key = context.casefold()
        if supporting_titles and any(title.casefold() not in context_key for title in supporting_titles):
            return None
        item["source_context"] = context
        item["source_answer_start"] = resolved_start
        item["source_context_length"] = len(context)
        item["context"] = context
        item["answer_start"] = resolved_start
        item["answers"] = {"text": [answer], "answer_start": [resolved_start]}
        item["strict_context_window_mode"] = "hotpot_supporting_context"
        item["strict_context_window_sentence_count"] = len(_sentence_spans(context))
    else:
        window = answer_sentence_window(
            context,
            answer,
            answer_start,
            window_sentences=window_sentences,
        )
        if not window:
            return None
        item["source_context"] = context
        item["source_answer_start"] = window["source_answer_start"]
        item["source_context_length"] = window["source_context_length"]
        item["context"] = window["context"]
        item["answer_start"] = window["answer_start"]
        item["answers"] = {"text": [answer], "answer_start": [window["answer_start"]]}
        item["strict_context_window_mode"] = "answer_sentence_window"
        item["strict_context_window_sentence_count"] = window["window_sentence_count"]
    quality = strict_sft_input_quality(item, min_question_overlap=min_question_overlap)
    item["strict_sft_input"] = True
    item["strict_input_quality_score"] = quality["question_context_overlap"]
    item["strict_input_rejection_reasons"] = quality["reasons"]
    if not quality["valid"]:
        return None
    return item


def normalize_sampling_difficulty(value, default="MEDIUM"):
    value = normalize_space(value).casefold()
    if value in {"easy", "e"}:
        return "EASY"
    if value in {"medium", "moderate", "m"}:
        return "MEDIUM"
    if value in {"hard", "difficult", "h"}:
        return "HARD"
    return default


def infer_squad_sampling_difficulty(row):
    """Infer a rough pre-alignment difficulty for SQuAD rows.

    SQuAD has no native difficulty label, so this is only for balanced candidate
    sampling before graph alignment produces the final training difficulty.
    """
    context = normalize_space(_item_get(row, "context", ""))
    question = normalize_space(_item_get(row, "question", ""))
    answer = normalize_space(_item_get(row, "answer", ""))
    if not answer:
        answers = _item_get(row, "answers", {}) or {}
        texts = answers.get("text") or []
        answer = normalize_space(texts[0] if texts else "")

    question_tokens = re.findall(r"[A-Za-z0-9]+", question)
    answer_tokens = re.findall(r"[A-Za-z0-9]+", answer)
    wh = question_tokens[0].casefold() if question_tokens else ""

    score = 0
    if wh in {"why", "how"}:
        score += 2
    elif wh in {"which", "where", "when"}:
        score += 1
    if len(context) >= 900:
        score += 2
    elif len(context) >= 650:
        score += 1
    if len(question_tokens) >= 13:
        score += 1
    if len(answer_tokens) >= 5:
        score += 2
    elif len(answer_tokens) >= 3:
        score += 1
    if any(token.casefold() in {"because", "cause", "reason", "purpose", "effect"} for token in question_tokens):
        score += 1

    if score >= 4:
        return "HARD"
    if score >= 2:
        return "MEDIUM"
    return "EASY"


def _difficulty_targets(total, labels=DIFFICULTY_LABELS):
    base = total // len(labels)
    remainder = total % len(labels)
    return {
        label: base + (1 if position < remainder else 0)
        for position, label in enumerate(labels)
    }


def _difficulty_counts(rows):
    counts = {label: 0 for label in DIFFICULTY_LABELS}
    for row in rows:
        label = normalize_sampling_difficulty(row.get("sampling_difficulty", ""))
        counts[label] = counts.get(label, 0) + 1
    return counts


def _balanced_sample(
    rows,
    n_questions,
    *,
    seed,
    difficulty_targets=None,
    allow_backfill=False,
    source_name="dataset",
):
    if n_questions <= 0:
        return []
    rng = random.Random(seed)
    buckets = {label: [] for label in DIFFICULTY_LABELS}
    for row in rows:
        label = normalize_sampling_difficulty(row.get("sampling_difficulty", ""))
        buckets.setdefault(label, []).append(row)
    for bucket in buckets.values():
        rng.shuffle(bucket)

    targets = dict(difficulty_targets or _difficulty_targets(n_questions))
    selected = []
    shortages = {}
    for label in DIFFICULTY_LABELS:
        requested = int(targets.get(label, 0))
        available = len(buckets.get(label, []))
        selected.extend(buckets.get(label, [])[:min(requested, available)])
        if available < requested:
            shortages[label] = {"requested": requested, "available": available}

    if shortages and not allow_backfill:
        available_counts = {label: len(buckets.get(label, [])) for label in DIFFICULTY_LABELS}
        raise ValueError(
            f"Not enough {source_name} rows to satisfy balanced difficulty targets: "
            f"targets={targets}, available={available_counts}."
        )

    if len(selected) < n_questions and allow_backfill:
        selected_ids = {id(row) for row in selected}
        surplus = [
            row
            for label in DIFFICULTY_LABELS
            for row in buckets.get(label, [])
            if id(row) not in selected_ids
        ]
        rng.shuffle(surplus)
        selected.extend(surplus[:n_questions - len(selected)])

    if len(selected) < n_questions:
        raise ValueError(f"Only {len(selected)} eligible {source_name} questions; requested {n_questions}.")
    rng.shuffle(selected)
    return selected[:n_questions]


def sample_squad_rows(
    n_questions=50,
    *,
    split="train",
    seed=42,
    min_chars=300,
    max_chars=1200,
    dataset_path="data/squad_hf",
    balance_by_difficulty=False,
    difficulty_targets=None,
    allow_difficulty_backfill=False,
    strict_sft_inputs=False,
    require_answer_groundable=False,
    max_preflight_relation_share=0.0,
    strict_window_sentences=1,
    strict_min_question_overlap=0.20,
    excluded_question_ids=None,
):
    dataset = _load_split("rajpurkar/squad", split, dataset_path=dataset_path)
    excluded_question_ids = {
        str(value).strip() for value in (excluded_question_ids or ()) if str(value).strip()
    }
    eligible = []
    seen_content = set()
    preflight_relation_counts = {}
    max_per_preflight_relation = (
        max(1, int(n_questions * float(max_preflight_relation_share) + 0.999))
        if require_answer_groundable and float(max_preflight_relation_share) > 0.0
        else 0
    )
    indices = list(range(len(dataset)))
    random.Random(seed).shuffle(indices)
    for index, row in _iter_rows_by_indices(dataset, indices):
        context = normalize_space(_item_get(row, "context", ""))
        question = normalize_space(_item_get(row, "question", ""))
        answers = _item_get(row, "answers", {}) or {}
        answer_texts = answers.get("text") or []
        answer = normalize_space(answer_texts[0] if answer_texts else "")
        answer_start = _find_answer_start(context, answer)
        if not (
            min_chars <= len(context) <= max_chars
            and question
            and answer
            and answer_start is not None
        ):
            continue
        item = dict(row)
        item["context"] = context
        item["question"] = question
        item["answer"] = answer
        item["answer_start"] = answer_start
        item["answers"] = {"text": [answer], "answer_start": [answer_start]}
        item["source"] = "squad"
        item["squad_index"] = index
        item["sampling_difficulty"] = infer_squad_sampling_difficulty(item)
        item["sampling_difficulty_source"] = "squad_pre_alignment_heuristic"
        if str(item.get("id") or "").strip() in excluded_question_ids:
            continue
        if strict_sft_inputs:
            item = prepare_strict_sft_input_row(
                item,
                window_sentences=strict_window_sentences,
                min_question_overlap=strict_min_question_overlap,
            )
            if item is None:
                continue
        content_key = (
            normalize_space(item.get("context", "")).casefold(),
            normalize_space(item.get("question", "")).casefold(),
            normalize_space(item.get("answer", "")).casefold(),
        )
        if content_key in seen_content:
            continue
        if require_answer_groundable:
            grounding = answer_grounded_input_quality(item)
            if not grounding["valid"]:
                continue
            relation = grounding["relation"]
            if (
                max_per_preflight_relation
                and preflight_relation_counts.get(relation, 0) >= max_per_preflight_relation
            ):
                continue
            item["preflight_grounded_relation"] = grounding["relation"]
            item["preflight_relation_direction"] = grounding["relation_direction"]
            item["preflight_grounding_method"] = grounding["method"]
            item["preflight_grounding_valid"] = True
            preflight_relation_counts[relation] = (
                preflight_relation_counts.get(relation, 0) + 1
            )
        eligible.append(item)
        seen_content.add(content_key)
        if not balance_by_difficulty and len(eligible) >= n_questions:
            break

    if len(eligible) < n_questions:
        raise ValueError(f"Only {len(eligible)} eligible SQuAD questions; requested {n_questions}.")
    if balance_by_difficulty:
        return _balanced_sample(
            eligible,
            n_questions,
            seed=seed,
            difficulty_targets=difficulty_targets,
            allow_backfill=allow_difficulty_backfill,
            source_name="SQuAD",
        )
    return eligible[:n_questions]


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _hotpot_context_pairs(context):
    if isinstance(context, dict):
        titles = _as_list(context.get("title"))
        sentence_groups = _as_list(context.get("sentences"))
        return list(zip(titles, sentence_groups))
    pairs = []
    for entry in _as_list(context):
        if isinstance(entry, dict):
            pairs.append((entry.get("title", ""), entry.get("sentences", [])))
        elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
            pairs.append((entry[0], entry[1]))
    return pairs


def _hotpot_supporting_titles(supporting_facts):
    if isinstance(supporting_facts, dict):
        return {
            normalize_space(title)
            for title in _as_list(supporting_facts.get("title"))
            if normalize_space(title)
        }
    titles = set()
    for fact in _as_list(supporting_facts):
        if isinstance(fact, dict):
            title = fact.get("title", "")
        elif isinstance(fact, (list, tuple)) and fact:
            title = fact[0]
        else:
            title = ""
        title = normalize_space(title)
        if title:
            titles.add(title)
    return titles


def _hotpot_supporting_references(row):
    """Return normalized ``(title, sentence_index)`` support annotations."""

    supporting_facts = _item_get(row, "supporting_facts", {}) or {}
    references = []
    if isinstance(supporting_facts, dict):
        references = list(zip(
            _as_list(supporting_facts.get("title")),
            _as_list(supporting_facts.get("sent_id")),
        ))
    else:
        for fact in _as_list(supporting_facts):
            if isinstance(fact, dict):
                references.append((fact.get("title", ""), fact.get("sent_id")))
            elif isinstance(fact, (list, tuple)) and len(fact) >= 2:
                references.append((fact[0], fact[1]))

    output = []
    for title, sentence_id in references:
        title = normalize_space(title)
        try:
            sentence_id = int(sentence_id)
        except (TypeError, ValueError):
            continue
        if title and sentence_id >= 0:
            output.append((title, sentence_id))
    return output


def _hotpot_supporting_fact_records(row, documents=None):
    """Retain HotpotQA's annotated evidence sentences with their provenance."""
    references = _hotpot_supporting_references(row)

    sentence_groups = {
        normalize_space(title): _as_list(sentences)
        for title, sentences in _hotpot_context_pairs(
            _item_get(row, "context", {})
        )
        if normalize_space(title)
    }
    records = []
    provenance_lookup = {}
    for document in documents or []:
        document_title = normalize_space(document.get("title", ""))
        for sentence in document.get("sentences", []) or []:
            try:
                sentence_index = int(sentence.get("sentence_id", sentence.get("sentence_index", -1)))
            except (TypeError, ValueError):
                continue
            provenance_lookup[(document_title.casefold(), sentence_index)] = sentence

    for title, sentence_id in references:
        sentences = sentence_groups.get(title, [])
        if sentence_id < 0 or sentence_id >= len(sentences):
            continue
        sentence = normalize_space(sentences[sentence_id])
        if not sentence:
            continue
        record = {
            "title": title,
            "sentence_index": sentence_id,
            "sentence": sentence,
        }
        provenance = provenance_lookup.get((title.casefold(), sentence_id), {})
        if provenance:
            record.update({
                "evidence_id": provenance.get("evidence_id", ""),
                "document_id": provenance.get("document_id", ""),
                "sentence_id": provenance.get("sentence_id", str(sentence_id)),
                "is_supporting": True,
            })
        records.append(record)
    return records


def _join_hotpot_sentences(sentences):
    flat = []
    for sentence in _as_list(sentences):
        if isinstance(sentence, (list, tuple)):
            flat.extend(normalize_space(item) for item in sentence if normalize_space(item))
        else:
            sentence = normalize_space(sentence)
            if sentence:
                flat.append(sentence)
    return normalize_space(" ".join(flat))


def _build_hotpot_context(row, context_mode="supporting"):
    pairs = _hotpot_context_pairs(_item_get(row, "context", {}))
    supporting_titles = _hotpot_supporting_titles(_item_get(row, "supporting_facts", {}))
    selected = []
    for title, sentences in pairs:
        title = normalize_space(title)
        if context_mode == "supporting" and supporting_titles and title not in supporting_titles:
            continue
        text = _join_hotpot_sentences(sentences)
        if text:
            selected.append((title, text))
    if not selected and context_mode == "supporting":
        return _build_hotpot_context(row, context_mode="full")

    paragraphs = []
    for title, text in selected:
        if title and not text.casefold().startswith(title.casefold()):
            paragraphs.append(f"{title}. {text}")
        else:
            paragraphs.append(text)
    return normalize_space(" ".join(paragraphs)), supporting_titles


def _build_hotpot_documents(row, *, context_mode="supporting", sample_id=""):
    """Build structured documents without flattening sentence provenance."""

    from .provenance import normalize_documents

    pairs = _hotpot_context_pairs(_item_get(row, "context", {}))
    supporting_titles = _hotpot_supporting_titles(_item_get(row, "supporting_facts", {}))
    supporting_references = {
        (title.casefold(), sentence_id)
        for title, sentence_id in _hotpot_supporting_references(row)
    }
    selected = []
    for document_index, (title, sentences) in enumerate(pairs):
        title = normalize_space(title)
        if context_mode == "supporting" and supporting_titles and title not in supporting_titles:
            continue
        sentence_rows = []
        for sentence_index, sentence in enumerate(_as_list(sentences)):
            text = normalize_space(sentence)
            if not text:
                continue
            sentence_rows.append({
                "sentence_id": str(sentence_index),
                "text": text,
                "is_supporting": (title.casefold(), sentence_index) in supporting_references,
            })
        if sentence_rows:
            selected.append({
                "document_id": f"{sample_id}:doc_{document_index}",
                "title": title,
                "sentences": sentence_rows,
            })
    if not selected and context_mode == "supporting":
        return _build_hotpot_documents(row, context_mode="full", sample_id=sample_id)
    return normalize_documents(selected, context_id=sample_id)


def hotpot_row_to_squad_row(
    row,
    index,
    *,
    context_mode="supporting",
    require_answer_in_context=True,
    include_yes_no=False,
    min_chars=120,
    max_chars=2500,
):
    question = normalize_space(_item_get(row, "question", ""))
    answer = normalize_space(_item_get(row, "answer", ""))
    if not question or not answer:
        return None
    if answer.casefold() in {"yes", "no"} and not include_yes_no:
        return None

    effective_context_mode = context_mode
    context, supporting_titles = _build_hotpot_context(row, context_mode=effective_context_mode)
    answer_start = _find_answer_start(context, answer)
    if answer_start is None and context_mode == "supporting":
        full_context, full_supporting_titles = _build_hotpot_context(row, context_mode="full")
        full_start = _find_answer_start(full_context, answer)
        if full_start is not None:
            context = full_context
            supporting_titles = full_supporting_titles
            answer_start = full_start
            effective_context_mode = "full"

    if require_answer_in_context and answer_start is None:
        return None
    context_key = context.casefold()
    if supporting_titles and any(
        normalize_space(title).casefold() not in context_key
        for title in supporting_titles
    ):
        return None
    if not (min_chars <= len(context) <= max_chars):
        return None

    row_id = normalize_space(_item_get(row, "id", "") or _item_get(row, "_id", ""))
    if not row_id:
        row_id = stable_id(f"hotpotqa\n{question}\n{answer}", prefix="qa")
    sample_id = f"hotpotqa_{row_id}"
    documents = _build_hotpot_documents(
        row,
        context_mode=effective_context_mode,
        sample_id=sample_id,
    )
    evidence_records = [
        dict(sentence)
        for document in documents
        for sentence in document.get("sentences", []) or []
    ]
    title = ", ".join(sorted(supporting_titles)) or f"HotpotQA {index}"
    level = normalize_space(_item_get(row, "level", ""))
    return {
        "id": sample_id,
        "title": title,
        "context": context,
        "question": question,
        "answer": answer,
        "answer_start": answer_start,
        "answers": {
            "text": [answer],
            "answer_start": [answer_start if answer_start is not None else -1],
        },
        "source": "hotpotqa",
        "squad_index": index,
        "hotpotqa_index": index,
        "hotpotqa_id": row_id,
        "hotpotqa_level": level,
        "hotpotqa_type": normalize_space(_item_get(row, "type", "")),
        "supporting_titles": sorted(supporting_titles),
        "supporting_facts": _hotpot_supporting_fact_records(row, documents=documents),
        "documents": documents,
        "evidence_records": evidence_records,
        "hotpotqa_context_mode": effective_context_mode,
        "sampling_difficulty": normalize_sampling_difficulty(level),
        "sampling_difficulty_source": "hotpotqa_level",
    }


def hotpot_multihop_input_quality(item):
    """Preflight Hotpot structure without forcing a direct answer relation."""

    supporting_facts = [
        fact for fact in item.get("supporting_facts", []) or []
        if isinstance(fact, dict) and normalize_space(fact.get("sentence", ""))
    ]
    evidence_ids = list(dict.fromkeys(
        normalize_space(fact.get("evidence_id", ""))
        for fact in supporting_facts
        if normalize_space(fact.get("evidence_id", ""))
    ))
    document_ids = list(dict.fromkeys(
        normalize_space(fact.get("document_id", ""))
        for fact in supporting_facts
        if normalize_space(fact.get("document_id", ""))
    ))
    titles = list(dict.fromkeys(
        normalize_space(fact.get("title", ""))
        for fact in supporting_facts
        if normalize_space(fact.get("title", ""))
    ))
    answer = normalize_space(item.get("answer", ""))
    question = normalize_space(item.get("question", ""))
    support_text = normalize_space(" ".join(fact.get("sentence", "") for fact in supporting_facts))
    reasons = []
    if len(supporting_facts) < 2 or len(evidence_ids) < 2:
        reasons.append("hotpot_preflight_requires_two_supporting_facts")
    if max(len(document_ids), len(titles)) < 2:
        reasons.append("hotpot_preflight_requires_two_documents")
    if not answer or answer.casefold() not in support_text.casefold():
        reasons.append("hotpot_preflight_answer_not_in_support")
    question_tokens = set(_content_tokens(question)) - set(_content_tokens(answer))
    support_tokens = set(_content_tokens(support_text))
    overlap = len(question_tokens & support_tokens) / len(question_tokens) if question_tokens else 0.0
    if overlap < 0.15:
        reasons.append("hotpot_preflight_low_question_support_overlap")
    hotpot_type = normalize_space(item.get("hotpotqa_type", "bridge")).casefold() or "bridge"
    return {
        "valid": not reasons,
        "reasons": list(dict.fromkeys(reasons)),
        "relation": f"hotpot_{hotpot_type}_path",
        "relation_direction": "answer_is_object",
        "method": "hotpot_supporting_provenance",
        "supporting_fact_count": len(supporting_facts),
        "evidence_count": len(evidence_ids),
        "document_count": max(len(document_ids), len(titles)),
        "question_support_overlap": round(overlap, 4),
    }


def sample_hotpotqa_rows(
    n_questions=50,
    *,
    split="train",
    seed=42,
    dataset_name="hotpotqa/hotpot_qa",
    config_name="distractor",
    dataset_path="data/hotpotqa_hf",
    context_mode="supporting",
    require_answer_in_context=True,
    include_yes_no=False,
    min_chars=120,
    max_chars=2500,
    balance_by_difficulty=False,
    difficulty_targets=None,
    allow_difficulty_backfill=False,
    strict_sft_inputs=False,
    require_answer_groundable=False,
    max_preflight_relation_share=0.0,
    strict_window_sentences=0,
    strict_min_question_overlap=0.20,
    excluded_question_ids=None,
):
    dataset = _load_split(
        dataset_name,
        split,
        dataset_path=dataset_path,
        config_name=config_name,
    )
    eligible = []
    excluded_question_ids = {
        str(value).strip() for value in (excluded_question_ids or ()) if str(value).strip()
    }
    seen_content = set()
    preflight_relation_counts = {}
    max_per_preflight_relation = (
        max(1, int(n_questions * float(max_preflight_relation_share) + 0.999))
        if require_answer_groundable and float(max_preflight_relation_share) > 0.0
        else 0
    )
    indices = list(range(len(dataset)))
    random.Random(seed).shuffle(indices)
    for index, row in _iter_rows_by_indices(dataset, indices):
        item = hotpot_row_to_squad_row(
            row,
            index,
            context_mode=context_mode,
            require_answer_in_context=require_answer_in_context,
            include_yes_no=include_yes_no,
            min_chars=min_chars,
            max_chars=max_chars,
        )
        if item is not None:
            if str(item.get("id") or "").strip() in excluded_question_ids:
                continue
            if strict_sft_inputs:
                item = prepare_strict_sft_input_row(
                    item,
                    window_sentences=strict_window_sentences,
                    min_question_overlap=strict_min_question_overlap,
                )
                if item is None:
                    continue
            content_key = (
                normalize_space(item.get("context", "")).casefold(),
                normalize_space(item.get("question", "")).casefold(),
                normalize_space(item.get("answer", "")).casefold(),
            )
            if content_key in seen_content:
                continue
            if require_answer_groundable:
                grounding = hotpot_multihop_input_quality(item)
                if not grounding["valid"]:
                    grounding = answer_grounded_input_quality(item)
                if not grounding["valid"]:
                    continue
                relation = grounding["relation"]
                if (
                    max_per_preflight_relation
                    and preflight_relation_counts.get(relation, 0)
                    >= max_per_preflight_relation
                ):
                    continue
                item["preflight_grounded_relation"] = grounding["relation"]
                item["preflight_relation_direction"] = grounding["relation_direction"]
                item["preflight_grounding_method"] = grounding["method"]
                item["preflight_grounding_valid"] = True
                item["preflight_supporting_fact_count"] = grounding.get("supporting_fact_count", 1)
                item["preflight_evidence_count"] = grounding.get("evidence_count", 1)
                item["preflight_document_count"] = grounding.get("document_count", 1)
                preflight_relation_counts[relation] = (
                    preflight_relation_counts.get(relation, 0) + 1
                )
            eligible.append(item)
            seen_content.add(content_key)
            if not balance_by_difficulty and len(eligible) >= n_questions:
                break

    if len(eligible) < n_questions:
        raise ValueError(f"Only {len(eligible)} eligible HotpotQA questions; requested {n_questions}.")
    if balance_by_difficulty:
        return _balanced_sample(
            eligible,
            n_questions,
            seed=seed,
            difficulty_targets=difficulty_targets,
            allow_backfill=allow_difficulty_backfill,
            source_name="HotpotQA",
        )
    return eligible[:n_questions]


def contexts_from_question_rows(rows):
    contexts = []
    for source in ("squad", "hotpotqa"):
        source_rows = [row for row in rows if row.get("source") == source]
        contexts.extend(group_squad_rows(source_rows, source=source))
    for text_id, context in enumerate(contexts):
        context["text_id"] = text_id
        context["qa_count"] = len(context.get("qas", []))
    return contexts


def build_trial_question_set(
    *,
    squad_questions=50,
    hotpotqa_questions=50,
    seed=42,
    squad_split="train",
    hotpotqa_split="train",
    squad_dataset_path="data/squad_hf",
    hotpotqa_dataset_path="data/hotpotqa_hf",
    hotpotqa_dataset_name="hotpotqa/hotpot_qa",
    hotpotqa_config_name="distractor",
    squad_min_chars=300,
    squad_max_chars=1200,
    hotpotqa_min_chars=120,
    hotpotqa_max_chars=2500,
    hotpotqa_context_mode="supporting",
    require_hotpotqa_answer_in_context=True,
    include_hotpotqa_yes_no=False,
    balance_by_difficulty=False,
    allow_difficulty_backfill=False,
    squad_difficulty_targets=None,
    hotpotqa_difficulty_targets=None,
    strict_sft_inputs=False,
    require_answer_groundable=False,
    max_preflight_relation_share=0.0,
    hotpotqa_max_preflight_relation_share=None,
    strict_window_sentences=1,
    strict_min_question_overlap=0.20,
    excluded_question_ids=None,
):
    excluded_question_ids = {
        str(value).strip() for value in (excluded_question_ids or ()) if str(value).strip()
    }
    squad_difficulty_targets = dict(squad_difficulty_targets or _difficulty_targets(squad_questions))
    hotpotqa_difficulty_targets = dict(hotpotqa_difficulty_targets or _difficulty_targets(hotpotqa_questions))
    hotpotqa_relation_share = (
        max_preflight_relation_share
        if hotpotqa_max_preflight_relation_share is None
        else float(hotpotqa_max_preflight_relation_share)
    )
    squad_rows = sample_squad_rows(
        squad_questions,
        split=squad_split,
        seed=seed,
        min_chars=squad_min_chars,
        max_chars=squad_max_chars,
        dataset_path=squad_dataset_path,
        balance_by_difficulty=balance_by_difficulty,
        difficulty_targets=squad_difficulty_targets,
        allow_difficulty_backfill=allow_difficulty_backfill,
        strict_sft_inputs=strict_sft_inputs,
        require_answer_groundable=require_answer_groundable,
        max_preflight_relation_share=max_preflight_relation_share,
        strict_window_sentences=strict_window_sentences,
        strict_min_question_overlap=strict_min_question_overlap,
        excluded_question_ids=excluded_question_ids,
    ) if squad_questions else []
    hotpotqa_rows = sample_hotpotqa_rows(
        hotpotqa_questions,
        split=hotpotqa_split,
        seed=seed,
        dataset_name=hotpotqa_dataset_name,
        config_name=hotpotqa_config_name,
        dataset_path=hotpotqa_dataset_path,
        context_mode=hotpotqa_context_mode,
        require_answer_in_context=require_hotpotqa_answer_in_context,
        include_yes_no=include_hotpotqa_yes_no,
        min_chars=hotpotqa_min_chars,
        max_chars=hotpotqa_max_chars,
        balance_by_difficulty=balance_by_difficulty,
        difficulty_targets=hotpotqa_difficulty_targets,
        allow_difficulty_backfill=allow_difficulty_backfill,
        strict_sft_inputs=strict_sft_inputs,
        require_answer_groundable=require_answer_groundable,
        max_preflight_relation_share=hotpotqa_relation_share,
        strict_window_sentences=strict_window_sentences,
        strict_min_question_overlap=strict_min_question_overlap,
        excluded_question_ids=excluded_question_ids,
    ) if hotpotqa_questions else []
    rows = squad_rows + hotpotqa_rows
    contexts = contexts_from_question_rows(rows)
    summary = {
        "question_count": len(rows),
        "context_count": len(contexts),
        "source_question_counts": {
            "squad": len(squad_rows),
            "hotpotqa": len(hotpotqa_rows),
        },
        "source_sampling_difficulty_counts": {
            "squad": _difficulty_counts(squad_rows),
            "hotpotqa": _difficulty_counts(hotpotqa_rows),
        },
        "sampling_difficulty_counts": _difficulty_counts(rows),
        "balance_by_difficulty": balance_by_difficulty,
        "allow_difficulty_backfill": allow_difficulty_backfill,
        "strict_sft_inputs": strict_sft_inputs,
        "require_answer_groundable": require_answer_groundable,
        "max_preflight_relation_share": max_preflight_relation_share,
        "hotpotqa_max_preflight_relation_share": hotpotqa_relation_share,
        "preflight_relation_counts": dict(sorted(
            Counter(
                row.get("preflight_grounded_relation", "unknown")
                for row in rows
            ).items()
        )),
        "strict_window_sentences": strict_window_sentences,
        "strict_min_question_overlap": strict_min_question_overlap,
        "difficulty_targets": {
            "squad": squad_difficulty_targets,
            "hotpotqa": hotpotqa_difficulty_targets,
        },
        "source_context_counts": {
            "squad": sum(1 for item in contexts if item.get("source") == "squad"),
            "hotpotqa": sum(1 for item in contexts if item.get("source") == "hotpotqa"),
        },
        "seed": seed,
        "squad_split": squad_split,
        "hotpotqa_split": hotpotqa_split,
        "hotpotqa_context_mode": hotpotqa_context_mode,
        "include_hotpotqa_yes_no": include_hotpotqa_yes_no,
        "require_hotpotqa_answer_in_context": require_hotpotqa_answer_in_context,
        "excluded_question_id_count": len(excluded_question_ids),
    }
    return {"questions": rows, "contexts": contexts, "summary": summary}


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def write_trial_question_set(bundle, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    questions_path = write_jsonl(output_dir / "questions.jsonl", bundle["questions"])
    contexts_path = write_jsonl(output_dir / "contexts.jsonl", bundle["contexts"])
    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(bundle["summary"], file, indent=2, ensure_ascii=False)
    return {
        "questions_jsonl_path": str(questions_path),
        "contexts_jsonl_path": str(contexts_path),
        "summary_json_path": str(summary_path),
        **bundle["summary"],
    }
