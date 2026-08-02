import gc
import time

from .runtime import NAMED_ENTITY_TYPES, os, re, unicodedata, torch, nlp, select_torch_device

#Chuẩn hóa khoảng trắng trong văn bản
def normalize_space(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()

#Tạo ID chuẩn hóa
def canonical_id(text):
    text = normalize_space(text).casefold()
    text = text.replace("'s", "")
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[^\w]+", "_", text, flags=re.UNICODE)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "unknown"

#Làm sạch văn bản thô
def clean_text(text):
    text = text.replace("\u00a0", " ")
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+\.\S+", " ", text)
    return normalize_space(text)


COREF_MODEL = None
COREF_BACKEND = None
COREF_ERROR = None
COREF_RESULT_CACHE = {}
COREF_MODEL_ID = "biu-nlp/f-coref"
COREF_MODEL_REVISION = "main"
COREF_SNAPSHOT_PATTERNS = [
    "config.json",
    "merges.txt",
    "pytorch_model.bin",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
]
USE_FASTCOREF = os.environ.get("TRAINMCQ_USE_FASTCOREF", "1").strip().casefold() not in {
    "0", "false", "no", "off", ""
}
REQUIRE_FASTCOREF = os.environ.get("TRAINMCQ_REQUIRE_FASTCOREF", "0").strip().casefold() not in {
    "0", "false", "no", "off", ""
}
LOG_FASTCOREF_LOAD = False
FASTCOREF_MAX_TOKENS_IN_BATCH = int(
    os.environ.get("TRAINMCQ_FASTCOREF_MAX_TOKENS_IN_BATCH", "4096")
)
PRONOUNS = {
    "he", "him", "his", "she", "her", "hers", "it", "its", "they", "them", "their", "theirs",
    "this", "that", "these", "those"
}
COREF_TRIGGER_RE = re.compile(
    r"\b(?:" + "|".join(sorted(PRONOUNS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
POSSESSIVE_PRONOUNS = {"his", "her", "hers", "its", "their", "theirs"}
DEICTIC_NOMINAL_RE = re.compile(r"^(?:this|that|these|those)\s+[A-Za-z][\w'-]*$", re.IGNORECASE)
COREF_ANTECEDENT_CLAUSE_RE = re.compile(
    r"\s+(?:designed|created|written|built|located|completed|founded|established|"
    r"which|who|that)\b.*$",
    re.IGNORECASE,
)
PARENTHETICAL_NICKNAME_RE = re.compile(r"\s*\([\"'][^\"']{1,80}[\"']\)")
PARENTHETICAL_COREF_METADATA_RE = re.compile(r"\s*\([^()]{1,160}\)")
TRAILING_PARENTHETICAL_COREF_METADATA_RE = re.compile(r"\s*\([^)]*$")
NICKNAME_ONLY_RE = re.compile(r"^\(?\s*[\"'][^\"']{1,80}[\"']\s*\)?$")
ALLOW_REPEATED_SINGLE_WORDS = {
    "had", "that", "is", "was", "were", "do", "does", "did", "very", "so", "no",
}

#load mô hình coreference resolution
def patch_fastcoref_transformers_compat():
    try:
        from transformers.utils import logging as transformers_logging
        from transformers.modeling_utils import PreTrainedModel
        transformers_logging.set_verbosity_error()
        if not isinstance(getattr(PreTrainedModel, "all_tied_weights_keys", None), dict):
            PreTrainedModel.all_tied_weights_keys = {}
    except Exception:
        pass

    try:
        import math
        from fastcoref import modeling as fastcoref_modeling
        from fastcoref.utilities import util as fastcoref_util

        if getattr(fastcoref_modeling.CorefModel, "_trainmcq_stable_inference", False):
            return

        class _DictDataset:
            def __init__(self, data):
                self.data = data
                self.size = len(next(iter(data.values()), []))

            def __iter__(self):
                for index in range(self.size):
                    yield {key: values[index] for key, values in self.data.items()}

            def __len__(self):
                return self.size

        class _StableDynamicBatchSampler:
            def __init__(self, dataset, collator, max_tokens, max_segment_len, max_doc_len=None):
                self.max_tokens = max_tokens
                self.collator = collator
                self.max_segment_len = max_segment_len
                self.max_doc_len = max_doc_len
                if isinstance(dataset, dict):
                    indices = sorted(range(len(dataset["length"])), key=lambda i: dataset["length"][i])
                    self.dataset = _DictDataset({
                        key: [values[index] for index in indices]
                        for key, values in dataset.items()
                    })
                else:
                    self.dataset = dataset.sort("length", reverse=False)

            def __iter__(self):
                batch = []
                for example in self.dataset:
                    if self.max_doc_len is not None and example["length"] > self.max_doc_len:
                        continue
                    effective_length = math.ceil(example["length"] / self.max_segment_len) * self.max_segment_len
                    if batch and (len(batch) + 1) * effective_length > self.max_tokens:
                        yield self.collator(batch)
                        batch = []
                    batch.append(example)
                if batch:
                    yield self.collator(batch)

            def __len__(self):
                count = 0
                batch_size = 0
                for example in self.dataset:
                    if self.max_doc_len is not None and example["length"] > self.max_doc_len:
                        continue
                    effective_length = math.ceil(example["length"] / self.max_segment_len) * self.max_segment_len
                    if batch_size and (batch_size + 1) * effective_length > self.max_tokens:
                        count += 1
                        batch_size = 0
                    batch_size += 1
                return count + int(batch_size > 0)

        def _tokenize_with_spacy_tokenizer_only(texts, nlp):
            tokens_batch = []
            offsets_batch = []
            for doc in nlp.tokenizer.pipe(texts):
                tokens_batch.append([token.text for token in doc])
                offsets_batch.append([(token.idx, token.idx + len(token.text)) for token in doc])
            return {"tokens": tokens_batch, "offset_mapping": offsets_batch}

        def _create_dataset_without_hf_map(self, texts, is_split_into_words):
            texts = list(texts)
            batch = {"text": texts, "idx": list(range(len(texts)))}
            if is_split_into_words:
                batch["tokens"] = texts
            encoded = fastcoref_util.encode(
                batch,
                self.tokenizer,
                self.nlp if not is_split_into_words else None,
            )
            encoded["text"] = texts
            encoded["idx"] = list(range(len(texts)))
            return encoded

        original_batch_inference = fastcoref_modeling.CorefModel._batch_inference

        def _batch_inference_mode(self, batch):
            with torch.inference_mode():
                return original_batch_inference(self, batch)

        fastcoref_util.tokenize_with_spacy = _tokenize_with_spacy_tokenizer_only
        fastcoref_modeling.DynamicBatchSampler = _StableDynamicBatchSampler
        fastcoref_modeling.CorefModel._create_dataset = _create_dataset_without_hf_map
        fastcoref_modeling.CorefModel._batch_inference = _batch_inference_mode
        fastcoref_modeling.CorefModel._trainmcq_stable_inference = True
    except Exception as error:
        print(f"FastCoref runtime patch skipped: {error}")


def ensure_coref_model_snapshot():
    from huggingface_hub import snapshot_download

    download_args = {
        "repo_id": COREF_MODEL_ID,
        "revision": COREF_MODEL_REVISION,
        "allow_patterns": COREF_SNAPSHOT_PATTERNS,
        "max_workers": 1,
    }
    try:
        return snapshot_download(local_files_only=True, **download_args)
    except Exception:
        print(f"FastCoref cache miss; downloading {COREF_MODEL_ID} with resume support...")
        snapshot_path = snapshot_download(etag_timeout=30, **download_args)
        print(f"FastCoref snapshot ready: {snapshot_path}")
        return snapshot_path


def load_coref_model():
    global COREF_MODEL, COREF_BACKEND, COREF_ERROR
    if COREF_MODEL is not None or COREF_ERROR is not None:
        return COREF_MODEL
    if not USE_FASTCOREF:
        if REQUIRE_FASTCOREF:
            raise RuntimeError(
                "FastCoref is required for this production run but TRAINMCQ_USE_FASTCOREF is disabled."
            )
        COREF_MODEL = None
        COREF_BACKEND = "heuristic_fallback"
        COREF_ERROR = None
        return None
    try:
        patch_fastcoref_transformers_compat()
        from fastcoref import FCoref
        device = select_torch_device(torch, os.environ.get("TRAINMCQ_FASTCOREF_DEVICE"), prefer_cuda=True)
        model_path = ensure_coref_model_snapshot()
        if LOG_FASTCOREF_LOAD:
            COREF_MODEL = FCoref(model_name_or_path=model_path, device=device, enable_progress_bar=True)
        else:
            import contextlib
            import io
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                COREF_MODEL = FCoref(model_name_or_path=model_path, device=device, enable_progress_bar=False)
        COREF_BACKEND = f"fastcoref/FCoref/{device}"
    except Exception as error:
        COREF_MODEL = None
        COREF_BACKEND = "heuristic_fallback"
        COREF_ERROR = str(error)
        if REQUIRE_FASTCOREF:
            raise RuntimeError(f"FastCoref is required but could not be loaded: {error}") from error
        print(f"khong tai duoc fastcoref, dung heuristic fallback: {error}")
    return COREF_MODEL


def release_coref_model():
    global COREF_MODEL
    if COREF_MODEL is None:
        return
    COREF_MODEL = None
    gc.collect()
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    print("FastCoref model released after preprocessing.")

#đại từ
def is_pronoun_mention(text):
    return normalize_space(text).casefold() in PRONOUNS


def is_deictic_nominal_mention(text):
    """Return True for unresolved mentions such as ``this mural``."""
    return bool(DEICTIC_NOMINAL_RE.fullmatch(normalize_space(text)))

#sở hữu cách
def possessive_form(entity):
    entity = normalize_space(entity)
    if not entity:
        return entity
    return entity + "'" if entity.endswith("s") else entity + "'s"


def collapse_adjacent_duplicate_phrases(text, max_phrase_len=6):
    tokens = normalize_space(text).split()
    if len(tokens) < 2:
        return normalize_space(text)

    def key(token):
        return token.strip(".,;:!?\"'()[]{}").casefold()

    def ends_sentence(token):
        return bool(re.search(r"[.!?][\"')\]]*$", token))

    output = []
    i = 0
    while i < len(tokens):
        collapsed = False
        for size in range(min(max_phrase_len, (len(tokens) - i) // 2), 0, -1):
            if ends_sentence(tokens[i + size - 1]):
                continue
            left = [key(token) for token in tokens[i:i + size]]
            right = [key(token) for token in tokens[i + size:i + 2 * size]]
            if left and left == right and any(left):
                if size == 1 and left[0] in ALLOW_REPEATED_SINGLE_WORDS:
                    continue
                output.extend(tokens[i:i + size])
                i += 2 * size
                collapsed = True
                break
        if not collapsed:
            output.append(tokens[i])
            i += 1
    return normalize_space(" ".join(output))


def compact_coref_antecedent(mention):
    """Keep a nominal antecedent without copying relative/participial clauses."""
    mention = normalize_space(mention).strip(" .,:;!?\"'")
    if not mention:
        return ""
    mention = re.split(r"\s*[,;]\s*", mention, maxsplit=1)[0]
    mention = PARENTHETICAL_NICKNAME_RE.sub("", mention)
    mention = PARENTHETICAL_COREF_METADATA_RE.sub("", mention)
    mention = TRAILING_PARENTHETICAL_COREF_METADATA_RE.sub("", mention)
    mention = COREF_ANTECEDENT_CLAUSE_RE.sub("", mention)
    mention = re.sub(
        r"^(?:his|her|their)\s+(?:son|daughter|father|mother|brother|sister)\s+",
        "",
        mention,
        flags=re.IGNORECASE,
    )
    return normalize_space(mention).strip(" .,:;!?\"'")


def iter_valid_coref_spans(text, cluster):
    """Yield only valid character spans from a FastCoref cluster."""
    text_len = len(text)
    if not cluster:
        return
    for mention in cluster:
        if mention is None:
            continue
        if isinstance(mention, dict):
            mention = (mention.get("start"), mention.get("end"))
        try:
            if len(mention) != 2:
                continue
            start, end = mention
        except (TypeError, ValueError):
            continue
        try:
            start = int(start)
            end = int(end)
        except (TypeError, ValueError):
            continue
        if start < 0 or end <= start or start >= text_len:
            continue
        yield start, min(end, text_len)


def choose_cluster_main(text, cluster):
    """Choose the most specific short nominal mention in a coreference cluster."""
    candidates = []
    for start, end in iter_valid_coref_spans(text, cluster):
        raw_mention = normalize_space(text[start:end])
        if not raw_mention or is_pronoun_mention(raw_mention):
            continue
        if NICKNAME_ONLY_RE.fullmatch(raw_mention):
            continue
        mention = compact_coref_antecedent(raw_mention)
        if NICKNAME_ONLY_RE.fullmatch(mention):
            continue
        words = mention.split()
        if not mention or len(words) > 8:
            continue
        title_tokens = sum(
            bool(word[:1].isupper())
            for word in words
            if word.casefold() not in {"the", "a", "an", "of", "and", "for"}
        )
        deictic_penalty = 6.0 if is_deictic_nominal_mention(mention) else 0.0
        specificity_bonus = 1.0 if re.search(
            r"\b(?:mural|painting|album|book|novel|film|library|stadium|company|university)\b",
            mention,
            flags=re.IGNORECASE,
        ) else 0.0
        score = 2.0 * title_tokens + specificity_bonus - 0.10 * len(words) - deictic_penalty
        candidates.append((score, -len(words), mention))
    return max(candidates)[2] if candidates else None


def _text_requires_coref(text):
    return bool(COREF_TRIGGER_RE.search(str(text or "")))


def _postprocess_coref_prediction(text, prediction):
    if prediction is None:
        return text, []
    clusters = prediction.get_clusters(as_strings=False) or []
    replacements = []
    for cluster in clusters:
        valid_spans = list(iter_valid_coref_spans(text, cluster))
        if not valid_spans:
            continue
        main = choose_cluster_main(text, valid_spans)
        if not main:
            continue
        for start, end in valid_spans:
            mention = normalize_space(text[start:end])
            if not mention or mention == main:
                continue
            if is_pronoun_mention(mention) or is_deictic_nominal_mention(mention):
                replacement = (
                    possessive_form(main)
                    if mention.casefold() in POSSESSIVE_PRONOUNS
                    else main
                )
                replacements.append((start, end, replacement, mention, main))

    resolved = text
    for start, end, replacement, _, _ in sorted(
        replacements,
        key=lambda item: item[0],
        reverse=True,
    ):
        resolved = resolved[:start] + replacement + resolved[end:]
    return collapse_adjacent_duplicate_phrases(resolved), replacements


def prefetch_coreferences_with_fastcoref(texts):
    """Batch FastCoref work and cache results for the following context loop."""
    global COREF_MODEL, COREF_BACKEND, COREF_ERROR
    cleaned_texts = []
    seen_texts = set()
    for value in texts:
        text = clean_text(value)
        if not text or text in seen_texts:
            continue
        seen_texts.add(text)
        cleaned_texts.append(text)
    pending = []
    for text in cleaned_texts:
        if text in COREF_RESULT_CACHE:
            continue
        if not _text_requires_coref(text):
            COREF_RESULT_CACHE[text] = (text, [])
            continue
        pending.append(text)
    if not pending:
        return {
            "input_texts": len(cleaned_texts),
            "inferred_texts": 0,
            "skipped_texts": len(cleaned_texts),
            "seconds": 0.0,
        }

    model = load_coref_model()
    if model is None:
        return {
            "input_texts": len(cleaned_texts),
            "inferred_texts": 0,
            "skipped_texts": len(cleaned_texts) - len(pending),
            "seconds": 0.0,
        }

    start_time = time.time()
    try:
        if str(getattr(model, "device", "")).startswith("cuda"):
            torch.backends.cuda.matmul.allow_tf32 = True
        print(
            "FastCoref batch predict start: "
            f"texts={len(pending)} chars={sum(len(text) for text in pending)} "
            f"device={getattr(model, 'device', 'unknown')} "
            f"max_tokens={FASTCOREF_MAX_TOKENS_IN_BATCH}",
            flush=True,
        )
        predictions = model.predict(
            texts=pending,
            max_tokens_in_batch=FASTCOREF_MAX_TOKENS_IN_BATCH,
        )
        if len(predictions) != len(pending):
            raise RuntimeError(
                f"FastCoref returned {len(predictions)} predictions for {len(pending)} texts."
            )
        for text, prediction in zip(pending, predictions):
            COREF_RESULT_CACHE[text] = _postprocess_coref_prediction(text, prediction)
    except Exception as error:
        COREF_MODEL = None
        COREF_BACKEND = "heuristic_fallback"
        COREF_ERROR = f"fastcoref_batch_predict_failed: {error}"
        if REQUIRE_FASTCOREF:
            raise RuntimeError(
                f"FastCoref batch prediction failed in production mode: {error}"
            ) from error
        print(f"fastcoref batch predict failed, dung heuristic fallback: {error}")
        return {
            "input_texts": len(cleaned_texts),
            "inferred_texts": 0,
            "skipped_texts": len(cleaned_texts) - len(pending),
            "seconds": round(time.time() - start_time, 4),
        }

    elapsed = time.time() - start_time
    print(
        f"FastCoref batch predict done: texts={len(pending)} seconds={elapsed:.1f}",
        flush=True,
    )
    return {
        "input_texts": len(cleaned_texts),
        "inferred_texts": len(pending),
        "skipped_texts": len(cleaned_texts) - len(pending),
        "seconds": round(elapsed, 4),
    }


def resolve_coreferences_with_fastcoref(text):
    global COREF_MODEL, COREF_BACKEND, COREF_ERROR
    cached = COREF_RESULT_CACHE.pop(text, None)
    if cached is not None:
        return cached
    if not _text_requires_coref(text):
        COREF_BACKEND = (
            COREF_BACKEND
            or ("fastcoref/not_required" if USE_FASTCOREF else "heuristic_fallback")
        )
        return text, []

    model = load_coref_model()
    if model is None:
        return None, []

    try:
        if str(getattr(model, "device", "")).startswith("cuda"):
            torch.backends.cuda.matmul.allow_tf32 = True
        start_time = time.time()
        print(
            "FastCoref predict start: "
            f"chars={len(text)} device={getattr(model, 'device', 'unknown')} "
            f"max_tokens={FASTCOREF_MAX_TOKENS_IN_BATCH}"
        )
        predictions = model.predict(
            texts=[text],
            max_tokens_in_batch=FASTCOREF_MAX_TOKENS_IN_BATCH,
        )
        prediction = predictions[0] if predictions else None
        resolved = _postprocess_coref_prediction(text, prediction)
        print(f"FastCoref predict done: {time.time() - start_time:.1f}s")
        return resolved
    except Exception as error:
        COREF_MODEL = None
        COREF_BACKEND = "heuristic_fallback"
        COREF_ERROR = f"fastcoref_predict_failed: {error}"
        if REQUIRE_FASTCOREF:
            raise RuntimeError(f"FastCoref prediction failed in production mode: {error}") from error
        print(f"fastcoref predict failed, dung heuristic fallback: {error}")
        return None, []


def resolve_pronouns_heuristic(sentences):
    output = []
    last_person = None
    last_entity = None
    for original_sentence in sentences:
        sentence = original_sentence
        if last_person:
            sentence = re.sub(r"^(He|She|They)\b", last_person, sentence, count=1, flags=re.IGNORECASE)
        if last_entity:
            sentence = re.sub(r"^(It|This|That)\b", last_entity, sentence, count=1, flags=re.IGNORECASE)
        output.append(sentence)
        for ent in nlp(original_sentence).ents:
            if ent.label_ == "PERSON":
                last_person = ent.text
            elif ent.label_ in NAMED_ENTITY_TYPES:
                last_entity = ent.text
    return output


def resolve_coreferences(text):
    resolved_text, replacements = resolve_coreferences_with_fastcoref(text)
    if resolved_text is not None:
        return {
            "backend": COREF_BACKEND,
            "resolved_text": resolved_text,
            "replacements": [
                {"pronoun": old, "antecedent": main, "replacement": repl, "start": start, "end": end}
                for start, end, repl, old, main in replacements
            ],
            "error": None,
        }

    sentences = [normalize_space(sent.text) for sent in nlp(text).sents]
    resolved_sentences = resolve_pronouns_heuristic(sentences)
    return {
        "backend": COREF_BACKEND or "heuristic_fallback",
        "resolved_text": collapse_adjacent_duplicate_phrases(" ".join(resolved_sentences)),
        "replacements": [],
        "error": COREF_ERROR,
    }


def is_graphable_sentence(sentence):
    """Keep sentences with a grounded relation even when POS tagging misses its verb."""
    sentence = normalize_space(sentence)
    if not sentence:
        return False
    doc = nlp(sentence)
    content_tokens = [token for token in doc if token.is_alpha and not token.is_stop]
    has_noun = any(token.pos_ in {"NOUN", "PROPN"} for token in doc)
    has_verb = any(token.pos_ in {"VERB", "AUX"} for token in doc)
    if len(content_tokens) < 3 or not has_noun:
        return False
    if has_verb:
        return True

    # Some short broadcast/air constructions are consistently tagged as noun
    # sequences (for example, ``SBC TV air from Bosaso``).  The declarative
    # surface registry is stricter evidence of a relation than a broad lexical
    # verb whitelist, so reuse it as the fallback gate.
    from .surface_rules import iter_surface_emissions

    return next(iter_surface_emissions(sentence, {}), None) is not None


def preprocess_text(text, *, deduplicate_segments=True):
    cleaned = clean_text(text)
    coref = resolve_coreferences(cleaned)
    resolved_text = coref["resolved_text"]
    sentences = [normalize_space(sent.text) for sent in nlp(cleaned).sents]
    resolved_sentences = [normalize_space(sent.text) for sent in nlp(resolved_text).sents]
    segments = []

    for sentence in resolved_sentences:
        if is_graphable_sentence(sentence):
            segments.append(sentence)

    if deduplicate_segments:
        segments = list(dict.fromkeys(segments))
    return {
        "cleaned_text": cleaned,
        "coref_backend": coref["backend"],
        "coref_error": coref["error"],
        "coref_replacements": coref["replacements"],
        "coref_resolved_text": resolved_text,
        "sentences": sentences,
        "resolved_sentences": resolved_sentences,
        "segments": segments,
    }


def _record_match_score(sentence, record_text):
    sentence_key = normalize_space(sentence).casefold()
    record_key = normalize_space(record_text).casefold()
    if not sentence_key or not record_key:
        return 0.0
    if sentence_key == record_key:
        return 1.0
    if sentence_key in record_key or record_key in sentence_key:
        return min(len(sentence_key), len(record_key)) / max(len(sentence_key), len(record_key))
    sentence_tokens = set(re.findall(r"[^\W_]+", sentence_key, flags=re.UNICODE))
    record_tokens = set(re.findall(r"[^\W_]+", record_key, flags=re.UNICODE))
    if not sentence_tokens or not record_tokens:
        return 0.0
    return len(sentence_tokens & record_tokens) / len(sentence_tokens | record_tokens)


def _match_document_sentence(sentence, records, preferred_index=None):
    best = None
    best_score = 0.0
    for record in records or []:
        score = _record_match_score(sentence, record.get("text", ""))
        if score > best_score:
            best = record
            best_score = score
    if best is not None and best_score >= 0.45:
        return best
    if preferred_index is not None and 0 <= preferred_index < len(records or []):
        return records[preferred_index]
    return best


def _document_title_reference(title):
    """Return the lexical page subject, excluding disambiguation metadata."""
    title = normalize_space(title)
    return normalize_space(re.sub(r"\s*\([^()]{1,60}\)\s*$", "", title))


def document_title_alias_statement(title, lead_sentence):
    """Create a provenance-backed alias assertion for a biographical page lead."""
    title_reference = _document_title_reference(title)
    lead_sentence = normalize_space(lead_sentence)
    if not title_reference or not lead_sentence:
        return ""
    lead_doc = nlp(lead_sentence)
    people = [
        entity for entity in lead_doc.ents
        if entity.label_ == "PERSON" and entity.start_char == 0
    ]
    if not people:
        return ""
    full_name = max(people, key=lambda entity: entity.end_char).text
    if canonical_id(full_name) == canonical_id(title_reference):
        return ""
    full_tokens = re.findall(r"[^\W_]+", full_name.casefold(), flags=re.UNICODE)
    title_tokens = re.findall(r"[^\W_]+", title_reference.casefold(), flags=re.UNICODE)
    if (
        len(full_tokens) < 2
        or len(title_tokens) < 2
        or full_tokens[-1] != title_tokens[-1]
    ):
        return ""
    return f"{full_name} is also known as {title_reference}."


def anchor_document_title_references(original_sentence, resolved_sentence, title, intro_text=""):
    """Resolve high-confidence page-subject mentions from document metadata.

    HotpotQA preserves Wikipedia titles, which are legitimate provenance rather
    than question-derived hints.  Coreference models still commonly leave
    generic subjects such as ``The character`` unresolved.  This helper only
    handles a few page-lead shapes whose referent is established by the intro.
    """
    original_sentence = normalize_space(original_sentence)
    resolved_sentence = normalize_space(resolved_sentence) or original_sentence
    title_reference = _document_title_reference(title)
    intro_text = normalize_space(intro_text)
    if not original_sentence or not title_reference:
        return resolved_sentence, []

    escaped_title = re.escape(title_reference)
    title_established = bool(re.search(
        rf"^(?:the\s+)?{escaped_title}(?:\s*\([^)]*\))?\s+(?:is|are|was|were)\b",
        intro_text,
        flags=re.IGNORECASE,
    ))
    replacements = []

    def replace_original_prefix(prefix_pattern, replacement):
        nonlocal resolved_sentence
        match = re.match(prefix_pattern, original_sentence, flags=re.IGNORECASE)
        if not match:
            return False
        tail = original_sentence[match.end():]
        if resolved_sentence.casefold().startswith(replacement.casefold()):
            return False
        tail_index = resolved_sentence.find(tail) if tail else -1
        if 0 <= tail_index <= 120:
            resolved_sentence = replacement + resolved_sentence[tail_index:]
        else:
            resolved_sentence = replacement + tail
        replacements.append({
            "pronoun": match.group(0),
            "antecedent": title_reference,
            "replacement": replacement,
            "source": "document_title_anchor",
        })
        return True

    title_has_typed_suffix = bool(re.search(
        r"\((?:film|album|book|novel|song|TV\s+series|band)\)\s*$",
        normalize_space(title),
        flags=re.IGNORECASE,
    ))
    if re.match(r"^It\b", original_sentence, flags=re.IGNORECASE) and (
        title_established or title_has_typed_suffix
    ):
        replace_original_prefix(r"^It\b", title_reference)

    character_established = title_established and bool(re.search(
        rf"(?:the\s+)?{escaped_title}[^.;]{{0,100}}\b(?:character|mascot|cartoon)\b",
        intro_text,
        flags=re.IGNORECASE,
    ))
    if character_established and re.match(
        r"^The\s+character\b", original_sentence, flags=re.IGNORECASE
    ):
        replace_original_prefix(r"^The\s+character\b", title_reference)

    if title_established and re.match(
        r"^The\s+final\s+(?:will\s+)?(?:be\s+)?held\s+(?:at|in)\b",
        original_sentence,
        flags=re.IGNORECASE,
    ):
        # In competition pages, ``The final`` denotes the page event.  Using
        # the document title makes its venue fact connect to the other facts
        # about that competition while retaining the original provenance text.
        replace_original_prefix(r"^The\s+final\b", title_reference)

    work_established = title_established and bool(re.search(
        rf"(?:the\s+)?{escaped_title}[^.;]{{0,100}}"
        r"\b(?:album|book|film|novel|play|series|song|trilogy|work)\b",
        intro_text,
        flags=re.IGNORECASE,
    ))
    if work_established and re.search(
        r"\bpublishing\s+rights\b", original_sentence, flags=re.IGNORECASE
    ) and not re.search(escaped_title, resolved_sentence, flags=re.IGNORECASE):
        resolved_sentence = re.sub(
            r"\bpublishing\s+rights\b",
            f"{title_reference} publishing rights",
            resolved_sentence,
            count=1,
            flags=re.IGNORECASE,
        )
        replacements.append({
            "pronoun": "publishing rights",
            "antecedent": title_reference,
            "replacement": f"{title_reference} publishing rights",
            "source": "document_title_anchor",
        })

    return normalize_space(resolved_sentence), replacements


def preprocess_documents(documents, *, context_id=""):
    """Preprocess documents independently while retaining sentence provenance.

    Coreference is intentionally scoped to a document.  It may rewrite a
    segment, so both the resolved extractor text and original source sentence
    are retained in ``segment_records``.
    """

    from .provenance import flatten_evidence_records, normalize_documents

    normalized_documents = normalize_documents(documents, context_id=context_id)
    if not normalized_documents:
        return None

    segments = []
    segment_records = []
    cleaned_texts = []
    resolved_texts = []
    sentences = []
    resolved_sentences = []
    coref_replacements = []
    coref_backends = []
    coref_errors = []

    for document in normalized_documents:
        source_records = list(document.get("sentences", []) or [])
        document_text = normalize_space(" ".join(
            record.get("text", "") for record in source_records
        ))
        if not document_text:
            continue
        processed = preprocess_text(document_text, deduplicate_segments=False)
        original_sentences = processed.get("sentences", []) or []
        document_intro = normalize_space(" ".join(
            record.get("text", "") for record in source_records[:2]
        ))
        anchored_sentences = []
        title_replacements = []
        for sentence_index, resolved_sentence in enumerate(
            processed.get("resolved_sentences", []) or []
        ):
            original_sentence = (
                original_sentences[sentence_index]
                if sentence_index < len(original_sentences)
                else resolved_sentence
            )
            anchored, replacements = anchor_document_title_references(
                original_sentence,
                resolved_sentence,
                document.get("title", ""),
                document_intro,
            )
            anchored_sentences.append(anchored)
            title_replacements.extend(replacements)
        processed["resolved_sentences"] = anchored_sentences
        processed["coref_resolved_text"] = normalize_space(" ".join(anchored_sentences))
        processed.setdefault("coref_replacements", []).extend(title_replacements)
        cleaned_texts.append(processed.get("cleaned_text", ""))
        resolved_texts.append(processed.get("coref_resolved_text", ""))
        sentences.extend(processed.get("sentences", []) or [])
        resolved_sentences.extend(processed.get("resolved_sentences", []) or [])
        coref_replacements.extend(processed.get("coref_replacements", []) or [])
        if processed.get("coref_backend"):
            coref_backends.append(processed.get("coref_backend"))
        if processed.get("coref_error"):
            coref_errors.append(processed.get("coref_error"))

        for sentence_index, resolved_sentence in enumerate(processed.get("resolved_sentences", []) or []):
            resolved_sentence = normalize_space(resolved_sentence)
            if not resolved_sentence or not is_graphable_sentence(resolved_sentence):
                continue
            original_sentence = (
                original_sentences[sentence_index]
                if sentence_index < len(original_sentences)
                else resolved_sentence
            )
            source = _match_document_sentence(
                original_sentence,
                source_records,
                preferred_index=sentence_index,
            ) or {}
            row = dict(source)
            row.update({
                "document_id": document.get("document_id", ""),
                "title": document.get("title", ""),
                "resolved_text": resolved_sentence,
                "segment_text": resolved_sentence,
                "source_text": normalize_space(source.get("text", original_sentence)),
            })
            segments.append(resolved_sentence)
            segment_records.append(row)

        alias_statement = document_title_alias_statement(
            document.get("title", ""),
            source_records[0].get("text", "") if source_records else "",
        )
        if alias_statement and is_graphable_sentence(alias_statement):
            source = dict(source_records[0])
            source.update({
                "document_id": document.get("document_id", ""),
                "title": document.get("title", ""),
                "resolved_text": alias_statement,
                "segment_text": alias_statement,
                "source_text": normalize_space(source.get("text", "")),
            })
            segments.append(alias_statement)
            segment_records.append(source)
            resolved_sentences.append(alias_statement)
            coref_replacements.append({
                "pronoun": document.get("title", ""),
                "antecedent": alias_statement.split(" is also known as ", 1)[0],
                "replacement": alias_statement,
                "source": "document_title_alias",
            })

    evidence_records = flatten_evidence_records(
        normalized_documents,
        context_id=context_id,
    )
    return {
        "cleaned_text": normalize_space(" ".join(cleaned_texts)),
        "coref_backend": "+".join(dict.fromkeys(coref_backends)) or "not_required",
        "coref_error": " | ".join(dict.fromkeys(coref_errors)) or None,
        "coref_replacements": coref_replacements,
        "coref_resolved_text": normalize_space(" ".join(resolved_texts)),
        "sentences": sentences,
        "resolved_sentences": resolved_sentences,
        # Do not globally deduplicate: identical sentences in distinct Hotpot
        # documents must retain both provenance records.
        "segments": segments,
        "segment_records": segment_records,
        "documents": normalized_documents,
        "evidence_records": evidence_records,
        "provenance_enabled": True,
    }
