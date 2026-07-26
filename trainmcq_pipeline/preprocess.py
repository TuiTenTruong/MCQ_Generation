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
LOG_FASTCOREF_LOAD = False
FASTCOREF_MAX_TOKENS_IN_BATCH = 1024
PRONOUNS = {
    "he", "him", "his", "she", "her", "hers", "it", "its", "they", "them", "their", "theirs",
    "this", "that", "these", "those"
}
POSSESSIVE_PRONOUNS = {"his", "her", "hers", "its", "their", "theirs"}
DEICTIC_NOMINAL_RE = re.compile(r"^(?:this|that|these|those)\s+[A-Za-z][\w'-]*$", re.IGNORECASE)
COREF_ANTECEDENT_CLAUSE_RE = re.compile(
    r"\s+(?:designed|created|written|built|located|completed|founded|established|"
    r"which|who|that)\b.*$",
    re.IGNORECASE,
)
PARENTHETICAL_NICKNAME_RE = re.compile(r"\s*\([\"'][^\"']{1,80}[\"']\)")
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

    output = []
    i = 0
    while i < len(tokens):
        collapsed = False
        for size in range(min(max_phrase_len, (len(tokens) - i) // 2), 0, -1):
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


def resolve_coreferences_with_fastcoref(text):
    global COREF_MODEL, COREF_BACKEND, COREF_ERROR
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
        preds = model.predict(
            texts=[text],
            max_tokens_in_batch=FASTCOREF_MAX_TOKENS_IN_BATCH,
        )
        print(f"FastCoref predict done: {time.time() - start_time:.1f}s")
    except Exception as error:
        COREF_MODEL = None
        COREF_BACKEND = "heuristic_fallback"
        COREF_ERROR = f"fastcoref_predict_failed: {error}"
        print(f"fastcoref predict failed, dung heuristic fallback: {error}")
        return None, []
    if not preds:
        return text, []
    try:
        clusters = preds[0].get_clusters(as_strings=False) or []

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
                    replacement = possessive_form(main) if mention.casefold() in POSSESSIVE_PRONOUNS else main
                    replacements.append((start, end, replacement, mention, main))
    except Exception as error:
        COREF_BACKEND = "heuristic_fallback"
        COREF_ERROR = f"fastcoref_postprocess_failed: {error}"
        print(f"fastcoref postprocess failed, dung heuristic fallback: {error}")
        return None, []

    resolved = text
    for start, end, replacement, _, _ in sorted(replacements, key=lambda item: item[0], reverse=True):
        resolved = resolved[:start] + replacement + resolved[end:]
    return collapse_adjacent_duplicate_phrases(resolved), replacements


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


def preprocess_text(text):
    cleaned = clean_text(text)
    coref = resolve_coreferences(cleaned)
    resolved_text = coref["resolved_text"]
    sentences = [normalize_space(sent.text) for sent in nlp(cleaned).sents]
    resolved_sentences = [normalize_space(sent.text) for sent in nlp(resolved_text).sents]
    segments = []

    for sentence in resolved_sentences:
        if is_graphable_sentence(sentence):
            segments.append(sentence)

    return {
        "cleaned_text": cleaned,
        "coref_backend": coref["backend"],
        "coref_error": coref["error"],
        "coref_replacements": coref["replacements"],
        "coref_resolved_text": resolved_text,
        "sentences": sentences,
        "resolved_sentences": resolved_sentences,
        "segments": list(dict.fromkeys(segments)),
    }
