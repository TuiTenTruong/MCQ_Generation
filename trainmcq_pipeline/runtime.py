"""Shared runtime dependencies and global model handles for TrainMCQ."""

import json
import hashlib
import os
import random
import re
import sys
import time
import unicodedata

import networkx as nx
import nltk
import requests
import spacy
import torch

from .pipeline_config import get_pipeline_config
try:
    from keybert import KeyBERT
except Exception:
    KeyBERT = None
try:
    from nltk.corpus import wordnet as _wordnet
except Exception:
    _wordnet = None
try:
    from sentence_transformers import SentenceTransformer, util, CrossEncoder
except Exception:
    SentenceTransformer = None
    CrossEncoder = None

    class _TorchUtil:
        @staticmethod
        def cos_sim(a, b):
            a = torch.as_tensor(a, dtype=torch.float32)
            b = torch.as_tensor(b, dtype=torch.float32)
            if a.dim() == 1:
                a = a.unsqueeze(0)
            if b.dim() == 1:
                b = b.unsqueeze(0)
            a = torch.nn.functional.normalize(a, p=2, dim=-1)
            b = torch.nn.functional.normalize(b, p=2, dim=-1)
            return torch.mm(a, b.transpose(0, 1))

    util = _TorchUtil()
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

random.seed(42)
RUNTIME_BACKENDS = {}
RUNTIME_FALLBACKS = []


def _runtime_config():
    return (get_pipeline_config().get("runtime", {}) or {})


def _env_flag(name, default=False):
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    return str(value).strip().casefold() not in {"0", "false", "no", "off", ""}


def _strict_runtime_enabled():
    return _env_flag("TRAINMCQ_STRICT_RUNTIME", _runtime_config().get("strict_mode", False))


def _record_backend(name, backend, model_id="", device="", fallback_reason=""):
    RUNTIME_BACKENDS[name] = {
        "backend": backend,
        "model_id": model_id,
        "device": device,
        "fallback_reason": fallback_reason,
    }
    if fallback_reason:
        RUNTIME_FALLBACKS.append({"name": name, "reason": fallback_reason, "backend": backend})


def runtime_manifest():
    return {
        "runtime_backends": dict(RUNTIME_BACKENDS),
        "runtime_fallbacks": list(RUNTIME_FALLBACKS),
        "strict_mode": _strict_runtime_enabled(),
        "seed": int(get_pipeline_config().get("seed", 42)),
    }


def assert_required_backends(
    *,
    require_embedding=True,
    require_keyword=True,
):
    """Fail before extraction when a production run silently degraded."""
    failures = []
    embedding = RUNTIME_BACKENDS.get("embedding_model", {})
    keyword = RUNTIME_BACKENDS.get("keyword_model", {})
    if require_embedding and embedding.get("backend") != "sentence_transformer":
        failures.append(
            "embedding_model="
            + str(embedding.get("backend") or "unavailable")
            + (f" ({embedding.get('fallback_reason')})" if embedding.get("fallback_reason") else "")
        )
    if require_keyword and keyword.get("backend") != "keybert":
        failures.append(
            "keyword_model="
            + str(keyword.get("backend") or "unavailable")
            + (f" ({keyword.get('fallback_reason')})" if keyword.get("fallback_reason") else "")
        )
    if failures:
        raise RuntimeError(
            "Required production runtime backends are unavailable: "
            + "; ".join(failures)
            + ". Cache/install the models or explicitly run with runtime fallbacks enabled."
        )
    return runtime_manifest()

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _maybe_download_nltk(package, resource):
    try:
        nltk.data.find(resource)
        return
    except LookupError:
        pass
    if os.environ.get("TRAINMCQ_ALLOW_MODEL_DOWNLOADS") == "1":
        nltk.download(package, quiet=True)


_maybe_download_nltk("wordnet", "corpora/wordnet")
_maybe_download_nltk("omw-1.4", "corpora/omw-1.4")


class _EmptyWordNet:
    NOUN = "n"

    def synsets(self, *args, **kwargs):
        return []


def _load_wordnet():
    if _wordnet is None:
        _record_backend("wordnet", "empty_fallback", fallback_reason="nltk_wordnet_import_failed")
        return _EmptyWordNet()
    try:
        _wordnet.synsets("test", pos=_wordnet.NOUN)
        _record_backend("wordnet", "nltk_wordnet", model_id="wordnet")
        return _wordnet
    except LookupError:
        print("WordNet corpus not available; WordNet distractors will be skipped.")
        _record_backend("wordnet", "empty_fallback", fallback_reason="nltk_wordnet_corpus_missing")
        return _EmptyWordNet()
    except Exception as exc:
        print(f"WordNet could not be loaded ({type(exc).__name__}); WordNet distractors will be skipped.")
        _record_backend("wordnet", "empty_fallback", fallback_reason=f"nltk_wordnet_load_failed:{type(exc).__name__}")
        return _EmptyWordNet()


wn = _load_wordnet()

nlp = spacy.load("en_core_web_sm")


class HashingEmbeddingModel:
    def __init__(self, dimensions=384):
        self.dimensions = int(dimensions)

    def to(self, device):
        return self

    def encode(self, sentences, convert_to_tensor=False, **kwargs):
        single = isinstance(sentences, str)
        items = [sentences] if single else list(sentences)
        vectors = [self._encode_one(item) for item in items]
        result = torch.stack(vectors) if vectors else torch.empty((0, self.dimensions), dtype=torch.float32)
        if single:
            result = result[0]
        return result if convert_to_tensor else result.cpu().numpy()

    def _encode_one(self, text):
        vector = torch.zeros(self.dimensions, dtype=torch.float32)
        tokens = re.findall(r"[a-z0-9]+", str(text or "").casefold())
        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "little")
            index = value % self.dimensions
            sign = 1.0 if (value >> 8) & 1 else -1.0
            vector[index] += sign
        norm = torch.linalg.vector_norm(vector)
        return vector / norm if norm > 0 else vector


class SimpleKeywordModel:
    def __init__(self, model=None):
        self.model = model

    def extract_keywords(self, text, keyphrase_ngram_range=(1, 3), stop_words="english", use_mmr=True, diversity=0.55, top_n=6):
        doc = nlp(str(text or ""))
        candidates = []
        seen = set()
        spans = list(doc.ents) + list(doc.noun_chunks)
        for span in spans:
            phrase = re.sub(r"\s+", " ", span.text).strip(" .,:;!?\"'")
            key = phrase.casefold()
            if not phrase or key in seen:
                continue
            seen.add(key)
            content = [token for token in nlp(phrase) if not token.is_stop and not token.is_punct and not token.is_space]
            if not content:
                continue
            score = min(0.95, 0.35 + 0.08 * len(content) + (0.15 if span.label_ else 0.0))
            candidates.append((phrase, score))
        return sorted(candidates, key=lambda item: (-item[1], item[0].casefold()))[:top_n]


def load_embedding_model():
    runtime_config = _runtime_config()
    strict_mode = _strict_runtime_enabled()
    allow_fallback = bool(runtime_config.get("allow_hashing_embedding_fallback", True))
    if _env_flag("TRAINMCQ_FORCE_HASHING_EMBEDDING", False):
        print("Using hashing embedding fallback by request.")
        _record_backend(
            "embedding_model",
            "hashing_embedding",
            fallback_reason="forced_by_TRAINMCQ_FORCE_HASHING_EMBEDDING",
        )
        return HashingEmbeddingModel()
    if SentenceTransformer is None:
        if strict_mode or not allow_fallback:
            raise RuntimeError("SentenceTransformer unavailable and hashing fallback is disabled.")
        print("SentenceTransformer unavailable; using hashing embedding fallback.")
        _record_backend("embedding_model", "hashing_embedding", fallback_reason="sentence_transformers_import_failed")
        return HashingEmbeddingModel()
    model_id = os.environ.get(
        "TRAINMCQ_EMBEDDING_MODEL",
        str(runtime_config.get("embedding_model") or "sentence-transformers/all-MiniLM-L6-v2"),
    )
    allow_downloads = os.environ.get("TRAINMCQ_ALLOW_MODEL_DOWNLOADS") == "1"
    try:
        model = SentenceTransformer(model_id) if allow_downloads else SentenceTransformer(model_id, local_files_only=True)
        _record_backend("embedding_model", "sentence_transformer", model_id=model_id)
        return model
    except TypeError:
        try:
            model = SentenceTransformer(model_id, model_kwargs={"local_files_only": not allow_downloads})
            _record_backend("embedding_model", "sentence_transformer", model_id=model_id)
            return model
        except Exception as error:
            if strict_mode or not allow_fallback:
                raise RuntimeError(f"SentenceTransformer load failed and hashing fallback is disabled: {error}") from error
            print(f"SentenceTransformer load failed; using hashing embedding fallback: {error}")
            _record_backend("embedding_model", "hashing_embedding", model_id=model_id, fallback_reason=str(error))
            return HashingEmbeddingModel()
    except Exception as error:
        if strict_mode or not allow_fallback:
            raise RuntimeError(f"SentenceTransformer load failed and hashing fallback is disabled: {error}") from error
        print(f"SentenceTransformer load failed; using hashing embedding fallback: {error}")
        _record_backend("embedding_model", "hashing_embedding", model_id=model_id, fallback_reason=str(error))
        return HashingEmbeddingModel()


def load_keyword_model(model):
    strict_mode = _strict_runtime_enabled()
    if _env_flag("TRAINMCQ_FORCE_SIMPLE_KEYWORD", False):
        if strict_mode:
            raise RuntimeError(
                "TRAINMCQ_FORCE_SIMPLE_KEYWORD is incompatible with strict runtime mode."
            )
        print("Using simple keyword fallback by request.")
        _record_backend(
            "keyword_model",
            "simple_keyword",
            fallback_reason="forced_by_TRAINMCQ_FORCE_SIMPLE_KEYWORD",
        )
        return SimpleKeywordModel(model)
    if KeyBERT is None:
        if strict_mode:
            raise RuntimeError("KeyBERT unavailable and strict runtime mode is enabled.")
        _record_backend("keyword_model", "simple_keyword", fallback_reason="keybert_import_failed")
        return SimpleKeywordModel(model)
    try:
        keyword = KeyBERT(model=model)
        _record_backend("keyword_model", "keybert")
        return keyword
    except Exception as error:
        if strict_mode:
            raise RuntimeError(f"KeyBERT load failed in strict runtime mode: {error}") from error
        print(f"KeyBERT load failed; using simple keyword fallback: {error}")
        _record_backend("keyword_model", "simple_keyword", fallback_reason=str(error))
        return SimpleKeywordModel(model)


def select_torch_device(torch_module=torch, requested=None, prefer_cuda=True):
    requested = str(requested or "").strip().lower()
    if requested in {"gpu", "cuda", "cuda:0"}:
        if torch_module.cuda.is_available():
            return "cuda:0"
        return "cpu"
    if requested == "cpu":
        return "cpu"
    if requested.startswith("cuda:"):
        return requested if torch_module.cuda.is_available() else "cpu"
    return "cuda:0" if prefer_cuda and torch_module.cuda.is_available() else "cpu"


embedding_model = load_embedding_model()
keyword_model = load_keyword_model(embedding_model)

NAMED_ENTITY_TYPES = {"PERSON", "ORG", "GPE", "LOC", "FAC", "EVENT", "WORK_OF_ART", "PRODUCT"}
HTTP_HEADERS = {"User-Agent": "TrainMCQ-Modal/1.0 educational research"}
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
WIKIDATA_SPARQL = "https://query.wikidata.org/sparql"

print("Môi trường đã sẵn sàng.")
