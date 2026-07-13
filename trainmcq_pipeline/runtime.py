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
        return _EmptyWordNet()
    try:
        _wordnet.synsets("test", pos=_wordnet.NOUN)
        return _wordnet
    except LookupError:
        print("WordNet corpus not available; WordNet distractors will be skipped.")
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
    if SentenceTransformer is None:
        print("SentenceTransformer unavailable; using hashing embedding fallback.")
        return HashingEmbeddingModel()
    model_id = os.environ.get("TRAINMCQ_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    allow_downloads = os.environ.get("TRAINMCQ_ALLOW_MODEL_DOWNLOADS") == "1"
    try:
        if allow_downloads:
            return SentenceTransformer(model_id)
        return SentenceTransformer(model_id, local_files_only=True)
    except TypeError:
        try:
            return SentenceTransformer(model_id, model_kwargs={"local_files_only": not allow_downloads})
        except Exception as error:
            print(f"SentenceTransformer load failed; using hashing embedding fallback: {error}")
            return HashingEmbeddingModel()
    except Exception as error:
        print(f"SentenceTransformer load failed; using hashing embedding fallback: {error}")
        return HashingEmbeddingModel()


def load_keyword_model(model):
    if KeyBERT is None:
        return SimpleKeywordModel(model)
    try:
        return KeyBERT(model=model)
    except Exception as error:
        print(f"KeyBERT load failed; using simple keyword fallback: {error}")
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
