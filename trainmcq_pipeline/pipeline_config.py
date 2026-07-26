"""Central configuration and registry helpers for TrainMCQ."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
GRAPH_PIPELINE_CONFIG_PATH = CONFIG_DIR / "graph_pipeline.yaml"
RELATION_REGISTRY_PATH = CONFIG_DIR / "relation_registry.yaml"

DEFAULT_GRAPH_PIPELINE_CONFIG = {
    "version": "inline_fallback",
    "dataset_version": "local_trainmcq_inline",
    "seed": 42,
    "graph": {
        "node_min_score": 0.35,
        "edge_min_score": 0.40,
        "entity_link_threshold": 0.86,
    },
    "claim": {
        "accepted_threshold": 0.35,
        "uncertain_threshold": 0.25,
        "unknown_relation_prior": 0.25,
    },
    "alignment": {
        "max_hops": 3,
        "min_path_score": 0.50,
    },
    "sft": {
        "min_relation_specificity": 0.50,
        "strict_graph_origins": ["raw_extractor_graph"],
    },
    "runtime": {
        "strict_mode": False,
        "allow_hashing_embedding_fallback": True,
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    },
    "qwen": {
        "model_id": "Qwen/Qwen2.5-3B-Instruct",
        "adapter_path": None,
        "runtime_profile": "cuda_4bit",
        "max_new_tokens": 256,
        "question_generation": {"do_sample": False, "temperature": 0.2, "top_p": 0.9},
        "distractor_generation": {"do_sample": False, "temperature": 0.2, "top_p": 0.9},
    },
    "source_reliability": {
        "family_priors": {
            "dependency_rule": 0.82,
            "surface_pattern": 0.86,
            "openie_transformer": 0.78,
            "event_srl": 0.80,
            "discourse_relation": 0.72,
            "literal_extractor": 0.88,
            "coreference_resolver": 0.76,
            "entity_detector": 0.78,
            "keyword_extractor": 0.45,
            "linker": 0.86,
            "unknown": 0.45,
        },
        "smoothing": {"alpha": 2.0, "beta": 2.0},
    },
}

DEFAULT_RELATION_REGISTRY = {
    "version": "inline_fallback",
    "relations": {
        "open_relation": {
            "canonical_id": "open_relation",
            "family": "open",
            "aliases": [],
            "inverse": None,
            "domain": ["CONCEPT"],
            "range": ["CONCEPT"],
            "question_types": ["WHAT_OBJECT"],
            "mcq_enabled": False,
            "manual_prior": 0.25,
        }
    },
}

_CONFIG_CACHE = None
_REGISTRY_CACHE = None


def _load_yaml(path: Path):
    try:
        import yaml
    except Exception:
        return None
    try:
        with path.open("r", encoding="utf-8") as file:
            return yaml.safe_load(file) or {}
    except FileNotFoundError:
        return None


def _deep_merge(base, override):
    if not isinstance(base, dict) or not isinstance(override, dict):
        return deepcopy(override)
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def get_pipeline_config(refresh=False):
    global _CONFIG_CACHE
    if _CONFIG_CACHE is not None and not refresh:
        return deepcopy(_CONFIG_CACHE)
    loaded = _load_yaml(GRAPH_PIPELINE_CONFIG_PATH)
    _CONFIG_CACHE = _deep_merge(DEFAULT_GRAPH_PIPELINE_CONFIG, loaded or {})
    return deepcopy(_CONFIG_CACHE)


def get_relation_registry(refresh=False):
    global _REGISTRY_CACHE
    if _REGISTRY_CACHE is not None and not refresh:
        return deepcopy(_REGISTRY_CACHE)
    loaded = _load_yaml(RELATION_REGISTRY_PATH)
    _REGISTRY_CACHE = _deep_merge(DEFAULT_RELATION_REGISTRY, loaded or {})
    return deepcopy(_REGISTRY_CACHE)


def config_hash(config=None, registry=None):
    payload = {
        "graph_pipeline": config if config is not None else get_pipeline_config(),
        "relation_registry": registry if registry is not None else get_relation_registry(),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def config_manifest():
    config = get_pipeline_config()
    registry = get_relation_registry()
    return {
        "config_version": config.get("version", ""),
        "dataset_version": config.get("dataset_version", ""),
        "relation_registry_version": registry.get("version", ""),
        "config_hash": config_hash(config, registry),
        "config_paths": {
            "graph_pipeline": str(GRAPH_PIPELINE_CONFIG_PATH),
            "relation_registry": str(RELATION_REGISTRY_PATH),
        },
    }


def _normalize_relation_key(text):
    return str(text or "").strip().replace(" ", "_").casefold()


def relation_entry(predicate):
    registry = get_relation_registry()
    relations = registry.get("relations", {}) or {}
    key = _normalize_relation_key(predicate)
    if key in relations:
        entry = deepcopy(relations[key])
        entry.setdefault("canonical_id", key)
        entry.setdefault("open_relation", False)
        return entry
    for canonical_id, entry in relations.items():
        aliases = entry.get("aliases", []) or []
        alias_keys = {_normalize_relation_key(alias) for alias in aliases}
        if key in alias_keys:
            resolved = deepcopy(entry)
            resolved.setdefault("canonical_id", canonical_id)
            resolved.setdefault("open_relation", False)
            return resolved
    open_entry = deepcopy(relations.get("open_relation", DEFAULT_RELATION_REGISTRY["relations"]["open_relation"]))
    open_entry["observed_relation"] = str(predicate or "")
    open_entry["open_relation"] = True
    return open_entry


def source_family_for(source):
    value = str(source or "").strip()
    key = value.casefold()
    if key.startswith("spacy_surface"):
        return "surface_pattern"
    if key.startswith("surface_pattern"):
        return "surface_pattern"
    if key.startswith("spacy_event"):
        return "event_srl"
    if key.startswith("spacy") or key in {"noun_chunk"}:
        return "dependency_rule"
    if "rebel" in key or "openie" in key:
        return "openie_transformer"
    if "keyword" in key or key == "keybert":
        return "keyword_extractor"
    if "coref" in key:
        return "coreference_resolver"
    if key.startswith("exact_") or "alias" in key or "embedding_similarity" in key:
        return "linker"
    if key:
        return "unknown"
    return "unknown"


def pattern_id_for(source, family=None):
    value = str(source or "").strip()
    family = family or source_family_for(value)
    key = value.casefold()
    prefixes = {
        "surface_pattern": ("spacy_surface_", "surface_pattern_"),
        "dependency_rule": ("spacy_",),
        "event_srl": ("spacy_event_", "event_"),
        "openie_transformer": ("rebel_", "openie_"),
        "keyword_extractor": ("keyword_", "keybert_"),
        "linker": ("exact_", "embedding_"),
    }.get(family, ())
    for prefix in prefixes:
        if key.startswith(prefix):
            return key[len(prefix):] or key
    return key or "unknown"


def source_metadata(source, features=None):
    features = features or {}
    family = str(features.get("source_family") or source_family_for(source))
    pattern_id = str(features.get("pattern_id") or pattern_id_for(source, family))
    return {"source_family": family, "pattern_id": pattern_id}


def source_reliability(source, features=None):
    config = get_pipeline_config()
    metadata = source_metadata(source, features)
    family_priors = (config.get("source_reliability", {}) or {}).get("family_priors", {}) or {}
    prior = float(family_priors.get(metadata["source_family"], family_priors.get("unknown", 0.45)))
    aligned = (features or {}).get("aligned_gold_count")
    total = (features or {}).get("extracted_count")
    if aligned is None or total in (None, 0, "0"):
        return prior, metadata
    smoothing = (config.get("source_reliability", {}) or {}).get("smoothing", {}) or {}
    alpha = float(smoothing.get("alpha", 2.0))
    beta = float(smoothing.get("beta", 2.0))
    aligned = max(0.0, float(aligned))
    total = max(aligned, float(total))
    reliability = (aligned + alpha * prior) / (total + alpha + beta)
    return max(0.0, min(1.0, reliability)), metadata
