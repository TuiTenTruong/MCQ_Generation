"""Central configuration and registry helpers for TrainMCQ."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
GRAPH_PIPELINE_CONFIG_PATH = CONFIG_DIR / "graph_pipeline.yaml"
RELATION_REGISTRY_PATH = CONFIG_DIR / "relation_registry.yaml"

DEFAULT_GRAPH_PIPELINE_CONFIG = {
    "version": "inline_fallback",
    "dataset_version": "local_trainmcq_inline",
    "seed": 42,
    "contracts": {
        "evidence_provenance": "document_sentence_v1",
        "question_plan": "graph_first_question_plan_v2",
        "question_generator": "masked_question_plan_v3",
        "question_output": "question_json_v2",
        "mcq_validator": "graph_mcq_validator_v1",
        "difficulty": "complete_item_difficulty_v1",
    },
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
        # Kept opt-in for diagnostic comparisons.  Production strict export
        # remains raw-graph-only; extraction promotes safe dependency frames.
        "evidence_grounded_projection": False,
        "allow_dynamic_evidence_relations": True,
        # "graph" conditions the generator on structural difficulty; "sampling"
        # restores the dataset-heuristic label.
        "difficulty_label_source": "graph",
        # When false, relations inferred from the gold question are still
        # recorded but never exported as SFT input features.
        "allow_question_derived_relations": False,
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
            "qa_oracle": 0.90,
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


def _strip_yaml_comment(line: str) -> str:
    """Remove comments outside simple/double quotes for the fallback parser."""
    quote = ""
    escaped = False
    for index, char in enumerate(line):
        if escaped:
            escaped = False
            continue
        if char == "\\" and quote == '"':
            escaped = True
            continue
        if char in {"'", '"'}:
            if quote == char:
                quote = ""
            elif not quote:
                quote = char
            continue
        if char == "#" and not quote and (index == 0 or line[index - 1].isspace()):
            return line[:index].rstrip()
    return line.rstrip()


def _yaml_indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _yaml_scalar(value: str):
    value = value.strip()
    if not value:
        return ""
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    lowered = value.casefold()
    if lowered in {"null", "none", "~"}:
        return None
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        if re.fullmatch(r"[-+]?\d+", value):
            return int(value)
        if re.fullmatch(r"[-+]?(?:\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?", value):
            return float(value)
    except Exception:
        pass
    return value


def _fallback_yaml_load(path: Path):
    """Parse the restricted YAML emitted by this repo without PyYAML.

    The committed config files only use nested mappings and scalar lists.  This
    keeps Kaggle/local audits reproducible even in lean Python environments
    where the optional ``yaml`` package is unavailable.
    """
    try:
        raw_lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return None
    lines = []
    for raw_line in raw_lines:
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        line = _strip_yaml_comment(raw_line)
        if line.strip():
            lines.append(line)

    def parse_block(index: int, indent: int):
        if index >= len(lines):
            return {}, index
        is_list = _yaml_indent(lines[index]) == indent and lines[index].lstrip().startswith("- ")
        if is_list:
            output = []
            while index < len(lines):
                line = lines[index]
                current_indent = _yaml_indent(line)
                if current_indent < indent:
                    break
                if current_indent > indent:
                    index += 1
                    continue
                stripped = line.lstrip()
                if not stripped.startswith("- "):
                    break
                item = stripped[2:].strip()
                if not item:
                    child_indent = (
                        _yaml_indent(lines[index + 1])
                        if index + 1 < len(lines)
                        else indent + 2
                    )
                    child, index = parse_block(index + 1, child_indent)
                    output.append(child)
                else:
                    output.append(_yaml_scalar(item))
                    index += 1
            return output, index

        output = {}
        while index < len(lines):
            line = lines[index]
            current_indent = _yaml_indent(line)
            if current_indent < indent:
                break
            if current_indent > indent:
                index += 1
                continue
            stripped = line.strip()
            if stripped.startswith("- "):
                break
            if ":" not in stripped:
                index += 1
                continue
            key, value = stripped.split(":", 1)
            key = _yaml_scalar(key)
            value = value.strip()
            if value:
                scalar = _yaml_scalar(value)
                index += 1
                if isinstance(scalar, str):
                    continuation = []
                    while index < len(lines):
                        next_line = lines[index]
                        next_indent = _yaml_indent(next_line)
                        next_stripped = next_line.strip()
                        if next_indent <= current_indent:
                            break
                        if ":" in next_stripped or next_stripped.startswith("- "):
                            break
                        continuation.append(next_stripped)
                        index += 1
                    if continuation:
                        scalar = re.sub(r"\s+", " ", " ".join([scalar, *continuation])).strip()
                output[key] = scalar
                continue
            next_line = lines[index + 1] if index + 1 < len(lines) else ""
            child_indent = _yaml_indent(next_line) if next_line else indent + 2
            indentless_sequence = (
                bool(next_line)
                and child_indent == current_indent
                and next_line.lstrip().startswith("- ")
            )
            if child_indent <= current_indent and not indentless_sequence:
                output[key] = {}
                index += 1
                continue
            child, index = parse_block(index + 1, child_indent)
            output[key] = child
        return output, index

    parsed, _ = parse_block(0, 0)
    return parsed


def _load_yaml(path: Path):
    try:
        import yaml
    except Exception:
        return _fallback_yaml_load(path)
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
        entry["open_relation"] = bool(
            entry.get("open_relation") or entry.get("canonical_id") == "open_relation"
        )
        return entry
    for canonical_id, entry in relations.items():
        aliases = entry.get("aliases", []) or []
        alias_keys = {_normalize_relation_key(alias) for alias in aliases}
        if key in alias_keys:
            resolved = deepcopy(entry)
            resolved.setdefault("canonical_id", canonical_id)
            resolved["open_relation"] = bool(
                resolved.get("open_relation") or canonical_id == "open_relation"
            )
            return resolved
    open_entry = deepcopy(relations.get("open_relation", DEFAULT_RELATION_REGISTRY["relations"]["open_relation"]))
    open_entry["observed_relation"] = str(predicate or "")
    open_entry["open_relation"] = True
    return open_entry


MONEY_RELATION_RE = re.compile(
    r"(?:[$€£¥]\s*\d|\b\d[\d,.]*\s*(?:million|billion|trillion)?\s*"
    r"(?:dollars?|euros?|pounds?|yen|usd|eur|gbp)\b)",
    flags=re.IGNORECASE,
)


def contextual_relation_entry(predicate, *, object_text="", evidence=""):
    """Resolve only high-precision unknown surfaces onto the closed registry."""
    observed = _normalize_relation_key(predicate)
    entry = relation_entry(observed)
    if not entry.get("open_relation"):
        entry["observed_relation"] = str(predicate or "")
        return entry

    evidence_key = str(evidence or "").casefold()
    safe_alias = None
    if observed in {"join", "joins", "joined"}:
        if re.search(r"\b(?:river|stream|tributary|waterway)\b", evidence_key):
            safe_alias = "flows_into"
        elif re.search(
            r"\bjoin(?:ed|s)?\s+(?:the\s+)?(?:band|club|company|group|organization|team)\b",
            evidence_key,
        ):
            safe_alias = "member_of"

    safe_alias = safe_alias or {
        "born_on": "born_in",
        "bear_on": "born_in",
        "executed_by": "created_by",
        "redo_by": "created_by",
        "redone_by": "created_by",
        "painted_by": "created_by",
        "drawn_by": "created_by",
        "illustrated_by": "created_by",
        "authored_by": "written_by",
        "penned_by": "written_by",
        "directed_by": "directed_by",
        "produced_by": "produced_by",
        "composed_by": "composed_by",
        "established_by": "founded_by",
        "located_off": "located_in",
        "lie_off": "located_in",
        "lies_off": "located_in",
    }.get(observed)
    if not safe_alias and observed in {"amount", "amount_to", "total", "total_to"}:
        value_text = " ".join([str(object_text or ""), str(evidence or "")])
        if MONEY_RELATION_RE.search(value_text):
            safe_alias = "has_value"
    if safe_alias:
        resolved = relation_entry(safe_alias)
        resolved["observed_relation"] = str(predicate or "")
        resolved["contextual_mapping"] = True
        return resolved
    return entry


# Node candidates that are derived from an already-extracted triple carry a
# placeholder source string.  Their real provenance lives in
# ``features["triple_source"]``; resolving the family from the placeholder alone
# collapsed ~96% of candidates onto the "unknown" prior, which flattened node
# scoring entirely.
TRIPLE_DERIVED_SOURCES = {"triple_endpoint", "triple_fallback"}


def canonical_relation(predicate):
    """Resolve a raw predicate onto the closed relation vocabulary.

    Returns the canonical id plus the metadata downstream stages need: which
    family it belongs to, whether it may become an MCQ target, and whether it
    fell through to ``open_relation``.  Unregistered predicates are never
    silently promoted -- they stay in the graph but are not question-eligible.
    """
    entry = relation_entry(predicate)
    canonical_id = str(entry.get("canonical_id") or "open_relation")
    return {
        "canonical_relation": canonical_id,
        "relation_family": str(entry.get("family") or "open"),
        "relation_inverse": entry.get("inverse"),
        "relation_domain": list(entry.get("domain", []) or []),
        "relation_range": list(entry.get("range", []) or []),
        "relation_question_types": list(entry.get("question_types", []) or []),
        "relation_registered": not bool(entry.get("open_relation")) and canonical_id != "open_relation",
        "mcq_enabled": bool(entry.get("mcq_enabled", False)),
    }


def assert_config_loaded():
    """Fail loudly when the YAML configs were not packaged with the code.

    Every graph in the 2k shard carried ``config_version: inline_fallback``: the
    configs were referenced by a Kaggle path that did not exist, and the loader
    degraded silently.  Callers that care about reproducibility should invoke
    this at startup.
    """
    manifest = config_manifest()
    missing = [
        name
        for name, value in (
            ("graph_pipeline", manifest["config_version"]),
            ("relation_registry", manifest["relation_registry_version"]),
        )
        if value == "inline_fallback"
    ]
    if missing:
        raise RuntimeError(
            "config not loaded from disk: "
            + ", ".join(f"{name} ({manifest['config_paths'][name]})" for name in missing)
            + " -- package the configs/ directory alongside the code"
        )
    return manifest


def source_family_for(source):
    value = str(source or "").strip()
    key = value.casefold()
    if key in TRIPLE_DERIVED_SOURCES:
        return "dependency_rule"
    if key.startswith("qa_"):
        return "qa_oracle"
    if key.startswith("spacy_surface"):
        return "surface_pattern"
    if key.startswith("surface_pattern"):
        return "surface_pattern"
    if key.startswith("spacy_event"):
        return "event_srl"
    if key.startswith("spacy_entity") or key == "entity_detector":
        return "entity_detector"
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
    if key.startswith("literal"):
        return "literal_extractor"
    if key.startswith("discourse"):
        return "discourse_relation"
    if key:
        return "unknown"
    return "unknown"


def _resolve_triple_source(features):
    """Return the strongest underlying extractor behind a triple-derived node."""
    raw = str((features or {}).get("triple_source") or "").strip()
    if not raw:
        return ""
    parts = [part for part in raw.split("+") if part]
    if not parts:
        return ""
    config = get_pipeline_config()
    priors = (config.get("source_reliability", {}) or {}).get("family_priors", {}) or {}
    return max(parts, key=lambda part: float(priors.get(source_family_for(part), 0.0)))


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
    resolved_source = str(source or "")
    if resolved_source.strip().casefold() in TRIPLE_DERIVED_SOURCES:
        underlying = _resolve_triple_source(features)
        if underlying:
            resolved_source = underlying
    family = str(features.get("source_family") or source_family_for(resolved_source))
    pattern_id = str(features.get("pattern_id") or pattern_id_for(resolved_source, family))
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
