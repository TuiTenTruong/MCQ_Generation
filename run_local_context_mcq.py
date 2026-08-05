from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


DEFAULT_CONTEXT = (
    """In Turkey and the Ottoman Empire, the oldest technical university is Istanbul Technical University. Its graduates contributed to a wide variety of activities in scientific research and development. In 1950s, 2 technical universities were opened in Ankara and Trabzon. In recent years, Yildiz University is reorganized as Yildiz Technical University and 2 institutes of technology were founded in Kocaeli and Izmir. In 2010, another technical university named Bursa Technical University was founded in Bursa. Moreover, a sixth technical university is about to be opened in Konya named Konya Technical University."""
)

DEFAULT_ADAPTER_PATH = Path("modal_outputs/qwen25-3b-trainmcq-15k-a10-e2-eval-rerun1")
QUESTION_SYSTEM_PROMPT = (
    "You are a precise educational question writer. "
    "Generate exactly one grounded English question. "
    "Output only the question and nothing else."
)


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("question count must be a positive integer")
    return number


def difficulty_label(value: str) -> str:
    key = str(value or "").strip().replace("-", "_").replace(" ", "_").upper()
    key = re.sub(r"^(?:CAU|QUESTION|QUESTIONS)_+", "", key)
    aliases = {
        "EASY": "EASY",
        "DE": "EASY",
        "MEDIUM": "MEDIUM",
        "TRUNG_BINH": "MEDIUM",
        "TB": "MEDIUM",
        "HARD": "HARD",
        "KHO": "HARD",
    }
    if key not in aliases:
        raise argparse.ArgumentTypeError("difficulty must be EASY, MEDIUM, or HARD")
    return aliases[key]


def parse_difficulty_mix(value: str) -> dict[str, int]:
    text = str(value or "").strip()
    if not text:
        raise argparse.ArgumentTypeError("difficulty mix cannot be empty")
    output: dict[str, int] = {}
    for raw_part in re.split(r"[,;]+", text):
        part = raw_part.strip()
        if not part:
            continue
        match = re.fullmatch(r"([A-Za-z_\- ]+)\s*[:=]\s*(\d+)", part)
        if not match:
            match = re.fullmatch(r"(\d+)\s*([A-Za-z_\- ]+)", part)
            if match:
                count = int(match.group(1))
                difficulty = difficulty_label(match.group(2))
            else:
                raise argparse.ArgumentTypeError(
                    "difficulty mix must look like hard=2,easy=3"
                )
        else:
            difficulty = difficulty_label(match.group(1))
            count = int(match.group(2))
        if count <= 0:
            raise argparse.ArgumentTypeError("difficulty counts must be positive")
        output[difficulty] = output.get(difficulty, 0) + count
    if not output:
        raise argparse.ArgumentTypeError("difficulty mix cannot be empty")
    return output


def format_difficulty_mix(mix: dict[str, int]) -> str:
    return ",".join(f"{difficulty}={count}" for difficulty, count in mix.items())


def prepare_difficulty_request(args: argparse.Namespace) -> None:
    args.difficulty_mix_requested = bool(args.difficulty_mix)
    if args.difficulty_mix:
        args.difficulty_mix = dict(args.difficulty_mix)
        args.mcq_limit = sum(args.difficulty_mix.values())
        first_difficulty = next(iter(args.difficulty_mix))
        args.difficulty = first_difficulty
    else:
        args.difficulty_mix = {args.difficulty: int(args.mcq_limit)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a local TrainMCQ context -> preprocess -> graph -> question -> distractor pipeline. "
            "By default it uses the downloaded 15k LoRA adapter when present."
        )
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--text", help="Raw context text to process.")
    source.add_argument("--text-file", type=Path, help="UTF-8 text file containing the context.")
    source.add_argument("--stdin", action="store_true", help="Read context text from stdin.")

    parser.add_argument("--title", default="manual_context", help="Title saved in output artifacts.")
    parser.add_argument(
        "--mcq-limit",
        "--num-questions",
        "--n-questions",
        "--so-cau-hoi",
        dest="mcq_limit",
        type=positive_int,
        default=5,
        help="Requested number of MCQs to generate.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("local_run_outputs/local_context_mcq"),
        help="Directory for JSON/CSV/Markdown artifacts.",
    )
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-3B-Instruct", help="Base local HF model id/path.")
    parser.add_argument(
        "--adapter-path",
        type=Path,
        default=DEFAULT_ADAPTER_PATH if DEFAULT_ADAPTER_PATH.exists() else None,
        help="Local PEFT/LoRA adapter path. Defaults to the 15k Modal output if present.",
    )
    parser.add_argument(
        "--question-mode",
        choices=["auto", "local-sft", "json", "template"],
        default="auto",
        help=(
            "Question generator mode. auto uses local-sft when --adapter-path exists, otherwise json. "
            "template avoids Qwen for questions."
        ),
    )
    parser.add_argument(
        "--runtime-profile",
        choices=["auto", "cuda_4bit", "cuda_bf16", "cuda_fp16", "cpu"],
        default="auto",
        help="How to load the Qwen base model.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=96, help="Question max_new_tokens.")
    parser.add_argument(
        "--difficulty",
        "--difficulty-label",
        "--do-kho",
        dest="difficulty",
        type=difficulty_label,
        default="MEDIUM",
        help="Requested difficulty label: EASY/MEDIUM/HARD.",
    )
    parser.add_argument(
        "--difficulty-mix",
        "--difficulty-quota",
        "--do-kho-mix",
        dest="difficulty_mix",
        type=parse_difficulty_mix,
        default=None,
        help="Requested per-difficulty counts, e.g. hard=2,easy=3 or 2 hard,3 easy. Overrides --mcq-limit.",
    )
    parser.add_argument(
        "--no-template-fallback",
        action="store_true",
        help="Do not fall back to deterministic templates when local SFT output fails validation.",
    )
    parser.add_argument(
        "--allow-model-downloads",
        action="store_true",
        help="Allow Hugging Face/NLTK downloads. Without this, only local cache/files are used.",
    )
    parser.add_argument(
        "--use-rebel",
        action="store_true",
        help="Enable local REBEL OpenIE if the model is cached or downloads are allowed.",
    )
    parser.add_argument(
        "--rebel-device",
        default="auto",
        choices=["auto", "cpu", "cuda", "cuda:0", "gpu"],
        help="Device for REBEL when --use-rebel is set.",
    )
    parser.add_argument(
        "--allow-rebel-cpu",
        action="store_true",
        help="Permit very slow REBEL CPU inference.",
    )
    parser.add_argument(
        "--use-fastcoref",
        action="store_true",
        help="Enable FastCoref preprocessing if cached or downloads are allowed.",
    )
    parser.add_argument(
        "--fastcoref-device",
        default="auto",
        choices=["auto", "cpu", "cuda", "cuda:0", "gpu"],
        help="Device for FastCoref when --use-fastcoref is set.",
    )
    parser.add_argument(
        "--cross-encoder-device",
        default="cpu",
        choices=["auto", "cpu", "cuda", "cuda:0", "gpu"],
        help="Device for the optional distractor reranker when --use-cross-encoder is set.",
    )
    parser.add_argument(
        "--use-cross-encoder",
        action="store_true",
        help="Enable the optional distractor CrossEncoder reranker if cached or downloads are allowed.",
    )
    parser.add_argument(
        "--enable-wikidata",
        action="store_true",
        help="Allow Wikidata distractor lookup. Disabled by default for local/offline runs.",
    )
    parser.add_argument(
        "--no-qwen-distractors",
        action="store_true",
        help="Disable Qwen fallback for distractor generation.",
    )
    parser.add_argument(
        "--use-qwen-distractors",
        action="store_true",
        help="Compatibility flag; Qwen distractor fallback is enabled by default unless --no-qwen-distractors is set.",
    )
    parser.add_argument(
        "--warmup-model",
        action="store_true",
        help="Load the Qwen model before running the pipeline to fail early on model issues.",
    )
    parser.add_argument(
        "--print-env",
        action="store_true",
        help="Print Python/Torch/CUDA diagnostics and exit.",
    )
    return parser.parse_args()


def read_context(args: argparse.Namespace) -> str:
    if args.stdin:
        return sys.stdin.read().strip()
    if args.text_file:
        return args.text_file.read_text(encoding="utf-8").strip()
    if args.text:
        return args.text.strip()
    return DEFAULT_CONTEXT


def nvidia_smi_summary() -> str:
    if shutil.which("nvidia-smi") is None:
        return "nvidia-smi: not found"
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=10,
        )
        return "nvidia-smi: " + " | ".join(line.strip() for line in output.splitlines() if line.strip())
    except Exception as error:
        return f"nvidia-smi: unavailable ({error})"


def print_torch_env(torch_module: Any) -> None:
    print("Environment diagnostics:")
    print(f"  Python executable: {sys.executable}")
    print(f"  Python version: {sys.version.split()[0]}")
    print(f"  Torch version: {getattr(torch_module, '__version__', 'unknown')}")
    print(f"  Torch CUDA build: {getattr(torch_module.version, 'cuda', None)}")
    print(f"  torch.cuda.is_available(): {torch_module.cuda.is_available()}")
    print(f"  CUDA device count: {torch_module.cuda.device_count()}")
    print(f"  {nvidia_smi_summary()}")
    if torch_module.cuda.is_available():
        print(f"  CUDA device 0: {torch_module.cuda.get_device_name(0)}")


def setup_environment(args: argparse.Namespace, torch_module: Any) -> None:
    if args.allow_model_downloads:
        os.environ["TRAINMCQ_ALLOW_MODEL_DOWNLOADS"] = "1"
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
        os.environ.pop("HF_DATASETS_OFFLINE", None)
        os.environ.pop("TRAINMCQ_FORCE_HASHING_EMBEDDING", None)
        os.environ.pop("TRAINMCQ_FORCE_SIMPLE_KEYWORD", None)
    else:
        os.environ.pop("TRAINMCQ_ALLOW_MODEL_DOWNLOADS", None)
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
        os.environ.setdefault("TRAINMCQ_FORCE_HASHING_EMBEDDING", "1")
        os.environ.setdefault("TRAINMCQ_FORCE_SIMPLE_KEYWORD", "1")

    os.environ["TRAINMCQ_ENABLE_EVENT_GRAPH"] = "1"
    os.environ["TRAINMCQ_USE_FASTCOREF"] = "1" if args.use_fastcoref else "0"

    if args.use_rebel:
        rebel_device = select_runtime_device(torch_module, args.rebel_device, prefer_cuda=True)
        os.environ["TRAINMCQ_USE_REBEL"] = "1"
        os.environ["TRAINMCQ_REBEL_DEVICE"] = rebel_device
        if rebel_device.startswith("cuda"):
            os.environ["TRAINMCQ_RELEASE_REBEL_AFTER_TRIPLES"] = "1"
        else:
            os.environ.pop("TRAINMCQ_RELEASE_REBEL_AFTER_TRIPLES", None)
        if args.allow_rebel_cpu:
            os.environ["TRAINMCQ_ALLOW_REBEL_CPU_INFERENCE"] = "1"
        else:
            os.environ.pop("TRAINMCQ_ALLOW_REBEL_CPU_INFERENCE", None)
    else:
        os.environ["TRAINMCQ_USE_REBEL"] = "0"
        os.environ.pop("TRAINMCQ_RELEASE_REBEL_AFTER_TRIPLES", None)
        os.environ.pop("TRAINMCQ_ALLOW_REBEL_CPU_INFERENCE", None)

    if args.use_fastcoref:
        coref_device = select_runtime_device(torch_module, args.fastcoref_device, prefer_cuda=True)
        if coref_device.startswith("cuda"):
            os.environ["TRAINMCQ_RELEASE_FASTCOREF_AFTER_PREPROCESS"] = "1"
        else:
            os.environ.pop("TRAINMCQ_RELEASE_FASTCOREF_AFTER_PREPROCESS", None)
    else:
        os.environ.pop("TRAINMCQ_RELEASE_FASTCOREF_AFTER_PREPROCESS", None)


def select_runtime_device(torch_module: Any, requested: str, prefer_cuda: bool = True) -> str:
    requested = str(requested or "auto").strip().lower()
    if requested in {"gpu", "cuda", "cuda:0"}:
        return "cuda:0" if torch_module.cuda.is_available() else "cpu"
    if requested == "cpu":
        return "cpu"
    if requested.startswith("cuda:"):
        return requested if torch_module.cuda.is_available() else "cpu"
    return "cuda:0" if prefer_cuda and torch_module.cuda.is_available() else "cpu"


def resolve_runtime_profile(profile: str, torch_module: Any) -> str:
    if profile != "auto":
        return profile
    return "cuda_4bit" if torch_module.cuda.is_available() else "cpu"


def model_device(model: Any):
    try:
        return model.device
    except Exception:
        pass
    try:
        return next(model.parameters()).device
    except Exception:
        return "cpu"


class LocalQwenClient:
    def __init__(
        self,
        *,
        model_id: str,
        adapter_path: Path | None,
        runtime_profile: str,
        allow_model_downloads: bool,
        torch_module: Any,
    ) -> None:
        self.model_id = model_id
        self.adapter_path = Path(adapter_path) if adapter_path else None
        self.runtime_profile = runtime_profile
        self.allow_model_downloads = allow_model_downloads
        self.torch = torch_module
        self.tokenizer = None
        self.model = None

    def manifest(self) -> dict[str, str]:
        return {
            "model_id": self.model_id,
            "adapter_path": str(self.adapter_path or ""),
            "runtime_profile": self.runtime_profile,
            "device": str(model_device(self.model)) if self.model is not None else "not_loaded",
        }

    def _base_model_load_error(self, error: Exception) -> RuntimeError:
        if self.allow_model_downloads:
            hint = (
                f"Could not load or download the Qwen base model: {self.model_id}. "
                "Check the network connection, HuggingFace access, or pass --model-id to a local base model directory."
            )
        else:
            hint = (
                f"Qwen base model is not available locally: {self.model_id}. "
                "The LoRA adapter directory only contains adapter weights; the base model must also be cached or supplied "
                "with --model-id D:\\path\\to\\base_model. To download it once, rerun with --allow-model-downloads. "
                "To avoid loading Qwen, use --question-mode template --no-qwen-distractors."
            )
        return RuntimeError(f"{hint}\nOriginal error: {error}")

    def load(self):
        if self.tokenizer is not None and self.model is not None:
            return self.tokenizer, self.model

        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        model_kwargs: dict[str, Any] = {"local_files_only": not self.allow_model_downloads}
        if self.runtime_profile == "cuda_4bit":
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=self.torch.float16,
                bnb_4bit_quant_type="nf4",
            )
            model_kwargs["device_map"] = "auto"
        elif self.runtime_profile == "cuda_bf16":
            model_kwargs.update({"torch_dtype": self.torch.bfloat16, "device_map": "auto"})
        elif self.runtime_profile == "cuda_fp16":
            model_kwargs.update({"torch_dtype": self.torch.float16, "device_map": "auto"})
        elif self.runtime_profile == "cpu":
            model_kwargs["device_map"] = None
        else:
            raise ValueError(f"Unsupported runtime profile: {self.runtime_profile}")

        print(f"Loading tokenizer: {self.model_id}")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_id,
                local_files_only=not self.allow_model_downloads,
            )
        except OSError as error:
            raise self._base_model_load_error(error) from error
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print(f"Loading base model: {self.model_id} ({self.runtime_profile})")
        try:
            self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **model_kwargs)
        except OSError as error:
            raise self._base_model_load_error(error) from error
        if self.adapter_path:
            if not self.adapter_path.exists():
                raise FileNotFoundError(f"Adapter path does not exist: {self.adapter_path}")
            from peft import PeftModel

            print(f"Loading LoRA adapter: {self.adapter_path}")
            try:
                self.model = PeftModel.from_pretrained(
                    self.model,
                    str(self.adapter_path),
                    local_files_only=True,
                    is_trainable=False,
                )
            except TypeError:
                self.model = PeftModel.from_pretrained(
                    self.model,
                    str(self.adapter_path),
                    is_trainable=False,
                )
        self.model.eval()
        print(f"Qwen ready on {model_device(self.model)}")
        return self.tokenizer, self.model

    def generate_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_new_tokens: int,
        do_sample: bool = False,
        temperature: float = 0.2,
        top_p: float = 0.9,
        use_adapter: bool = True,
    ) -> str:
        tokenizer, model = self.load()
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        inputs = {key: value.to(model_device(model)) for key, value in inputs.items()}
        kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": bool(do_sample),
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if do_sample:
            kwargs["temperature"] = float(temperature)
            kwargs["top_p"] = float(top_p)

        adapter_context = contextlib.nullcontext()
        if not use_adapter and hasattr(model, "disable_adapter"):
            adapter_context = model.disable_adapter()
        with self.torch.inference_mode(), adapter_context:
            generated = model.generate(**inputs, **kwargs)
        new_tokens = generated[0][inputs["input_ids"].shape[-1] :]
        return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def clean_generated_question(text: str) -> str:
    value = str(text or "").strip()
    value = re.sub(r"^```(?:json|text)?\s*|\s*```$", "", value, flags=re.IGNORECASE | re.DOTALL).strip()
    value = re.sub(r"^\s*(?:question|answer|output)\s*:\s*", "", value, flags=re.IGNORECASE).strip()
    value = value.strip(" \t\r\n\"'`")
    match = re.search(r"([^?\n]{4,}\?)", value)
    if match:
        return re.sub(r"\s+", " ", match.group(1)).strip()
    first_line = next((line.strip() for line in value.splitlines() if line.strip()), value)
    first_line = re.sub(r"\s+", " ", first_line).strip(" \t\r\n\"'`")
    if first_line and not first_line.endswith("?"):
        first_line += "?"
    return first_line


def _canonical_support_key(value: Any) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip().casefold()
    tokens = re.findall(r"[^\W_]+", text, flags=re.UNICODE)
    return " ".join(tokens)


def _local_edge_id(edge: dict[str, Any]) -> str:
    for key in ("claim_id", "id"):
        value = str(edge.get(key, "") or "").strip()
        if value:
            return value
    parts = [
        edge.get("subject", ""),
        edge.get("predicate", ""),
        edge.get("object", ""),
        edge.get("evidence", ""),
    ]
    return "|".join(str(part) for part in parts if str(part or "").strip())


def _local_relation(value: Any) -> str:
    return re.sub(r"\s+", "_", str(value or "").strip().casefold())


def _local_support_path(edge: dict[str, Any]) -> list[str]:
    subject = re.sub(r"\s+", " ", str(edge.get("subject", "") or "")).strip()
    relation = _local_relation(edge.get("predicate", ""))
    obj = re.sub(r"\s+", " ", str(edge.get("object", "") or "")).strip()
    return [subject, relation, obj] if subject and relation and obj else []


def _support_surfaces(answer: str, aliases: list[Any]) -> list[str]:
    surfaces = []
    for value in [answer, *(aliases or [])]:
        text = re.sub(r"\s+", " ", str(value or "")).strip()
        key = _canonical_support_key(text)
        if len(key) >= 3:
            surfaces.append(text)
    return list(dict.fromkeys(surfaces))


def _support_text_contains_surface(text: Any, surfaces: list[str]) -> bool:
    key = f" {_canonical_support_key(text)} "
    for surface in surfaces:
        surface_key = _canonical_support_key(surface)
        if surface_key and f" {surface_key} " in key:
            return True
    return False


def _path_or_evidence_leaks_answer(path: list[str], evidence: str, answer_surfaces: list[str]) -> bool:
    return any(_support_text_contains_surface(value, answer_surfaces) for value in [*path, evidence])


def _token_overlap(left: Any, right: Any) -> float:
    left_tokens = set(_canonical_support_key(left).split())
    right_tokens = set(_canonical_support_key(right).split())
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / max(1, len(left_tokens))


RELATION_CUE_WORDS: dict[str, set[str]] = {
    "born_in": {"born", "birth", "birthplace"},
    "born_in_year": {"born", "birth"},
    "died_in": {"died", "death"},
    "founded_by": {"founded", "founder", "founded by", "established"},
    "founded_in": {"founded", "established"},
    "established_in": {"established", "founded"},
    "located_in": {"located", "situated", "based", "where", "location"},
    "headquartered_in": {"headquartered", "based", "headquarters", "where"},
    "created_by": {"created", "creator", "made", "by"},
    "designed_by": {"designed", "designer", "by"},
    "written_by": {"written", "wrote", "author", "by"},
    "produced_by": {"produced", "producer", "by"},
    "released_in": {"released", "release"},
    "completed_in": {"completed", "completion"},
    "opened_in": {"opened", "opening"},
    "played_in": {"played", "play"},
    "starred_as_in": {"starred", "played", "role"},
    "won_in": {"won", "win"},
    "contains": {"contains", "includes", "include"},
    "consists_of": {"consists", "composed", "made of"},
    "divided_into": {"divided", "split", "groups"},
    "compatible_with": {"compatible", "worked with", "with"},
}
RELATION_CUE_STOPWORDS = {
    "a", "an", "and", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "into", "is", "of", "on", "or", "the", "to", "with",
}
BRIDGE_SURFACE_STOPWORDS = RELATION_CUE_STOPWORDS | {
    "cell", "cells", "entity", "fact", "object", "order", "process", "processes",
    "result", "subject", "thing", "things",
}


def _relation_cues(relation: Any) -> set[str]:
    key = _local_relation(relation)
    cues = set(RELATION_CUE_WORDS.get(key, set()))
    cues.update(
        token
        for token in re.split(r"[_\s]+", key)
        if len(token) > 2 and token not in RELATION_CUE_STOPWORDS
    )
    variants = set(cues)
    for cue in list(cues):
        if len(cue) > 4 and cue.endswith("ed"):
            variants.add(cue[:-2])
            variants.add(cue[:-1])
        if len(cue) > 4 and cue.endswith("ing"):
            variants.add(cue[:-3])
        if len(cue) > 3 and not cue.endswith("s"):
            variants.add(cue + "s")
        if len(cue) > 3 and cue.endswith("e"):
            variants.add(cue[:-1] + "ing")
    return {cue for cue in variants if cue}


def _question_has_relation_cue(question: Any, relation: Any) -> bool:
    question_key = _canonical_support_key(question)
    if not question_key:
        return False
    padded = f" {question_key} "
    for cue in _relation_cues(relation):
        cue_key = _canonical_support_key(cue)
        if cue_key and f" {cue_key} " in padded:
            return True
    return False


def _question_asks_object_for_relation(question: Any, relation: Any) -> bool:
    question_key = _canonical_support_key(question)
    if not question_key or not re.match(r"^(?:what|which|who)\b", question_key):
        return False
    auxiliary_match = re.search(
        r"\b(?:do|does|did|is|are|was|were|has|have|had|can|could|will|would)\b",
        question_key,
    )
    if not auxiliary_match:
        return False
    relation_positions = [
        question_key.find(_canonical_support_key(cue))
        for cue in _relation_cues(relation)
        if _canonical_support_key(cue)
    ]
    relation_positions = [position for position in relation_positions if position >= 0]
    return bool(relation_positions and min(relation_positions) > auxiliary_match.end())


def _specific_bridge_surface(surface: Any) -> str:
    value = re.sub(r"\s+", " ", str(surface or "")).strip()
    tokens = [
        token
        for token in _canonical_support_key(value).split()
        if token not in BRIDGE_SURFACE_STOPWORDS and len(token) > 2
    ]
    if len(tokens) >= 2:
        return value
    return ""


def _question_uses_bridge_fact(question: Any, supporting_path: list[Any]) -> bool:
    if len(supporting_path or []) <= 1:
        return False
    primary = supporting_path[0]
    primary_surfaces = {
        _canonical_support_key(primary[0]),
        _canonical_support_key(primary[2]),
    } if isinstance(primary, (list, tuple)) and len(primary) >= 3 else set()
    for aux_path in supporting_path[1:]:
        if not isinstance(aux_path, (list, tuple)) or len(aux_path) < 3:
            continue
        aux_relation = aux_path[1]
        endpoint_overlap = False
        for endpoint in (aux_path[0], aux_path[2]):
            if _canonical_support_key(endpoint) in primary_surfaces:
                continue
            surface = _specific_bridge_surface(endpoint)
            if surface and _token_overlap(surface, question) >= 0.45:
                endpoint_overlap = True
                break
        if endpoint_overlap and (
            _question_has_relation_cue(question, aux_relation)
            or _token_overlap(aux_path[1], question) >= 0.45
        ):
            return True
    return False


def local_question_grounding_error(question_data: dict[str, Any]) -> str:
    """Reject nice-sounding local SFT questions that ask a support edge instead of the answer edge."""
    question = question_data.get("question", "")
    supporting_path = question_data.get("supporting_path", []) or []
    if not supporting_path:
        return ""
    primary_path = supporting_path[0]
    if not isinstance(primary_path, (list, tuple)) or len(primary_path) < 3:
        return ""
    primary_relation = question_data.get("predicate", "") or primary_path[1]
    relation_direction = str(question_data.get("relation_direction", "") or "").strip().casefold()
    if relation_direction == "answer_is_subject" and _question_asks_object_for_relation(question, primary_relation):
        return "question_asks_object_but_answer_is_subject"
    if len(supporting_path) > 1 and not _question_has_relation_cue(question, primary_relation):
        return "question_does_not_ask_primary_answer_relation"
    if (
        str(question_data.get("requested_difficulty", "")).strip().upper() == "HARD"
        and len(supporting_path) > 1
        and not _question_uses_bridge_fact(question, supporting_path)
    ):
        return "hard_question_does_not_use_supporting_bridge"
    for aux_path in supporting_path[1:]:
        if not isinstance(aux_path, (list, tuple)) or len(aux_path) < 3:
            continue
        aux_relation = aux_path[1]
        aux_object = aux_path[2]
        asks_aux_relation = _question_has_relation_cue(question, aux_relation)
        mentions_aux_object = _support_text_contains_surface(question, [aux_object])
        if asks_aux_relation and not _question_has_relation_cue(question, primary_relation):
            return "question_asks_support_relation_instead_of_answer_relation"
        if mentions_aux_object and asks_aux_relation and not _question_has_relation_cue(question, primary_relation):
            return "question_targets_support_edge_answer"
    return ""


def _support_endpoint_matches(value: Any, target_key: str) -> bool:
    key = _canonical_support_key(value)
    return bool(key and target_key and (key == target_key or _token_overlap(key, target_key) >= 0.75))


def _rank_auxiliary_support_edges(
    base_edge: dict[str, Any],
    *,
    answer: str,
    answer_aliases: list[Any],
    anchor: str,
    context_edges: list[dict[str, Any]],
    focus_keyphrases: list[Any] | None = None,
) -> list[dict[str, Any]]:
    answer_surfaces = _support_surfaces(answer, answer_aliases)
    anchor_key = _canonical_support_key(anchor)
    base_id = _local_edge_id(base_edge)
    focus_keyphrases = list(focus_keyphrases or [])
    candidates = []
    for peer in context_edges or []:
        peer_id = _local_edge_id(peer)
        if not peer_id or peer_id == base_id:
            continue
        path = _local_support_path(peer)
        evidence = re.sub(r"\s+", " ", str(peer.get("evidence", "") or "")).strip()
        if not path or not evidence:
            continue
        if _path_or_evidence_leaks_answer(path, evidence, answer_surfaces):
            continue
        shares_anchor = (
            _support_endpoint_matches(path[0], anchor_key)
            or _support_endpoint_matches(path[2], anchor_key)
        )
        focus_score = float(peer.get("focus_score", peer.get("score", 0.0)) or 0.0)
        keyword_overlap = float(peer.get("keyword_overlap", 0.0) or 0.0)
        focus_phrase_overlap = max(
            [_token_overlap(" ".join(path + [evidence]), phrase) for phrase in focus_keyphrases]
            or [0.0]
        )
        if not shares_anchor and max(keyword_overlap, focus_phrase_overlap) < 0.18:
            continue
        score = (
            (1.0 if shares_anchor else 0.0)
            + 0.35 * max(0.0, min(1.0, focus_score))
            + 0.30 * max(0.0, min(1.0, keyword_overlap))
            + 0.25 * max(0.0, min(1.0, focus_phrase_overlap))
        )
        candidates.append({
            "edge": peer,
            "edge_id": peer_id,
            "path": path,
            "evidence": evidence,
            "score": round(score, 4),
            "selection_reasons": [
                reason
                for reason, enabled in [
                    ("shares_anchor", shares_anchor),
                    ("keyword_overlap", keyword_overlap >= 0.18),
                    ("focus_phrase_overlap", focus_phrase_overlap >= 0.18),
                ]
                if enabled
            ],
        })
    return sorted(candidates, key=lambda item: item["score"], reverse=True)


def edge_with_contextual_support(
    edge: dict[str, Any],
    payload: dict[str, Any],
    *,
    difficulty: str,
    context_edges: list[dict[str, Any]] | None = None,
    focus_keyphrases: list[Any] | None = None,
) -> dict[str, Any]:
    """Attach a small multi-hop support subgraph to one ranked edge for local SFT prompts."""
    difficulty = str(difficulty or "").strip().upper()
    should_expand = difficulty in {"MEDIUM", "HARD"}
    if edge.get("supporting_path") and (not should_expand or len(edge.get("supporting_path", [])) > 1):
        return dict(edge)

    answer = re.sub(r"\s+", " ", str(payload.get("target_answer", "") or "")).strip()
    subject = re.sub(r"\s+", " ", str(edge.get("subject", "") or "")).strip()
    obj = re.sub(r"\s+", " ", str(edge.get("object", "") or "")).strip()
    relation = _local_relation(edge.get("predicate", ""))
    evidence = re.sub(r"\s+", " ", str(edge.get("evidence", "") or "")).strip()
    answer_key = _canonical_support_key(answer)
    subject_key = _canonical_support_key(subject)
    object_key = _canonical_support_key(obj)
    if object_key == answer_key:
        relation_direction = "answer_is_object"
        anchor = subject
    elif subject_key == answer_key:
        relation_direction = "answer_is_subject"
        anchor = obj
    else:
        relation_direction = ""
        anchor = subject or obj

    base_path = [subject, relation, obj]
    selected_paths = [base_path]
    selected_edge_ids = [_local_edge_id(edge)]
    supporting_evidence = [evidence] if evidence else []
    selected_candidates = []
    if should_expand and context_edges:
        max_edges = 4 if difficulty == "HARD" else 3
        seen_paths = {tuple(_canonical_support_key(value) for value in base_path)}
        for candidate in _rank_auxiliary_support_edges(
            edge,
            answer=answer,
            answer_aliases=payload.get("target_aliases", []),
            anchor=anchor,
            context_edges=context_edges,
            focus_keyphrases=focus_keyphrases,
        ):
            if len(selected_paths) >= max_edges:
                break
            path_key = tuple(_canonical_support_key(value) for value in candidate["path"])
            if path_key in seen_paths:
                continue
            selected_paths.append(candidate["path"])
            selected_edge_ids.append(candidate["edge_id"])
            supporting_evidence.append(candidate["evidence"])
            selected_candidates.append({
                "edge_id": candidate["edge_id"],
                "path": candidate["path"],
                "score": candidate["score"],
                "selection_reasons": candidate["selection_reasons"],
            })
            seen_paths.add(path_key)

    output = dict(edge)
    output.update({
        "relation_direction": relation_direction,
        "supporting_edge_ids": list(dict.fromkeys(value for value in selected_edge_ids if value)),
        "supporting_path": selected_paths,
        "supporting_evidence_sentences": list(dict.fromkeys(value for value in supporting_evidence if value)),
        "supporting_subgraph_candidates": selected_candidates,
        "supporting_subgraph_strategy": (
            "local_context_expanded"
            if len(selected_paths) > 1
            else "local_context_single_edge"
        ),
    })
    return output


def build_sft_generator_input(edge: dict[str, Any], payload: dict[str, Any], difficulty: str, repair_hint: str = ""):
    from trainmcq_pipeline.preprocess import normalize_space
    from trainmcq_pipeline.question_plan import (
        ANSWER_MARKER,
        build_question_plan,
        generator_input_from_plan,
        serialize_generator_prompt,
    )

    answer = normalize_space(payload["target_answer"])
    relation = normalize_space(edge.get("predicate", "")).casefold().replace(" ", "_")
    subject = normalize_space(edge.get("subject", ""))
    obj = normalize_space(edge.get("object", ""))
    evidence = normalize_space(edge.get("evidence", ""))
    aliases = payload.get("target_aliases", []) or []

    answer_key = answer.casefold()
    if obj.casefold() == answer_key:
        relation_direction = "answer_is_object"
        anchor = subject
    elif subject.casefold() == answer_key:
        relation_direction = "answer_is_subject"
        anchor = obj
    else:
        relation_direction = ""
        anchor = subject or obj
    relation_direction = normalize_space(edge.get("relation_direction", relation_direction)) or relation_direction

    alignment = {
        "id": str(edge.get("claim_id") or edge.get("id") or f"{subject}|{relation}|{obj}"),
        "answer": answer,
        "answer_type": payload.get("target_fine_answer_type") or payload.get("target_answer_type"),
        "answer_node_name": answer,
        "answer_aliases": aliases,
        "anchor_text": anchor,
        "target_relation": relation,
        "relation_direction": relation_direction,
        "supporting_edge_ids": edge.get("supporting_edge_ids") or [str(edge.get("claim_id") or edge.get("id") or "")],
        "supporting_path": edge.get("supporting_path") or [[subject, relation, obj]],
        "supporting_evidence_sentences": edge.get("supporting_evidence_sentences") or [evidence],
        "supporting_subgraph_strategy": edge.get("supporting_subgraph_strategy", ""),
        "evidence_sentence": evidence,
        "question": "",
    }
    plan = build_question_plan(alignment, requested_difficulty=difficulty)
    generator_input = generator_input_from_plan(plan, alignment, marker=ANSWER_MARKER)
    if not generator_input.get("masking_valid"):
        reasons = ", ".join(generator_input.get("masking_reasons", []) or ["unknown"])
        raise ValueError(f"Could not build valid masked SFT input: {reasons}")

    if repair_hint:
        generator_input["question_form_hint"] = (
            f"{generator_input.get('question_form_hint', '')} "
            f"Previous attempt failed validation: {repair_hint}"
        ).strip()
    if len(generator_input.get("masked_subgraph", []) or []) > 1:
        generator_input["question_form_hint"] = (
            f"{generator_input.get('question_form_hint', '')} "
            "The first graph line is the answer edge, and the hidden answer is the [ANSWER] endpoint in that line. "
            "Ask for that hidden answer and preserve the first-line relation. "
            "Use later graph lines only as bridge context; do not ask for a value from a later line."
        ).strip()
        answer_surfaces = _support_surfaces(answer, aliases)
        extra_evidence = []
        for sentence in edge.get("supporting_evidence_sentences", []) or []:
            sentence = normalize_space(sentence)
            if not sentence or sentence == evidence:
                continue
            if _support_text_contains_surface(sentence, answer_surfaces):
                continue
            extra_evidence.append(sentence)
        if extra_evidence:
            generator_input["masked_evidence"] = list(dict.fromkeys([
                *generator_input.get("masked_evidence", []),
                *extra_evidence,
            ]))
        generator_input["supporting_subgraph_strategy"] = edge.get("supporting_subgraph_strategy", "")
        generator_input["supporting_edge_count"] = len(edge.get("supporting_edge_ids", []) or [])
    return generator_input, serialize_generator_prompt(generator_input)


def generate_local_sft_question(
    edge: dict[str, Any],
    *,
    client: LocalQwenClient,
    difficulty: str,
    max_attempts: int,
    max_new_tokens: int,
    allow_template_fallback: bool,
    context_edges: list[dict[str, Any]] | None = None,
    context_text: str = "",
    focus_keyphrases: list[Any] | None = None,
) -> dict[str, Any]:
    from trainmcq_pipeline.graph_builder import canonical_phrase
    from trainmcq_pipeline import question_generator as qg

    payload = qg.build_question_prompt(edge)
    target_answer = payload["target_answer"]
    target_type = payload["target_answer_type"]
    target_aliases = payload.get("target_aliases", [])
    target_fine_type = payload["target_fine_answer_type"]
    last_reason = "unknown"
    raw_generation = ""
    prompt_edge = edge_with_contextual_support(
        edge,
        payload,
        difficulty=difficulty,
        context_edges=context_edges,
        focus_keyphrases=focus_keyphrases,
    )

    for _ in range(max(1, int(max_attempts))):
        try:
            generator_input, prompt = build_sft_generator_input(prompt_edge, payload, difficulty, repair_hint=last_reason)
            raw_generation = client.generate_chat(
                QUESTION_SYSTEM_PROMPT,
                prompt,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_adapter=True,
            )
            question = clean_generated_question(raw_generation)
            result = qg._hydrate_question_result(
                {"question": question, "domain": canonical_phrase(prompt_edge.get("object", ""))},
                prompt_edge,
                payload,
                "local_sft",
            )
            result["local_sft_prompt"] = prompt
            result["local_sft_raw_generation"] = raw_generation
            result["local_sft_generator_input"] = generator_input
            result["supporting_path"] = prompt_edge.get("supporting_path", [])
            result["supporting_edge_ids"] = prompt_edge.get("supporting_edge_ids", [])
            result["supporting_evidence_sentences"] = prompt_edge.get("supporting_evidence_sentences", [])
            result["supporting_subgraph_strategy"] = prompt_edge.get("supporting_subgraph_strategy", "")
            result["supporting_edge_count"] = len(prompt_edge.get("supporting_edge_ids", []) or [])
            result["relation_direction"] = prompt_edge.get("relation_direction", "")
            result["requested_difficulty"] = difficulty
            is_valid, reason = qg.validate_question_answer(result)
            if is_valid:
                grounding_reason = local_question_grounding_error(result)
                if grounding_reason:
                    is_valid = False
                    reason = grounding_reason
            result["validation_passed"] = bool(is_valid)
            result["validation_reason"] = reason
            if is_valid:
                return result
            last_reason = reason
        except Exception as error:
            last_reason = str(error)
            break

    if allow_template_fallback:
        fallback = qg.generate_template_question(
            prompt_edge,
            target_answer,
            target_type,
            target_aliases,
            target_fine_type,
            f"local_sft_failed: {last_reason}; raw={raw_generation[:160]}",
        )
        fallback["question_source"] = "template_after_local_sft"
        fallback["supporting_path"] = prompt_edge.get("supporting_path", [])
        fallback["supporting_edge_ids"] = prompt_edge.get("supporting_edge_ids", [])
        fallback["supporting_evidence_sentences"] = prompt_edge.get("supporting_evidence_sentences", [])
        fallback["supporting_subgraph_strategy"] = prompt_edge.get("supporting_subgraph_strategy", "")
        fallback["supporting_edge_count"] = len(prompt_edge.get("supporting_edge_ids", []) or [])
        fallback["relation_direction"] = prompt_edge.get("relation_direction", "")
        fallback["requested_difficulty"] = difficulty
        grounding_reason = local_question_grounding_error(fallback)
        if grounding_reason:
            raise ValueError(f"Template fallback failed local grounding: {grounding_reason}")
        return fallback
    raise ValueError(f"Local SFT question generation failed validation: {last_reason}")


def install_cross_encoder_loader(
    distractor_generator: Any,
    torch_module: Any,
    requested_device: str,
    *,
    enabled: bool,
) -> None:
    distractor_generator.distractor_cross_encoder = None
    distractor_generator.cross_encoder_error = None

    if not enabled:
        distractor_generator.cross_encoder_error = "cross_encoder_disabled"
        distractor_generator.load_distractor_cross_encoder = lambda: None
        print("Distractor CrossEncoder disabled; using embedding/cosine ranking.")
        return

    def load_distractor_cross_encoder():
        if (
            distractor_generator.distractor_cross_encoder is not None
            or distractor_generator.cross_encoder_error is not None
        ):
            return distractor_generator.distractor_cross_encoder
        if distractor_generator.CrossEncoder is None:
            distractor_generator.cross_encoder_error = "sentence_transformers_cross_encoder_unavailable"
            return None
        try:
            device = select_runtime_device(torch_module, requested_device, prefer_cuda=False)
            distractor_generator.distractor_cross_encoder = distractor_generator.CrossEncoder(
                distractor_generator.CROSS_ENCODER_MODEL_ID,
                device=device,
            )
            print(f"Distractor CrossEncoder loaded on {device}.")
        except Exception as error:
            distractor_generator.distractor_cross_encoder = None
            distractor_generator.cross_encoder_error = str(error)
            print(f"CrossEncoder load failed, using cosine fallback: {error}")
        return distractor_generator.distractor_cross_encoder

    distractor_generator.load_distractor_cross_encoder = load_distractor_cross_encoder


def install_local_qwen_hooks(
    *,
    client: LocalQwenClient,
    qwen_module: Any,
    question_generator: Any,
    distractor_generator: Any,
) -> None:
    def load_qwen_local():
        tokenizer, model = client.load()
        qwen_module.tokenizer = tokenizer
        qwen_module.qwen = model
        qwen_module.qwen_runtime_metadata = client.manifest()
        return tokenizer, model

    def call_qwen_base_json(
        system_prompt,
        payload,
        max_new_tokens=None,
        required_keys=None,
        generation_profile="question_generation",
    ):
        raw = client.generate_chat(
            system_prompt,
            json.dumps(payload, ensure_ascii=False),
            max_new_tokens=int(max_new_tokens or 256),
            do_sample=False,
            use_adapter=False,
        )
        return qwen_module.validate_json_object(
            qwen_module.parse_json_object(raw),
            required_keys=required_keys,
        )

    qwen_module.load_qwen = load_qwen_local
    qwen_module.call_qwen = call_qwen_base_json
    question_generator.call_qwen = call_qwen_base_json
    distractor_generator.call_qwen = call_qwen_base_json


def install_question_mode(
    *,
    args: argparse.Namespace,
    client: LocalQwenClient,
    question_generator: Any,
    mcq_module: Any,
) -> str:
    adapter_exists = bool(args.adapter_path and Path(args.adapter_path).exists())
    mode = args.question_mode
    if mode == "auto":
        mode = "local-sft" if adapter_exists else "json"

    if mode == "local-sft":
        if not adapter_exists:
            raise FileNotFoundError("--question-mode local-sft requires a valid --adapter-path")

        def generate_question(edge, max_attempts=4):
            return generate_local_sft_question(
                edge,
                client=client,
                difficulty=getattr(args, "_active_difficulty", args.difficulty),
                max_attempts=max_attempts,
                max_new_tokens=args.max_new_tokens,
                allow_template_fallback=not args.no_template_fallback,
                context_edges=getattr(args, "_active_context_edges", None),
                context_text=getattr(args, "_active_context_text", ""),
                focus_keyphrases=getattr(args, "_active_focus_keyphrases", None),
            )

        question_generator.generate_question = generate_question
        mcq_module.generate_question = generate_question
    elif mode == "template":
        def generate_question(edge, max_attempts=4):
            payload = question_generator.build_question_prompt(edge)
            return question_generator.generate_template_question(
                edge,
                payload["target_answer"],
                payload["target_answer_type"],
                payload.get("target_aliases", []),
                payload["target_fine_answer_type"],
                "template_mode",
            )

        question_generator.generate_question = generate_question
        mcq_module.generate_question = generate_question
    return mode


def install_difficulty_mix_mcq_generator(args: argparse.Namespace, mcq_module: Any) -> None:
    difficulty_order = list(args.difficulty_mix.keys())
    requested_quota = dict(args.difficulty_mix)
    quota_source = "difficulty_mix" if getattr(args, "difficulty_mix_requested", False) else "single_difficulty"

    def remaining_difficulties(remaining: dict[str, int]) -> list[str]:
        return [difficulty for difficulty in difficulty_order if remaining.get(difficulty, 0) > 0]

    def generate_mcqs_with_difficulty_mix(
        graph,
        limit=10,
        min_distractors=3,
        context_text=None,
        focus_keyphrases=None,
        type_quota="auto",
    ):
        total_requested = sum(requested_quota.values())
        effective_limit = min(int(limit or total_requested), total_requested)
        remaining = dict(requested_quota)
        mcqs = []
        skipped = []
        diagnostics = []
        used_fact_anchors = set()
        used_anchor_relation_evidence = set()
        used_questions = set()
        type_counts: dict[str, int] = {}
        if type_quota == "auto":
            type_quota = mcq_module.context_sensitive_answer_type_quota(effective_limit, context_text)

        ranked_edges = mcq_module.diversify_ranked_edges(
            mcq_module.rank_edges(
                graph,
                context_text=context_text,
                focus_keyphrases=focus_keyphrases,
            )
        )
        setattr(args, "_active_context_edges", ranked_edges)
        setattr(args, "_active_context_text", context_text or "")
        setattr(args, "_active_focus_keyphrases", list(focus_keyphrases or []))
        for edge in ranked_edges:
            if sum(remaining.values()) <= max(0, total_requested - effective_limit):
                break
            if (
                mcq_module.normalize_space(edge.get("subject", "")).casefold() in {"-", "unknown", ""}
                or mcq_module.normalize_space(edge.get("object", "")).casefold() in {"-", "unknown", ""}
            ):
                skipped.append({
                    "edge": edge,
                    "stage": "trash_edge_filter",
                    "reason": "Skipped edge with empty or trash subject/object.",
                })
                continue
            edge_valid, edge_reason = mcq_module.validate_edge_for_question(edge)
            if not edge_valid:
                skipped.append({
                    "edge": edge,
                    "stage": "edge_validation",
                    "reason": edge_reason,
                })
                continue

            edge_satisfied = False
            for difficulty in remaining_difficulties(remaining):
                setattr(args, "_active_difficulty", difficulty)
                try:
                    question_data = mcq_module.generate_question(edge)
                    question_data["requested_difficulty"] = difficulty
                    question_data["difficulty_quota_source"] = quota_source
                    for key in [
                        "focus_score",
                        "centrality_score",
                        "keyword_overlap",
                        "focus_penalty",
                        "focus_keyphrases",
                        "claim_id",
                        "claim_status",
                        "questionability_score",
                        "claim_reasons",
                    ]:
                        if key in edge:
                            question_data[key] = edge[key]

                    anchor_valid, anchor_reason = mcq_module.validate_anchor_for_question(question_data)
                    if not anchor_valid:
                        skipped.append({
                            "edge": edge,
                            "stage": "anchor_validation",
                            "requested_difficulty": difficulty,
                            "answer": question_data.get("anchor", ""),
                            "reason": anchor_reason,
                        })
                        continue

                    answer_type = mcq_module.effective_answer_type(question_data)
                    if not mcq_module.quota_allows_type(type_counts, answer_type, effective_limit, type_quota):
                        skipped.append({
                            "edge": edge,
                            "stage": "type_quota",
                            "requested_difficulty": difficulty,
                            "answer_type": answer_type,
                            "reason": f"Exceeded answer-type quota {answer_type}.",
                        })
                        continue

                    fact_anchor_key = mcq_module.triple_fact_key(edge, question_data)
                    anchor_relation_key = mcq_module.anchor_evidence_relation_key(edge, question_data)
                    question_key = mcq_module.re.sub(
                        r"[^a-z0-9]+",
                        " ",
                        question_data["question"].casefold(),
                    ).strip()
                    if (
                        fact_anchor_key in used_fact_anchors
                        or anchor_relation_key in used_anchor_relation_evidence
                        or question_key in used_questions
                    ):
                        skipped.append({
                            "edge": edge,
                            "stage": "question_dedup",
                            "requested_difficulty": difficulty,
                            "reason": "Duplicate anchor-evidence-relation, fact anchor, or question.",
                        })
                        continue

                    selected, all_candidates = mcq_module.generate_distractors(question_data, graph, count=3)
                    emergency_candidates = []
                    if len(selected) < 3:
                        emergency_candidates = mcq_module.emergency_qwen_distractor_candidates(
                            question_data,
                            previous_candidates=all_candidates,
                            count=7,
                        )
                        all_candidates = mcq_module.rank_candidates(
                            question_data,
                            all_candidates + emergency_candidates,
                        )
                        selected = mcq_module.select_ranked_distractors(question_data, all_candidates, 3)

                    diagnostics.append({
                        "question_data": question_data,
                        "requested_difficulty": difficulty,
                        "candidates": all_candidates,
                        "emergency_candidates": emergency_candidates,
                        "used_emergency_fallback": bool(emergency_candidates),
                        "option_count": len(selected) + 1,
                        "focus_score": question_data.get("focus_score"),
                        "keyword_overlap": question_data.get("keyword_overlap"),
                        "centrality_score": question_data.get("centrality_score"),
                        "supporting_subgraph_strategy": question_data.get("supporting_subgraph_strategy"),
                        "supporting_edge_count": question_data.get("supporting_edge_count"),
                    })
                    if len(selected) < max(3, min_distractors):
                        skipped.append({
                            "edge": edge,
                            "stage": "distractor_count",
                            "requested_difficulty": difficulty,
                            "reason": "Khong du 3 distractor hop le de tao 4 lua chon.",
                        })
                        continue

                    mcq = mcq_module.assemble_mcq(question_data, selected)
                    verified, verify_reason = mcq_module.verify_mcq(mcq, question_data, selected)
                    if not verified:
                        skipped.append({
                            "edge": edge,
                            "stage": "final_verifier",
                            "requested_difficulty": difficulty,
                            "answer": question_data.get("anchor", ""),
                            "reason": verify_reason,
                        })
                        diagnostics.append({
                            "stage": "final_verifier_failed",
                            "requested_difficulty": difficulty,
                            "question_data": question_data,
                            "selected": selected,
                            "reason": verify_reason,
                        })
                        continue

                    mcq["requested_difficulty"] = difficulty
                    mcq["difficulty_quota_source"] = quota_source
                    mcqs.append(mcq)
                    remaining[difficulty] -= 1
                    type_counts[answer_type] = type_counts.get(answer_type, 0) + 1
                    used_fact_anchors.add(fact_anchor_key)
                    used_anchor_relation_evidence.add(anchor_relation_key)
                    used_questions.add(question_key)
                    edge_satisfied = True
                    break
                except ValueError as error:
                    diagnostics.append({
                        "stage": "question_generation_failed",
                        "edge": edge,
                        "requested_difficulty": difficulty,
                        "error_type": type(error).__name__,
                        "error": str(error),
                    })
                    skipped.append({
                        "edge": edge,
                        "stage": "question_generation",
                        "requested_difficulty": difficulty,
                        "error_type": type(error).__name__,
                        "reason": str(error),
                    })
                except Exception as error:
                    diagnostics.append({
                        "stage": "pipeline_error",
                        "edge": edge,
                        "requested_difficulty": difficulty,
                        "error_type": type(error).__name__,
                        "error": str(error),
                    })
                    skipped.append({
                        "edge": edge,
                        "stage": "pipeline_error",
                        "requested_difficulty": difficulty,
                        "error_type": type(error).__name__,
                        "reason": str(error),
                    })
            if edge_satisfied and len(mcqs) >= effective_limit:
                break

        setattr(args, "_active_difficulty", args.difficulty)
        setattr(args, "_active_context_edges", None)
        setattr(args, "_active_context_text", "")
        setattr(args, "_active_focus_keyphrases", None)
        return mcqs, skipped, diagnostics

    mcq_module.generate_mcqs = generate_mcqs_with_difficulty_mix


def attach_request_metadata(
    result: dict[str, Any],
    *,
    args: argparse.Namespace,
    question_mode: str,
    runtime_profile: str,
) -> None:
    difficulty_mix = dict(getattr(args, "difficulty_mix", {}) or {args.difficulty: int(args.mcq_limit)})
    request = {
        "requested_difficulty": args.difficulty,
        "difficulty_mix": difficulty_mix,
        "requested_question_count": int(args.mcq_limit),
        "actual_question_count": len(result.get("mcqs", []) or []),
        "question_mode": question_mode,
        "runtime_profile": runtime_profile,
        "model_id": str(args.model_id),
        "adapter_path": str(args.adapter_path or ""),
    }
    result["request"] = request
    remaining = dict(difficulty_mix)
    for mcq in result.get("mcqs", []) or []:
        difficulty = mcq.get("requested_difficulty")
        if difficulty in remaining and remaining[difficulty] > 0:
            remaining[difficulty] -= 1
    actual_counts: dict[str, int] = {}
    for index, mcq in enumerate(result.get("mcqs", []) or [], start=1):
        difficulty = mcq.get("requested_difficulty")
        if not difficulty:
            difficulty = next(
                (item for item, count in remaining.items() if count > 0),
                args.difficulty,
            )
            if difficulty in remaining and remaining[difficulty] > 0:
                remaining[difficulty] -= 1
            mcq["requested_difficulty"] = difficulty
        mcq["requested_question_count"] = request["requested_question_count"]
        mcq["question_index"] = index
        actual_counts[difficulty] = actual_counts.get(difficulty, 0) + 1
    request["actual_difficulty_counts"] = actual_counts


def write_mcq_markdown(path: Path, result: dict[str, Any]) -> None:
    request = result.get("request", {}) or {}
    lines = [
        f"# {result.get('title', 'TrainMCQ Local Context')}",
        "",
        f"- Requested difficulty: {request.get('requested_difficulty', '')}",
        f"- Difficulty mix: {format_difficulty_mix(request.get('difficulty_mix', {}) or {})}",
        f"- Requested questions: {request.get('requested_question_count', '')}",
        f"- Actual difficulty counts: {format_difficulty_mix(request.get('actual_difficulty_counts', {}) or {})}",
        f"- Nodes: {result.get('nodes_count')}",
        f"- Edges: {result.get('edges_count')}",
        f"- MCQs: {len(result.get('mcqs', []))}",
        "",
    ]
    for index, mcq in enumerate(result.get("mcqs", []), start=1):
        lines.append(f"## Question {index}")
        lines.append("")
        lines.append(mcq.get("question", ""))
        lines.append("")
        options = mcq.get("options", {}) or {}
        for label in sorted(options):
            marker = " (correct)" if label == mcq.get("correct_option") else ""
            lines.append(f"- {label}. {options[label]}{marker}")
        if mcq.get("evidence"):
            lines.append("")
            lines.append(f"Evidence: {mcq['evidence']}")
        if mcq.get("requested_difficulty"):
            lines.append("")
            lines.append(f"Requested difficulty: {mcq['requested_difficulty']}")
        if mcq.get("supporting_subgraph_strategy"):
            lines.append(f"Support subgraph: {mcq.get('supporting_subgraph_strategy')} ({mcq.get('supporting_edge_count', 0)} edges)")
        if mcq.get("distractor_hardness"):
            hardness = ", ".join(str(value) for value in mcq.get("distractor_hardness", []))
            lines.append(f"Distractor hardness: {hardness}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _as_list(value: Any) -> list[Any]:
    if not value:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _short_text(value: Any, limit: int = 160) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)].rstrip() + "..."


def skipped_summary(result: dict[str, Any], example_limit: int = 5) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for item in _as_list(result.get("skipped")):
        if not isinstance(item, dict):
            continue
        stage = str(item.get("stage") or "unknown")
        reason = str(item.get("reason") or item.get("error") or "unknown")
        key = (stage, reason)
        group = groups.setdefault(
            key,
            {
                "stage": stage,
                "reason": reason,
                "count": 0,
                "examples": [],
            },
        )
        group["count"] += 1
        if len(group["examples"]) < example_limit:
            edge = item.get("edge") if isinstance(item.get("edge"), dict) else {}
            group["examples"].append(
                {
                    "subject": edge.get("subject", ""),
                    "predicate": edge.get("predicate", ""),
                    "object": edge.get("object", ""),
                    "evidence": _short_text(edge.get("evidence", "")),
                }
            )
    return sorted(groups.values(), key=lambda item: (-int(item["count"]), item["stage"], item["reason"]))


def save_outputs(output_dir: Path, title: str, text: str, result: dict[str, Any]) -> dict[str, str]:
    from trainmcq_pipeline.pipeline import save_single_context_debug_outputs

    output_dir.mkdir(parents=True, exist_ok=True)
    result.update(
        {
            "text_id": 0,
            "source": "manual",
            "squad_index": -1,
            "title": title,
            "text": text,
        }
    )
    paths = save_single_context_debug_outputs(
        [result],
        debug_json_path=output_dir / "context_debug.json",
        nodes_csv_path=output_dir / "nodes.csv",
        triples_csv_path=output_dir / "triples.csv",
        claims_csv_path=output_dir / "claims.csv",
        questions_csv_path=output_dir / "questions.csv",
        events_csv_path=output_dir / "events.csv",
        event_roles_csv_path=output_dir / "event_roles.csv",
    )
    mcqs_path = output_dir / "mcqs.json"
    mcqs_path.write_text(json.dumps(result.get("mcqs", []), indent=2, ensure_ascii=False), encoding="utf-8")
    summary_path = output_dir / "summary.json"
    summary = {
        "title": title,
        "chars": len(text),
        "request": result.get("request", {}),
        "requested_difficulty": (result.get("request", {}) or {}).get("requested_difficulty", ""),
        "difficulty_mix": (result.get("request", {}) or {}).get("difficulty_mix", {}),
        "actual_difficulty_counts": (result.get("request", {}) or {}).get("actual_difficulty_counts", {}),
        "requested_question_count": (result.get("request", {}) or {}).get("requested_question_count", 0),
        "segments": result.get("segments"),
        "nodes_count": result.get("nodes_count"),
        "edges_count": result.get("edges_count"),
        "mcq_count": len(result.get("mcqs", [])),
        "graph_quality": result.get("graph_quality", {}),
        "triple_extraction_stats": result.get("triple_extraction_stats", {}),
        "skip_summary": skipped_summary(result),
        "runtime_manifest": result.get("runtime_manifest", {}),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    markdown_path = output_dir / "mcqs.md"
    write_mcq_markdown(markdown_path, result)
    paths.update(
        {
            "mcqs_json_path": str(mcqs_path),
            "summary_json_path": str(summary_path),
            "mcqs_markdown_path": str(markdown_path),
        }
    )
    return {key: str(value) for key, value in paths.items()}


def print_mcqs(result: dict[str, Any]) -> None:
    mcqs = result.get("mcqs", []) or []
    if not mcqs:
        print("No MCQs generated.")
        summary = skipped_summary(result)
        if summary:
            print("Skip summary:")
            for item in summary[:6]:
                print(f"  - {item['stage']}: {item['reason']} (count={item['count']})")
                for example in item.get("examples", [])[:1]:
                    edge_text = " -- ".join(
                        part
                        for part in [
                            _short_text(example.get("subject"), 60),
                            _short_text(example.get("predicate"), 40),
                            _short_text(example.get("object"), 60),
                        ]
                        if part
                    )
                    if edge_text:
                        print(f"    edge: {edge_text}")
                    if example.get("evidence"):
                        print(f"    evidence: {_short_text(example.get('evidence'), 140)}")
        else:
            print("No skip records were emitted; inspect diagnostics in context_debug.json.")
        return
    print("")
    print("Generated MCQs:")
    for index, mcq in enumerate(mcqs, start=1):
        difficulty = mcq.get("requested_difficulty", "")
        suffix = f" [{difficulty}]" if difficulty else ""
        print(f"{index}. {mcq.get('question', '')}{suffix}")
        for label, value in sorted((mcq.get("options", {}) or {}).items()):
            correct = " *" if label == mcq.get("correct_option") else ""
            print(f"   {label}. {value}{correct}")
        print(f"   source={mcq.get('question_source', '')} answer={mcq.get('anchor', '')}")


def main() -> None:
    args = parse_args()
    prepare_difficulty_request(args)
    text = read_context(args)
    if not text:
        raise ValueError("Input context is empty.")

    import torch

    if args.print_env:
        print_torch_env(torch)
        return

    setup_environment(args, torch)
    runtime_profile = resolve_runtime_profile(args.runtime_profile, torch)
    client = LocalQwenClient(
        model_id=args.model_id,
        adapter_path=args.adapter_path,
        runtime_profile=runtime_profile,
        allow_model_downloads=args.allow_model_downloads,
        torch_module=torch,
    )

    if args.no_qwen_distractors:
        os.environ["TRAINMCQ_DISABLE_QWEN_DISTRACTORS"] = "1"
    else:
        os.environ.pop("TRAINMCQ_DISABLE_QWEN_DISTRACTORS", None)
        os.environ.setdefault("TRAINMCQ_USE_QWEN_DISTRACTORS", "1")

    from trainmcq_pipeline import distractor_generator, mcq, qwen, question_generator, runtime
    from trainmcq_pipeline.pipeline import run_pipeline_for_text

    install_cross_encoder_loader(
        distractor_generator,
        runtime.torch,
        args.cross_encoder_device,
        enabled=args.use_cross_encoder,
    )
    if not args.enable_wikidata:
        distractor_generator.wikidata_candidates = lambda *_, **__: []
        print("Wikidata distractors disabled for local/offline run.")
    if args.no_qwen_distractors:
        distractor_generator.qwen_distractor_candidates = lambda *_, **__: []
        distractor_generator.emergency_qwen_distractor_candidates = lambda *_, **__: []
        mcq.emergency_qwen_distractor_candidates = lambda *_, **__: []
        print("Qwen distractor fallback disabled.")

    install_local_qwen_hooks(
        client=client,
        qwen_module=qwen,
        question_generator=question_generator,
        distractor_generator=distractor_generator,
    )
    question_mode = install_question_mode(
        args=args,
        client=client,
        question_generator=question_generator,
        mcq_module=mcq,
    )
    install_difficulty_mix_mcq_generator(args, mcq)

    if args.warmup_model and question_mode != "template":
        client.load()

    print(
        "Running TrainMCQ local context pipeline. "
        f"chars={len(text)} requested_questions={args.mcq_limit} difficulty={args.difficulty} "
        f"difficulty_mix={format_difficulty_mix(args.difficulty_mix)} "
        f"question_mode={question_mode} "
        f"adapter={args.adapter_path or ''}"
    )
    result = run_pipeline_for_text(text, mcq_limit=args.mcq_limit, context_title=args.title)
    result["text"] = text
    result["local_qwen_manifest"] = client.manifest()
    result["runtime_manifest"] = runtime.runtime_manifest()
    attach_request_metadata(
        result,
        args=args,
        question_mode=question_mode,
        runtime_profile=runtime_profile,
    )

    paths = save_outputs(args.output_dir, args.title, text, result)
    quality = result.get("graph_quality", {}) or {}
    print_mcqs(result)
    print("")
    print(
        "Done. "
        f"MCQs={len(result.get('mcqs', []))} "
        f"Nodes={result.get('nodes_count')} "
        f"Edges={result.get('edges_count')} "
        f"GraphQuality={quality.get('quality_score')} "
        f"Components={quality.get('component_count')}"
    )
    print("Artifacts:")
    for key, value in paths.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
