from __future__ import annotations
import argparse
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


DEFAULT_TEXT = (
    "The library system of the university is divided between the main library and each of the colleges and schools. The main building is the 14-story Theodore M. Hesburgh Library, completed in 1963, which is the third building to house the main collection of books. The front of the library is adorned with the Word of Life mural designed by artist Millard Sheets. This mural is popularly known as \"Touchdown Jesus\" because of its proximity to Notre Dame Stadium and Jesus' arms appearing to make the signal for a touchdown."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Local smoke test: auxiliary models CPU, Qwen GPU, TrainMCQ pipeline outputs."
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--text", help="Manual context text to process.")
    source.add_argument("--text-file", type=Path, help="UTF-8 text file containing the context.")
    parser.add_argument("--title", default="local_aux_cpu_qwen_gpu", help="Title stored in outputs.")
    parser.add_argument("--mcq-limit", type=int, default=3, help="Maximum MCQs to generate.")
    parser.add_argument("--output-dir", type=Path, default=Path("local_run_outputs"), help="Output folder.")
    parser.add_argument(
        "--allow-qwen-cpu",
        action="store_true",
        help="Allow Qwen to run even when CUDA is unavailable. By default this script requires GPU.",
    )
    parser.add_argument(
        "--skip-warmup",
        action="store_true",
        help="Skip explicit Qwen warmup; models will load lazily during the pipeline.",
    )
    parser.add_argument(
        "--no-fastcoref",
        action="store_true",
        help="Disable FastCoref and use the heuristic fallback. FastCoref is enabled by default.",
    )
    parser.add_argument(
        "--no-rebel",
        action="store_true",
        help="Disable REBEL OpenIE and use only rule-based triple extraction.",
    )
    parser.add_argument(
        "--rebel-device",
        default="cuda:0",
        choices=["auto", "cpu", "cuda", "cuda:0", "gpu"],
        help="Device for REBEL OpenIE. Default cuda:0 runs REBEL on GPU for local extraction.",
    )
    parser.add_argument(
        "--allow-rebel-cpu",
        action="store_true",
        help="Force REBEL inference on CPU. This can be very slow with rebel-large.",
    )
    parser.add_argument(
        "--allow-model-downloads",
        action="store_true",
        help="Allow Hugging Face model downloads for optional local models such as REBEL.",
    )
    parser.add_argument(
        "--fastcoref-device",
        default="auto",
        choices=["auto", "cpu", "cuda", "cuda:0", "gpu"],
        help="Device for FastCoref. Default auto uses CUDA when available, then releases it before Qwen.",
    )
    parser.add_argument(
        "--cross-encoder-device",
        default="cpu",
        choices=["auto", "cpu", "cuda", "cuda:0", "gpu"],
        help="Device for distractor CrossEncoder. Default cpu keeps small local GPUs free for Qwen.",
    )
    parser.add_argument(
        "--print-env",
        action="store_true",
        help="Print Python, Torch, CUDA, and NVIDIA diagnostics, then exit.",
    )
    return parser.parse_args()


def read_context(args: argparse.Namespace) -> str:
    if args.text_file:
        return args.text_file.read_text(encoding="utf-8").strip()
    if args.text:
        return args.text.strip()
    return DEFAULT_TEXT


def nvidia_smi_summary() -> str:
    if shutil.which("nvidia-smi") is None:
        return "nvidia-smi: not found"
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=10,
        )
        return "nvidia-smi: " + " | ".join(line.strip() for line in output.splitlines() if line.strip())
    except Exception as error:
        return f"nvidia-smi: unavailable ({error})"


def torch_env_lines(torch_module) -> list[str]:
    lines = [
        f"Python executable: {sys.executable}",
        f"Python version: {sys.version.split()[0]}",
        f"Torch version: {getattr(torch_module, '__version__', 'unknown')}",
        f"Torch CUDA build: {getattr(torch_module.version, 'cuda', None)}",
        f"torch.cuda.is_available(): {torch_module.cuda.is_available()}",
        f"CUDA device count: {torch_module.cuda.device_count()}",
        nvidia_smi_summary(),
    ]
    if torch_module.cuda.is_available():
        lines.append(f"CUDA device 0: {torch_module.cuda.get_device_name(0)}")
    return lines


def print_torch_env(torch_module) -> None:
    print("Environment diagnostics:")
    for line in torch_env_lines(torch_module):
        print(f"  {line}")


def cuda_torch_install_hint() -> str:
    return (
        f'"{sys.executable}" -m pip install --upgrade --force-reinstall '
        "torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126"
    )


def require_qwen_gpu(torch_module, allow_cpu: bool) -> None:
    if torch_module.cuda.is_available():
        device_name = torch_module.cuda.get_device_name(0)
        print(f"CUDA available: {device_name}")
        return
    if allow_cpu:
        print("CUDA unavailable; --allow-qwen-cpu was set, so Qwen may run on CPU.")
        return
    print_torch_env(torch_module)
    install_hint = cuda_torch_install_hint()
    cpu_only_note = ""
    if "+cpu" in str(getattr(torch_module, "__version__", "")) or getattr(torch_module.version, "cuda", None) is None:
        cpu_only_note = " Current PyTorch looks CPU-only."
    raise RuntimeError(
        "CUDA is not available to PyTorch, so Qwen cannot load on GPU."
        f"{cpu_only_note}\n"
        "Install a CUDA-enabled PyTorch wheel in this exact environment, then rerun:\n"
        f"  {install_hint}\n"
        "Use --allow-qwen-cpu only for a very slow CPU fallback test."
    )


def select_runtime_device(torch_module, requested: str, prefer_cuda: bool = False) -> str:
    requested = str(requested or "auto").strip().lower()
    if requested in {"gpu", "cuda", "cuda:0"}:
        return "cuda:0" if torch_module.cuda.is_available() else "cpu"
    if requested == "cpu":
        return "cpu"
    if requested.startswith("cuda:"):
        return requested if torch_module.cuda.is_available() else "cpu"
    return "cuda:0" if prefer_cuda and torch_module.cuda.is_available() else "cpu"


def move_shared_embedding_to_cpu(runtime_module) -> None:
    try:
        runtime_module.embedding_model.to("cpu")
        print("SentenceTransformer embedding model moved to CPU.")
    except Exception as error:
        print(f"Could not move embedding model to CPU: {error}")
    try:
        runtime_module.torch.cuda.empty_cache()
    except Exception:
        pass


def install_coref_loader(preprocess_module, torch_module, enabled=False, requested_device="auto") -> None:
    preprocess_module.USE_FASTCOREF = bool(enabled)
    preprocess_module.COREF_MODEL = None
    preprocess_module.COREF_BACKEND = None
    preprocess_module.COREF_ERROR = None

    def load_coref_model():
        if preprocess_module.COREF_MODEL is not None or preprocess_module.COREF_ERROR is not None:
            return preprocess_module.COREF_MODEL
        if not preprocess_module.USE_FASTCOREF:
            preprocess_module.COREF_MODEL = None
            preprocess_module.COREF_BACKEND = "heuristic_fallback"
            preprocess_module.COREF_ERROR = None
            return None
        try:
            preprocess_module.patch_fastcoref_transformers_compat()
            from fastcoref import FCoref
            model_path = preprocess_module.ensure_coref_model_snapshot()
            device = select_runtime_device(torch_module, requested_device, prefer_cuda=True)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                preprocess_module.COREF_MODEL = FCoref(
                    model_name_or_path=model_path,
                    device=device,
                    enable_progress_bar=False,
                )
            preprocess_module.COREF_BACKEND = f"fastcoref/FCoref/{device}"
            print(f"FastCoref loaded on {device}.")
        except Exception as error:
            preprocess_module.COREF_MODEL = None
            preprocess_module.COREF_BACKEND = "heuristic_fallback"
            preprocess_module.COREF_ERROR = str(error)
            print(f"FastCoref load failed, using heuristic fallback: {error}")
        return preprocess_module.COREF_MODEL

    preprocess_module.load_coref_model = load_coref_model
    if not enabled:
        print("FastCoref disabled; using non-blocking heuristic coreference fallback.")


def install_cross_encoder_loader(distractor_generator, torch_module, requested_device: str) -> None:
    distractor_generator.distractor_cross_encoder = None
    distractor_generator.cross_encoder_error = None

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


def warmup_qwen(qwen_module) -> None:
    tokenizer, model = qwen_module.load_qwen()
    device = getattr(model, "device", "unknown")
    device_map = getattr(model, "hf_device_map", None)
    print(f"Qwen loaded. model.device={device}")
    if device_map:
        print(f"Qwen hf_device_map={json.dumps(device_map, default=str)}")
    if str(device).startswith("cpu"):
        print("Warning: Qwen appears to be on CPU. Check CUDA, bitsandbytes, and device_map.")
    _ = tokenizer


def install_qwen_gpu_loader(qwen_module, torch_module, allow_cpu: bool) -> None:
    original_load_qwen = qwen_module.load_qwen

    def load_qwen_gpu():
        if qwen_module.tokenizer is not None and qwen_module.qwen is not None:
            return qwen_module.tokenizer, qwen_module.qwen
        if allow_cpu and not torch_module.cuda.is_available():
            return original_load_qwen()

        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch_module.float16,
            bnb_4bit_quant_type="nf4",
        )
        qwen_module.tokenizer = AutoTokenizer.from_pretrained(qwen_module.QWEN_MODEL_ID)
        qwen_module.qwen = AutoModelForCausalLM.from_pretrained(
            qwen_module.QWEN_MODEL_ID,
            quantization_config=quantization_config,
            device_map={"": 0},
        )
        return qwen_module.tokenizer, qwen_module.qwen

    qwen_module.load_qwen = load_qwen_gpu


def save_outputs(output_dir: Path, title: str, result: dict, save_debug_outputs) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    result.update(
        {
            "text_id": 0,
            "source": "manual",
            "squad_index": -1,
            "title": title,
            "text": result.get("text", ""),
        }
    )
    paths = save_debug_outputs(
        [result],
        debug_json_path=output_dir / "local_aux_cpu_qwen_gpu_debug.json",
        nodes_csv_path=output_dir / "local_aux_cpu_qwen_gpu_nodes.csv",
        triples_csv_path=output_dir / "local_aux_cpu_qwen_gpu_triples.csv",
        questions_csv_path=output_dir / "local_aux_cpu_qwen_gpu_questions.csv",
    )
    return paths


def main() -> None:
    args = parse_args()
    text = read_context(args)
    if not text:
        raise ValueError("Input context is empty.")

    import torch

    if args.print_env:
        print_torch_env(torch)
        return

    require_qwen_gpu(torch, args.allow_qwen_cpu)

    if args.allow_model_downloads:
        os.environ["TRAINMCQ_ALLOW_MODEL_DOWNLOADS"] = "1"
    os.environ["TRAINMCQ_ENABLE_EVENT_GRAPH"] = "1"
    if args.no_rebel:
        os.environ["TRAINMCQ_USE_REBEL"] = "0"
        os.environ.pop("TRAINMCQ_RELEASE_REBEL_AFTER_TRIPLES", None)
        print("REBEL OpenIE disabled; using rule-based triple extraction only.")
    else:
        selected_rebel_device = select_runtime_device(torch, args.rebel_device, prefer_cuda=False)
        os.environ["TRAINMCQ_USE_REBEL"] = "1"
        os.environ["TRAINMCQ_REBEL_DEVICE"] = selected_rebel_device
        if selected_rebel_device.startswith("cuda"):
            os.environ["TRAINMCQ_RELEASE_REBEL_AFTER_TRIPLES"] = "1"
        else:
            os.environ.pop("TRAINMCQ_RELEASE_REBEL_AFTER_TRIPLES", None)
        if args.allow_rebel_cpu:
            os.environ["TRAINMCQ_ALLOW_REBEL_CPU_INFERENCE"] = "1"
        print(f"REBEL OpenIE enabled on {selected_rebel_device}.")

    from trainmcq_pipeline import distractor_generator, graph_builder, preprocess, qwen, runtime
    from trainmcq_pipeline.pipeline import run_pipeline_for_text, save_single_context_debug_outputs

    move_shared_embedding_to_cpu(runtime)
    selected_fastcoref_device = select_runtime_device(runtime.torch, args.fastcoref_device, prefer_cuda=True)
    if not args.no_fastcoref and selected_fastcoref_device.startswith("cuda"):
        os.environ["TRAINMCQ_RELEASE_FASTCOREF_AFTER_PREPROCESS"] = "1"
        print(f"FastCoref selected device: {selected_fastcoref_device}. It will be released before Qwen loads.")
    else:
        os.environ.pop("TRAINMCQ_RELEASE_FASTCOREF_AFTER_PREPROCESS", None)
    install_coref_loader(preprocess, runtime.torch, enabled=not args.no_fastcoref, requested_device=args.fastcoref_device)
    install_cross_encoder_loader(distractor_generator, runtime.torch, args.cross_encoder_device)
    install_qwen_gpu_loader(qwen, runtime.torch, args.allow_qwen_cpu)

    if not args.skip_warmup:
        if not args.no_fastcoref and selected_fastcoref_device.startswith("cuda"):
            print("Deferring Qwen warmup until after FastCoref releases CUDA memory.")
        elif (not args.no_rebel) and selected_rebel_device.startswith("cuda"):
            print("Deferring Qwen warmup until after REBEL releases CUDA memory.")
        else:
            warmup_qwen(qwen)

    print(f"Running local pipeline. chars={len(text)} mcq_limit={args.mcq_limit}")
    result = run_pipeline_for_text(text, mcq_limit=args.mcq_limit)
    result["text"] = text

    paths = save_outputs(args.output_dir, args.title, result, save_single_context_debug_outputs)
    stats = result.get("triple_extraction_stats", {})
    quality = result.get("graph_quality", {})
    print(
        "Done. "
        f"MCQs={len(result.get('mcqs', []))} "
        f"Nodes={result.get('nodes_count')} "
        f"Edges={result.get('edges_count')} "
        f"GraphQuality={quality.get('quality_score')} "
        f"Components={quality.get('component_count')} "
        f"SuspiciousRelations={quality.get('suspicious_relation_count')}"
    )
    print("Artifacts:")
    for key, value in paths.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
