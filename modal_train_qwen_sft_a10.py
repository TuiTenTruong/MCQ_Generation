from __future__ import annotations

import gzip
import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import modal


APP_NAME = "trainmcq-qwen-sft-a10"
GPU_TYPE = os.environ.get("MODAL_GPU_TYPE", "A10")
TIMEOUT_SECONDS = int(os.environ.get("MODAL_TRAIN_TIMEOUT_SECONDS", str(8 * 60 * 60)))

RUN_VOLUME_NAME = "trainmcq-qwen-sft-runs"
HF_CACHE_VOLUME_NAME = "trainmcq-qwen-hf-cache"
RUNS_MOUNT = "/runs"
HF_CACHE_MOUNT = "/cache"
HF_SECRET_NAME = "huggingface"

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_SFT_JSONL = "data/question_sft_clean_v2_5k/question_sft_training.jsonl"


run_volume = modal.Volume.from_name(RUN_VOLUME_NAME, create_if_missing=True)
hf_cache_volume = modal.Volume.from_name(HF_CACHE_VOLUME_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_name(HF_SECRET_NAME)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .run_commands(
        "python -m pip install --upgrade pip",
        "python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126",
    )
    .pip_install(
        "transformers>=4.45.0",
        "accelerate>=0.33.0",
        "peft>=0.12.0",
        "bitsandbytes>=0.43.3",
        "sentencepiece",
        "safetensors",
        "matplotlib>=3.8.0",
    )
    .env(
        {
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HOME": f"{HF_CACHE_MOUNT}/huggingface",
            "HF_DATASETS_CACHE": f"{HF_CACHE_MOUNT}/datasets",
            "HF_HUB_CACHE": f"{HF_CACHE_MOUNT}/huggingface/hub",
            "TRANSFORMERS_CACHE": f"{HF_CACHE_MOUNT}/transformers",
        }
    )
)

app = modal.App(APP_NAME, image=image)


def _safe_run_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip()).strip(".-")
    return cleaned or f"qwen25-3b-trainmcq-sft-a10-{int(time.time())}"


def _local_default_run_name() -> str:
    return f"qwen25-3b-trainmcq-sft-a10-{time.strftime('%Y%m%d-%H%M%S')}"


@app.function(
    image=image,
    gpu=GPU_TYPE,
    timeout=TIMEOUT_SECONDS,
    cpu=8,
    memory=32768,
    volumes={RUNS_MOUNT: run_volume, HF_CACHE_MOUNT: hf_cache_volume},
    secrets=[hf_secret],
)
def train_qwen_trainmcq_sft(sft_jsonl_gzip: bytes, config: dict[str, Any] | None = None) -> dict[str, Any]:
    import contextlib
    import inspect

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from torch.utils.data import Dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainerCallback,
        TrainingArguments,
        set_seed,
    )

    cfg: dict[str, Any] = {
        "model_id": DEFAULT_MODEL_ID,
        "run_name": _local_default_run_name(),
        "max_seq_length": 1024,
        "num_train_epochs": 3.0,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "learning_rate": 1e-4,
        "warmup_ratio": 0.03,
        "logging_steps": 10,
        "eval_ratio": 0.10,
        "save_steps": 200,
        "save_total_limit": 3,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "use_4bit": True,
        "seed": 42,
        "max_train_rows": 0,
        "preview_samples": 8,
        "eval_generation_samples": 128,
        "eval_max_new_tokens": 96,
        "eval_base_model": True,
        "auto_resume": True,
        "commit_checkpoints": True,
    }
    if config:
        cfg.update(config)
    cfg["run_name"] = _safe_run_name(str(cfg["run_name"]))

    output_dir = Path(RUNS_MOUNT) / cfg["run_name"]
    output_dir.mkdir(parents=True, exist_ok=True)

    sft_text = gzip.decompress(sft_jsonl_gzip).decode("utf-8")
    input_sft_path = output_dir / "question_sft_training.jsonl"
    input_sft_path.write_text(sft_text if sft_text.endswith("\n") else sft_text + "\n", encoding="utf-8")

    def target_for_row(row: dict[str, Any]) -> str:
        value = row.get("target_question")
        if value:
            return str(value).strip()
        value = row.get("target_text")
        if value:
            return str(value).strip()
        value = row.get("target_distractors")
        if isinstance(value, list):
            return json.dumps({"distractors": value}, ensure_ascii=False)
        return ""

    def load_rows(text: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            prompt = str(row.get("prompt", "")).strip()
            target = target_for_row(row)
            if not prompt or not target:
                raise ValueError(f"Missing prompt/target at JSONL line {line_number}")
            rows.append(row)
        max_train_rows = int(cfg["max_train_rows"] or 0)
        if max_train_rows > 0:
            rows = rows[:max_train_rows]
        if not rows:
            raise ValueError("No SFT rows were provided.")
        return rows

    def split_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        explicit_splits = {str(row.get("split", "")).strip().casefold() for row in rows}
        if explicit_splits and explicit_splits <= {"train", "validation", "test"}:
            train = [row for row in rows if str(row.get("split", "")).strip().casefold() == "train"]
            validation = [row for row in rows if str(row.get("split", "")).strip().casefold() == "validation"]
            test = [row for row in rows if str(row.get("split", "")).strip().casefold() == "test"]
            if not train or not validation or not test:
                raise ValueError(
                    "Explicit graph-SFT splits must contain non-empty train, validation, and test partitions."
                )
            return train, validation, test
        shuffled = list(rows)
        random.Random(int(cfg["seed"])).shuffle(shuffled)
        eval_count = max(1, int(round(len(shuffled) * float(cfg["eval_ratio"])))) if len(shuffled) >= 20 else 0
        return (
            shuffled[eval_count:] if eval_count else shuffled,
            shuffled[:eval_count],
            [],
        )

    def row_value(row: dict[str, Any], *keys: str) -> str:
        metadata = row.get("validator_metadata")
        if not isinstance(metadata, dict):
            metadata = {}
        features = metadata.get("difficulty_features")
        if not isinstance(features, dict):
            features = {}
        for source in (row, metadata, features):
            for key in keys:
                value = source.get(key)
                if value:
                    return str(value)
        return "UNKNOWN"

    def counter_for(rows: list[dict[str, Any]], *keys: str) -> dict[str, int]:
        return dict(sorted(Counter(row_value(row, *keys) for row in rows).items()))

    def checkpoint_step(path: Path) -> int:
        match = re.fullmatch(r"checkpoint-(\d+)", path.name)
        return int(match.group(1)) if match else -1

    def latest_checkpoint(path: Path) -> Path | None:
        checkpoints = [
            checkpoint
            for checkpoint in path.glob("checkpoint-*")
            if checkpoint.is_dir()
            and checkpoint_step(checkpoint) >= 0
            and (checkpoint / "trainer_state.json").is_file()
        ]
        return max(checkpoints, key=checkpoint_step) if checkpoints else None

    rows = load_rows(sft_text)
    train_rows, eval_rows, test_rows = split_rows(rows)

    print("Torch:", torch.__version__)
    print("CUDA build:", torch.version.cuda)
    print("CUDA available:", torch.cuda.is_available())
    if not torch.cuda.is_available():
        raise RuntimeError("Modal GPU container did not expose CUDA to PyTorch.")
    print("GPU:", torch.cuda.get_device_name(0))
    print("Run name:", cfg["run_name"])
    print("Output dir:", output_dir)
    print(
        f"SFT rows: {len(rows)} | train: {len(train_rows)} | "
        f"validation: {len(eval_rows)} | test: {len(test_rows)}"
    )

    set_seed(int(cfg["seed"]))
    random.seed(int(cfg["seed"]))

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    model_id = str(cfg["model_id"])
    if model_id.startswith("meta-llama/") and not hf_token:
        raise RuntimeError(
            "HF_TOKEN is required for gated Meta Llama models. "
            "Create Modal secret 'huggingface' with HF_TOKEN=<your Hugging Face token>."
        )
    hub_kwargs: dict[str, Any] = {"token": hf_token} if hf_token else {}
    print("HF token available:", bool(hf_token))

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True,
        use_fast=True,
        **hub_kwargs,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quantization_config = None
    if bool(cfg["use_4bit"]):
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    model_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "device_map": "auto",
        "low_cpu_mem_usage": True,
    }
    if quantization_config is not None:
        model_kwargs["quantization_config"] = quantization_config
    else:
        model_kwargs["torch_dtype"] = compute_dtype

    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs, **hub_kwargs)
    model.config.use_cache = False
    if bool(cfg["use_4bit"]):
        model = prepare_model_for_kbit_training(model)
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        model.gradient_checkpointing_enable()

    lora_config = LoraConfig(
        r=int(cfg["lora_r"]),
        lora_alpha=int(cfg["lora_alpha"]),
        lora_dropout=float(cfg["lora_dropout"]),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    system_prompt = (
        "You are a precise educational question writer. "
        "Generate exactly one grounded English question. "
        "Output only the question and nothing else."
    )

    def build_train_text(row: dict[str, Any]) -> tuple[str, str]:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": str(row.get("prompt", "")).strip()},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return prompt, target_for_row(row) + (tokenizer.eos_token or "")

    class TrainMCQDataset(Dataset):
        def __init__(self, dataset_rows: list[dict[str, Any]]) -> None:
            self.rows = dataset_rows

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int) -> dict[str, list[int]]:
            prompt, target = build_train_text(self.rows[index])
            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            target_ids = tokenizer(target, add_special_tokens=False)["input_ids"]
            max_seq_length = int(cfg["max_seq_length"])
            if len(target_ids) >= max_seq_length:
                target_ids = target_ids[:max_seq_length]
                if tokenizer.eos_token_id is not None:
                    target_ids[-1] = tokenizer.eos_token_id
                prompt_ids = []
            elif len(prompt_ids) + len(target_ids) > max_seq_length:
                keep_prompt = max_seq_length - len(target_ids)
                prompt_ids = prompt_ids[-keep_prompt:] if keep_prompt > 0 else []
            return {"input_ids": prompt_ids + target_ids, "labels": [-100] * len(prompt_ids) + target_ids}

    class CausalCollator:
        def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
            pad_id = tokenizer.pad_token_id
            max_len = max(len(item["input_ids"]) for item in features)
            input_ids = []
            attention_mask = []
            labels = []
            for item in features:
                pad = max_len - len(item["input_ids"])
                input_ids.append(item["input_ids"] + [pad_id] * pad)
                attention_mask.append([1] * len(item["input_ids"]) + [0] * pad)
                labels.append(item["labels"] + [-100] * pad)
            return {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
            }

    train_dataset = TrainMCQDataset(train_rows)
    eval_dataset = TrainMCQDataset(eval_rows) if eval_rows else None

    args_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": float(cfg["num_train_epochs"]),
        "per_device_train_batch_size": int(cfg["per_device_train_batch_size"]),
        "per_device_eval_batch_size": int(cfg["per_device_eval_batch_size"]),
        "gradient_accumulation_steps": int(cfg["gradient_accumulation_steps"]),
        "learning_rate": float(cfg["learning_rate"]),
        "warmup_ratio": float(cfg["warmup_ratio"]),
        "lr_scheduler_type": "cosine",
        "logging_steps": int(cfg["logging_steps"]),
        "save_total_limit": int(cfg["save_total_limit"]),
        "fp16": compute_dtype == torch.float16,
        "bf16": compute_dtype == torch.bfloat16,
        "gradient_checkpointing": True,
        "optim": "paged_adamw_8bit" if bool(cfg["use_4bit"]) else "adamw_torch",
        "report_to": [],
        "remove_unused_columns": False,
    }
    save_steps = int(cfg.get("save_steps") or 0)
    if save_steps > 0:
        args_kwargs["save_strategy"] = "steps"
        args_kwargs["save_steps"] = save_steps
    else:
        args_kwargs["save_strategy"] = "epoch"

    sig = inspect.signature(TrainingArguments)
    if eval_dataset is not None:
        args_kwargs["eval_strategy" if "eval_strategy" in sig.parameters else "evaluation_strategy"] = "epoch"
    if "gradient_checkpointing_kwargs" in sig.parameters:
        args_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

    class CommitVolumeOnSaveCallback(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            if bool(cfg["commit_checkpoints"]):
                run_volume.commit()
                print(f"Committed Modal volume checkpoint at step {state.global_step}")
            return control

    training_args = TrainingArguments(**args_kwargs)
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "data_collator": CausalCollator(),
        "callbacks": [CommitVolumeOnSaveCallback()],
    }
    trainer_sig = inspect.signature(Trainer)
    trainer_kwargs["processing_class" if "processing_class" in trainer_sig.parameters else "tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)
    resume_checkpoint = latest_checkpoint(output_dir) if bool(cfg["auto_resume"]) else None
    if resume_checkpoint is not None:
        print("Resuming from checkpoint:", resume_checkpoint)

    train_result = trainer.train(resume_from_checkpoint=str(resume_checkpoint) if resume_checkpoint else None)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    trainer.save_state()
    trainer.save_metrics("train", train_result.metrics)

    final_eval_metrics = trainer.evaluate() if eval_dataset is not None else {}
    if final_eval_metrics:
        trainer.save_metrics("eval", final_eval_metrics)

    def generate(row: dict[str, Any], *, use_adapter: bool = True) -> str:
        prompt, _target = build_train_text(row)
        encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        encoded = {key: value.to(model.device) for key, value in encoded.items()}
        adapter_context = contextlib.nullcontext()
        if not use_adapter:
            if not hasattr(model, "disable_adapter"):
                raise RuntimeError("Cannot disable adapter for base-model generation comparison.")
            adapter_context = model.disable_adapter()
        with adapter_context, torch.no_grad():
            generated = model.generate(
                **encoded,
                max_new_tokens=int(cfg["eval_max_new_tokens"]),
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        new_tokens = generated[0][encoded["input_ids"].shape[-1] :]
        return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def generation_record(row: dict[str, Any], index: int, *, model_variant: str, generated_question: str) -> dict[str, Any]:
        return {
            "index": index,
            "id": str(row.get("id", "")),
            "task": str(row.get("task", "")),
            "source": row_value(row, "source", "source_dataset", "dataset_source"),
            "difficulty": row_value(row, "difficulty", "sampling_difficulty"),
            "structural_difficulty": row_value(row, "structural_difficulty"),
            "difficulty_control": row_value(row, "difficulty_control"),
            "question_type": str(row.get("question_type") or ""),
            "target_relation": str(row.get("target_relation") or ""),
            "target_question": target_for_row(row),
            "generated_question": generated_question,
            "model_variant": model_variant,
            "metrics": {},
        }

    # Test rows are never seen by the optimiser or validation loss.  Prefer
    # them for generation quality reporting when a graph-SFT corpus supplies
    # its deterministic context-level splits.
    generation_rows = (test_rows or eval_rows)[: int(cfg["eval_generation_samples"] or 0)]
    base_generation_records: list[dict[str, Any]] = []
    generation_records: list[dict[str, Any]] = []
    base_generation_error = ""
    model.eval()
    if generation_rows and bool(cfg.get("eval_base_model", True)):
        try:
            for index, row in enumerate(generation_rows):
                base_generation_records.append(
                    generation_record(
                        row,
                        index,
                        model_variant="base_before_sft",
                        generated_question=generate(row, use_adapter=False),
                    )
                )
        except Exception as error:
            base_generation_error = str(error)
            print(f"Base-model generation comparison skipped: {error}")
            base_generation_records = []
    if base_generation_records:
        (output_dir / "generation_eval_base_before_sft.jsonl").write_text(
            "\n".join(json.dumps(record, ensure_ascii=False) for record in base_generation_records) + "\n",
            encoding="utf-8",
        )

    for index, row in enumerate(generation_rows):
        generation_records.append(
            generation_record(
                row,
                index,
                model_variant="trained_after_sft",
                generated_question=generate(row, use_adapter=True),
            )
        )
    if generation_records:
        (output_dir / "generation_eval_trained_after_sft.jsonl").write_text(
            "\n".join(json.dumps(record, ensure_ascii=False) for record in generation_records) + "\n",
            encoding="utf-8",
        )

    loss_points: list[dict[str, Any]] = []
    for item in trainer.state.log_history:
        point = {key: item[key] for key in ("step", "epoch", "loss", "eval_loss", "learning_rate") if key in item}
        if "loss" in point or "eval_loss" in point:
            loss_points.append(point)
    (output_dir / "loss_history.json").write_text(json.dumps(loss_points, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "run_name": cfg["run_name"],
        "model_id": cfg["model_id"],
        "gpu_type": GPU_TYPE,
        "volume_name": RUN_VOLUME_NAME,
        "volume_path": cfg["run_name"],
        "output_dir": str(output_dir),
        "sft_rows": len(rows),
        "train_rows": len(train_rows),
        "eval_rows": len(eval_rows),
        "test_rows": len(test_rows),
        "split_mode": "explicit_context" if test_rows else "legacy_record_random",
        "task_counts": counter_for(rows, "task"),
        "difficulty_counts": counter_for(rows, "difficulty", "sampling_difficulty"),
        "source_counts": counter_for(rows, "source_dataset", "dataset_source", "source"),
        "max_seq_length": int(cfg["max_seq_length"]),
        "num_train_epochs": float(cfg["num_train_epochs"]),
        "effective_batch_size": int(cfg["per_device_train_batch_size"]) * int(cfg["gradient_accumulation_steps"]),
        "lora_r": int(cfg["lora_r"]),
        "lora_alpha": int(cfg["lora_alpha"]),
        "use_4bit": bool(cfg["use_4bit"]),
        "compute_dtype": str(compute_dtype).replace("torch.", ""),
        "metrics": train_result.metrics,
        "final_eval_metrics": final_eval_metrics,
        "generation_eval_records": len(generation_records),
        "base_generation_eval_records": len(base_generation_records),
        "base_generation_error": base_generation_error,
        "eval_base_model": bool(cfg.get("eval_base_model", True)),
    }
    (output_dir / "trainmcq_modal_run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    hf_cache_volume.commit()
    run_volume.commit()
    print("Saved adapter to Modal Volume:", RUN_VOLUME_NAME, cfg["run_name"])
    return summary


@app.local_entrypoint()
def main(
    sft_jsonl: str = DEFAULT_SFT_JSONL,
    run_name: str = "",
    model_id: str = DEFAULT_MODEL_ID,
    max_seq_length: int = 1024,
    num_train_epochs: float = 3.0,
    per_device_train_batch_size: int = 1,
    per_device_eval_batch_size: int = 1,
    gradient_accumulation_steps: int = 8,
    learning_rate: float = 1e-4,
    warmup_ratio: float = 0.03,
    eval_ratio: float = 0.10,
    save_steps: int = 200,
    save_total_limit: int = 3,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    max_train_rows: int = 0,
    use_4bit: bool = True,
    preview_samples: int = 8,
    eval_generation_samples: int = 128,
    eval_max_new_tokens: int = 96,
    eval_base_model: bool = True,
    auto_resume: bool = True,
    commit_checkpoints: bool = True,
) -> None:
    sft_path = Path(sft_jsonl)
    if not sft_path.is_file():
        raise FileNotFoundError(f"Missing SFT JSONL: {sft_path}")

    resolved_run_name = _safe_run_name(run_name or _local_default_run_name())
    raw_bytes = sft_path.read_bytes()
    compressed = gzip.compress(raw_bytes, compresslevel=6)
    print(f"SFT file: {sft_path.resolve()}")
    print(f"Raw bytes: {len(raw_bytes):,} | gzipped payload: {len(compressed):,}")
    print(f"Modal app: {APP_NAME} | GPU: {GPU_TYPE} | timeout: {TIMEOUT_SECONDS}s")
    print(f"Run name: {resolved_run_name}")

    config: dict[str, Any] = {
        "model_id": model_id,
        "run_name": resolved_run_name,
        "max_seq_length": max_seq_length,
        "num_train_epochs": num_train_epochs,
        "per_device_train_batch_size": per_device_train_batch_size,
        "per_device_eval_batch_size": per_device_eval_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "learning_rate": learning_rate,
        "warmup_ratio": warmup_ratio,
        "eval_ratio": eval_ratio,
        "save_steps": save_steps,
        "save_total_limit": save_total_limit,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "max_train_rows": max_train_rows,
        "use_4bit": use_4bit,
        "preview_samples": preview_samples,
        "eval_generation_samples": eval_generation_samples,
        "eval_max_new_tokens": eval_max_new_tokens,
        "eval_base_model": eval_base_model,
        "auto_resume": auto_resume,
        "commit_checkpoints": commit_checkpoints,
    }
    result = train_qwen_trainmcq_sft.remote(compressed, config)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print()
    print("Download adapter later with:")
    print(
        f"python download_modal_volume_run.py --remote-path {result['volume_path']} "
        f"--local-dir modal_outputs/{result['run_name']} --force"
    )
