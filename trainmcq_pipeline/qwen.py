"""Shared Qwen client used for question and distractor generation."""

from __future__ import annotations

import json

from .pipeline_config import get_pipeline_config


tokenizer = None
qwen = None
qwen_runtime_metadata = {}


def _qwen_config():
    return (get_pipeline_config().get("qwen", {}) or {})


def _model_device(model):
    try:
        return model.device
    except Exception:
        return next(model.parameters()).device


def load_qwen():
    global tokenizer, qwen, qwen_runtime_metadata
    if tokenizer is not None and qwen is not None:
        return tokenizer, qwen

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    config = _qwen_config()
    model_id = str(config.get("model_id") or "Qwen/Qwen2.5-3B-Instruct")
    adapter_path = config.get("adapter_path")
    runtime_profile = str(config.get("runtime_profile") or "cuda_4bit").casefold()
    allow_downloads = get_pipeline_config().get("runtime", {}).get("allow_model_downloads", False)

    model_kwargs = {"local_files_only": not bool(allow_downloads)}
    quantization_config = None
    torch_dtype = None
    device_map = "auto"
    if runtime_profile == "cuda_4bit":
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )
        model_kwargs["quantization_config"] = quantization_config
        model_kwargs["device_map"] = device_map
    elif runtime_profile == "cuda_bf16":
        torch_dtype = torch.bfloat16
        model_kwargs.update({"torch_dtype": torch_dtype, "device_map": device_map})
    elif runtime_profile == "cuda_fp16":
        torch_dtype = torch.float16
        model_kwargs.update({"torch_dtype": torch_dtype, "device_map": device_map})
    elif runtime_profile == "cpu":
        model_kwargs.update({"device_map": None})
    else:
        raise ValueError(f"Unsupported Qwen runtime_profile: {runtime_profile}")

    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=not bool(allow_downloads))
    qwen = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    if adapter_path:
        from peft import PeftModel

        qwen = PeftModel.from_pretrained(qwen, adapter_path)
    qwen.eval()
    qwen_runtime_metadata = {
        "model_id": model_id,
        "adapter_path": str(adapter_path or ""),
        "runtime_profile": runtime_profile,
        "device": str(_model_device(qwen)),
    }
    return tokenizer, qwen


def qwen_manifest():
    return dict(qwen_runtime_metadata or {
        "model_id": str(_qwen_config().get("model_id") or "Qwen/Qwen2.5-3B-Instruct"),
        "adapter_path": str(_qwen_config().get("adapter_path") or ""),
        "runtime_profile": str(_qwen_config().get("runtime_profile") or "cuda_4bit"),
        "device": "not_loaded",
    })


def parse_json_object(text):
    """Parse the first complete JSON object without greedy regex matching."""
    text = str(text or "")
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            payload, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
    raise ValueError("Qwen did not return a valid JSON object.")


def validate_json_object(payload, required_keys=None):
    if not isinstance(payload, dict):
        raise ValueError("Qwen output is not a JSON object.")
    missing = [key for key in (required_keys or []) if key not in payload]
    if missing:
        raise ValueError(f"Qwen JSON output missing required keys: {', '.join(missing)}")
    return payload


def _generation_kwargs(profile_name, max_new_tokens=None):
    config = _qwen_config()
    profile = dict(config.get(profile_name, {}) or {})
    kwargs = {
        "max_new_tokens": int(max_new_tokens or config.get("max_new_tokens", 256)),
        "do_sample": bool(profile.get("do_sample", False)),
    }
    if kwargs["do_sample"]:
        kwargs["temperature"] = float(profile.get("temperature", 0.2))
        kwargs["top_p"] = float(profile.get("top_p", 0.9))
    return kwargs


def call_qwen(system_prompt, payload, max_new_tokens=None, required_keys=None, generation_profile="question_generation"):
    tokenizer, qwen = load_qwen()
    import torch

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(_model_device(qwen))
    with torch.inference_mode():
        generated = qwen.generate(**inputs, **_generation_kwargs(generation_profile, max_new_tokens=max_new_tokens))
    response = tokenizer.decode(generated[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return validate_json_object(parse_json_object(response), required_keys=required_keys)


def call_qwen_batch(system_prompt, payloads, max_new_tokens=None, required_keys=None, generation_profile="question_generation"):
    return [
        call_qwen(
            system_prompt,
            payload,
            max_new_tokens=max_new_tokens,
            required_keys=required_keys,
            generation_profile=generation_profile,
        )
        for payload in payloads
    ]
