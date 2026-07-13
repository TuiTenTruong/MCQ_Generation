"""Shared Qwen client used for question and distractor generation."""

import json
import re

QWEN_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
tokenizer = None
qwen = None


def load_qwen():
    global tokenizer, qwen
    if tokenizer is not None and qwen is not None:
        return tokenizer, qwen

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
    )
    tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL_ID)
    qwen = AutoModelForCausalLM.from_pretrained(
        QWEN_MODEL_ID,
        quantization_config=quantization_config,
        device_map="auto",
    )
    return tokenizer, qwen


def parse_json_object(text):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("Qwen không trả về JSON object.")
    return json.loads(match.group(0))


def call_qwen(system_prompt, payload, max_new_tokens=256):
    tokenizer, qwen = load_qwen()
    import torch

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(qwen.device)
    with torch.inference_mode():
        generated = qwen.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    response = tokenizer.decode(generated[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return parse_json_object(response)
