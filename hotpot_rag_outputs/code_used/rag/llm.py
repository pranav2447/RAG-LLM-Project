"""Open-source LLM backends.

* HFChatLLM          - runs a chat model locally with Hugging Face transformers.
* OpenAICompatLLM    - talks to any OpenAI-compatible server hosting an open model
                       (vLLM, Ollama, llama.cpp server, TGI, LM Studio). Much faster for
                       large runs; recommended with vLLM on a GPU.
"""
from __future__ import annotations

import re


class LLM:
    def generate(self, messages: list[dict], max_new_tokens: int = 64) -> str:
        raise NotImplementedError


class HFChatLLM(LLM):
    def __init__(self, model_name: str, device_map: str = "auto"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=(torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 else torch.float16 if torch.cuda.is_available() else torch.float32), device_map=device_map)
        self.model.eval()

    def generate(self, messages, max_new_tokens=64):
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tok(text, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


class OpenAICompatLLM(LLM):
    def __init__(self, model_name: str, base_url: str, api_key: str = "EMPTY", timeout: int = 180):
        import requests
        self.requests = requests
        self.model_name, self.url = model_name, base_url.rstrip("/") + "/chat/completions"
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self.timeout = timeout

    def generate(self, messages, max_new_tokens=64):
        r = self.requests.post(self.url, headers=self.headers, timeout=self.timeout, json={
            "model": self.model_name, "messages": messages,
            "max_tokens": max_new_tokens, "temperature": 0.0})
        r.raise_for_status()
        return (r.json()["choices"][0]["message"]["content"] or "").strip()


def strip_thinking(s: str) -> str:
    """Remove <think>...</think> blocks emitted by reasoning models (Qwen3, DeepSeek-R1 distills)."""
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S)
    return s.split("</think>")[-1].strip()


def build_llm(backend: str, model_name: str, base_url: str = "", api_key: str = "EMPTY") -> LLM:
    if backend == "hf":
        return HFChatLLM(model_name)
    if backend == "openai":
        return OpenAICompatLLM(model_name, base_url, api_key)
    raise ValueError(f"unknown llm backend {backend}")
