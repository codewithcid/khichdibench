"""Model backends. Every backend turns a batch of chat requests into strings.

* ``hf``      - a local Hugging Face ``transformers`` model (``pip install khichdibench[local]``)
* ``openai``  - any OpenAI-compatible chat endpoint: Ollama, vLLM, LM Studio,
                Hugging Face Inference Providers, OpenRouter, Groq, ...
* ``oracle``  - returns the gold answer; used by the test suite and to sanity-check scoring
"""

from __future__ import annotations

import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .schema import Case

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


@dataclass
class Request:
    case: Case
    messages: list[dict[str, str]]
    max_new_tokens: int


def strip_reasoning(text: str) -> str:
    text = _THINK.sub("", text or "")
    if "<think>" in text:  # unterminated reasoning: nothing usable after it
        text = text.split("<think>")[0]
    return text.strip()


class Backend:
    name = "base"

    def __init__(self, model: str):
        self.model = model

    def generate(self, requests: list[Request]) -> list[str]:  # pragma: no cover
        raise NotImplementedError

    def info(self) -> dict:
        return {"backend": self.name, "model": self.model}


class OracleBackend(Backend):
    name = "oracle"

    def generate(self, requests: list[Request]) -> list[str]:
        out = []
        for r in requests:
            c = r.case
            if c.task == "classification":
                out.append(str(c.answer))
            elif c.task == "translation":
                out.append((c.references or [""])[0])
            else:
                out.append(str(int(c.gold_rating or 0)))
        return out


class CachedBackend(Backend):
    """Re-scores outputs already on disk; fails if a case was never generated."""

    name = "cached"

    def __init__(self, model: str, info: dict | None = None):
        super().__init__(model)
        self._info = info or {}

    def generate(self, requests: list[Request]) -> list[str]:
        missing = ", ".join(r.case.id for r in requests[:3])
        raise RuntimeError(f"no cached output for {len(requests)} case(s), e.g. {missing}; "
                           "run `khichdi run` first")

    def info(self) -> dict:
        return {"backend": "cached", "model": self.model} | self._info


class OpenAIBackend(Backend):
    name = "openai"

    def __init__(self, model: str, base_url: str, api_key_env: str = "OPENAI_API_KEY",
                 concurrency: int = 4, timeout: float = 120.0):
        super().__init__(model)
        import httpx

        self.base_url = base_url.rstrip("/")
        key = os.environ.get(api_key_env, "")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.client = httpx.Client(headers=headers, timeout=timeout)
        self.concurrency = concurrency

    def _one(self, r: Request) -> str:
        body = {
            "model": self.model,
            "messages": r.messages,
            "temperature": 0,
            "max_tokens": r.max_new_tokens,
        }
        delay = 2.0
        for attempt in range(6):
            resp = self.client.post(f"{self.base_url}/chat/completions", json=body)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < 5:
                time.sleep(delay)
                delay *= 2
                continue
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"].get("content") or ""
            return strip_reasoning(content)
        return ""

    def generate(self, requests: list[Request]) -> list[str]:
        with ThreadPoolExecutor(self.concurrency) as pool:
            return list(pool.map(self._one, requests))

    def info(self) -> dict:
        return super().info() | {"base_url": self.base_url}


class HFBackend(Backend):
    name = "hf"

    def __init__(self, model: str, batch_size: int = 16, dtype: str = "auto",
                 revision: str | None = None):
        super().__init__(model)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        torch_dtype = (
            (torch.float16 if self.device == "cuda" else torch.float32)
            if dtype == "auto" else getattr(torch, dtype)
        )
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.lm = AutoModelForCausalLM.from_pretrained(
            model, revision=revision, dtype=torch_dtype
        ).to(self.device).eval()
        self.batch_size = batch_size
        self.revision = revision or getattr(self.lm.config, "_commit_hash", None)

    def _render(self, messages: list[dict[str, str]]) -> str:
        try:
            return self.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return self.tok.apply_chat_template(messages, tokenize=False,
                                                add_generation_prompt=True)

    def generate(self, requests: list[Request]) -> list[str]:
        outs: list[str] = []
        for i in range(0, len(requests), self.batch_size):
            chunk = requests[i:i + self.batch_size]
            prompts = [self._render(r.messages) for r in chunk]
            enc = self.tok(prompts, return_tensors="pt", padding=True,
                           add_special_tokens=False).to(self.device)
            with self.torch.inference_mode():
                gen = self.lm.generate(
                    **enc,
                    max_new_tokens=max(r.max_new_tokens for r in chunk),
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=self.tok.pad_token_id,
                )
            new = gen[:, enc["input_ids"].shape[1]:]
            outs.extend(strip_reasoning(t) for t in
                        self.tok.batch_decode(new, skip_special_tokens=True))
        return outs

    def info(self) -> dict:
        return super().info() | {"revision": self.revision, "device": self.device}


def make_backend(kind: str, model: str, **kw) -> Backend:
    if kind == "oracle":
        return OracleBackend(model or "oracle")
    if kind == "openai":
        if not kw.get("base_url"):
            raise ValueError("--base-url is required for the openai backend")
        return OpenAIBackend(model, kw["base_url"], kw.get("api_key_env") or "OPENAI_API_KEY",
                             kw.get("concurrency") or 4)
    if kind == "hf":
        return HFBackend(model, kw.get("batch_size") or 16, revision=kw.get("revision"))
    raise ValueError(f"unknown backend {kind!r}")
