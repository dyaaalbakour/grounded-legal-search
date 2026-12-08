"""OpenRouter chat completions with an on-disk response cache.

Every response is cached under data/cache/llm/, keyed by model, messages and request parameters,
so reruns are free and repeatable. The cache stores the original token counts, cost and latency,
so a cached rerun still reports what the call really cost. Tool definitions, when given, are part of
the key, and the model's tool calls are cached with the response.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from functools import cached_property
from pathlib import Path

from dotenv import load_dotenv

from gls.config import LLMConfig


@dataclass
class LLMResponse:
    content: str
    model: str
    provider: str | None
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    cost_usd: float
    latency_s: float
    cached: bool = False
    tool_calls: list[dict] = field(default_factory=list)  # {"id", "name", "arguments" (a JSON string)}


def cache_key(model: str, messages: list[dict], params: dict) -> str:
    payload = json.dumps({"model": model, "messages": messages, "params": params}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


class LLM:
    def __init__(self, cfg: LLMConfig, cache_dir: Path):
        self.cfg = cfg
        self.cache_dir = cache_dir / "llm"

    @cached_property
    def client(self):
        from openai import OpenAI

        load_dotenv()
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is not set: add it to .env")
        return OpenAI(base_url=self.cfg.base_url, api_key=key, max_retries=3, timeout=180)

    def params(
        self,
        model: str,
        response_format: dict | None,
        reasoning_effort: str | None,
        max_tokens: int | None = None,
        tools: list[dict] | None = None,
    ) -> dict:
        params = {
            "temperature": self.cfg.temperature,
            "seed": self.cfg.seed,
            "max_tokens": max_tokens or self.cfg.max_tokens,
            "reasoning": {"effort": reasoning_effort or self.cfg.reasoning_effort},
            "provider": self.cfg.provider_for(model),
        }
        if response_format:
            params["response_format"] = response_format
        if tools:
            params["tools"] = tools
        return params

    def cache_path(
        self,
        model: str,
        messages: list[dict],
        response_format: dict | None = None,
        reasoning_effort: str | None = None,
        max_tokens: int | None = None,
        run: int = 1,
        tools: list[dict] | None = None,
    ) -> Path:
        """`run` above 1 gives a repeat of the same request its own cache entry (it is never sent)."""
        params = self.params(model, response_format, reasoning_effort, max_tokens, tools)
        if run > 1:
            params = params | {"run": run}
        return self.cache_dir / f"{cache_key(self.cfg.resolve(model), messages, params)}.json"

    def chat(
        self,
        model: str,
        messages: list[dict],
        response_format: dict | None = None,
        reasoning_effort: str | None = None,
        max_tokens: int | None = None,
        run: int = 1,
        tools: list[dict] | None = None,
    ) -> LLMResponse:
        path = self.cache_path(model, messages, response_format, reasoning_effort, max_tokens, run, tools)
        if path.exists():
            return LLMResponse(**{**json.loads(path.read_text()), "cached": True})
        params = self.params(model, response_format, reasoning_effort, max_tokens, tools)
        response = self._call(self.cfg.resolve(model), messages, params)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")  # threads may write the same key
        tmp.write_text(json.dumps(asdict(response), indent=1))
        tmp.replace(path)
        return response

    def _call(self, model: str, messages: list[dict], params: dict) -> LLMResponse:
        body = {k: params[k] for k in ("reasoning", "provider")}
        kwargs = {k: v for k, v in params.items() if k not in body}
        start = time.perf_counter()
        resp = self.client.chat.completions.create(model=model, messages=messages, extra_body=body, **kwargs)
        latency = time.perf_counter() - start
        usage = resp.usage
        details = usage.completion_tokens_details if usage else None
        message = resp.choices[0].message
        return LLMResponse(
            content=message.content or "",
            model=resp.model,
            provider=(resp.model_extra or {}).get("provider"),
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            reasoning_tokens=(details.reasoning_tokens or 0) if details else 0,
            cost_usd=float((usage.model_extra or {}).get("cost") or 0.0) if usage else 0.0,
            latency_s=latency,
            tool_calls=[
                {"id": t.id, "name": t.function.name, "arguments": t.function.arguments}
                for t in message.tool_calls or []
                if t.type == "function"
            ],
        )
