"""
app/llm/ollama_client.py -- local models through Ollama.

Uses the `ollama` package directly (it is already installed as a dependency
of langchain-ollama). The schema is sent as `format=`, so Ollama constrains
decoding to valid JSON of that shape -- far more reliable for a 4B model than
asking for JSON in the prompt.

Needs: the Ollama app/server running, and the model pulled
(e.g. `ollama pull gemma3:4b`).
"""

from __future__ import annotations

import os
from typing import Any

import httpx
import ollama
from dotenv import load_dotenv
from pydantic import BaseModel

from app.llm.base import DEFAULT_MAX_ATTEMPTS, BaseLLMClient, LLMTransportError

DEFAULT_MODEL = "gemma3:4b"
DEFAULT_NUM_CTX = 4096  # context window; keep prompts well under this
DEFAULT_TIMEOUT_S = 300.0  # CPU-only generation is slow; never wait forever


class OllamaClient(BaseLLMClient):
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        host: str | None = None,
        temperature: float = 0.0,
        num_ctx: int = DEFAULT_NUM_CTX,
        keep_alive: str = "10m",
        timeout: float = DEFAULT_TIMEOUT_S,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        client: Any = None,
    ) -> None:
        """`client` lets tests inject a stub instead of a real server."""
        super().__init__(max_attempts=max_attempts)
        self.model = model
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive
        self._client = client if client is not None else ollama.Client(host=host, timeout=timeout)
        self.last_stats: dict[str, Any] = {}

    @classmethod
    def from_env(cls, **overrides: Any) -> "OllamaClient":
        """Read OLLAMA_MODEL (and OLLAMA_NUM_CTX) from the environment/.env.
        OLLAMA_HOST is read by the ollama package itself."""
        load_dotenv()
        settings: dict[str, Any] = {"model": os.getenv("OLLAMA_MODEL", DEFAULT_MODEL)}
        if os.getenv("OLLAMA_NUM_CTX"):
            settings["num_ctx"] = int(os.environ["OLLAMA_NUM_CTX"])
        settings.update(overrides)
        return cls(**settings)

    def _complete(self, *, system: str, user: str, schema: type[BaseModel]) -> str:
        # Exactly two messages, every time: no history can leak between calls.
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        try:
            response = self._client.chat(
                model=self.model,
                messages=messages,
                format=schema.model_json_schema(),
                options={"temperature": self.temperature, "num_ctx": self.num_ctx, "seed": 0},
                keep_alive=self.keep_alive,
            )
        except (ConnectionError, ollama.ResponseError, ollama.RequestError, httpx.HTTPError) as error:
            raise LLMTransportError(f"Ollama call failed ({type(error).__name__}): {error}") from error

        self.last_stats = self._stats(response)
        return response.message.content or ""

    def _stats(self, response: Any) -> dict[str, Any]:
        eval_count = getattr(response, "eval_count", None)
        eval_ns = getattr(response, "eval_duration", None)
        prompt_tokens = getattr(response, "prompt_eval_count", None)
        tokens_per_second = (
            round(eval_count / (eval_ns / 1e9), 2) if eval_count and eval_ns else None
        )
        return {
            "prompt_tokens": prompt_tokens,
            "output_tokens": eval_count,
            "tokens_per_second": tokens_per_second,
            "total_seconds": round(getattr(response, "total_duration", 0) / 1e9, 2)
            if getattr(response, "total_duration", None)
            else None,
            # If the prompt filled the window, Ollama silently drops the start of it.
            "possible_truncation": bool(prompt_tokens and prompt_tokens >= self.num_ctx - 16),
        }
