"""
app/llm/base.py -- the one interface every stage uses to talk to an LLM.

    client.generate_structured(system=..., user=..., schema=SomePydanticModel)
        -> a validated instance of SomePydanticModel

Design rules
------------
* STATELESS BY CONTRACT. Every call receives everything the model may see
  (one system message, one user message). There is no conversation history,
  so nothing can leak from one requirement to the next through this layer.
* Swapping the provider (Ollama, a hosted API, a fake for tests) means
  writing one small subclass that implements `_complete`. No stage changes.
* The output is untrusted text until it parses AND validates against the
  schema. If it does not, the client retries ONCE with a short error note,
  then raises LLMOutputError. Stages decide what a failure means.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

DEFAULT_MAX_ATTEMPTS = 2
_ERROR_NOTE_LIMIT = 300


class LLMError(Exception):
    """Base class for LLM-layer failures."""


class LLMTransportError(LLMError):
    """The model could not be reached or the server refused the request
    (Ollama not running, model not pulled, timeout, ...)."""


class LLMOutputError(LLMError):
    """The model replied, but never with output matching the schema."""

    def __init__(self, message: str, *, raw_output: str = "", attempts: int = 0) -> None:
        super().__init__(message)
        self.raw_output = raw_output
        self.attempts = attempts


def strip_code_fences(text: str) -> str:
    """Remove a surrounding ```json ... ``` fence if the model added one."""
    text = text.strip()
    if not text.startswith("```"):
        return text
    lines = text.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def parse_json_response(raw: str, schema: type[T]) -> T:
    """Parse raw model text into `schema`.

    Raises ValueError (pydantic's ValidationError is a ValueError) when the
    text is empty, is not JSON, or does not match the schema."""
    if not raw or not raw.strip():
        raise ValueError("the model returned an empty response")

    text = strip_code_fences(raw)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Tolerate chatter around the JSON: take the outermost {...}.
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("the model response was not valid JSON") from None
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            raise ValueError("the model response was not valid JSON") from None

    if not isinstance(data, dict):
        raise ValueError("the model response must be a JSON object")
    return schema.model_validate(data)


class BaseLLMClient(ABC):
    """Template: subclasses implement `_complete`; parsing and retry live here."""

    def __init__(self, *, max_attempts: int = DEFAULT_MAX_ATTEMPTS) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.max_attempts = max_attempts
        self.last_raw: str = ""  # raw text of the most recent model reply (for diagnosis)

    @abstractmethod
    def _complete(self, *, system: str, user: str, schema: type[BaseModel]) -> str:
        """Send one system + one user message; return the model's raw text.
        Raise LLMTransportError if the model cannot be reached."""

    def generate_structured(self, *, system: str, user: str, schema: type[T]) -> T:
        raw = ""
        prompt = user
        last_error = "unknown error"

        for attempt in range(1, self.max_attempts + 1):
            raw = self._complete(system=system, user=prompt, schema=schema)
            self.last_raw = raw
            try:
                return parse_json_response(raw, schema)
            except ValueError as error:
                last_error = " ".join(str(error).split())[:_ERROR_NOTE_LIMIT]
                prompt = (
                    f"{user}\n\n"
                    f"[Your previous reply was rejected: {last_error} "
                    f"Reply again with ONLY one valid JSON object that matches the schema.]"
                )

        raise LLMOutputError(
            f"no valid output after {self.max_attempts} attempt(s): {last_error}",
            raw_output=raw,
            attempts=self.max_attempts,
        )