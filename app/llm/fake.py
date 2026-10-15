"""
app/llm/fake.py -- a scripted stand-in for a real model, for tests.

It goes through the same parsing/retry path as a real client, so tests
exercise real behaviour. It also RECORDS every prompt it receives, which is
how we test state isolation deterministically: run requirement A, then B,
and assert nothing from A appears in any prompt sent for B.

Script entries may be: a JSON string, a dict/list, a pydantic model, or a
callable (system, user, schema) -> any of those. Entries are consumed in
order; once they run out, `default` is used if given, else the test fails
loudly (an unexpected extra LLM call is usually a bug).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from app.llm.base import DEFAULT_MAX_ATTEMPTS, BaseLLMClient


@dataclass(frozen=True)
class LLMCall:
    system: str
    user: str
    schema_name: str
    raw_response: str


class FakeLLM(BaseLLMClient):
    def __init__(
        self,
        responses: list[Any] | tuple[Any, ...] = (),
        *,
        default: Any = None,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    ) -> None:
        super().__init__(max_attempts=max_attempts)
        self._queue: list[Any] = list(responses)
        self._default = default
        self.calls: list[LLMCall] = []

    def queue(self, *responses: Any) -> None:
        self._queue.extend(responses)

    def all_prompt_text(self) -> str:
        """Every system and user message sent so far, joined (for leak checks)."""
        return "\n".join(f"{c.system}\n{c.user}" for c in self.calls)

    def _complete(self, *, system: str, user: str, schema: type[BaseModel]) -> str:
        if self._queue:
            entry = self._queue.pop(0)
        elif self._default is not None:
            entry = self._default
        else:
            raise AssertionError(
                f"FakeLLM has no scripted response for call #{len(self.calls) + 1} "
                f"(schema {schema.__name__}); the code made an unexpected LLM call."
            )

        if callable(entry) and not isinstance(entry, BaseModel):
            entry = entry(system, user, schema)

        raw = self._to_text(entry)
        self.calls.append(LLMCall(system, user, schema.__name__, raw))
        return raw

    @staticmethod
    def _to_text(entry: Any) -> str:
        if isinstance(entry, str):
            return entry
        if isinstance(entry, BaseModel):
            return entry.model_dump_json()
        return json.dumps(entry)