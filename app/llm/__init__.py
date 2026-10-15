"""LLM layer. Import OllamaClient explicitly from app.llm.ollama_client so that
tests using only FakeLLM never need the ollama package."""

from app.llm.base import (
    BaseLLMClient,
    LLMError,
    LLMOutputError,
    LLMTransportError,
    parse_json_response,
    strip_code_fences,
)
from app.llm.fake import FakeLLM, LLMCall

__all__ = [
    "BaseLLMClient",
    "FakeLLM",
    "LLMCall",
    "LLMError",
    "LLMOutputError",
    "LLMTransportError",
    "parse_json_response",
    "strip_code_fences",
]