"""Tests for app/llm/ -- no real model or server needed."""

from types import SimpleNamespace

import httpx
import ollama
import pytest
from pydantic import BaseModel

from app.llm import (
    FakeLLM,
    LLMOutputError,
    LLMTransportError,
    parse_json_response,
    strip_code_fences,
)
from app.llm.ollama_client import OllamaClient
from app.schemas import AnalysisProposal


class Ping(BaseModel):
    answer: str


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def test_strip_code_fences():
    assert strip_code_fences('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_code_fences('{"a": 1}') == '{"a": 1}'


def test_parse_plain_fenced_and_chatty_json():
    assert parse_json_response('{"answer": "ok"}', Ping).answer == "ok"
    assert parse_json_response('```json\n{"answer": "ok"}\n```', Ping).answer == "ok"
    assert parse_json_response('Sure! {"answer": "ok"} Hope that helps.', Ping).answer == "ok"


@pytest.mark.parametrize("raw", ["", "   ", "not json at all", "{broken", "[1, 2]", '"text"'])
def test_parse_rejects_bad_text(raw):
    with pytest.raises(ValueError):
        parse_json_response(raw, Ping)


def test_parse_rejects_schema_mismatch():
    with pytest.raises(ValueError):
        parse_json_response('{"wrong": 1}', Ping)


# ---------------------------------------------------------------------------
# Retry behaviour (through FakeLLM, which uses the real base-class path)
# ---------------------------------------------------------------------------


def test_valid_first_reply_makes_one_call():
    llm = FakeLLM(['{"answer": "ok"}'])
    out = llm.generate_structured(system="S", user="U", schema=Ping)
    assert out.answer == "ok" and len(llm.calls) == 1


def test_one_retry_with_error_note_then_success():
    llm = FakeLLM(["garbage", '{"answer": "fixed"}'])
    out = llm.generate_structured(system="S", user="Original task", schema=Ping)
    assert out.answer == "fixed"
    assert len(llm.calls) == 2
    retry_prompt = llm.calls[1].user
    assert "Original task" in retry_prompt and "rejected" in retry_prompt
    assert llm.calls[0].user == "Original task"  # first call is untouched


def test_gives_up_after_max_attempts():
    llm = FakeLLM(["nope", "still nope"])
    with pytest.raises(LLMOutputError) as info:
        llm.generate_structured(system="S", user="U", schema=Ping)
    assert info.value.attempts == 2 and info.value.raw_output == "still nope"
    assert len(llm.calls) == 2


def test_max_attempts_one_means_no_retry():
    llm = FakeLLM(["nope"], max_attempts=1)
    with pytest.raises(LLMOutputError):
        llm.generate_structured(system="S", user="U", schema=Ping)
    assert len(llm.calls) == 1


def test_max_attempts_must_be_positive():
    with pytest.raises(ValueError):
        FakeLLM(max_attempts=0)


# ---------------------------------------------------------------------------
# FakeLLM itself
# ---------------------------------------------------------------------------


def test_fake_accepts_dict_model_and_callable():
    llm = FakeLLM([
        {"answer": "from dict"},
        Ping(answer="from model"),
        lambda system, user, schema: {"answer": f"{schema.__name__}:{user}"},
    ])
    assert llm.generate_structured(system="s", user="u", schema=Ping).answer == "from dict"
    assert llm.generate_structured(system="s", user="u", schema=Ping).answer == "from model"
    assert llm.generate_structured(system="s", user="u", schema=Ping).answer == "Ping:u"


def test_unexpected_extra_call_fails_loudly():
    llm = FakeLLM([{"answer": "only one"}])
    llm.generate_structured(system="s", user="u", schema=Ping)
    with pytest.raises(AssertionError, match="unexpected LLM call"):
        llm.generate_structured(system="s", user="u", schema=Ping)


def test_default_response_used_when_queue_empty():
    llm = FakeLLM(default={"answer": "always"})
    assert llm.generate_structured(system="s", user="u", schema=Ping).answer == "always"
    assert llm.generate_structured(system="s", user="u", schema=Ping).answer == "always"


def test_fake_records_prompts_for_leak_checks():
    llm = FakeLLM(default={"answer": "x"})
    llm.generate_structured(system="SYS", user="lock accounts after failed logins", schema=Ping)
    llm.generate_structured(system="SYS", user="reset a password", schema=Ping)
    second_only = llm.calls[1].system + llm.calls[1].user
    assert "failed logins" not in second_only  # nothing carried over between calls
    assert "failed logins" in llm.all_prompt_text()


def test_fake_can_return_analysis_proposal():
    llm = FakeLLM([
    AnalysisProposal(choice_candidates=[], value_candidates=[])
])
    out = llm.generate_structured(system="s", user="u", schema=AnalysisProposal)
    assert out.candidates == []


# ---------------------------------------------------------------------------
# OllamaClient wiring (stub server)
# ---------------------------------------------------------------------------


class StubOllama:
    def __init__(self, content='{"answer": "ok"}', *, error=None, **response_fields):
        self.content = content
        self.error = error
        self.calls = []
        self.fields = dict(eval_count=50, eval_duration=5_000_000_000,
                           prompt_eval_count=300, total_duration=7_000_000_000)
        self.fields.update(response_fields)

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(message=SimpleNamespace(content=self.content), **self.fields)


def test_ollama_request_shape():
    stub = StubOllama()
    client = OllamaClient("gemma3:4b", temperature=0.0, num_ctx=2048, client=stub)
    out = client.generate_structured(system="SYSTEM TEXT", user="USER TEXT", schema=Ping)
    assert out.answer == "ok"

    call = stub.calls[0]
    assert call["model"] == "gemma3:4b"
    assert call["messages"] == [
        {"role": "system", "content": "SYSTEM TEXT"},
        {"role": "user", "content": "USER TEXT"},
    ]  # exactly two messages: no history
    assert call["format"] == Ping.model_json_schema()
    assert call["options"] == {"temperature": 0.0, "num_ctx": 2048, "seed": 0}


def test_ollama_each_call_is_independent():
    stub = StubOllama()
    client = OllamaClient(client=stub)
    client.generate_structured(system="s", user="first requirement", schema=Ping)
    client.generate_structured(system="s", user="second requirement", schema=Ping)
    assert "first requirement" not in str(stub.calls[1]["messages"])


def test_ollama_stats():
    client = OllamaClient(client=StubOllama(), num_ctx=4096)
    client.generate_structured(system="s", user="u", schema=Ping)
    assert client.last_stats["tokens_per_second"] == 10.0
    assert client.last_stats["output_tokens"] == 50
    assert client.last_stats["total_seconds"] == 7.0
    assert client.last_stats["possible_truncation"] is False


def test_ollama_flags_possible_truncation():
    client = OllamaClient(client=StubOllama(prompt_eval_count=4090), num_ctx=4096)
    client.generate_structured(system="s", user="u", schema=Ping)
    assert client.last_stats["possible_truncation"] is True


@pytest.mark.parametrize(
    "error",
    [
        ConnectionError("Failed to connect to Ollama"),
        ollama.ResponseError("model 'x' not found", 404),
        httpx.ReadTimeout("timed out"),
    ],
)
def test_ollama_transport_errors_are_wrapped(error):
    client = OllamaClient(client=StubOllama(error=error))
    with pytest.raises(LLMTransportError):
        client.generate_structured(system="s", user="u", schema=Ping)


def test_ollama_empty_content_triggers_the_retry_path():
    stub = StubOllama(content="")
    client = OllamaClient(client=stub, max_attempts=2)
    with pytest.raises(LLMOutputError):
        client.generate_structured(system="s", user="u", schema=Ping)
    assert len(stub.calls) == 2


def test_ollama_accepts_the_analysis_schema_shape():
    # The schema we will send for the analysis stage must be plain JSON-schema data.
    stub = StubOllama(content='{"choice_candidates": [], "value_candidates": []}')
    client = OllamaClient(client=stub)
    out = client.generate_structured(system="s", user="u", schema=AnalysisProposal)
    assert out.candidates == []
    sent = stub.calls[0]["format"]
    assert sent["type"] == "object" and "choice_candidates" in sent["properties"]


def test_from_env_reads_model_name(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:3b")
    monkeypatch.setenv("OLLAMA_NUM_CTX", "2048")
    client = OllamaClient.from_env()
    assert client.model == "qwen2.5:3b" and client.num_ctx == 2048


def test_last_raw_keeps_the_most_recent_reply_for_diagnosis():
    llm = FakeLLM(["garbage", '{"answer": "fixed"}'])
    llm.generate_structured(system="s", user="u", schema=Ping)
    assert llm.last_raw == '{"answer": "fixed"}'
    failing = FakeLLM(["nope", "still nope"])
    with pytest.raises(LLMOutputError):
        failing.generate_structured(system="s", user="u", schema=Ping)
    assert failing.last_raw == "still nope"
