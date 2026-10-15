"""
Step 0/2 smoke test: does your local model run, how fast is it, and does
Ollama accept OUR schemas as structured-output constraints?

Run from the project root (venv active, Ollama running):

    python scripts/smoke_llm.py

The prompts below are throwaway test prompts, NOT the real stage prompts.
Only check the numbers and that parsing succeeds; the quality of the
candidates printed in test 2 is not meaningful yet.
"""

import os
import sys
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pydantic import BaseModel

from app.llm.base import LLMError
from app.llm.ollama_client import OllamaClient
from app.schemas import AnalysisProposal


class Ping(BaseModel):
    answer: str


def report(label: str, client: OllamaClient, seconds: float) -> None:
    s = client.last_stats
    print(f"  wall time        : {seconds:.1f}s")
    print(f"  prompt tokens    : {s.get('prompt_tokens')}")
    print(f"  output tokens    : {s.get('output_tokens')}")
    print(f"  tokens/second    : {s.get('tokens_per_second')}")
    print(f"  possible truncation: {s.get('possible_truncation')}")


def main() -> None:
    client = OllamaClient.from_env()
    print(f"Model: {client.model}   num_ctx: {client.num_ctx}")

    print("\n[1] Tiny structured call (first call also loads the model, so it is slow)")
    try:
        t = time.time()
        ping = client.generate_structured(
            system="You answer with JSON only.",
            user='Reply with the JSON {"answer": "ok"}.',
            schema=Ping,
        )
        print(f"  parsed: {ping}")
        report("ping", client, time.time() - t)
    except LLMError as error:
        print(f"  FAILED: {error}")
        print("  Is Ollama running, and have you run `ollama pull " + client.model + "`?")
        return

    print("\n[2] Does Ollama accept the AnalysisProposal schema? (throwaway prompt)")
    try:
        t = time.time()
        result = client.generate_structured(
            system=(
                "You list behavioural decisions that a software requirement leaves open. "
                "Reply with JSON matching the schema. Use an empty candidates list if none."
            ),
            user="Requirement: Users can archive their playlists.",
            schema=AnalysisProposal,
        )
        print(f"  parsed OK: {len(result.candidates)} candidate(s)")
        for c in result.candidates:
            print(f"   - {c.key} [{c.category}/{c.decision_type}] outcomes={len(c.outcomes)}")
        report("analysis", client, time.time() - t)
    except LLMError as error:
        print(f"  FAILED: {error}")


if __name__ == "__main__":
    main()