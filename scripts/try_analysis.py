"""
Run the REAL model through the analysis stage (Step 3) and show what happens.

From the project root, venv active, Ollama running:

    python scripts/try_analysis.py                      # the six core requirements (~1 min each)
    python scripts/try_analysis.py --heldout            # 4 requirements the prompt was NOT tuned on
    python scripts/try_analysis.py "Users can rename their playlists."
    python scripts/try_analysis.py --file evaluation/test_requirements.json   # all 20 (slow)

For each requirement it prints the candidates Python ACCEPTED, the ones it
REJECTED (with reasons), any repeats of known decisions, and the timing.
Everything -- including the model's RAW reply -- is also written to
evaluation/analysis_run_latest.json, so runs can be compared after a prompt
change and a rejection can be diagnosed.

Paste the printed output back into the chat, and upload the JSON file too.
"""

import argparse
import hashlib
import inspect
import json
import os
import re
import sys
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.llm.base import LLMError, LLMOutputError
from app.llm.ollama_client import OllamaClient
from app.prompts import analyse as analyse_prompt
from app.prompts.analyse import SYSTEM_PROMPT
from app.schemas import create_session
from app.stages.analyse import run_analysis

CORE_REQUIREMENTS = [
    "Users can delete their posts.",
    "Users can permanently delete their posts.",
    "Users can cancel orders before shipping.",
    "Users can edit comments within 10 minutes.",
    "The system should lock an account after failed login attempts.",
    "Users can reset their password.",
]


# Requirements the prompt was never tuned on. Use them to check that an
# improvement on the core six is real and not memorisation.
HELDOUT_REQUIREMENTS = [
    "Members can archive their playlists.",
    "Members can borrow up to 3 books at a time.",
    "Customers can change their delivery address before the parcel is dispatched.",
    "The app should remove inactive users automatically.",
]


class CountingOllamaClient(OllamaClient):
    """Track physical chat requests, including structured-output retries."""

    def __init__(self, *args, **kwargs):
        self.model_calls = 0
        super().__init__(*args, **kwargs)

    def _complete(self, **kwargs):
        self.model_calls += 1
        return super()._complete(**kwargs)


def benchmark_metadata(client: CountingOllamaClient) -> dict:
    doc = inspect.getdoc(analyse_prompt) or ""
    version = re.search(r"version\s+(\d+)", doc, re.IGNORECASE)
    return {
        "model": client.model,
        "prompt_version": int(version.group(1)) if version else None,
        "prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "configuration": {
            "model": client.model,
            "temperature": client.temperature,
            "num_ctx": client.num_ctx,
            "keep_alive": client.keep_alive,
            "max_attempts": client.max_attempts,
            "seed": 0,
        },
    }


def describe_decision(decision) -> list[str]:
    lines = [
        f"    + {decision.key}  [{decision.category.value} / {decision.decision_type.value}]",
        f"        anchor : \"{decision.anchor}\"",
        f"        summary: {decision.summary}",
    ]
    if decision.outcomes:
        for outcome in decision.outcomes:
            lines.append(f"        {outcome.id}: {outcome.label}  ->  {outcome.effect_in_scenario}")
    else:
        unit = f" ({decision.parameter_unit})" if decision.parameter_unit else ""
        lines.append(f"        value  : {decision.parameter_name}{unit}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("requirements", nargs="*", help="requirement text(s) to analyse")
    parser.add_argument("--file", help="JSON list of objects with a 'requirement' field")
    parser.add_argument("--heldout", action="store_true", help="run the held-out requirements")
    parser.add_argument("--raw", action="store_true", help="also print the model's raw reply")
    parser.add_argument("--out", default="evaluation/analysis_run_latest.json")
    args = parser.parse_args()

    if args.file:
        with open(args.file, encoding="utf-8") as handle:
            requirements = [item["requirement"] for item in json.load(handle)]
    elif args.heldout:
        requirements = HELDOUT_REQUIREMENTS
    else:
        requirements = args.requirements or CORE_REQUIREMENTS

    client = CountingOllamaClient.from_env()
    print(f"Model: {client.model}   num_ctx: {client.num_ctx}   requirements: {len(requirements)}")

    runs = []
    for text in requirements:
        print("\n" + "=" * 72)
        print(f"Requirement: {text}")
        session = create_session(text)  # fresh, isolated session every time
        started = time.time()
        calls_before = client.model_calls
        try:
            session, report = run_analysis(client, session)
        except LLMOutputError as error:
            print(f"  FAILED (model output never matched the schema): {error}")
            print(f"  last raw output: {error.raw_output[:300]!r}")
            runs.append({
                "requirement": text,
                "context": session.requirement.context,
                "user_answers": [turn.raw_answer for turn in session.turns],
                "seconds": round(time.time() - started, 1),
                "llm_calls": client.model_calls - calls_before,
                "error": str(error),
                "raw_reply": error.raw_output,
            })
            continue
        except LLMError as error:
            print(f"  FAILED: {error}")
            print("  Is Ollama running, and is the model pulled?")
            return
        elapsed = time.time() - started

        stats = client.last_stats
        print(f"  time {elapsed:.0f}s | output tokens {stats.get('output_tokens')} | "
              f"{stats.get('tokens_per_second')} tok/s | proposed {report.proposed}")
        if stats.get("possible_truncation"):
            print("  WARNING: the prompt may have filled the context window")

        print(f"  accepted: {len(report.accepted)}")
        for key in report.accepted:
            for line in describe_decision(session.decisions[key]):
                print(line)
        print(f"  rejected: {len(report.rejected)}")
        for rejected in report.rejected:
            print(f"    - {rejected.raw_key or '(no key)'}")
            for reason in rejected.reasons:
                print(f"        because: {reason}")
        if report.rediscovered:
            print(f"  repeats of known decisions: {', '.join(report.rediscovered)}")
        if args.raw:
            print(f"  raw reply: {client.last_raw}")

        runs.append({
            "requirement": text,
            "context": session.requirement.context,
            "user_answers": [turn.raw_answer for turn in session.turns],
            "seconds": round(elapsed, 1),
            "llm_calls": client.model_calls - calls_before,
            "output_tokens": stats.get("output_tokens"),
            "prompt_tokens": stats.get("prompt_tokens"),
            "ollama_total_seconds": stats.get("total_seconds"),
            "proposed": report.proposed,
            "raw_reply": client.last_raw,
            "accepted": [session.decisions[k].model_dump(mode="json") for k in report.accepted],
            "rejected": [r.model_dump(mode="json") for r in report.rejected],
        })

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump({**benchmark_metadata(client), "runs": runs}, handle, indent=2, ensure_ascii=False)
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
