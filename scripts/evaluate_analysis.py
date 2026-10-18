"""Deterministically score saved analysis benchmark runs.

Usage from the project root:
    python scripts/evaluate_analysis.py evaluation/analysis_run_latest.json

Scores are an explicit regression rubric, not an LLM quality judgment. Missing
latency/call metadata in older benchmark files is reported as unavailable.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))

from app.validators import find_ungrounded_numbers, locate_quote

PERMANENT_DELETE = "Users can permanently delete their posts."
AMBIGUOUS_DELETE = "Users can delete their posts."
LOCKOUT = "The system should lock an account after failed login attempts."
CANCEL_BOUNDARY = "Users can cancel orders before shipping."
EDIT_BOUNDARY = "Users can edit comments within 10 minutes."
EXPECTED_BEHAVIORS = frozenset({"clarification_expected", "abstention_expected"})


def _candidate_text(candidate: dict[str, Any]) -> str:
    parts = [
        candidate.get(name, "")
        for name in ("anchor", "key", "category", "summary", "divergence_scenario",
                     "parameter_name", "parameter_unit")
    ]
    for outcome in candidate.get("outcomes", []):
        parts.extend((outcome.get("label", ""), outcome.get("effect_in_scenario", "")))
    return " ".join(str(part) for part in parts).replace("_", " ").casefold()


def _proposals(run: dict[str, Any]) -> tuple[list[tuple[str, dict[str, Any]]], bool]:
    try:
        raw = json.loads(run.get("raw_reply") or "")
    except (json.JSONDecodeError, TypeError):
        return [], False
    if not isinstance(raw, dict):
        return [], False
    candidates = []
    for field, kind in (("choice_candidates", "choice"), ("value_candidates", "value")):
        values = raw.get(field)
        if not isinstance(values, list):
            return [], False
        candidates.extend((kind, item) for item in values if isinstance(item, dict))
    return candidates, True


def _relevance(requirement: str, candidates: list[tuple[str, dict[str, Any]]]) -> bool | None:
    texts = [_candidate_text(candidate) for _, candidate in candidates]
    if requirement == PERMANENT_DELETE:
        unsupported = re.compile(r"\b(?:confirm\w*|batch|bulk|trigger\w*|who may|who can)\b")
        asks_permanence = re.compile(r"\b(?:whether|if|is|should)\b.{0,35}\bpermanent\b")
        return not any(unsupported.search(text) or asks_permanence.search(text) for text in texts)
    if requirement == AMBIGUOUS_DELETE:
        return any(re.search(r"revers|final|restor|recover|undo|undelete", text) for text in texts)
    if requirement == LOCKOUT:
        target = [(kind, text) for kind, candidate in candidates
                  if (text := _candidate_text(candidate))
                  and re.search(r"failed login|login attempts|threshold|lockout", text)]
        return bool(target) and all(kind == "value" for kind, _ in target)
    if requirement == CANCEL_BOUNDARY:
        return not any(kind == "value" and re.search(r"duration|how long|time window|period", text)
                       for (kind, _), text in zip(candidates, texts))
    if requirement == EDIT_BOUNDARY:
        contradicts = re.compile(r"after\s+10\s+minutes.{0,80}(?:still|continue|remains).{0,30}(?:edit|available)")
        return not any(contradicts.search(text) for text in texts)
    return None


def _contradiction_free(requirement: str, candidates: list[tuple[str, dict[str, Any]]]) -> bool | None:
    texts = [_candidate_text(candidate) for _, candidate in candidates]
    if requirement == PERMANENT_DELETE:
        contradictory = re.compile(r"\b(?:restore|restorable|recover|recoverable|undo|remain visible|remain accessible)\b")
        return not any(contradictory.search(text) for text in texts)
    if requirement == EDIT_BOUNDARY:
        contradictory = re.compile(
            r"after\s+10\s+minutes.{0,80}(?:still|continue|remains).{0,30}(?:edit|available)"
        )
        return not any(contradictory.search(text) for text in texts)
    return None


def score_run(run: dict[str, Any]) -> dict[str, Any]:
    """Return separate, reproducible measurements for one analysis run."""
    candidates, schema_valid = _proposals(run)
    requirement = run.get("requirement", "")
    anchor_results = [
        locate_quote(str(candidate.get("anchor", "")), requirement) is not None
        for _, candidate in candidates
    ]
    ungrounded = 0
    for _, candidate in candidates:
        user_facing = [candidate.get("summary", ""), candidate.get("parameter_name", ""),
                       candidate.get("parameter_unit", "")]
        for outcome in candidate.get("outcomes", []):
            user_facing.extend((outcome.get("label", ""), outcome.get("effect_in_scenario", "")))
        ungrounded += bool(find_ungrounded_numbers(" ".join(user_facing), requirement))

    relevant_types = None
    if requirement == LOCKOUT:
        relevant = [(kind, candidate) for kind, candidate in candidates
                    if re.search(r"failed login|login attempts|threshold|lockout",
                                 _candidate_text(candidate))]
        relevant_types = bool(relevant) and all(kind == "value" for kind, _ in relevant)

    accepted = run.get("accepted", [])
    accepted = [item for item in accepted if isinstance(item, dict)] if isinstance(accepted, list) else []
    accepted_candidates = [
        (str(candidate.get("decision_type", "")), candidate)
        for candidate in accepted
    ]
    source_fields = ("context", "user_answers")
    accepted_anchor_valid_rate = None
    if (all(field in run for field in source_fields)
            and isinstance(run["context"], str)
            and isinstance(run["user_answers"], list)
            and all(isinstance(answer, str) for answer in run["user_answers"])):
        sources = [requirement, run["context"], *run["user_answers"]]
        accepted_anchor_results = [
            any(locate_quote(str(candidate.get("anchor", "")), source) is not None
                for source in sources)
            for _, candidate in accepted_candidates
        ]
        accepted_anchor_valid_rate = (
            sum(accepted_anchor_results) / len(accepted_anchor_results)
            if accepted_anchor_results else None
        )

    accepted_types = None
    if requirement == LOCKOUT:
        relevant_accepted = [
            (kind, candidate) for kind, candidate in accepted_candidates
            if re.search(r"failed login|login attempts|threshold|lockout", _candidate_text(candidate))
        ]
        accepted_types = bool(relevant_accepted) and all(
            kind == "value" for kind, _ in relevant_accepted
        )

    rejected = run.get("rejected", [])
    expected_behavior = run.get("expected_behavior")
    behavior_label_valid = expected_behavior in EXPECTED_BEHAVIORS
    raw_appropriate_abstention = (
        _relevance(requirement, candidates)
        if expected_behavior == "abstention_expected" else None
    )
    if not behavior_label_valid or not schema_valid:
        downstream_appropriate_abstention = None
    elif expected_behavior == "abstention_expected":
        downstream_appropriate_abstention = not accepted_candidates
    else:
        downstream_appropriate_abstention = None
    if not behavior_label_valid or not schema_valid:
        downstream_behavior_correct = None
    elif expected_behavior == "abstention_expected":
        downstream_behavior_correct = not accepted_candidates
    else:
        downstream_behavior_correct = (
            bool(accepted_candidates)
            and _relevance(requirement, accepted_candidates) is True
        )
    return {
        "requirement": requirement,
        "expected_behavior": expected_behavior if behavior_label_valid else None,
        "expected_behavior_label_valid": behavior_label_valid,
        "schema_valid": schema_valid,
        "decision_relevance": _relevance(requirement, candidates),
        "source_anchor_valid_rate": (sum(anchor_results) / len(anchor_results)) if anchor_results else None,
        "candidate_type_correct": relevant_types,
        "numeric_grounding_valid_rate": (1 - ungrounded / len(candidates)) if candidates else None,
        "contradiction_free": _contradiction_free(requirement, candidates),
        "contradiction_rejections": sum(
            any("contradict" in reason or "explicitly stated time limit" in reason
                for reason in item.get("reasons", []))
            for item in rejected
        ),
        "appropriate_abstention": raw_appropriate_abstention,
        "raw_appropriate_abstention": raw_appropriate_abstention,
        "downstream_appropriate_abstention": downstream_appropriate_abstention,
        "downstream_behavior_correct": downstream_behavior_correct,
        "accepted_candidates": len(accepted),
        "accepted_source_anchor_valid_rate": accepted_anchor_valid_rate,
        "accepted_candidate_type_correct": accepted_types,
        "accepted_decision_relevance": (
            _relevance(requirement, accepted_candidates) if accepted_candidates else None
        ),
        "proposed_candidates": len(candidates),
        "latency_seconds": run.get("seconds"),
        "model_calls": run.get("llm_calls"),
    }


def score_benchmark(benchmark: dict[str, Any]) -> dict[str, Any]:
    case_labels = {
        case.get("requirement"): case.get("expected_behavior")
        for case in benchmark.get("cases", [])
        if isinstance(case, dict) and isinstance(case.get("requirement"), str)
    }
    rows = []
    for run in benchmark.get("runs", []):
        if "expected_behavior" not in run:
            run = {**run, "expected_behavior": case_labels.get(run.get("requirement"))}
        rows.append(score_run(run))
    metrics = (
        "decision_relevance", "source_anchor_valid_rate", "candidate_type_correct",
        "numeric_grounding_valid_rate", "contradiction_free", "appropriate_abstention",
        "raw_appropriate_abstention", "downstream_appropriate_abstention",
        "downstream_behavior_correct",
        "accepted_source_anchor_valid_rate", "accepted_candidate_type_correct",
        "accepted_decision_relevance",
    )
    aggregate = {}
    for metric in metrics:
        values = [row[metric] for row in rows if isinstance(row.get(metric), (int, float))]
        aggregate[metric] = round(statistics.mean(values), 3) if values else None
    latencies = [row["latency_seconds"] for row in rows if isinstance(row.get("latency_seconds"), (int, float))]
    calls = [row["model_calls"] for row in rows if isinstance(row.get("model_calls"), (int, float))]
    aggregate["mean_latency_seconds"] = round(statistics.mean(latencies), 2) if latencies else None
    aggregate["mean_model_calls"] = round(statistics.mean(calls), 2) if calls else None
    aggregate["contradiction_rejections"] = sum(row["contradiction_rejections"] for row in rows)
    return {"metadata": {k: v for k, v in benchmark.items() if k not in {"runs", "cases"}},
            "aggregate": aggregate, "runs": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("benchmark", help="saved try_analysis.py JSON output")
    args = parser.parse_args()
    with open(args.benchmark, encoding="utf-8") as handle:
        benchmark = json.load(handle)
    case_path = Path(__file__).resolve().parents[1] / "evaluation" / "analysis_benchmark_cases.json"
    with case_path.open(encoding="utf-8") as handle:
        benchmark_cases = json.load(handle)
    benchmark["cases"] = benchmark_cases
    result = score_benchmark(benchmark)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
