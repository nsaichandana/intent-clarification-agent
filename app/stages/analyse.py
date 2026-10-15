"""
app/stages/analyse.py -- Step 3: from a requirement to validated candidate
decisions. Nothing else.

    session (phase ANALYSING)
        -> one LLM call (proposals; untrusted)
        -> validators.convert_candidates (anchor, structure, number/role/term
           guards, duplicate keys)
        -> new session with accepted candidates in `decisions`
           and refusals in `rejected`

This stage does NOT audit evidence, judge impact, generate options or write
questions. Keeping those apart means a bad result here can only be an
analysis problem.

The prompt is built from this session only (requirement, context, and this
session's own settled decisions), so nothing from another requirement can
reach the model.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.llm.base import BaseLLMClient
from app.prompts.analyse import SYSTEM_PROMPT
from app.schemas import (
    AnalysisProposal,
    Decision,
    DecisionStatus,
    MAX_CANDIDATES_PER_PASS,
    Phase,
    RejectedCandidate,
    Session,
)
from app.validators import convert_candidates

_DUPLICATE_PREFIX = "duplicate of existing decision"


@dataclass(frozen=True)
class AnalysisReport:
    """What happened in one analysis pass (for tests, logs and tuning)."""

    user_prompt: str
    proposed: int
    accepted: tuple[str, ...]  # keys of new candidate decisions
    rejected: tuple[RejectedCandidate, ...]  # logged in session.rejected
    rediscovered: tuple[str, ...]  # proposals that merely repeated a known decision


def describe_resolution(decision: Decision) -> str:
    """The user's answer in words, for the 'already settled' note."""
    if decision.chosen_outcome_id:
        for outcome in decision.outcomes:
            if outcome.id == decision.chosen_outcome_id:
                return outcome.label
    return decision.resolved_value or ""


def build_user_prompt(session: Session) -> str:
    """Everything the model sees besides the fixed system prompt. Built from
    this session alone."""
    lines = [f"Requirement: {session.requirement.text}"]
    if session.requirement.context:
        lines.append(f"Context: {session.requirement.context}")

    settled = [
        f"- {d.summary}: {describe_resolution(d)}"
        for d in session.decisions.values()
        if d.status is DecisionStatus.RESOLVED_BY_USER and describe_resolution(d)
    ]
    if settled:
        lines.append("Settled by the user (do not raise again):")
        lines.extend(settled)

    if session.decisions:
        lines.append("Already listed (do not raise again): " + ", ".join(session.decisions))
    return "\n".join(lines)


def run_analysis(llm: BaseLLMClient, session: Session) -> tuple[Session, AnalysisReport]:
    """One analysis pass. Raises LLMOutputError / LLMTransportError loudly if the
    model fails: an analysis that silently found nothing would mean 'ask no
    questions', which is the wrong way to fail."""
    if session.phase is not Phase.ANALYSING:
        raise ValueError(f"analysis needs phase ANALYSING, session is {session.phase.value}")

    user_prompt = build_user_prompt(session)
    proposal = llm.generate_structured(
        system=SYSTEM_PROMPT, user=user_prompt, schema=AnalysisProposal
    )

    accepted, rejected = convert_candidates(
        proposal.candidates,
        session.requirement,
        existing_keys=session.decisions.keys(),
        analysis_pass=len(session.turns),
        max_candidates=MAX_CANDIDATES_PER_PASS,
        extra_sources=[turn.raw_answer for turn in session.turns],
    )

    rediscovered = [
        r.raw_key
        for r in rejected
        if len(r.reasons) == 1 and r.reasons[0].startswith(_DUPLICATE_PREFIX)
    ]
    logged = [r for r in rejected if r.raw_key not in rediscovered]

    updated = session.with_changes(
        decisions={**session.decisions, **{d.key: d for d in accepted}},
        rejected=session.rejected + tuple(logged),
    )
    report = AnalysisReport(
        user_prompt=user_prompt,
        proposed=len(proposal.candidates),
        accepted=tuple(d.key for d in accepted),
        rejected=tuple(logged),
        rediscovered=tuple(rediscovered),
    )
    return updated, report


def analyse(llm: BaseLLMClient, session: Session) -> Session:
    """Pure stage function: session in, new session out."""
    return run_analysis(llm, session)[0]