
"""Select the highest-priority unresolved decision and ask one question."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from app.llm.base import BaseLLMClient
from app.schemas import (
    AnswerMode,
    Decision,
    DecisionStatus,
    Phase,
    Question,
    QuestionOption,
    Session,
)


class QuestionTextProposal(BaseModel):
    """The LLM proposes wording only, never answer options."""

    text: str = Field(min_length=1)


SYSTEM_PROMPT = """
Write one short, clear clarification question for a software requirement.

Rules:
- Ask only about the supplied decision.
- Use simple, direct language.
- Ask about the behavioural difference described in the scenario.
- Do not assume a preferred answer.
- Do not invent requirements, rules, or constraints.
- Do not include answer options in the question text.
- Return valid JSON matching the requested schema.
"""


def _priority(decision: Decision) -> int:
    """Higher-impact decisions should be asked first."""
    priorities = {"high": 3, "medium": 2, "low": 1}
    return priorities.get(decision.impact_level.value, 0)


def _decision_words(decision: Decision) -> set[str]:
    text = " ".join((
        decision.key,
        decision.summary,
        decision.parameter_name,
        decision.parameter_unit,
    )).casefold().replace("_", " ").replace("-", " ")
    return set(re.findall(r"[a-z]+", text))


def _is_failed_login_threshold(decision: Decision) -> bool:
    words = _decision_words(decision)
    unit = decision.parameter_unit.casefold().strip()
    return (
        decision.decision_type.value == "value"
        and unit in {"attempt", "attempts"}
        and {"failed", "login"}.issubset(words)
        and bool(words & {"threshold", "trigger", "count", "number", "before"})
    )


def _is_account_lock_duration(decision: Decision) -> bool:
    words = _decision_words(decision)
    unit = decision.parameter_unit.casefold().strip()
    time_units = {
        "second", "seconds", "minute", "minutes", "hour", "hours",
        "day", "days", "week", "weeks", "month", "months",
    }
    return (
        decision.decision_type.value == "value"
        and unit in time_units
        and bool(words & {"account", "accounts"})
        and bool(words & {"lock", "locked", "locking", "lockout"})
        and bool(words & {"duration", "long", "remain", "remaining", "unlock"})
    )


def _priority_pool(session: Session, unresolved: list[Decision]) -> list[Decision]:
    """Order the account-lock trigger and duration as a two-step clarification.

    This narrow rule applies only when the source requirement concerns failed
    login attempts locking an account. Other decisions retain impact ranking.
    """
    requirement_words = set(re.findall(r"[a-z]+", session.requirement.text.casefold()))
    if not {"account", "failed", "login", "attempts"}.issubset(requirement_words):
        return unresolved
    if not requirement_words & {"lock", "locks", "locked", "locking"}:
        return unresolved

    thresholds = [decision for decision in unresolved if _is_failed_login_threshold(decision)]
    durations = [decision for decision in unresolved if _is_account_lock_duration(decision)]

    if thresholds and durations:
        # Defer duration until the trigger count has been answered.
        duration_keys = {decision.key for decision in durations}
        return [decision for decision in unresolved if decision.key not in duration_keys]

    threshold_resolved = any(
        _is_failed_login_threshold(decision)
        and decision.status in (
            DecisionStatus.RESOLVED_BY_USER,
            DecisionStatus.RESOLVED_BY_TEXT,
        )
        for decision in session.decisions.values()
    )
    if durations and threshold_resolved:
        # Once the threshold is settled, ask the remaining lock duration next.
        return durations

    return unresolved


def _question_prompt(decision: Decision, session: Session) -> str:
    lines = [
        f"Requirement: {session.requirement.text}",
        f"Context: {session.requirement.context or '(none)'}",
        f"Decision: {decision.summary}",
        f"Scenario: {decision.divergence_scenario}",
    ]

    if decision.decision_type.value == "choice":
        lines.append("Possible behaviours:")
        for outcome in decision.outcomes:
            lines.append(
                f"- {outcome.label}: {outcome.effect_in_scenario}"
            )
    else:
        lines.append(f"Quantity needed: {decision.parameter_name}")
        lines.append(f"Unit: {decision.parameter_unit}")

    return "\n".join(lines)


def run_question_selection(
    llm: BaseLLMClient,
    session: Session,
) -> tuple[Session, Question]:
    """Create one question for the highest-priority unresolved decision."""
    if session.phase is not Phase.ANALYSING:
        raise ValueError(
            "question selection needs phase ANALYSING, "
            f"session is {session.phase.value}"
        )

    unresolved = [
        decision
        for decision in session.decisions.values()
        if decision.status is DecisionStatus.UNRESOLVED
    ]

    if not unresolved:
        raise ValueError("there are no unresolved decisions to ask about")

    if len(session.turns) >= session.question_budget:
        raise ValueError("the question budget has been exhausted")

    # Python selects the decision; the LLM only writes its question.
    priority_pool = _priority_pool(session, unresolved)
    decision = min(
        priority_pool,
        key=lambda item: (
            -_priority(item),
            item.key,
        ),
    )

    proposal = llm.generate_structured(
        system=SYSTEM_PROMPT,
        user=_question_prompt(decision, session),
        schema=QuestionTextProposal,
    )

    if decision.decision_type.value == "choice":
        question = Question(
            decision_key=decision.key,
            text=proposal.text,
            answer_mode=AnswerMode.PICK,
            options=tuple(
                QuestionOption(id=outcome.id, label=outcome.label)
                for outcome in decision.outcomes
            ),
            allow_custom=True,
        )
    else:
        question = Question(
            decision_key=decision.key,
            text=proposal.text,
            answer_mode=AnswerMode.VALUE_INPUT,
            options=(),
            allow_custom=True,
        )

    updated = session.with_changes(
        pending_question=question,
        phase=Phase.AWAITING_ANSWER,
    )

    return updated, question


def select_question(
    llm: BaseLLMClient,
    session: Session,
) -> Session:
    """Convenience wrapper returning only the updated session."""
    return run_question_selection(llm, session)[0]
