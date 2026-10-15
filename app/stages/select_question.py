
"""Select the highest-priority unresolved decision and ask one question."""

from __future__ import annotations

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
    decision = max(unresolved, key=_priority)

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
