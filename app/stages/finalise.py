
"""Generate a structured, testable specification from a finalising session."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.llm.base import BaseLLMClient
from app.schemas import (
    AcceptanceCriterion,
    DecisionStatus,
    FinalSpec,
    Phase,
    Session,
    StopReason,
    VerificationScenario,
)


class FinalSpecProposal(BaseModel):
    """Untrusted structured output requested from the LLM."""

    requirement_statement: str = Field(min_length=1)
    acceptance_criteria: list[AcceptanceCriterion] = Field(min_length=1)
    scenarios: list[VerificationScenario] = Field(min_length=1)


SYSTEM_PROMPT = """\
You generate a clear, structured, testable software specification.

Rules:
- Use only the original requirement and decisions supplied in the input.
- Incorporate decisions resolved by the user and decisions resolved by
  explicit requirement evidence.
- Do not invent features, business rules, limits, or implementation choices.
- Treat unresolved decisions as unspecified. Do not silently choose an outcome.
- Write acceptance criteria as observable, testable requirements.
- Write verification scenarios using Given, When, Then.
- Every criterion and scenario must have a unique, stable ID.
- Use decision_keys only for decision keys included in the input.
- Return only the JSON object matching the requested schema.
"""


def _session_context(session: Session) -> str:
    """Build a self-contained specification input from the session."""
    lines = [
        "ORIGINAL REQUIREMENT:",
        session.requirement.text,
    ]

    if session.requirement.context:
        lines.extend([
            "",
            "ADDITIONAL CONTEXT:",
            session.requirement.context,
        ])

    lines.extend(["", "DECISIONS:"])

    if not session.decisions:
        lines.append("No behavioural decisions were recorded.")
    else:
        for decision in session.decisions.values():
            lines.extend([
                f"- Key: {decision.key}",
                f"  Summary: {decision.summary}",
                f"  Status: {decision.status.value}",
            ])

            if decision.status is DecisionStatus.RESOLVED_BY_TEXT:
                if decision.chosen_outcome_id:
                    outcome = next(
                        item for item in decision.outcomes
                        if item.id == decision.chosen_outcome_id
                    )
                    lines.append(f"  Chosen behaviour: {outcome.label}")
                    lines.append(f"  Effect: {outcome.effect_in_scenario}")
                elif decision.resolved_value:
                    lines.append(f"  Resolved value: {decision.resolved_value}")

            elif decision.status is DecisionStatus.RESOLVED_BY_USER:
                if decision.chosen_outcome_id:
                    outcome = next(
                        item for item in decision.outcomes
                        if item.id == decision.chosen_outcome_id
                    )
                    lines.append(f"  Chosen behaviour: {outcome.label}")
                    lines.append(f"  Effect: {outcome.effect_in_scenario}")
                elif decision.resolved_value:
                    lines.append(f"  Resolved value: {decision.resolved_value}")

            elif decision.status is DecisionStatus.UNRESOLVED:
                lines.append(
                    "  Instruction: Do not assume an outcome; represent "
                    "the unspecified behaviour explicitly."
                )

            elif decision.status is DecisionStatus.NOT_MATERIAL:
                lines.append(
                    "  Instruction: This decision was judged not to require "
                    "clarification."
                )

    lines.extend([
        "",
        f"STOP REASON: {session.stop_reason.value}",
        f"CLARIFICATION TURNS USED: {len(session.turns)}",
    ])

    for turn in session.turns:
        lines.extend([
            f"Turn {turn.index}: {turn.question.text}",
            f"Answer: {turn.raw_answer}",
        ])

    return "\n".join(lines)


def run_finalisation(
    llm: BaseLLMClient,
    session: Session,
) -> Session:
    """Generate and validate the final specification for a finalising session."""
    if session.phase is not Phase.FINALISING:
        raise ValueError(
            "finalisation needs phase FINALISING, "
            f"session is {session.phase.value}"
        )

    if session.stop_reason is None:
        raise ValueError("finalisation requires a stop reason")

    # NO_UNRESOLVED must never leave candidate decisions behind.
    if session.stop_reason is StopReason.NO_UNRESOLVED:
        open_decisions = [
            decision.key
            for decision in session.decisions.values()
            if decision.status in (
                DecisionStatus.CANDIDATE,
                DecisionStatus.UNRESOLVED,
            )
        ]
        if open_decisions:
            raise ValueError(
                "cannot finalise with open decisions: "
                + ", ".join(open_decisions)
            )

    proposal = llm.generate_structured(
        system=SYSTEM_PROMPT,
        user=_session_context(session),
        schema=FinalSpecProposal,
    )

    # Construct the strict state model before changing the session.
    final_spec = FinalSpec(
        requirement_statement=proposal.requirement_statement,
        acceptance_criteria=tuple(proposal.acceptance_criteria),
        scenarios=tuple(proposal.scenarios),
    )

    return session.with_changes(
        phase=Phase.COMPLETE,
        final_spec=final_spec,
    )
