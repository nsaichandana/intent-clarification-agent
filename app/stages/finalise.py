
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
- Every unresolved decision must be explicitly represented in the final
  specification as unspecified, not decided, or requiring clarification.
- Do not describe any particular outcome of an unresolved decision as fact.
- Write acceptance criteria as observable, testable requirements.
- Write verification scenarios using Given, When, Then.
- Every criterion and scenario must have a unique, stable ID.
- Use decision_keys only for decision keys included in the input.
- Link unresolved decisions to specification items that explicitly preserve
  their unspecified status.
- Return only the JSON object matching the requested schema.
"""


# These phrases are deliberately checked by Python as well as requested
# in the prompt. This is a lightweight guard, not a full semantic proof.
_UNSPECIFIED_MARKERS = (
    "unspecified",
    "not specified",
    "not yet specified",
    "remains undecided",
    "not decided",
    "not yet decided",
    "not defined",
    "not yet defined",
    "requires clarification",
    "needs clarification",
    "to be clarified",
    "not determined",
    "not yet determined",
)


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

            if decision.status in (
                DecisionStatus.RESOLVED_BY_TEXT,
                DecisionStatus.RESOLVED_BY_USER,
            ):
                if decision.chosen_outcome_id:
                    outcome = next(
                        (
                            item
                            for item in decision.outcomes
                            if item.id == decision.chosen_outcome_id
                        ),
                        None,
                    )
                    if outcome is not None:
                        lines.append(
                            f"  Chosen behaviour: {outcome.label}"
                        )
                        lines.append(
                            f"  Effect: {outcome.effect_in_scenario}"
                        )
                elif decision.resolved_value:
                    lines.append(
                        f"  Resolved value: {decision.resolved_value}"
                    )

            elif decision.status is DecisionStatus.UNRESOLVED:
                lines.append(
                    "  Instruction: Do not assume an outcome. "
                    "Represent this decision explicitly as unspecified."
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


def _validate_decision_references(
    final_spec: FinalSpec,
    session: Session,
) -> None:
    """Reject specification items that reference unknown decisions."""
    known_keys = set(session.decisions)

    items = (
        ("acceptance criterion", final_spec.acceptance_criteria),
        ("verification scenario", final_spec.scenarios),
    )

    for label, entries in items:
        for entry in entries:
            unknown_keys = set(entry.decision_keys) - known_keys

            if unknown_keys:
                raise ValueError(
                    f"{label} {entry.id} references unknown decision keys: "
                    + ", ".join(sorted(unknown_keys))
                )


def _validate_unresolved_decisions(
    final_spec: FinalSpec,
    session: Session,
) -> None:
    """Require unresolved decisions to remain explicitly unspecified."""
    unresolved_keys = {
        decision.key
        for decision in session.decisions.values()
        if decision.status is DecisionStatus.UNRESOLVED
    }

    if not unresolved_keys:
        return

    entries = [
        (
            "acceptance criterion",
            entry.id,
            entry.decision_keys,
            entry.text,
        )
        for entry in final_spec.acceptance_criteria
    ]

    entries.extend(
        (
            "verification scenario",
            entry.id,
            entry.decision_keys,
            " ".join((
                entry.title,
                entry.given,
                entry.when,
                entry.then,
            )),
        )
        for entry in final_spec.scenarios
    )

    referenced_unresolved: set[str] = set()

    for label, entry_id, decision_keys, text in entries:
        linked_unresolved = set(decision_keys) & unresolved_keys

        if not linked_unresolved:
            continue

        referenced_unresolved.update(linked_unresolved)
        normalised_text = " ".join(text.lower().split())

        if not any(
            marker in normalised_text
            for marker in _UNSPECIFIED_MARKERS
        ):
            raise ValueError(
                f"{label} {entry_id} references unresolved decision(s) "
                f"{', '.join(sorted(linked_unresolved))} but does not "
                "explicitly preserve their unresolved behaviour"
            )

    missing_keys = unresolved_keys - referenced_unresolved

    if missing_keys:
        raise ValueError(
            "unresolved decisions must be explicitly represented in the "
            "final specification: " + ", ".join(sorted(missing_keys))
        )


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

    _validate_decision_references(final_spec, session)
    _validate_unresolved_decisions(final_spec, session)

    return session.with_changes(
        phase=Phase.COMPLETE,
        final_spec=final_spec,
    )
