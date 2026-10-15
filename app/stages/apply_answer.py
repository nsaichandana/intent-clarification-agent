
"""Validate and record an answer to the pending clarification question."""

from __future__ import annotations

from app.schemas import (
    AnswerKind,
    AnswerMode,
    DecisionStatus,
    Evidence,
    EvidenceSource,
    Phase,
    Session,
    Turn,
)


def apply_answer(
    session: Session,
    *,
    answer_kind: AnswerKind,
    raw_answer: str,
    selected_option_id: str | None = None,
) -> Session:
    """Validate an answer and return a new session with the decision resolved."""
    if session.phase is not Phase.AWAITING_ANSWER:
        raise ValueError(
            "answer handling needs phase AWAITING_ANSWER, "
            f"session is {session.phase.value}"
        )

    question = session.pending_question
    if question is None:
        raise ValueError("there is no pending question")

    decision = session.decisions.get(question.decision_key)
    if decision is None:
        raise ValueError("the pending question refers to an unknown decision")

    if decision.status is not DecisionStatus.UNRESOLVED:
        raise ValueError("the pending decision is not unresolved")

    raw_answer = raw_answer.strip()
    if not raw_answer:
        raise ValueError("the answer must not be empty")

    # Validate the answer type and resolve the decision.
    if answer_kind is AnswerKind.OPTION:
        if question.answer_mode is not AnswerMode.PICK:
            raise ValueError("an option answer requires a PICK question")

        valid_option_ids = {option.id for option in question.options}
        if selected_option_id not in valid_option_ids:
            raise ValueError("selected option is not one of the options shown")

        selected_option = next(
            option
            for option in question.options
            if option.id == selected_option_id
        )

        if raw_answer != selected_option.label:
            raise ValueError("raw_answer must match the selected option label")

        changes = {
            "status": DecisionStatus.RESOLVED_BY_USER,
            "chosen_outcome_id": selected_option_id,
            "resolved_value": None,
        }

    elif answer_kind is AnswerKind.CUSTOM_TEXT:
        if question.answer_mode is not AnswerMode.PICK:
            raise ValueError("custom text requires a PICK question")

        if not question.allow_custom:
            raise ValueError("custom answers are not allowed for this question")

        if selected_option_id is not None:
            raise ValueError("a custom answer cannot select an option")

        changes = {
            "status": DecisionStatus.RESOLVED_BY_USER,
            "chosen_outcome_id": None,
            "resolved_value": raw_answer,
        }

    elif answer_kind is AnswerKind.VALUE:
        if question.answer_mode is not AnswerMode.VALUE_INPUT:
            raise ValueError("a value answer requires a VALUE_INPUT question")

        if selected_option_id is not None:
            raise ValueError("a value answer cannot select an option")

        changes = {
            "status": DecisionStatus.RESOLVED_BY_USER,
            "chosen_outcome_id": None,
            "resolved_value": raw_answer,
        }

    else:
        raise ValueError(f"unsupported answer kind: {answer_kind!r}")

    # Preserve the exact user response as evidence; it is not text-resolved
    # evidence and must not be marked as independently verified.
    evidence = Evidence(
        quote=raw_answer,
        source=EvidenceSource.USER_ANSWER,
    )

    updated_decision = decision.with_changes(
        evidence=evidence,
        evidence_verdict=None,
        is_material=True,
        **changes,
    )

    turn = Turn(
        index=len(session.turns) + 1,
        question=question,
        answer_kind=answer_kind,
        selected_option_id=selected_option_id,
        raw_answer=raw_answer,
    )

    decisions = dict(session.decisions)
    decisions[decision.key] = updated_decision

    return session.with_changes(
        decisions=decisions,
        turns=(*session.turns, turn),
        pending_question=None,
        phase=Phase.ANALYSING,
    )
