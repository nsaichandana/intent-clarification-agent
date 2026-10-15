
"""Coordinate analysis, evidence auditing, and clarification questions."""

from __future__ import annotations

from dataclasses import dataclass

from app.llm.base import BaseLLMClient
from app.schemas import (
    AnswerKind,
    DecisionStatus,
    Phase,
    Session,
    StopReason,
)
from app.stages.analyse import run_analysis
from app.stages.apply_answer import apply_answer
from app.stages.audit import run_audit
from app.stages.select_question import run_question_selection
from app.stages.finalise import run_finalisation


@dataclass(frozen=True)
class OrchestrationReport:
    analysis_passes: int
    audited_keys: tuple[str, ...]
    question_key: str | None


def run_orchestration(
    llm: BaseLLMClient,
    session: Session,
) -> tuple[Session, OrchestrationReport]:
    """Analyse and audit decisions, then ask the next question if needed."""
    if session.phase is not Phase.ANALYSING:
        raise ValueError(
            f"orchestration needs phase ANALYSING, "
            f"session is {session.phase.value}"
        )

    # If the budget is already exhausted, do not make unnecessary LLM calls.
    # A candidate or unresolved decision means clarification work remains.
    if len(session.turns) >= session.question_budget:
        has_open_decisions = any(
            decision.status
            in (DecisionStatus.CANDIDATE, DecisionStatus.UNRESOLVED)
            for decision in session.decisions.values()
        )

        stop_reason = (
            StopReason.BUDGET_EXHAUSTED
            if has_open_decisions
            else StopReason.NO_UNRESOLVED
        )

        finalising = session.with_changes(
            phase=Phase.FINALISING,
            stop_reason=stop_reason,
        )
        return finalising, OrchestrationReport(
            analysis_passes=0,
            audited_keys=(),
            question_key=None,
        )

    analysed, _analysis_report = run_analysis(llm, session)
    audited, audit_report = run_audit(llm, analysed)

    report = OrchestrationReport(
        analysis_passes=1,
        audited_keys=audit_report.audited,
        question_key=None,
    )

    unresolved = [
        decision
        for decision in audited.decisions.values()
        if decision.status is DecisionStatus.UNRESOLVED
    ]

    if not unresolved:
        finalising = audited.with_changes(
            phase=Phase.FINALISING,
            stop_reason=StopReason.NO_UNRESOLVED,
        )
        return finalising, report

    if len(audited.turns) >= audited.question_budget:
        finalising = audited.with_changes(
            phase=Phase.FINALISING,
            stop_reason=StopReason.BUDGET_EXHAUSTED,
        )
        return finalising, report

    questioned, question = run_question_selection(llm, audited)

    report = OrchestrationReport(
        analysis_passes=1,
        audited_keys=audit_report.audited,
        question_key=question.decision_key,
    )

    return questioned, report


def orchestrate(
    llm: BaseLLMClient,
    session: Session,
) -> Session:
    """Convenience wrapper returning only the updated session."""
    return run_orchestration(llm, session)[0]


def submit_answer(
    llm: BaseLLMClient,
    session: Session,
    *,
    answer_kind: AnswerKind,
    raw_answer: str,
    selected_option_id: str | None = None,
) -> tuple[Session, OrchestrationReport]:
    """Record the answer and resume the clarification workflow."""
    answered = apply_answer(
        session,
        answer_kind=answer_kind,
        raw_answer=raw_answer,
        selected_option_id=selected_option_id,
    )

    return run_orchestration(llm, answered)

def _finalise_if_ready(
    llm: BaseLLMClient,
    session: Session,
) -> Session:
    """Generate the final specification when clarification has stopped."""
    if session.phase is Phase.FINALISING:
        return run_finalisation(llm, session)

    return session


def run_workflow(
    llm: BaseLLMClient,
    session: Session,
) -> tuple[Session, OrchestrationReport]:
    """Run orchestration and finalise automatically when ready."""
    updated, report = run_orchestration(llm, session)
    updated = _finalise_if_ready(llm, updated)

    return updated, report


def submit_answer_and_continue(
    llm: BaseLLMClient,
    session: Session,
    *,
    answer_kind: AnswerKind,
    raw_answer: str,
    selected_option_id: str | None = None,
) -> tuple[Session, OrchestrationReport]:
    """Submit a clarification answer and continue toward completion."""
    updated, report = submit_answer(
        llm,
        session,
        answer_kind=answer_kind,
        raw_answer=raw_answer,
        selected_option_id=selected_option_id,
    )

    updated = _finalise_if_ready(llm, updated)

    return updated, report
