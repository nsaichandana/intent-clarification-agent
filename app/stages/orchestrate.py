"""Compatibility workflow helpers backed by the LangGraph state machine."""

from __future__ import annotations

from dataclasses import dataclass

from app.llm.base import BaseLLMClient
from app.schemas import AnswerKind, Phase, Session
from app.stages.finalise import run_finalisation
from app.workflow_graph import invoke_workflow_graph


@dataclass(frozen=True)
class OrchestrationReport:
    analysis_passes: int
    audited_keys: tuple[str, ...]
    question_key: str | None


def _report(state: dict) -> OrchestrationReport:
    return OrchestrationReport(
        analysis_passes=state["analysis_passes"],
        audited_keys=state["audited_keys"],
        question_key=state["question_key"],
    )


def run_orchestration(
    llm: BaseLLMClient,
    session: Session,
) -> tuple[Session, OrchestrationReport]:
    """Run the graph through question selection or the finalising phase."""
    if session.phase is not Phase.ANALYSING:
        raise ValueError(
            f"orchestration needs phase ANALYSING, session is {session.phase.value}"
        )
    state = invoke_workflow_graph(llm, session, auto_finalise=False)
    return state["session"], _report(state)


def orchestrate(llm: BaseLLMClient, session: Session) -> Session:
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
    """Apply an answer in the graph, then resume analysis and routing."""
    state = invoke_workflow_graph(
        llm,
        session,
        auto_finalise=False,
        answer_kind=answer_kind,
        raw_answer=raw_answer,
        selected_option_id=selected_option_id,
    )
    return state["session"], _report(state)


def _finalise_if_ready(llm: BaseLLMClient, session: Session) -> Session:
    if session.phase is Phase.FINALISING:
        return run_finalisation(llm, session)
    return session


def run_workflow(
    llm: BaseLLMClient,
    session: Session,
) -> tuple[Session, OrchestrationReport]:
    """Run graph orchestration and finalise automatically when appropriate."""
    if session.phase is not Phase.ANALYSING:
        raise ValueError(
            f"orchestration needs phase ANALYSING, session is {session.phase.value}"
        )
    state = invoke_workflow_graph(llm, session, auto_finalise=True)
    return state["session"], _report(state)


def submit_answer_and_continue(
    llm: BaseLLMClient,
    session: Session,
    *,
    answer_kind: AnswerKind,
    raw_answer: str,
    selected_option_id: str | None = None,
) -> tuple[Session, OrchestrationReport]:
    """Apply a pending answer and run the graph through finalisation if ready."""
    state = invoke_workflow_graph(
        llm,
        session,
        auto_finalise=True,
        answer_kind=answer_kind,
        raw_answer=raw_answer,
        selected_option_id=selected_option_id,
    )
    return state["session"], _report(state)
