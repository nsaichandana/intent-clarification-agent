"""LangGraph orchestration for the staged clarification workflow.

The graph owns transitions; existing stage functions retain all business rules.
Each invocation is isolated and uncheckpointed. Streamlit stores the immutable
Session while a question is pending and passes it back with the user's answer.
"""

from __future__ import annotations

from typing import NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph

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
from app.stages.finalise import run_finalisation
from app.stages.select_question import run_question_selection


class WorkflowState(TypedDict):
    """Per-invocation graph state; never shared between user sessions."""

    session: Session
    llm: BaseLLMClient
    auto_finalise: bool
    analysis_passes: int
    audited_keys: tuple[str, ...]
    question_key: str | None
    answer_kind: NotRequired[AnswerKind]
    raw_answer: NotRequired[str]
    selected_option_id: NotRequired[str | None]


def _apply_answer_node(state: WorkflowState) -> dict:
    answered = apply_answer(
        state["session"],
        answer_kind=state["answer_kind"],
        raw_answer=state["raw_answer"],
        selected_option_id=state.get("selected_option_id"),
    )
    return {"session": answered}


def _analysis_node(state: WorkflowState) -> dict:
    session, _report = run_analysis(state["llm"], state["session"])
    return {"session": session, "analysis_passes": 1}


def _audit_node(state: WorkflowState) -> dict:
    session, report = run_audit(state["llm"], state["session"])
    return {"session": session, "audited_keys": report.audited}


def _route_initial(state: WorkflowState) -> str:
    if state["session"].phase is Phase.AWAITING_ANSWER:
        if "answer_kind" not in state or "raw_answer" not in state:
            raise ValueError("an awaiting session requires an answer to resume")
        return "apply_answer"
    if state["session"].phase is not Phase.ANALYSING:
        raise ValueError(
            "workflow needs phase ANALYSING or an answer for AWAITING_ANSWER, "
            f"session is {state['session'].phase.value}"
        )
    return "budget_gate"


def _route_after_answer(_state: WorkflowState) -> str:
    return "budget_gate"


def _route_budget(state: WorkflowState) -> str:
    return "mark_budget_stop" if len(state["session"].turns) >= state["session"].question_budget else "analyse"


def _budget_stop_node(state: WorkflowState) -> dict:
    session = state["session"]
    open_decisions = any(
        decision.status in (DecisionStatus.CANDIDATE, DecisionStatus.UNRESOLVED)
        for decision in session.decisions.values()
    )
    reason = StopReason.BUDGET_EXHAUSTED if open_decisions else StopReason.NO_UNRESOLVED
    return {
        "session": session.with_changes(phase=Phase.FINALISING, stop_reason=reason)
    }


def _route_after_audit(state: WorkflowState) -> str:
    session = state["session"]
    unresolved = any(
        decision.status is DecisionStatus.UNRESOLVED
        for decision in session.decisions.values()
    )
    if not unresolved:
        return "mark_no_unresolved"
    if len(session.turns) >= session.question_budget:
        return "mark_budget_stop"
    return "select_question"


def _no_unresolved_node(state: WorkflowState) -> dict:
    return {
        "session": state["session"].with_changes(
            phase=Phase.FINALISING, stop_reason=StopReason.NO_UNRESOLVED
        )
    }


def _select_question_node(state: WorkflowState) -> dict:
    session, question = run_question_selection(state["llm"], state["session"])
    return {"session": session, "question_key": question.decision_key}


def _route_finalisation(state: WorkflowState) -> str:
    return "finalise" if state["auto_finalise"] else END


def _finalise_node(state: WorkflowState) -> dict:
    return {"session": run_finalisation(state["llm"], state["session"])}


def build_workflow_graph():
    """Build and compile the graph using LangGraph's StateGraph API."""
    graph = StateGraph(WorkflowState)
    graph.add_node("apply_answer", _apply_answer_node)
    graph.add_node("budget_gate", lambda _state: {})
    graph.add_node("mark_budget_stop", _budget_stop_node)
    graph.add_node("analyse", _analysis_node)
    graph.add_node("audit", _audit_node)
    graph.add_node("mark_no_unresolved", _no_unresolved_node)
    graph.add_node("select_question", _select_question_node)
    graph.add_node("finalise", _finalise_node)

    graph.add_conditional_edges(START, _route_initial)
    # A spent question budget blocks another question, not analysis. Reanalyse
    # after every accepted answer so newly surfaced decisions can be audited
    # and preserved as unresolved before the budget stop is applied.
    graph.add_edge("apply_answer", "analyse")
    graph.add_conditional_edges("budget_gate", _route_budget)
    graph.add_edge("analyse", "audit")
    graph.add_conditional_edges("audit", _route_after_audit)
    graph.add_conditional_edges("mark_budget_stop", _route_finalisation)
    graph.add_conditional_edges("mark_no_unresolved", _route_finalisation)
    graph.add_edge("select_question", END)
    graph.add_edge("finalise", END)
    return graph.compile()


workflow_graph = build_workflow_graph()


def invoke_workflow_graph(
    llm: BaseLLMClient,
    session: Session,
    *,
    auto_finalise: bool,
    answer_kind: AnswerKind | None = None,
    raw_answer: str | None = None,
    selected_option_id: str | None = None,
) -> WorkflowState:
    """Run a fresh graph invocation, optionally applying a pending answer."""
    answer_supplied = (
        answer_kind is not None
        or raw_answer is not None
        or selected_option_id is not None
    )
    if session.phase is Phase.AWAITING_ANSWER:
        if answer_kind is None or raw_answer is None:
            raise ValueError("an awaiting session requires an answer to resume")
    elif answer_supplied:
        raise ValueError("answers can only be supplied when session is AWAITING_ANSWER")

    state: WorkflowState = {
        "session": session,
        "llm": llm,
        "auto_finalise": auto_finalise,
        "analysis_passes": 0,
        "audited_keys": (),
        "question_key": None,
    }
    if answer_kind is not None:
        state.update(
            answer_kind=answer_kind,
            raw_answer=raw_answer,
            selected_option_id=selected_option_id,
        )
    return workflow_graph.invoke(state)
