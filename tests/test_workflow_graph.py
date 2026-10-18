"""Focused coverage for LangGraph routing and invocation isolation."""

import pytest

from app.llm.fake import FakeLLM
from app.schemas import (
    AcceptanceCriterion,
    AnalysisProposal,
    AnswerKind,
    CandidateProposal,
    Category,
    DecisionStatus,
    DecisionType,
    EvidenceClaim,
    ImpactClaim,
    ImpactLevel,
    Layer,
    OutcomeProposal,
    Phase,
    StopReason,
    VerificationScenario,
    create_session,
)
from app.stages.finalise import FinalSpecProposal
from app.stages.orchestrate import submit_answer, submit_answer_and_continue
from app.stages.select_question import QuestionTextProposal
from app.workflow_graph import invoke_workflow_graph


def lockout_candidate() -> CandidateProposal:
    return CandidateProposal(
        anchor="lock an account after failed login attempts",
        key="failed_login_threshold",
        category=Category.BOUNDARY,
        decision_type=DecisionType.VALUE,
        layer=Layer.BEHAVIOUR,
        summary="How many failed login attempts trigger an account lock",
        divergence_scenario="A user enters an incorrect password repeatedly",
        parameter_name="number of failed login attempts",
        parameter_unit="attempts",
    )


def question_flow_responses():
    return [
        AnalysisProposal.from_candidates([lockout_candidate()]),
        EvidenceClaim(decision_key="failed_login_threshold", quote=None),
        ImpactClaim(
            decision_key="failed_login_threshold",
            material=True,
            level=ImpactLevel.HIGH,
            reason="The threshold changes account access behavior.",
        ),
        QuestionTextProposal(text="How many failed login attempts should trigger a lock?"),
    ]


def playlist_decision(key: str, anchor: str, summary: str) -> CandidateProposal:
    return CandidateProposal(
        anchor=anchor,
        key=key,
        category=Category.STATE,
        decision_type=DecisionType.CHOICE,
        layer=Layer.BEHAVIOUR,
        summary=summary,
        divergence_scenario="A member uses playlists and the available behavior differs",
        outcomes=[
            OutcomeProposal(label="Allow", effect_in_scenario="The member can perform the action"),
            OutcomeProposal(label="Disallow", effect_in_scenario="The member cannot perform the action"),
        ],
    )


def materiality_responses(key: str):
    return [
        EvidenceClaim(decision_key=key, quote=None),
        ImpactClaim(
            decision_key=key,
            material=True,
            level=ImpactLevel.HIGH,
            reason="The alternatives change user-visible behavior.",
        ),
    ]


def simple_final_spec(requirement: str, *, unresolved_key: str | None = None):
    criteria = [
    AcceptanceCriterion(
        id="AC-1",
        text=(
            f"{requirement} The remaining sharing behavior is unspecified."
            if unresolved_key
            else requirement
        ),
        decision_keys=[unresolved_key] if unresolved_key else [],
    )
        ]
    scenarios = [
        VerificationScenario(
            id="VS-1",
            title="Verify the stated playlist behavior",
            given="A member uses the app.",
            when="The member uses playlist features.",
            then=(
                "The unresolved sharing behavior remains unspecified."
                if unresolved_key
                else "The stated playlist behavior is available."
            ),
            decision_keys=[unresolved_key] if unresolved_key else [],
        )
    ]
    return FinalSpecProposal(
        requirement_statement=requirement,
        acceptance_criteria=criteria,
        scenarios=scenarios,
    )


def test_graph_routes_unresolved_material_decision_to_question_and_pauses():
    llm = FakeLLM(question_flow_responses())
    session = create_session(
        "The system should lock an account after failed login attempts."
    )

    state = invoke_workflow_graph(llm, session, auto_finalise=True)

    assert state["session"].phase is Phase.AWAITING_ANSWER
    assert state["session"].pending_question is not None
    assert state["session"].pending_question.decision_key == "failed_login_threshold"
    assert state["question_key"] == "failed_login_threshold"
    assert state["analysis_passes"] == 1
    assert state["audited_keys"] == ("failed_login_threshold",)
    assert len(llm.calls) == 4


def test_graph_asks_about_unspecified_cancellation_fee_condition():
    key = "cancellation_fee_condition"
    llm = FakeLLM([
        AnalysisProposal.from_candidates([]),
        EvidenceClaim(decision_key=key, quote=None),
        ImpactClaim(
            decision_key=key,
            material=False,
            level=ImpactLevel.LOW,
            reason="The model judged the condition unimportant.",
        ),
        QuestionTextProposal(text="When should a cancellation fee apply?"),
    ])

    state = invoke_workflow_graph(
        llm,
        create_session("The system may charge a cancellation fee."),
        auto_finalise=True,
    )

    session = state["session"]
    assert session.phase is Phase.AWAITING_ANSWER
    assert session.pending_question is not None
    assert session.pending_question.decision_key == key
    assert session.decisions[key].status is DecisionStatus.UNRESOLVED
    assert session.decisions[key].anchor == "The system may charge a cancellation fee"


def test_graph_applies_answer_then_reanalyses_on_resume():
    llm = FakeLLM(
        question_flow_responses()
        + [AnalysisProposal.from_candidates([])]
    )
    session = create_session(
        "The system should lock an account after failed login attempts."
    )
    waiting = invoke_workflow_graph(llm, session, auto_finalise=False)["session"]

    resumed = invoke_workflow_graph(
        llm,
        waiting,
        auto_finalise=False,
        answer_kind=AnswerKind.VALUE,
        raw_answer="5 attempts",
    )

    updated = resumed["session"]
    decision = updated.decisions["failed_login_threshold"]
    assert decision.status is DecisionStatus.RESOLVED_BY_USER
    assert decision.resolved_value == "5 attempts"
    assert len(updated.turns) == 1
    assert updated.phase is Phase.FINALISING
    assert updated.stop_reason is StopReason.NO_UNRESOLVED
    assert resumed["analysis_passes"] == 1
    assert resumed["question_key"] is None
    assert "5 attempts" in llm.calls[-1].user
    assert llm.calls[-1].schema_name == "AnalysisProposal"


@pytest.mark.parametrize("submit", [submit_answer, submit_answer_and_continue])
def test_answer_helpers_reject_answers_for_analyzing_sessions(submit):
    llm = FakeLLM([])
    session = create_session("The system should lock an account after failed login attempts.")

    with pytest.raises(ValueError, match="only be supplied when session is AWAITING_ANSWER"):
        submit(llm, session, answer_kind=AnswerKind.VALUE, raw_answer="5 attempts")

    assert llm.calls == []


def test_graph_rejects_awaiting_session_without_an_answer():
    llm = FakeLLM(question_flow_responses())
    session = create_session(
        "The system should lock an account after failed login attempts."
    )
    waiting = invoke_workflow_graph(llm, session, auto_finalise=False)["session"]
    no_answer_llm = FakeLLM([])

    with pytest.raises(ValueError, match="requires an answer to resume"):
        invoke_workflow_graph(no_answer_llm, waiting, auto_finalise=False)

    assert no_answer_llm.calls == []


def test_graph_finalises_when_no_clarification_is_required():
    llm = FakeLLM([
        AnalysisProposal.from_candidates([]),
        FinalSpecProposal(
            requirement_statement="Accounts lock after failed login attempts.",
            acceptance_criteria=[
                AcceptanceCriterion(id="AC-1", text="The system locks an account after failed login attempts.")
            ],
            scenarios=[
                VerificationScenario(
                    id="VS-1",
                    title="Failed login lockout",
                    given="An account exists.",
                    when="Failed login attempts occur.",
                    then="The system locks the account.",
                )
            ],
        ),
    ])
    session = create_session(
        "The system should lock an account after failed login attempts."
    )

    state = invoke_workflow_graph(llm, session, auto_finalise=True)

    assert state["session"].phase is Phase.COMPLETE
    assert state["session"].final_spec is not None
    assert state["session"].stop_reason is StopReason.NO_UNRESOLVED
    assert llm.calls[-1].schema_name == "FinalSpecProposal"


def test_graph_invocations_keep_independent_user_sessions_isolated():
    llm = FakeLLM(
        default=AnalysisProposal.from_candidates([])
    )
    first_session = create_session("Members can share playlists.")
    second_session = create_session("Users can reset their password.")

    first = invoke_workflow_graph(llm, first_session, auto_finalise=False)
    second = invoke_workflow_graph(llm, second_session, auto_finalise=False)

    assert first["session"].requirement.text == "Members can share playlists."
    assert second["session"].requirement.text == "Users can reset their password."
    assert "share playlists" in llm.calls[0].user
    assert "reset their password" in llm.calls[1].user
    assert "share playlists" not in llm.calls[1].user
    assert "reset their password" not in llm.calls[0].user


def test_two_decisions_resolve_over_successive_turns_without_reasking_first():
    requirement = "Members can save playlists and share playlists."
    save = playlist_decision("a_save_policy", "save playlists", "Who can save playlists")
    share = playlist_decision("b_share_policy", "share playlists", "Who can share playlists")
    llm = FakeLLM(
        [
            AnalysisProposal.from_candidates([save, share]),
            *materiality_responses(save.key),
            *materiality_responses(share.key),
            QuestionTextProposal(text="Who can save playlists?"),
            # Reanalysis repeats the original proposals. Existing decisions
            # must remain intact and must not be asked again.
            AnalysisProposal.from_candidates([save, share]),
            QuestionTextProposal(text="Who can share playlists?"),
            AnalysisProposal.from_candidates([]),
            simple_final_spec(requirement),
        ]
    )

    first_waiting = invoke_workflow_graph(
        llm, create_session(requirement, question_budget=2), auto_finalise=False
    )["session"]
    first_question = first_waiting.pending_question
    assert first_question is not None
    assert first_question.decision_key == save.key

    first_answered = submit_answer(
        llm,
        first_waiting,
        answer_kind=AnswerKind.OPTION,
        raw_answer="Allow",
        selected_option_id="o1",
    )[0]
    assert first_answered.decisions[save.key].status is DecisionStatus.RESOLVED_BY_USER
    assert first_answered.decisions[save.key].chosen_outcome_id == "o1"
    assert first_answered.decisions[share.key].status is DecisionStatus.UNRESOLVED
    assert first_answered.pending_question is not None
    assert first_answered.pending_question.decision_key == share.key
    assert all(turn.question.decision_key != share.key for turn in first_answered.turns)
    assert "Settled by the user" in llm.calls[6].user
    assert "Allow" in llm.calls[6].user

    completed, _report = submit_answer_and_continue(
        llm,
        first_answered,
        answer_kind=AnswerKind.OPTION,
        raw_answer="Disallow",
        selected_option_id="o2",
    )

    assert completed.phase is Phase.COMPLETE
    assert completed.stop_reason is StopReason.NO_UNRESOLVED
    assert completed.decisions[save.key].status is DecisionStatus.RESOLVED_BY_USER
    assert completed.decisions[save.key].chosen_outcome_id == "o1"
    assert completed.decisions[share.key].status is DecisionStatus.RESOLVED_BY_USER
    assert completed.decisions[share.key].chosen_outcome_id == "o2"
    assert len(completed.turns) == 2


def test_last_allowed_answer_still_reanalyses_and_preserves_new_unresolved_behavior():
    requirement = "Members can save playlists and share playlists."
    save = playlist_decision("a_save_policy", "save playlists", "Who can save playlists")
    share = playlist_decision("b_share_policy", "share playlists", "Who can share playlists")
    llm = FakeLLM(
        [
            AnalysisProposal.from_candidates([save]),
            *materiality_responses(save.key),
            QuestionTextProposal(text="Who can save playlists?"),
            # This decision appears only during reanalysis after the sole
            # permitted answer. It must be audited and carried to finalisation.
            AnalysisProposal.from_candidates([share]),
            *materiality_responses(share.key),
            simple_final_spec(requirement, unresolved_key=share.key),
        ]
    )

    waiting = invoke_workflow_graph(
        llm, create_session(requirement, question_budget=1), auto_finalise=False
    )["session"]
    completed, report = submit_answer_and_continue(
        llm,
        waiting,
        answer_kind=AnswerKind.OPTION,
        raw_answer="Allow",
        selected_option_id="o1",
    )

    assert completed.phase is Phase.COMPLETE
    assert completed.stop_reason is StopReason.BUDGET_EXHAUSTED
    assert completed.decisions[save.key].status is DecisionStatus.RESOLVED_BY_USER
    assert completed.decisions[share.key].status is DecisionStatus.UNRESOLVED
    assert completed.final_spec is not None
    assert completed.final_spec.acceptance_criteria[0].decision_keys == (share.key,)
    assert report.question_key is None
    assert llm.calls[-1].schema_name == "FinalSpecProposal"


def test_invalid_or_missing_answer_fields_fail_before_reanalysis():
    requirement = "Members can save playlists."
    candidate = playlist_decision(
        "save_policy", "save playlists", "Who can save playlists"
    )
    setup_llm = FakeLLM(
        [
            AnalysisProposal.from_candidates([candidate]),
            *materiality_responses(candidate.key),
            QuestionTextProposal(text="Who can save playlists?"),
        ]
    )
    waiting = invoke_workflow_graph(
        setup_llm, create_session(requirement), auto_finalise=False
    )["session"]

    invalid_llm = FakeLLM([])
    with pytest.raises(ValueError, match="not one of the options"):
        submit_answer(
            invalid_llm,
            waiting,
            answer_kind=AnswerKind.OPTION,
            raw_answer="Not an option",
            selected_option_id="o9",
        )
    with pytest.raises(ValueError, match="requires an answer to resume"):
        invoke_workflow_graph(
            invalid_llm, waiting, auto_finalise=False, raw_answer="5 attempts"
        )
    assert invalid_llm.calls == []
