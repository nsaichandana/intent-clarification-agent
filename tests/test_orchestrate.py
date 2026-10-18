
import pytest

from app.llm.fake import FakeLLM
from app.schemas import (
    AnalysisProposal,
    AnswerKind,
    AnswerMode,
    CandidateProposal,
    Category,
    Decision,
    DecisionStatus,
    DecisionType,
    Evidence,
    EvidenceSource,
    EvidenceVerdict,
    EvidenceClaim,
    ImpactClaim,
    ImpactLevel,
    Layer,
    Outcome,
    OutcomeProposal,
    Phase,
    Question,
    QuestionOption,
    StopReason,
    Turn,
    create_session,
)
from app.stages.orchestrate import run_orchestration, submit_answer
from app.stages.select_question import QuestionTextProposal


def choice_candidate() -> CandidateProposal:
    return CandidateProposal(
        anchor="delete their posts",
        key="post_deletion_semantics",
        category=Category.STATE,
        decision_type=DecisionType.CHOICE,
        layer=Layer.BEHAVIOUR,
        summary="Whether deletion can be undone",
        divergence_scenario="A user deletes a post and later wants it back",
        outcomes=[
            OutcomeProposal(
                label="Reversible",
                effect_in_scenario="The user can restore the post",
            ),
            OutcomeProposal(
                label="Permanent",
                effect_in_scenario="The user cannot restore the post",
            ),
        ],
    )


def test_orchestration_rejects_session_not_in_analysing_phase():
    session = create_session("Users can delete their posts.")
    session = session.with_changes(
        phase=Phase.FINALISING,
        stop_reason=StopReason.NO_UNRESOLVED,
    )

    with pytest.raises(ValueError, match="needs phase ANALYSING"):
        run_orchestration(FakeLLM([]), session)


def test_orchestration_finalises_when_analysis_finds_no_candidates():
    llm = FakeLLM([
        AnalysisProposal.from_candidates([]),
    ])
    session = create_session("Users can delete their posts.")

    updated, report = run_orchestration(llm, session)

    assert updated.phase is Phase.FINALISING
    assert updated.stop_reason is StopReason.NO_UNRESOLVED
    assert updated.decisions == {}
    assert report.question_key is None
    assert len(llm.calls) == 1


def test_explicit_permanent_deletion_rejections_leave_workflow_without_question():
    confirmation = CandidateProposal(
        anchor="permanently delete their posts",
        key="post_deletion_confirmation",
        category=Category.STATE,
        decision_type=DecisionType.CHOICE,
        layer=Layer.BEHAVIOUR,
        summary="Confirmation before deletion",
        divergence_scenario="A user deletes a post",
        outcomes=[
            OutcomeProposal(label="Confirm", effect_in_scenario="The user confirms deletion"),
            OutcomeProposal(label="Immediate", effect_in_scenario="The post is deleted immediately"),
        ],
    )
    trigger = CandidateProposal(
        anchor="permanently delete their posts",
        key="post_deletion_triggers",
        category=Category.FAILURE,
        decision_type=DecisionType.VALUE,
        layer=Layer.BEHAVIOUR,
        summary="How many attempts trigger permanent deletion",
        divergence_scenario="A user attempts deletion repeatedly",
        parameter_name="deletion attempts",
        parameter_unit="attempts",
    )
    llm = FakeLLM([AnalysisProposal.from_candidates([confirmation, trigger])])

    updated, report = run_orchestration(
        llm, create_session("Users can permanently delete their posts.")
    )

    assert updated.decisions == {}
    assert updated.phase is Phase.FINALISING
    assert updated.stop_reason is StopReason.NO_UNRESOLVED
    assert updated.pending_question is None
    assert report.question_key is None
    assert len(updated.rejected) == 2
    assert len(llm.calls) == 1


def test_orchestration_audits_candidate_and_selects_question():
    llm = FakeLLM([
        AnalysisProposal.from_candidates([choice_candidate()]),
        EvidenceClaim(
            decision_key="post_deletion_semantics",
            quote=None,
            excludes_others=False,
        ),
        ImpactClaim(
            decision_key="post_deletion_semantics",
            material=True,
            level=ImpactLevel.HIGH,
            reason="The alternatives produce different user-visible behaviour.",
        ),
        QuestionTextProposal(
            text="Should deletion be reversible or permanent?"
        ),
    ])
    session = create_session("Users can delete their posts.")

    updated, report = run_orchestration(llm, session)

    decision = updated.decisions["post_deletion_semantics"]

    assert decision.status is DecisionStatus.UNRESOLVED
    assert updated.phase is Phase.AWAITING_ANSWER
    assert updated.pending_question is not None
    assert updated.pending_question.decision_key == "post_deletion_semantics"
    assert report.audited_keys == ("post_deletion_semantics",)
    assert report.question_key == "post_deletion_semantics"
    assert len(llm.calls) == 4


def test_submit_answer_resolves_decision_and_resumes_orchestration():
    llm = FakeLLM([
        AnalysisProposal.from_candidates([choice_candidate()]),
        EvidenceClaim(
            decision_key="post_deletion_semantics",
            quote=None,
            excludes_others=False,
        ),
        ImpactClaim(
            decision_key="post_deletion_semantics",
            material=True,
            level=ImpactLevel.HIGH,
            reason="The alternatives produce different user-visible behaviour.",
        ),
        QuestionTextProposal(
            text="Should deletion be reversible or permanent?"
        ),
        AnalysisProposal.from_candidates([]),
    ])

    session = create_session("Users can delete their posts.")
    awaiting, _ = run_orchestration(llm, session)

    question = awaiting.pending_question
    assert question is not None
    assert question.options

    selected_option = question.options[0]

    updated, _ = submit_answer(
        llm,
        awaiting,
        answer_kind=AnswerKind.OPTION,
        raw_answer=selected_option.label,
        selected_option_id=selected_option.id,
    )

    decision = updated.decisions["post_deletion_semantics"]

    assert decision.status is DecisionStatus.RESOLVED_BY_USER
    assert decision.chosen_outcome_id == selected_option.id
    assert decision.evidence is not None
    assert decision.evidence.quote == selected_option.label
    assert len(updated.turns) == 1
    assert updated.turns[0].raw_answer == selected_option.label
    assert updated.pending_question is None
    assert updated.phase is Phase.FINALISING
    assert updated.stop_reason is StopReason.NO_UNRESOLVED





def test_orchestration_finalises_when_question_budget_is_exhausted():
    session = create_session(
        "Users can delete their posts.",
        question_budget=1,
    )

    candidate = choice_candidate()
    outcomes = tuple(
        Outcome(
            id=f"o{i}",
            label=item.label,
            effect_in_scenario=item.effect_in_scenario,
        )
        for i, item in enumerate(candidate.outcomes, start=1)
    )

    previous_question = Question(
        decision_key=candidate.key,
        text="Should deletion be reversible or permanent?",
        answer_mode=AnswerMode.PICK,
        options=tuple(
            QuestionOption(id=outcome.id, label=outcome.label)
            for outcome in outcomes
        ),
    )

    # Decision 1: already resolved by the user's previous answer.
    resolved_decision = Decision(
        key=candidate.key,
        anchor=candidate.anchor,
        category=candidate.category,
        decision_type=candidate.decision_type,
        summary=candidate.summary,
        divergence_scenario=candidate.divergence_scenario,
        outcomes=outcomes,
        status=DecisionStatus.RESOLVED_BY_USER,
        chosen_outcome_id=outcomes[0].id,
        resolved_value=None,
        evidence=Evidence(
            quote=outcomes[0].label,
            source=EvidenceSource.USER_ANSWER,
        ),
        evidence_verdict=None,
        is_material=True,
        impact_level=ImpactLevel.HIGH,
    )

    # Decision 2: still unresolved, but no questions remain in the budget.
    unresolved_key = "post_restore_permissions"
    unresolved_decision = Decision(
        key=unresolved_key,
        anchor="delete their posts",
        category=candidate.category,
        decision_type=candidate.decision_type,
        summary="Permissions after restoring a deleted post",
        divergence_scenario=(
            "A user restores a deleted post and another user "
            "tries to access it."
        ),
        outcomes=outcomes,
        status=DecisionStatus.UNRESOLVED,
        evidence=None,
        evidence_verdict=EvidenceVerdict.NONE_FOUND,
        is_material=True,
        impact_level=ImpactLevel.HIGH,
    )

    session = session.with_changes(
        decisions={
            resolved_decision.key: resolved_decision,
            unresolved_decision.key: unresolved_decision,
        },
        turns=(
            Turn(
                index=1,
                question=previous_question,
                answer_kind=AnswerKind.OPTION,
                selected_option_id=outcomes[0].id,
                raw_answer=outcomes[0].label,
            ),
        ),
    )

    llm = FakeLLM([])

    updated, report = run_orchestration(llm, session)

    assert updated.phase is Phase.FINALISING
    assert updated.stop_reason is StopReason.BUDGET_EXHAUSTED
    assert updated.pending_question is None
    assert report.question_key is None
    assert report.analysis_passes == 0
    assert report.audited_keys == ()
    assert len(updated.turns) == 1
    assert (
        updated.decisions[unresolved_key].status
        is DecisionStatus.UNRESOLVED
    )
    assert len(llm.calls) == 0
