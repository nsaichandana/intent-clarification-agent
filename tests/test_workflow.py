
from app.llm.fake import FakeLLM

from app.schemas import (
    AcceptanceCriterion,
    AnalysisProposal,
    AnswerKind,
    AnswerMode,
    Decision,
    DecisionStatus,
    Evidence,
    EvidenceSource,
    EvidenceVerdict,
    Outcome,
    Category,
    DecisionType,
    Layer,
    EvidenceClaim,
    ImpactClaim,
    ImpactLevel,
    Phase,
    Question,
    QuestionOption,
    StopReason,
    Turn,
    VerificationScenario,
    create_session,
)

from app.stages.finalise import FinalSpecProposal
from app.stages.orchestrate import (
    run_workflow,
    submit_answer_and_continue,
)
from app.stages.select_question import QuestionTextProposal


def valid_final_spec() -> FinalSpecProposal:
    return FinalSpecProposal(
        requirement_statement="Users can delete their posts.",
        acceptance_criteria=[
            {
                "id": "AC-1",
                "text": "A user can delete their own post.",
            }
        ],
        scenarios=[
            {
                "id": "VS-1",
                "title": "Delete a post",
                "given": "A user has an existing post.",
                "when": "The user deletes the post.",
                "then": "The post is no longer available as an active post.",
            }
        ],
    )


def test_workflow_completes_when_no_clarification_is_needed():
    llm = FakeLLM([
        AnalysisProposal.from_candidates([]),
        valid_final_spec(),
    ])
    session = create_session("Users can delete their posts.")

    updated, report = run_workflow(llm, session)

    assert updated.phase is Phase.COMPLETE
    assert updated.stop_reason is StopReason.NO_UNRESOLVED
    assert updated.final_spec is not None
    assert updated.final_spec.requirement_statement == (
        "Users can delete their posts."
    )
    assert len(updated.final_spec.acceptance_criteria) == 1
    assert len(updated.final_spec.scenarios) == 1
    assert report.question_key is None
    assert llm.calls[-1].schema_name == "FinalSpecProposal"


def test_workflow_waits_for_clarification_before_finalising():
    from tests.test_orchestrate import choice_candidate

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

    updated, report = run_workflow(llm, session)

    assert updated.phase is Phase.AWAITING_ANSWER
    assert updated.pending_question is not None
    assert updated.final_spec is None
    assert report.question_key == "post_deletion_semantics"
    assert all(
        call.schema_name != "FinalSpecProposal"
        for call in llm.calls
    )


def test_submit_answer_and_continue_completes_workflow():
    from tests.test_orchestrate import choice_candidate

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
        valid_final_spec(),
    ])
    session = create_session("Users can delete their posts.")

    awaiting, _ = run_workflow(llm, session)

    assert awaiting.phase is Phase.AWAITING_ANSWER
    question = awaiting.pending_question
    assert question is not None
    assert question.options

    selected_option = question.options[0]

    updated, _ = submit_answer_and_continue(
        llm,
        awaiting,
        answer_kind=AnswerKind.OPTION,
        raw_answer=selected_option.label,
        selected_option_id=selected_option.id,
    )

    assert updated.phase is Phase.COMPLETE
    assert updated.final_spec is not None
    assert updated.stop_reason is StopReason.NO_UNRESOLVED
    assert len(updated.turns) == 1
    assert (
        updated.decisions["post_deletion_semantics"].chosen_outcome_id
        == selected_option.id
    )
    assert llm.calls[-1].schema_name == "FinalSpecProposal"

def test_workflow_finalises_when_question_budget_is_exhausted():
    from tests.test_orchestrate import choice_candidate
    from app.schemas import (
        Decision,
        DecisionStatus,
        Evidence,
        EvidenceSource,
        EvidenceVerdict,
        Outcome,
        Category,
        DecisionType,
        Layer,
    )
    from app.stages.orchestrate import _finalise_if_ready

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

    # This decision has already been answered by the user.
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

    # A second decision remains unresolved because the question budget
    # has been exhausted.
    unresolved_key = "post_restore_permissions"
    unresolved_decision = Decision(
        key=unresolved_key,
        anchor=candidate.anchor,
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

    previous_question = Question(
        decision_key=candidate.key,
        text="Should deletion be reversible or permanent?",
        answer_mode=AnswerMode.PICK,
        options=tuple(
            QuestionOption(id=o.id, label=o.label)
            for o in outcomes
        ),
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
        phase=Phase.FINALISING,
        stop_reason=StopReason.BUDGET_EXHAUSTED,
    )

    llm = FakeLLM([
        FinalSpecProposal(
            requirement_statement="Users can delete their posts.",
            acceptance_criteria=[
                AcceptanceCriterion(
                    id="AC-1",
                    text=(
                            "Users can delete their posts; the behaviour for post_restore_permissions "
                        "remains unspecified until clarification."
                    ),
                    decision_keys=("post_restore_permissions",),
                )
            ],
            scenarios=[
                VerificationScenario(
                    id="VS-1",
                    title="Delete a post",
                    given="A user has an existing post.",
                    when="The user deletes the post.",
                    then=(
                        "The behaviour associated with post_restore_permissions "
                        "remains unspecified until clarification."
                    ),
                    decision_keys=("post_restore_permissions",),
                )
            ],
        )
    ])
    updated = _finalise_if_ready(llm, session)

    assert updated.phase is Phase.COMPLETE
    assert updated.stop_reason is StopReason.BUDGET_EXHAUSTED
    assert updated.final_spec is not None
    assert (
        updated.decisions[unresolved_key].status
        is DecisionStatus.UNRESOLVED
    )
    assert len(llm.calls) == 1

