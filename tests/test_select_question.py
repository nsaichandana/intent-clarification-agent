
import pytest

from app.llm.fake import FakeLLM
from app.schemas import (
    AnswerMode,
    Category,
    Decision,
    DecisionStatus,
    DecisionType,
    EvidenceVerdict,
    ImpactLevel,
    Outcome,
    Phase,
    create_session,
)
from app.stages.select_question import (
    QuestionTextProposal,
    run_question_selection,
)


def unresolved_choice(
    key: str,
    impact: ImpactLevel,
) -> Decision:
    return Decision(
        key=key,
        anchor="delete their posts",
        category=Category.RULE,
        decision_type=DecisionType.CHOICE,
        summary=f"How {key} should behave",
        divergence_scenario="A user deletes a post.",
        outcomes=(
            Outcome(
                id="o1",
                label="Reversible deletion",
                effect_in_scenario="The post can be restored.",
            ),
            Outcome(
                id="o2",
                label="Permanent deletion",
                effect_in_scenario="The post cannot be restored.",
            ),
        ),
        evidence_verdict=EvidenceVerdict.NONE_FOUND,
        status=DecisionStatus.UNRESOLVED,
        is_material=True,
        impact_level=impact,
        impact_reason="The alternatives produce different user-visible results.",
    )


def unresolved_value(
    key: str,
    impact: ImpactLevel = ImpactLevel.MEDIUM,
) -> Decision:
    return Decision(
        key=key,
        anchor="failed login attempts",
        category=Category.BOUNDARY,
        decision_type=DecisionType.VALUE,
        summary="How many failed attempts trigger account locking",
        divergence_scenario="A user repeatedly enters an incorrect password.",
        parameter_name="failed login threshold",
        parameter_unit="attempts",
        evidence_verdict=EvidenceVerdict.NONE_FOUND,
        status=DecisionStatus.UNRESOLVED,
        is_material=True,
        impact_level=impact,
        impact_reason="The threshold changes when the account is locked.",
    )


def test_selects_highest_impact_unresolved_decision():
    session = create_session("Users can delete their posts.")
    decisions = {
        "medium_decision": unresolved_choice(
            "medium_decision", ImpactLevel.MEDIUM
        ),
        "high_decision": unresolved_choice(
            "high_decision", ImpactLevel.HIGH
        ),
    }
    session = session.with_changes(decisions=decisions)
    llm = FakeLLM([
        QuestionTextProposal(text="Should deletion be reversible or permanent?")
    ])

    updated, question = run_question_selection(llm, session)

    assert question.decision_key == "high_decision"
    assert updated.pending_question == question
    assert updated.phase is Phase.AWAITING_ANSWER
    assert len(llm.calls) == 1


def test_choice_question_uses_decision_outcomes():
    session = create_session("Users can delete their posts.")
    decision = unresolved_choice("post_deletion", ImpactLevel.HIGH)
    session = session.with_changes(
        decisions={decision.key: decision}
    )
    llm = FakeLLM([
        QuestionTextProposal(text="Should deletion be reversible or permanent?")
    ])

    updated, question = run_question_selection(llm, session)

    assert question.answer_mode is AnswerMode.PICK
    assert [option.id for option in question.options] == ["o1", "o2"]
    assert [option.label for option in question.options] == [
        "Reversible deletion",
        "Permanent deletion",
    ]
    assert question.allow_custom is True
    assert updated.phase is Phase.AWAITING_ANSWER


def test_value_question_has_no_predefined_options():
    session = create_session("Accounts are locked after failed login attempts.")
    decision = unresolved_value("login_threshold")
    session = session.with_changes(
        decisions={decision.key: decision}
    )
    llm = FakeLLM([
        QuestionTextProposal(text="How many failed attempts should trigger a lock?")
    ])

    updated, question = run_question_selection(llm, session)

    assert question.answer_mode is AnswerMode.VALUE_INPUT
    assert question.options == ()
    assert question.allow_custom is True
    assert updated.pending_question == question


def test_selection_fails_when_no_unresolved_decisions_exist():
    session = create_session("Users can delete their posts.")
    llm = FakeLLM([])

    with pytest.raises(ValueError, match="no unresolved decisions"):
        run_question_selection(llm, session)

    assert len(llm.calls) == 0
