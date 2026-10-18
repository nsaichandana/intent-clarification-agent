
import pytest

from app.llm.fake import FakeLLM
from app.schemas import (
    AnswerKind,
    AnswerMode,
    Category,
    Decision,
    DecisionStatus,
    DecisionType,
    EvidenceVerdict,
    ImpactLevel,
    Outcome,
    Phase,
    Question,
    create_session,
)
from app.stages.select_question import (
    QuestionTextProposal,
    run_question_selection,
)
from app.stages.apply_answer import apply_answer


LOCKOUT_REQUIREMENT = "The system should lock an account after failed login attempts."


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


def unresolved_lockout_decisions():
    threshold = unresolved_value(
        "failed_login_attempts_threshold", ImpactLevel.LOW
    ).with_changes(
        summary="How many failed login attempts trigger the account lock",
        parameter_name="number of failed login attempts before lock",
    )
    duration = unresolved_value("account_lock_duration", ImpactLevel.HIGH).with_changes(
        anchor="lock an account",
        summary="How long an account remains locked",
        parameter_name="account lock duration",
        parameter_unit="minutes",
    )
    return threshold, duration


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

def test_equal_impact_selection_is_independent_of_insertion_order():
    session = create_session("Users can delete their posts.")

    first = unresolved_choice("z_decision", ImpactLevel.MEDIUM)
    second = unresolved_choice("a_decision", ImpactLevel.MEDIUM)

    llm_first = FakeLLM([
        QuestionTextProposal(text="Question about the selected decision?")
    ])
    session_first = session.with_changes(
        decisions={
            first.key: first,
            second.key: second,
        }
    )
    _, question_first = run_question_selection(llm_first, session_first)

    llm_second = FakeLLM([
        QuestionTextProposal(text="Question about the selected decision?")
    ])
    session_second = session.with_changes(
        decisions={
            second.key: second,
            first.key: first,
        }
    )
    _, question_second = run_question_selection(llm_second, session_second)

    assert question_first.decision_key == question_second.decision_key


def test_failed_login_trigger_threshold_precedes_lock_duration():
    threshold, duration = unresolved_lockout_decisions()
    session = create_session(LOCKOUT_REQUIREMENT).with_changes(
        decisions={duration.key: duration, threshold.key: threshold}
    )
    llm = FakeLLM([
        QuestionTextProposal(
            text="How many failed login attempts should trigger the account lock?"
        )
    ])

    _, question = run_question_selection(llm, session)

    assert question.decision_key == threshold.key
    assert question.answer_mode is AnswerMode.VALUE_INPUT
    assert "minutes" not in llm.calls[0].user


def test_lock_duration_is_selected_after_threshold_is_answered():
    threshold, duration = unresolved_lockout_decisions()
    session = create_session(LOCKOUT_REQUIREMENT).with_changes(
        decisions={threshold.key: threshold, duration.key: duration},
        pending_question=Question(
            decision_key=threshold.key,
            text="How many failed login attempts should trigger the account lock?",
            answer_mode=AnswerMode.VALUE_INPUT,
            options=(),
        ),
        phase=Phase.AWAITING_ANSWER,
    )
    answered = apply_answer(
        session,
        answer_kind=AnswerKind.VALUE,
        raw_answer="5 failed login attempts",
    )
    llm = FakeLLM([
        QuestionTextProposal(text="How long should the account remain locked?")
    ])

    _, question = run_question_selection(llm, answered)

    assert answered.decisions[threshold.key].resolved_value == "5 failed login attempts"
    assert question.decision_key == duration.key
    assert question.answer_mode is AnswerMode.VALUE_INPUT
    assert "5 failed login attempts" not in llm.calls[0].user
