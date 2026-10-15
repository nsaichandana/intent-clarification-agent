
import pytest

from app.schemas import (
    AnswerKind,
    AnswerMode,
    Category,
    Decision,
    DecisionStatus,
    DecisionType,
    EvidenceSource,
    EvidenceVerdict,
    ImpactLevel,
    Outcome,
    Phase,
    Question,
    QuestionOption,
    create_session,
)
from app.stages.apply_answer import apply_answer


def make_pending_session(answer_mode=AnswerMode.PICK):
    session = create_session("Users can delete their posts.")

    decision = Decision(
        key="post_deletion",
        anchor="delete their posts",
        category=Category.RULE,
        decision_type=(
            DecisionType.CHOICE
            if answer_mode is AnswerMode.PICK
            else DecisionType.VALUE
        ),
        summary="What happens when a post is deleted",
        divergence_scenario="A user deletes a post and its later availability differs.",
        outcomes=(
            (
                Outcome(
                    id="o1",
                    label="Delete permanently",
                    effect_in_scenario="The post cannot be recovered.",
                ),
                Outcome(
                    id="o2",
                    label="Allow recovery",
                    effect_in_scenario="The post can be recovered.",
                ),
            )
            if answer_mode is AnswerMode.PICK
            else ()
        ),
        parameter_name="recovery period" if answer_mode is AnswerMode.VALUE_INPUT else "",
        parameter_unit="days" if answer_mode is AnswerMode.VALUE_INPUT else "",
        evidence=None,
        evidence_verdict=EvidenceVerdict.NONE_FOUND,
        is_material=True,
        impact_level=ImpactLevel.HIGH,
        status=DecisionStatus.UNRESOLVED,
    )

    question = Question(
        decision_key=decision.key,
        text=(
            "What should happen when a post is deleted?"
            if answer_mode is AnswerMode.PICK
            else "How many days should recovery be allowed?"
        ),
        answer_mode=answer_mode,
        options=(
            (
                QuestionOption(id="o1", label="Delete permanently"),
                QuestionOption(id="o2", label="Allow recovery"),
            )
            if answer_mode is AnswerMode.PICK
            else ()
        ),
        allow_custom=True,
    )

    decisions = {decision.key: decision}
    return session.with_changes(
        decisions=decisions,
        pending_question=question,
        phase=Phase.AWAITING_ANSWER,
    )


def test_valid_option_answer_resolves_decision_and_records_turn():
    session = make_pending_session()

    updated = apply_answer(
        session,
        answer_kind=AnswerKind.OPTION,
        selected_option_id="o1",
        raw_answer="Delete permanently",
    )

    assert updated.decisions["post_deletion"].status is DecisionStatus.RESOLVED_BY_USER
    assert updated.decisions["post_deletion"].chosen_outcome_id == "o1"
    assert len(updated.turns) == 1
    assert updated.turns[0].raw_answer == "Delete permanently"
    assert updated.pending_question is None
    assert updated.phase is Phase.ANALYSING
    assert updated.decisions["post_deletion"].evidence.source is EvidenceSource.USER_ANSWER


def test_valid_custom_text_answer_is_recorded():
    session = make_pending_session()

    updated = apply_answer(
        session,
        answer_kind=AnswerKind.CUSTOM_TEXT,
        raw_answer="Move the post to a temporary archive.",
    )

    decision = updated.decisions["post_deletion"]
    assert decision.status is DecisionStatus.RESOLVED_BY_USER
    assert decision.resolved_value == "Move the post to a temporary archive."
    assert decision.chosen_outcome_id is None
    assert updated.turns[0].answer_kind is AnswerKind.CUSTOM_TEXT


def test_valid_value_answer_is_recorded():
    session = make_pending_session(AnswerMode.VALUE_INPUT)

    updated = apply_answer(
        session,
        answer_kind=AnswerKind.VALUE,
        raw_answer="30",
    )

    decision = updated.decisions["post_deletion"]
    assert decision.status is DecisionStatus.RESOLVED_BY_USER
    assert decision.resolved_value == "30"
    assert updated.turns[0].answer_kind is AnswerKind.VALUE


def test_invalid_option_id_is_rejected():
    session = make_pending_session()

    with pytest.raises(ValueError, match="not one of the options"):
        apply_answer(
            session,
            answer_kind=AnswerKind.OPTION,
            selected_option_id="o9",
            raw_answer="Unknown option",
        )


def test_wrong_answer_type_is_rejected():
    session = make_pending_session()

    with pytest.raises(ValueError, match="requires a VALUE_INPUT question"):
        apply_answer(
            session,
            answer_kind=AnswerKind.VALUE,
            raw_answer="30",
        )


def test_empty_answer_is_rejected():
    session = make_pending_session()

    with pytest.raises(ValueError, match="must not be empty"):
        apply_answer(
            session,
            answer_kind=AnswerKind.OPTION,
            selected_option_id="o1",
            raw_answer="   ",
        )


def test_original_session_remains_unchanged():
    session = make_pending_session()

    updated = apply_answer(
        session,
        answer_kind=AnswerKind.OPTION,
        selected_option_id="o1",
        raw_answer="Delete permanently",
    )

    assert session.phase is Phase.AWAITING_ANSWER
    assert session.pending_question is not None
    assert session.turns == ()
    assert session.decisions["post_deletion"].status is DecisionStatus.UNRESOLVED

    assert updated.phase is Phase.ANALYSING
    assert len(updated.turns) == 1
