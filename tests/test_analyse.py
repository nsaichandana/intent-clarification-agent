"""Tests for the analysis stage (Step 3). A FakeLLM stands in for the model."""

import json
import re

import pytest

from app.llm import FakeLLM, LLMOutputError
from app.prompts.analyse import SYSTEM_PROMPT
from app.schemas import (
    AnalysisProposal,
    AnswerKind,
    AnswerMode,
    CandidateProposal,
    Category,
    Decision,
    DecisionStatus,
    DecisionType,
    EvidenceVerdict,
    ImpactLevel,
    Layer,
    OutcomeProposal,
    Phase,
    Question,
    QuestionOption,
    RequirementInput,
    Turn,
    create_session,
)
from app.stages.analyse import analyse, build_user_prompt, run_analysis
from app.validators import convert_candidates

DELETE = "Users can delete their posts."
LOCKOUT = "The system should lock an account after failed login attempts."
RESET = "Users can reset their password."


def choice_candidate(key="post_deletion_semantics", anchor="delete their posts", **overrides) -> CandidateProposal:
    data = dict(
        anchor=anchor,
        key=key,
        category=Category.STATE,
        decision_type=DecisionType.CHOICE,
        layer=Layer.BEHAVIOUR,
        summary=f"Behaviour of {key.replace('_', ' ')}",
        divergence_scenario="A user changes their mind afterwards",
        outcomes=[
            OutcomeProposal(label="Reversible", effect_in_scenario="The user can undo it"),
            OutcomeProposal(label="Final", effect_in_scenario="The user cannot undo it"),
        ],
    )
    data.update(overrides)
    return CandidateProposal(**data)


def reply(*candidates: CandidateProposal) -> AnalysisProposal:
    return AnalysisProposal.from_candidates(list(candidates))


# ---------------------------------------------------------------------------
# Basic behaviour
# ---------------------------------------------------------------------------


def test_valid_candidate_enters_state_as_a_candidate():
    llm = FakeLLM([reply(choice_candidate())])
    before = create_session(DELETE)
    after = analyse(llm, before)
    assert list(after.decisions) == ["post_deletion_semantics"]
    assert after.decisions["post_deletion_semantics"].status is DecisionStatus.CANDIDATE
    assert after.rejected == ()
    assert after.phase is Phase.ANALYSING


def test_ambiguous_deletion_candidate_is_reversible_versus_final():
    candidate = choice_candidate(
        key="post_deletion_semantics",
        summary="Whether a deleted post can be restored",
        divergence_scenario="The user changes their mind after deleting a post",
        outcomes=[
            OutcomeProposal(
                label="Recoverable",
                effect_in_scenario="The user can restore the post",
            ),
            OutcomeProposal(
                label="Final",
                effect_in_scenario="The user cannot restore the post",
            ),
        ],
    )

    after = analyse(FakeLLM([reply(candidate)]), create_session(DELETE))

    decision = after.decisions["post_deletion_semantics"]
    assert decision.decision_type is DecisionType.CHOICE
    assert [outcome.label for outcome in decision.outcomes] == ["Recoverable", "Final"]


def test_failed_login_threshold_is_a_value_with_a_verbatim_anchor():
    candidate = choice_candidate(
        key="failed_login_attempts_threshold",
        anchor="failed login attempts",
        category=Category.FAILURE,
        decision_type=DecisionType.VALUE,
        summary="Number of failed login attempts before account lock",
        parameter_name="number of failed login attempts",
        parameter_unit="attempts",
        outcomes=[],
    )

    after = analyse(FakeLLM([reply(candidate)]), create_session(LOCKOUT))

    decision = after.decisions["failed_login_attempts_threshold"]
    assert decision.decision_type is DecisionType.VALUE
    assert decision.anchor == "failed login attempts"
    assert decision.parameter_unit == "attempts"
    assert decision.outcomes == ()


def test_ambiguous_post_deletion_replaces_irrelevant_authorization_with_semantics():
    authorization = choice_candidate(
        key="post_deletion_permission",
        category=Category.AUTHORIZATION,
        summary="Who can delete their own posts",
        outcomes=[
            OutcomeProposal(label="Only the creator", effect_in_scenario="Only the creator can delete"),
            OutcomeProposal(label="Anyone", effect_in_scenario="Anyone can delete a post"),
        ],
    )

    after = analyse(FakeLLM([reply(authorization)]), create_session(DELETE))

    decision = after.decisions["post_deletion_semantics"]
    assert decision.anchor == "delete their posts"
    assert decision.category is Category.STATE
    assert [outcome.label for outcome in decision.outcomes] == ["Recoverable", "Final"]
    assert not any("permission" in key for key in after.decisions)


def test_relevant_deletion_candidate_repairs_only_to_an_exact_source_anchor():
    semantic = choice_candidate(
        key="post_deletion_semantics",
        anchor="users_can_delete_posts",
        summary="Whether deletion is reversible",
        outcomes=[
            OutcomeProposal(label="Recoverable", effect_in_scenario="The user can restore the post"),
            OutcomeProposal(label="Final", effect_in_scenario="The user cannot restore the post"),
        ],
    )
    after = analyse(FakeLLM([reply(semantic)]), create_session(DELETE))
    assert after.decisions["post_deletion_semantics"].anchor == "delete their posts"


def test_explicit_permanent_deletion_does_not_gain_a_deterministic_candidate():
    confirmation = choice_candidate(
        key="post_deletion_confirmation",
        anchor="permanently delete their posts",
        summary="Whether confirmation is required",
        outcomes=[
            OutcomeProposal(label="Confirm", effect_in_scenario="The user confirms before deletion"),
            OutcomeProposal(label="No prompt", effect_in_scenario="Deletion happens immediately"),
        ],
    )
    trigger = choice_candidate(
        key="post_deletion_triggers",
        anchor="permanently delete their posts",
        decision_type=DecisionType.VALUE,
        summary="How many attempts trigger permanent deletion",
        parameter_name="deletion attempts",
        parameter_unit="attempts",
        outcomes=[],
    )

    after = analyse(
        FakeLLM([reply(confirmation, trigger)]),
        create_session("Users can permanently delete their posts."),
    )

    assert after.decisions == {}
    reasons = [reason for item in after.rejected for reason in item.reasons]
    assert any("confirmation behavior is unsupported" in reason for reason in reasons)
    assert any("deletion trigger or count is unsupported" in reason for reason in reasons)


def test_lockout_threshold_replaces_bad_anchor_and_choice_with_grounded_value():
    malformed_value = choice_candidate(
        key="account_lock_threshold",
        anchor="lock_account_after_failed_attempts",
        category=Category.FAILURE,
        decision_type=DecisionType.VALUE,
        summary="How many failed login attempts trigger account lock",
        parameter_name="threshold",
        parameter_unit="login attempts",
        outcomes=[],
    )
    malformed_choice = choice_candidate(
        key="account_lock_threshold",
        anchor="lock_account_after_failed_attempts",
        category=Category.FAILURE,
        summary="How many failed login attempts trigger account lock",
    )

    after = analyse(
        FakeLLM([reply(malformed_choice, malformed_value)]),
        create_session(LOCKOUT),
    )

    decision = after.decisions["account_lock_threshold"]
    assert decision.anchor == "failed login attempts"
    assert decision.decision_type is DecisionType.VALUE
    assert decision.parameter_unit == "attempts"
    assert decision.outcomes == ()


def test_lockout_anchor_extraction_preserves_source_case_exactly():
    requirement = "The system should lock an account after Failed Login Attempts."
    malformed = choice_candidate(
        key="account_lock_threshold",
        anchor="account_lock_threshold",
        category=Category.FAILURE,
        decision_type=DecisionType.VALUE,
        summary="How many failed login attempts trigger account lock",
        parameter_name="threshold",
        parameter_unit="attempts",
        outcomes=[],
    )
    after = analyse(FakeLLM([reply(malformed)]), create_session(requirement))
    assert after.decisions["account_lock_threshold"].anchor == "Failed Login Attempts"


def test_failed_sign_in_threshold_variant_is_repaired_to_verbatim_source():
    requirement = "The service locks an account after failed sign-in attempts."
    candidate = choice_candidate(
        key="failed_sign_in_threshold",
        anchor="failed signin threshold",
        category=Category.FAILURE,
        decision_type=DecisionType.VALUE,
        summary="Number of failed sign-in attempts before account lock",
        parameter_name="number of failed sign-in attempts",
        parameter_unit="attempts",
        outcomes=[],
    )

    after = analyse(FakeLLM([reply(candidate)]), create_session(requirement))

    assert after.decisions["failed_sign_in_threshold"].anchor == "failed sign-in attempts"
    assert after.decisions["failed_sign_in_threshold"].decision_type is DecisionType.VALUE


def test_explicit_cancellation_fee_conflict_is_created_from_verbatim_clause():
    requirement = (
        "Build an equipment rental app. Customers can reserve available equipment "
        "and receive pickup instructions by email. The policy says customers may "
        "cancel any rental without a fee up to pickup time, but it also says "
        "cancellation fees apply to all cancellations."
    )

    after = analyse(FakeLLM([reply()]), create_session(requirement))

    decision = after.decisions["cancellation_fee_policy_conflict"]
    assert decision.anchor == "cancellation fees apply to all cancellations"
    assert decision.decision_type is DecisionType.CHOICE
    assert {outcome.label for outcome in decision.outcomes} == {
        "Fee-free until pickup", "Fee on every cancellation"
    }


def test_cancellation_fee_may_apply_creates_condition_decision():
    requirement = "Cancellation fees may apply."

    after = analyse(FakeLLM([reply()]), create_session(requirement))

    decision = after.decisions["cancellation_fee_condition"]
    assert decision.anchor == "Cancellation fees may apply"
    assert decision.decision_type is DecisionType.CHOICE
    assert any("not charged" in o.effect_in_scenario for o in decision.outcomes)


def test_may_charge_cancellation_fee_creates_grounded_condition_decision():
    requirement = "The system may charge a cancellation fee."

    after = analyse(FakeLLM([reply()]), create_session(requirement))

    decision = after.decisions["cancellation_fee_condition"]
    assert decision.anchor == "The system may charge a cancellation fee"
    assert decision.decision_type is DecisionType.CHOICE
    assert {outcome.label for outcome in decision.outcomes} == {"Fee applies", "No fee applies"}


def test_may_charge_fee_with_explicit_condition_does_not_create_duplicate_decision():
    requirement = "The system may charge a cancellation fee only when cancelled within 2 hours."

    after = analyse(FakeLLM([reply()]), create_session(requirement))

    assert "cancellation_fee_condition" not in after.decisions


def test_refund_form_is_clarified_when_approved_return_form_is_unspecified():
    requirement = "The shop provides a refund for an approved return."

    after = analyse(FakeLLM([reply()]), create_session(requirement))

    decision = after.decisions["approved_return_refund_method"]
    assert decision.anchor == "refund for an approved return"
    assert {outcome.label for outcome in decision.outcomes} == {
        "Original payment method", "Store credit"
    }


def test_reminder_lead_time_uses_exact_source_anchor_and_not_frequency():
    requirement = (
        "Build a pet grooming booking app. The app sends a reminder before each visit."
    )
    frequency_candidate = choice_candidate(
        key="reminder_frequency",
        anchor="reminder cadence",
        summary="How often reminders are sent",
        outcomes=[
            OutcomeProposal(label="Once", effect_in_scenario="One reminder is sent"),
            OutcomeProposal(label="Repeated", effect_in_scenario="Reminders are sent repeatedly"),
        ],
    )

    after = analyse(FakeLLM([reply(frequency_candidate)]), create_session(requirement))

    decision = after.decisions["appointment_reminder_lead_time"]
    assert decision.anchor == "sends a reminder before each visit"
    assert decision.decision_type is DecisionType.VALUE
    assert decision.parameter_name == "reminder lead time"
    assert "reminder_frequency" not in after.decisions


def test_file_size_candidate_repairs_to_the_exact_restriction_phrase():
    requirement = (
        "Build a design review portal. Designers can upload files. "
        "The portal restricts the size of uploaded files."
    )
    candidate = choice_candidate(
        key="maximum_upload_file_size",
        anchor="maximum size limit for uploads",
        category=Category.BOUNDARY,
        decision_type=DecisionType.VALUE,
        summary="Maximum uploaded file size",
        divergence_scenario="A designer uploads files above or below the limit and acceptance differs",
        parameter_name="maximum file size",
        parameter_unit="MB",
        outcomes=[],
    )

    after = analyse(FakeLLM([reply(candidate)]), create_session(requirement))

    assert after.decisions["maximum_upload_file_size"].anchor == "restricts the size of uploaded files"


def test_explicitly_specified_fee_reminder_refund_and_file_size_do_not_create_questions():
    requirement = (
        "Cancellation fees may apply only when an appointment is cancelled within 12 hours. "
        "The shop refunds approved returns to the original payment method. "
        "The app sends a reminder 2 hours before each visit. "
        "The portal restricts the size of uploaded files to 10MB."
    )

    after = analyse(FakeLLM([reply()]), create_session(requirement))

    assert after.decisions == {}


def test_unrelated_invalid_anchor_is_not_repaired_by_targeted_rules():
    candidate = choice_candidate(anchor="account_lock_threshold", key="password_reset_notice")
    after = analyse(FakeLLM([reply(candidate)]), create_session(RESET))
    assert after.decisions == {}
    assert len(after.rejected) == 1
    assert "anchor not found verbatim" in after.rejected[0].reasons[0]


def test_input_session_is_not_modified():
    before = create_session(DELETE)
    analyse(FakeLLM([reply(choice_candidate())]), before)
    assert before.decisions == {} and before.rejected == ()


def test_empty_reply_means_no_candidates():
    after = analyse(FakeLLM([reply()]), create_session("Staff can export the invoice list as a CSV file."))
    assert after.decisions == {} and after.rejected == ()


def test_stage_reports_what_happened():
    llm = FakeLLM([reply(choice_candidate(), choice_candidate(key="bad_one", anchor="not in text"))])
    _, report = run_analysis(llm, create_session(DELETE))
    assert report.proposed == 2
    assert report.accepted == ("post_deletion_semantics",)
    assert [r.raw_key for r in report.rejected] == ["bad_one"]


# ---------------------------------------------------------------------------
# Rejections are logged, with reasons
# ---------------------------------------------------------------------------


def test_invented_topic_without_a_grounded_anchor_is_rejected_and_logged():
    llm = FakeLLM([reply(choice_candidate(key="retention_policy", anchor="retention period for archives"))])
    after = analyse(llm, create_session(DELETE))
    assert after.decisions == {}
    assert len(after.rejected) == 1
    assert "anchor" in after.rejected[0].reasons[0]


def test_implementation_candidate_is_rejected():
    llm = FakeLLM([reply(choice_candidate(key="storage_engine", layer=Layer.IMPLEMENTATION,
                                          summary="Which database engine stores posts"))])
    after = analyse(llm, create_session(DELETE))
    assert after.decisions == {}
    assert "implementation" in after.rejected[0].reasons[0]


def test_candidate_with_a_role_the_requirement_never_names_is_rejected():
    outcomes = [
        OutcomeProposal(label="Only the author", effect_in_scenario="others refused"),
        OutcomeProposal(label="Author and administrators", effect_in_scenario="admins allowed"),
    ]
    llm = FakeLLM([reply(choice_candidate(key="post_delete_permission", category=Category.AUTHORIZATION,
                                          outcomes=outcomes))])
    after = analyse(llm, create_session(DELETE))
    assert list(after.decisions) == ["post_deletion_semantics"]
    assert any("role(s)" in reason for item in after.rejected for reason in item.reasons)


# ---------------------------------------------------------------------------
# Size caps
# ---------------------------------------------------------------------------

FIVE_KEYS = [
    "post_deletion_semantics",
    "deleted_content_visibility",
    "post_deletion_state",
    "deletion_notification_recipients",
    "bulk_deletion_limit",
]


def test_no_more_than_three_candidates_enter_state():
    llm = FakeLLM([reply(*[choice_candidate(key=k) for k in FIVE_KEYS])])
    after = analyse(llm, create_session(DELETE))
    assert list(after.decisions) == FIVE_KEYS[:3]
    assert len(after.rejected) == 2 and all("cap" in r.reasons[0] for r in after.rejected)


def test_more_than_three_outcomes_cannot_enter_state():
    four = [OutcomeProposal(label=f"Behaviour {n}", effect_in_scenario=f"effect {n}") for n in "abcd"]
    candidate = choice_candidate(
        summary="Whether deletion is reversible",
        outcomes=four,
    )
    after = analyse(FakeLLM([reply(candidate)]), create_session(DELETE))
    assert after.decisions == {}
    assert any("at most 3" in reason for reason in after.rejected[0].reasons)


def test_value_candidate_never_carries_outcomes_into_state():
    invented = [
        OutcomeProposal(label="A few failures", effect_in_scenario="locks early"),
        OutcomeProposal(label="Many failures", effect_in_scenario="locks late"),
    ]
    c = choice_candidate(key="lockout_threshold", anchor="failed login attempts", decision_type=DecisionType.VALUE,
                         category=Category.FAILURE, outcomes=invented,
                         parameter_name="failed attempts before the lock", parameter_unit="attempts")
    after = analyse(FakeLLM([reply(c)]), create_session(LOCKOUT))
    assert after.decisions["lockout_threshold"].outcomes == ()


# ---------------------------------------------------------------------------
# Isolation between requirements
# ---------------------------------------------------------------------------


def test_requirement_a_never_appears_in_requirement_bs_prompts():
    llm = FakeLLM([
        reply(choice_candidate(key="lockout_threshold", anchor="failed login attempts",
                               decision_type=DecisionType.VALUE, category=Category.FAILURE, outcomes=[],
                               parameter_name="failed attempts before the lock", parameter_unit="attempts")),
        reply(),
    ])
    analyse(llm, create_session(LOCKOUT))
    analyse(llm, create_session(RESET))

    first, second = llm.calls
    assert "failed login attempts" in first.user
    second_text = (second.system + second.user).lower()
    for leaked in (
        "lock an account",
        "failed login",
        "lockout",
        "lockout_threshold",
        "failed_login_attempts_threshold",
    ):
        assert leaked not in second_text
    assert second.user == f"Requirement: {RESET}"
    assert first.system == second.system  # the fixed prompt is identical for every requirement


def test_first_pass_prompt_is_just_the_requirement():
    assert build_user_prompt(create_session(DELETE)) == f"Requirement: {DELETE}"


def test_context_appears_only_when_given():
    s = create_session(DELETE, context="Social network for students")
    assert build_user_prompt(s).splitlines() == [f"Requirement: {DELETE}", "Context: Social network for students"]


# ---------------------------------------------------------------------------
# Prompt hygiene
# ---------------------------------------------------------------------------

TEST_VOCABULARY = [
    "delete", "deleted", "deletion", "cancel", "shipping", "shipped", "comment", "comments", "lock", "locked",
    "login", "password", "reset", "order", "orders", "post", "posts", "edit", "minutes", "return", "returns",
    "account", "accounts", "upload", "report", "reports", "leave", "approve", "withdraw", "money", "notify",
    "notification", "download", "pdf", "temperature", "profile", "username", "appointment", "appointments",
    "archive", "disable", "inactive", "image", "images", "permanently", "recoverable", "attempts", "megabytes",
]


def test_system_prompt_contains_no_test_requirement_vocabulary():
    words = set(re.findall(r"[a-z]+", SYSTEM_PROMPT.lower()))
    assert sorted(words & set(TEST_VOCABULARY)) == []


def test_system_prompt_stays_short():
    assert len(SYSTEM_PROMPT.split()) <= 450


def test_prompt_requires_an_anchor_and_allows_an_empty_answer():
    assert "anchor" in SYSTEM_PROMPT and "make both lists empty" in SYSTEM_PROMPT
    assert '"choice_candidates":[],"value_candidates":[]' in SYSTEM_PROMPT


def test_prompt_encodes_deletion_and_missing_threshold_rules():
    prompt = SYSTEM_PROMPT.lower()
    assert "treat explicit irreversibility as settled" in prompt
    assert "consider reversibility only when unspecified" in prompt
    assert "do not default to authorization" in prompt
    assert "infer confirmation steps or batch thresholds" in prompt
    assert "explicit permanence rules out permanence questions" in prompt
    assert "unsupported confirmation, trigger/count, or batch behavior" in prompt
    assert "if no other material uncertainty is supported, make both lists empty" in prompt
    assert "represent a missing count only as a value candidate" in prompt
    assert "never offer numeric choices unless supplied sources contain the values" in prompt


def test_worked_examples_in_the_prompt_are_valid():
    """The prompt's own examples must pass our own validators -- otherwise we
    would be teaching the model something Python rejects."""
    lines = SYSTEM_PROMPT.splitlines()
    checked = 0
    for index, line in enumerate(lines):
        if line.startswith("Requirement: "):
            requirement = RequirementInput(text=line.removeprefix("Requirement: "))
            proposal = AnalysisProposal.model_validate(json.loads(lines[index + 1]))
            accepted, rejected = convert_candidates(proposal.candidates, requirement)
            assert rejected == [], (requirement.text, rejected)
            assert len(accepted) == len(proposal.candidates)
            checked += 1
    assert checked == 3


# ---------------------------------------------------------------------------
# Re-analysis (later passes)
# ---------------------------------------------------------------------------


def session_after_a_custom_answer():
    """Answered once, in free text; the decision is settled by the user."""
    s = create_session(DELETE)
    first = analyse(FakeLLM([reply(choice_candidate())]), s)
    d = first.decisions["post_deletion_semantics"].with_changes(
        evidence_verdict=EvidenceVerdict.NONE_FOUND, is_material=True,
        impact_level=ImpactLevel.HIGH, status=DecisionStatus.UNRESOLVED,
    )
    question = Question(
        decision_key=d.key, text="How should deleting work?", answer_mode=AnswerMode.PICK,
        options=(QuestionOption(id="o1", label="Reversible"), QuestionOption(id="o2", label="Final")),
    )
    asked = first.with_changes(decisions={d.key: d}, phase=Phase.AWAITING_ANSWER, pending_question=question)
    turn = Turn(index=1, question=question, answer_kind=AnswerKind.CUSTOM_TEXT,
                raw_answer="recoverable for 30 days")
    resolved = d.with_changes(status=DecisionStatus.RESOLVED_BY_USER, resolved_value="Recoverable for 30 days")
    return asked.with_changes(decisions={d.key: resolved}, turns=(turn,), pending_question=None,
                              phase=Phase.ANALYSING)


def test_reanalysis_tells_the_model_what_is_already_settled():
    s = session_after_a_custom_answer()
    prompt = build_user_prompt(s)
    assert "Settled by the user (do not raise again):" in prompt
    assert "Recoverable for 30 days" in prompt
    assert "Already listed (do not raise again): post_deletion_semantics" in prompt


def test_rediscovering_a_known_decision_is_not_re_added_or_logged():
    s = session_after_a_custom_answer()
    llm = FakeLLM([reply(choice_candidate(key="deletion_semantics"),  # same decision, new name
                         choice_candidate(key="deleted_content_visibility"))])
    after, report = run_analysis(llm, s)
    assert report.rediscovered == ("deletion_semantics",)
    assert set(after.decisions) == {"post_deletion_semantics", "deleted_content_visibility"}
    assert after.rejected == ()  # repeats are counted in the report, not logged as rejections
    assert after.decisions["post_deletion_semantics"].status is DecisionStatus.RESOLVED_BY_USER  # untouched


def test_numbers_the_user_gave_are_allowed_in_later_candidates():
    s = session_after_a_custom_answer()
    outcomes = [
        OutcomeProposal(label="Restore lasts 30 days", effect_in_scenario="restore works for a month"),
        OutcomeProposal(label="Restore lasts until emptied", effect_in_scenario="restore works longer"),
    ]
    c = choice_candidate(key="restore_period", outcomes=outcomes)
    assert "restore_period" in analyse(FakeLLM([reply(c)]), s).decisions
    # the same candidate in a session where nobody said "30" is refused
    assert analyse(FakeLLM([reply(c)]), create_session(DELETE)).decisions == {}


def test_rejections_record_which_pass_they_came_from():
    s = session_after_a_custom_answer()
    after = analyse(FakeLLM([reply(choice_candidate(key="made_up", anchor="nothing like this"))]), s)
    assert after.rejected[0].analysis_pass == 1  # one answer had been given


# ---------------------------------------------------------------------------
# Failure handling
# ---------------------------------------------------------------------------


def test_analysis_only_runs_in_the_analysing_phase():
    s = session_after_a_custom_answer().with_changes(phase=Phase.FINALISING,
                                                      stop_reason="no_unresolved")
    with pytest.raises(ValueError, match="ANALYSING"):
        analyse(FakeLLM(), s)


def test_a_model_that_never_produces_valid_output_fails_loudly():
    with pytest.raises(LLMOutputError):
        analyse(FakeLLM(["not json", "still not json"]), create_session(DELETE))


def test_decisions_that_enter_state_are_real_decisions():
    after = analyse(FakeLLM([reply(choice_candidate())]), create_session(DELETE))
    d = after.decisions["post_deletion_semantics"]
    assert isinstance(d, Decision) and d.anchor == "delete their posts"
    assert [o.id for o in d.outcomes] == ["o1", "o2"]
