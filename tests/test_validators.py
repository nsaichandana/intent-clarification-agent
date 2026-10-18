"""Tests for app/validators.py -- pure functions, no LLM."""

import pytest

from app.llm import FakeLLM
from app.schemas import (
    AnalysisProposal,
    CandidateProposal,
    Category,
    Decision,
    DecisionStatus,
    DecisionType,
    EvidenceClaim,
    EvidenceSource,
    EvidenceVerdict,
    Layer,
    OutcomeProposal,
    RejectedCandidate,
    RequirementInput,
)
from app.validators import (
    IMPLEMENTATION_TERMS,
    ROLE_TERMS,
    attach_audit,
    audit_claim,
    candidate_to_decision,
    convert_candidates,
    extract_numbers,
    find_duplicate_key,
    find_ungrounded_numbers,
    find_ungrounded_terms,
    locate_quote,
    normalise_key,
)


def req(text: str, context: str = "") -> RequirementInput:
    return RequirementInput(text=text, context=context)


def proposal(**overrides) -> CandidateProposal:
    data = dict(
        anchor="delete their posts",
        key="post_deletion_semantics",
        category=Category.STATE,
        decision_type=DecisionType.CHOICE,
        layer=Layer.BEHAVIOUR,
        summary="What happens to a post when its author deletes it",
        divergence_scenario="Author deletes a post, then changes their mind",
        outcomes=[
            OutcomeProposal(label="Recoverable deletion", effect_in_scenario="Author can restore the post"),
            OutcomeProposal(label="Permanent deletion", effect_in_scenario="The post is gone for good"),
        ],
    )
    data.update(overrides)
    return CandidateProposal(**data)


def lockout_proposal(**overrides) -> CandidateProposal:
    data = dict(
        anchor="failed login attempts",
        key="lockout_threshold",
        category=Category.FAILURE,
        decision_type=DecisionType.VALUE,
        layer=Layer.BEHAVIOUR,
        summary="How many failed logins trigger the lock",
        divergence_scenario="A user mistypes the password several times in a row",
        parameter_name="failed login attempts before lock",
        parameter_unit="attempts",
    )
    data.update(overrides)
    return CandidateProposal(**data)


def deletion_decision() -> Decision:
    result = candidate_to_decision(proposal(), req("Users can delete their posts."))
    assert isinstance(result, Decision)
    return result


# ---------------------------------------------------------------------------
# Keys
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Post Deletion Semantics!", "post_deletion_semantics"),
        ("  --Lock-out threshold ", "lock_out_threshold"),
        ("already_snake_case", "already_snake_case"),
        ("!!!", ""),
    ],
)
def test_normalise_key(raw, expected):
    assert normalise_key(raw) == expected


def test_normalise_key_caps_length():
    assert len(normalise_key("word_" * 30)) <= 60


def test_duplicate_keys_are_detected_across_wordings():
    assert find_duplicate_key("post_deletion_semantics", ["post_deletion_semantics"]) == "post_deletion_semantics"
    assert find_duplicate_key("deletion_semantics", ["post_deletion_semantics"])
    assert find_duplicate_key("account_lockout_threshold", ["lockout_threshold"])


def test_related_but_different_decisions_are_not_duplicates():
    assert find_duplicate_key("post_deletion_authorization", ["post_deletion_semantics"]) is None
    assert find_duplicate_key("order_cancellation_refund", ["order_cancellation_window"]) is None
    assert find_duplicate_key("lockout_threshold", []) is None


# ---------------------------------------------------------------------------
# Term filters
# ---------------------------------------------------------------------------


def test_implementation_terms_are_caught():
    text = "Create a recycle_bin table in PostgreSQL behind a REST API"
    hits = find_ungrounded_terms(text, IMPLEMENTATION_TERMS, "Users can delete their posts.")
    assert {"table", "postgresql", "api"} <= set(hits)


def test_implementation_term_allowed_when_requirement_uses_it():
    assert find_ungrounded_terms("Which table is booked", IMPLEMENTATION_TERMS, "Users can book a table.") == []


def test_term_matching_respects_word_boundaries():
    assert find_ungrounded_terms("rapid response, a capital idea", IMPLEMENTATION_TERMS, "") == []


def test_roles_not_in_requirement_are_caught_and_synonyms_ground_them():
    text = "Can administrators also edit?"
    assert find_ungrounded_terms(text, ROLE_TERMS, "Users can edit posts.") == ["administrators"]
    assert find_ungrounded_terms(text, ROLE_TERMS, "Admins and users can edit posts.") == []


# ---------------------------------------------------------------------------
# Number guard
# ---------------------------------------------------------------------------


def test_extract_numbers_unifies_digits_and_words():
    assert extract_numbers("within 10 minutes, ten days, 10.0 and 1,000 items") == {"10", "1000"}


def test_one_is_not_treated_as_a_number():
    assert extract_numbers("one of the users") == set()


def test_invented_numbers_are_flagged():
    source = "Users can cancel orders before shipping."
    assert find_ungrounded_numbers("Cancel within 5 minutes or 1 hour", source) == ["1", "5"]


def test_grounded_numbers_pass_in_any_notation():
    source = "Users can edit comments within 10 minutes."
    assert find_ungrounded_numbers("Editing allowed for ten minutes", source) == []
    assert find_ungrounded_numbers("Editing allowed for 10 minutes", source) == []


def test_numbers_can_be_grounded_by_any_source():
    assert find_ungrounded_numbers("3 attempts", "requirement text", "the user said 3 is fine") == []


# ---------------------------------------------------------------------------
# Quote location
# ---------------------------------------------------------------------------


def test_locate_exact_quote_with_offsets():
    text = "Users can permanently delete their posts."
    quote, start, end = locate_quote("permanently delete", text)
    assert (quote, text[start:end]) == ("permanently delete", "permanently delete")


def test_locate_ignores_case_whitespace_wrapping_and_trailing_punctuation():
    text = "Users can permanently delete their posts."
    assert locate_quote('"PERMANENTLY   Delete".', text)[0] == "permanently delete"  # source's own wording


@pytest.mark.parametrize("quote", ["recoverable", "", "ab", "..", "permanently remove"])
def test_locate_rejects_missing_short_or_punctuation_quotes(quote):
    assert locate_quote(quote, "Users can permanently delete their posts.") is None


# ---------------------------------------------------------------------------
# Evidence audit
# ---------------------------------------------------------------------------


def claim(**overrides) -> EvidenceClaim:
    data = dict(
        decision_key="post_deletion_semantics",
        supported_outcome_id="o2",
        quote="permanently delete",
        excludes_others=True,
        exclusion_reason="'permanently' rules out recovery",
    )
    data.update(overrides)
    return EvidenceClaim(**data)


PERMANENT = {EvidenceSource.REQUIREMENT: "Users can permanently delete their posts."}
PLAIN = {EvidenceSource.REQUIREMENT: "Users can delete their posts."}


def test_example2_permanent_delete_resolves_and_the_decision_accepts_it():
    d = deletion_decision()
    audit = audit_claim(claim(), d, PERMANENT)
    assert audit.verdict is EvidenceVerdict.RESOLVING
    assert audit.evidence.verified and audit.evidence.excludes_others

    d = attach_audit(d, audit)
    resolved = d.with_changes(status=DecisionStatus.RESOLVED_BY_TEXT, chosen_outcome_id="o2")
    assert resolved.status is DecisionStatus.RESOLVED_BY_TEXT


def test_fabricated_quote_is_not_evidence():
    # The model claims "permanently" is in a requirement that lacks it.
    audit = audit_claim(claim(), deletion_decision(), PLAIN)
    assert audit.verdict is EvidenceVerdict.NONE_FOUND
    assert audit.evidence is None
    assert "fabricated" in audit.notes[0]


def test_example1_real_but_non_excluding_quote_stays_unresolved():
    audit = audit_claim(
        claim(quote="delete their posts", supported_outcome_id=None, excludes_others=False, exclusion_reason=""),
        deletion_decision(),
        PLAIN,
    )
    assert audit.verdict is EvidenceVerdict.NON_EXCLUDING
    assert audit.evidence.verified and not audit.evidence.excludes_others


def test_no_quote_means_none_found():
    audit = audit_claim(claim(quote=None, supported_outcome_id=None, excludes_others=False), deletion_decision(), PLAIN)
    assert audit.verdict is EvidenceVerdict.NONE_FOUND


def test_exclusion_claim_without_reason_is_downgraded():
    audit = audit_claim(claim(exclusion_reason=""), deletion_decision(), PERMANENT)
    assert audit.verdict is EvidenceVerdict.NON_EXCLUDING


def test_unknown_outcome_id_is_downgraded():
    audit = audit_claim(claim(supported_outcome_id="o9"), deletion_decision(), PERMANENT)
    assert audit.verdict is EvidenceVerdict.NON_EXCLUDING
    assert audit.evidence.supported_outcome_id is None


def test_evidence_quote_uses_the_sources_own_wording():
    audit = audit_claim(claim(quote="PERMANENTLY DELETE"), deletion_decision(), PERMANENT)
    assert audit.evidence.quote == "permanently delete"


def lockout_decision() -> Decision:
    result = candidate_to_decision(lockout_proposal(), req("The system should lock an account after failed login attempts."))
    assert isinstance(result, Decision)
    return result


def value_claim(quote, **overrides) -> EvidenceClaim:
    data = dict(
        decision_key="lockout_threshold",
        quote=quote,
        excludes_others=True,
        exclusion_reason="the quote fixes the threshold",
    )
    data.update(overrides)
    return EvidenceClaim(**data)


def test_example5_threshold_is_not_resolved_by_a_quote_without_a_number():
    sources = {EvidenceSource.REQUIREMENT: "The system should lock an account after failed login attempts."}
    audit = audit_claim(value_claim("after failed login attempts"), lockout_decision(), sources)
    assert audit.verdict is EvidenceVerdict.NON_EXCLUDING
    assert "no number" in audit.notes[0]


def test_value_decision_is_resolved_by_a_quote_that_states_the_quantity():
    sources = {EvidenceSource.REQUIREMENT: "The system should lock an account after 5 failed login attempts."}
    audit = audit_claim(value_claim("after 5 failed login attempts"), lockout_decision(), sources)
    assert audit.verdict is EvidenceVerdict.RESOLVING


def test_value_decision_without_unit_does_not_need_a_number():
    d = candidate_to_decision(
        lockout_proposal(key="business_hours_definition", anchor="business hours",
                         parameter_name="business hours", parameter_unit=""),
        req("Users can access reports during business hours."),
    )
    audit = audit_claim(
        value_claim("business hours", decision_key="business_hours_definition"),
        d,
        {EvidenceSource.REQUIREMENT: "Users can access reports during business hours."},
    )
    assert audit.verdict is EvidenceVerdict.RESOLVING


def test_user_answer_can_be_the_evidence_source():
    audit = audit_claim(claim(quote="gone for good", supported_outcome_id="o2"), deletion_decision(),
                        {EvidenceSource.USER_ANSWER: "it should be gone for good"})
    assert audit.evidence.source is EvidenceSource.USER_ANSWER


def test_audit_rejects_a_claim_for_another_decision():
    with pytest.raises(ValueError):
        audit_claim(claim(decision_key="something_else"), deletion_decision(), PERMANENT)


def test_audit_attaches_only_to_candidates():
    d = deletion_decision()
    audit = audit_claim(claim(), d, PERMANENT)
    attached = attach_audit(d, audit)
    asked = attached.with_changes(status=DecisionStatus.RESOLVED_BY_TEXT, chosen_outcome_id="o2")
    with pytest.raises(ValueError):
        attach_audit(asked, audit)


# ---------------------------------------------------------------------------
# Proposal -> Decision
# ---------------------------------------------------------------------------


def test_valid_choice_proposal_becomes_a_candidate_decision():
    d = candidate_to_decision(proposal(), req("Users can delete their posts."))
    assert isinstance(d, Decision) and d.status is DecisionStatus.CANDIDATE
    assert [o.id for o in d.outcomes] == ["o1", "o2"]





def test_example5_value_proposal_drops_invented_outcomes():
    invented = [
        OutcomeProposal(label="Lock after a few failures", effect_in_scenario="locks early"),
        OutcomeProposal(label="Lock after 5 failures", effect_in_scenario="locks later"),
        OutcomeProposal(label="Lock after 10 failures", effect_in_scenario="locks latest"),
    ]
    d = candidate_to_decision(lockout_proposal(outcomes=invented),
                              req("The system should lock an account after failed login attempts."))
    assert isinstance(d, Decision) and d.outcomes == ()  # no invented 5 / 10


def test_numbers_in_a_value_parameter_are_rejected_when_ungrounded():
    r = candidate_to_decision(lockout_proposal(parameter_name="lock after 5 attempts"),
                              req("The system should lock an account after failed login attempts."))
    assert isinstance(r, RejectedCandidate) and "5" in r.reasons[0]


def test_numeric_choice_alternatives_are_rejected_for_unspecified_login_threshold():
    candidate = proposal(
        key="failed_login_attempts_threshold",
        anchor="failed login attempts",
        category=Category.FAILURE,
        summary="How many failed login attempts trigger the lock",
        outcomes=[
            OutcomeProposal(
                label="Lock after 3 attempts",
                effect_in_scenario="The account locks after 3 failed login attempts",
            ),
            OutcomeProposal(
                label="Lock after 5 attempts",
                effect_in_scenario="The account locks after 5 failed login attempts",
            ),
        ],
    )

    result = candidate_to_decision(
        candidate,
        req("The system should lock an account after failed login attempts."),
    )

    assert isinstance(result, RejectedCandidate)
    assert any("number(s)" in reason and "3, 5" in reason for reason in result.reasons)


@pytest.mark.parametrize(
    "parameter_name, parameter_unit",
    [
        ("post_deletion_permission", "user"),
        ("post_deletion_role", "role"),
    ],
)
def test_permission_or_role_value_is_rejected_as_non_quantitative(
    parameter_name,
    parameter_unit,
):
    candidate = proposal(
        key="post_deletion_permission",
        anchor="delete their posts",
        category=Category.AUTHORIZATION,
        decision_type=DecisionType.VALUE,
        summary="Who can delete their own posts",
        outcomes=[],
        parameter_name=parameter_name,
        parameter_unit=parameter_unit,
    )

    result = candidate_to_decision(candidate, req("Users can delete their posts."))

    assert isinstance(result, RejectedCandidate)
    assert any("not a quantitative parameter" in reason for reason in result.reasons)


def test_missing_login_threshold_remains_a_valid_quantitative_value():
    result = candidate_to_decision(
        lockout_proposal(
            anchor="failed login attempts",
            key="failed_login_attempts_threshold",
            parameter_name="number of failed login attempts",
        ),
        req("The system should lock an account after failed login attempts."),
    )

    assert isinstance(result, Decision)
    assert result.anchor == "failed login attempts"
    assert result.decision_type is DecisionType.VALUE
def test_specified_lockout_threshold_is_not_a_missing_value():
    requirement = req(
        "The system should lock an account after 3 failed login attempts."
    )
    candidate = lockout_proposal(
        anchor="3 failed login attempts",
        key="failed_login_attempts_threshold",
        summary="Number of failed login attempts before account lock",
        parameter_name="failed login attempts before lock",
        parameter_unit="attempts",
    )

    result = candidate_to_decision(candidate, requirement)

    assert isinstance(result, RejectedCandidate)

def test_missing_lockout_threshold_is_not_rejected_as_already_specified():
    requirement = req(
        "The system should lock an account after failed login attempts."
    )
    candidate = lockout_proposal(
        anchor="lock an account",
        key="failed_login_attempts_threshold",
        summary="Number of failed login attempts before account lock",
        parameter_name="failed login attempts before lock",
        parameter_unit="attempts",
    )

    result = candidate_to_decision(candidate, requirement)

    assert isinstance(result, Decision)
def test_invented_number_in_outcome_effect_is_rejected():
    outcomes = [
        OutcomeProposal(
            label="Account remains locked",
            effect_in_scenario="The account remains locked for 15 minutes",
        ),
        OutcomeProposal(
            label="Account unlocks immediately",
            effect_in_scenario="The user can log in immediately",
        ),
    ]

    result = candidate_to_decision(
        proposal(
            key="lock_duration",
            anchor="delete their posts",
            outcomes=outcomes,
        ),
        req("Users can delete their posts."),
    )

    assert isinstance(result, RejectedCandidate)
    assert any(
        "number(s)" in reason and "15" in reason
        for reason in result.reasons
    )

def test_invented_time_window_is_rejected():
    invented = [
        OutcomeProposal(label="Cancel within 5 minutes", effect_in_scenario="short window"),
        OutcomeProposal(label="Cancel within 1 hour", effect_in_scenario="long window"),
    ]
    r = candidate_to_decision(
        proposal(key="cancellation_window", anchor="cancel orders before shipping", outcomes=invented),
        req("Users can cancel orders before shipping."),
    )
    assert isinstance(r, RejectedCandidate)
    assert any("number(s)" in reason and "1" in reason and "5" in reason for reason in r.reasons)


def test_grounded_number_is_allowed():
    outcomes = [
        OutcomeProposal(label="Window starts at posting", effect_in_scenario="10 minutes from post time"),
        OutcomeProposal(label="Window starts at last edit", effect_in_scenario="10 minutes from last edit"),
    ]
    d = candidate_to_decision(
        proposal(key="edit_window_start", anchor="within 10 minutes",
                 summary="Whether the 10 minutes restarts", outcomes=outcomes),
        req("Users can edit comments within 10 minutes."),
    )
    assert isinstance(d, Decision)

def test_permanent_deletion_candidate_cannot_keep_post_visible():
    outcomes = [
        OutcomeProposal(
            label="Post is permanently removed",
            effect_in_scenario="The post is removed from the system",
        ),
        OutcomeProposal(
            label="Post remains visible",
            effect_in_scenario="The post remains visible while deletion is pending review",
        ),
    ]

    result = candidate_to_decision(
        proposal(
            key="permanent_deletion_semantics",
            anchor="permanently delete their posts",
            summary="What happens after permanent deletion",
            outcomes=outcomes,
        ),
        req("Users can permanently delete their posts."),
    )

    assert isinstance(result, RejectedCandidate)


def test_confirmation_behavior_requires_support_in_a_supplied_source():
    candidate = proposal(
        key="post_deletion_confirmation",
        anchor="delete their posts",
        summary="Whether a confirmation prompt is required",
        outcomes=[
            OutcomeProposal(
                label="Confirmation required",
                effect_in_scenario="The user confirms before the action",
            ),
            OutcomeProposal(
                label="No confirmation",
                effect_in_scenario="The action proceeds without confirmation",
            ),
        ],
    )

    result = candidate_to_decision(candidate, req("Users can delete their posts."))

    assert isinstance(result, RejectedCandidate)
    assert any("confirmation behavior is unsupported" in reason for reason in result.reasons)


def test_unsupported_batch_behavior_is_rejected():
    candidate = proposal(
        key="post_deletion_batch_limit",
        anchor="delete their posts",
        summary="Whether posts can be deleted in batches",
        outcomes=[
            OutcomeProposal(label="Batch deletion", effect_in_scenario="Posts are deleted in batches"),
            OutcomeProposal(label="One at a time", effect_in_scenario="Posts are deleted one at a time"),
        ],
    )
    result = candidate_to_decision(candidate, req("Users can delete their posts."))
    assert isinstance(result, RejectedCandidate)
    assert any("batch behavior is unsupported" in reason for reason in result.reasons)


def test_unsupported_permanent_deletion_trigger_is_rejected_with_valid_anchor():
    candidate = lockout_proposal(
        key="post_deletion_triggers",
        anchor="permanently delete their posts",
        summary="How many attempts trigger permanent deletion",
        parameter_name="deletion attempts",
        parameter_unit="attempts",
    )
    result = candidate_to_decision(
        candidate,
        req("Users can permanently delete their posts."),
    )
    assert isinstance(result, RejectedCandidate)
    assert any("deletion trigger or count is unsupported" in reason for reason in result.reasons)

def test_event_boundary_does_not_imply_missing_duration():
    candidate = proposal(
        category=Category.BOUNDARY,
        decision_type=DecisionType.VALUE,
        layer=Layer.BEHAVIOUR,
        divergence_scenario="A user tries to cancel an order before shipping",
        outcomes=[],
        key="cancellation_window_duration",
        anchor="cancel orders before shipping",
        summary="The duration of the cancellation window.",
        parameter_name="cancellation window duration",
        parameter_unit="minutes",
    )
    result = candidate_to_decision(
        candidate,
        req("Users can cancel orders before shipping."),
    )
    assert isinstance(result, RejectedCandidate)
    assert any(
        "time duration is unsupported" in reason for reason in result.reasons
    )


def test_missing_reminder_lead_time_is_allowed_when_source_requires_pre_event_reminder():
    candidate = proposal(
        key="appointment_reminder_lead_time",
        anchor="sends booking reminders before the reservation",
        category=Category.TEMPORAL_SEQUENCE,
        decision_type=DecisionType.VALUE,
        layer=Layer.BEHAVIOUR,
        summary="How long before the reservation the reminder is sent",
        divergence_scenario="The reminder arrives at different times before the reservation",
        parameter_name="reminder lead time",
        parameter_unit="hours",
        outcomes=[],
    )

    result = candidate_to_decision(
        candidate,
        req("The app sends booking reminders before the reservation."),
    )

    assert isinstance(result, Decision)
    assert result.anchor == "sends booking reminders before the reservation"


def test_permanent_deletion_does_not_imply_removal_duration():
    candidate = proposal(
        key="deletion_retrieval_time",
        anchor="permanently delete their posts",
        decision_type=DecisionType.VALUE,
        summary="How long it takes to fully remove a post",
        parameter_name="post deletion retrieval time",
        parameter_unit="seconds",
        outcomes=[],
    )
    result = candidate_to_decision(
        candidate,
        req("Users can permanently delete their posts."),
    )
    assert isinstance(result, RejectedCandidate)
    assert any("time duration is unsupported" in reason for reason in result.reasons)


def test_explicit_edit_limit_cannot_be_reopened_after_the_limit():
    outcomes = [
        OutcomeProposal(
            label="Comment remains editable",
            effect_in_scenario="The user can continue to edit the comment",
        ),
        OutcomeProposal(
            label="Comment becomes read-only",
            effect_in_scenario="The user cannot edit the comment anymore",
        ),
    ]
    candidate = proposal(
        key="comment_edit_time_window",
        anchor="edit comments within 10 minutes",
        summary="What happens if a comment is edited after 10 minutes",
        divergence_scenario="A user edits a comment after 10 minutes",
        outcomes=outcomes,
    )
    result = candidate_to_decision(
        candidate,
        req("Users can edit comments within 10 minutes."),
    )
    assert isinstance(result, RejectedCandidate)
    assert any("explicitly stated time limit" in reason for reason in result.reasons)


def test_edit_window_start_can_remain_a_valid_ambiguity():
    outcomes = [
        OutcomeProposal(
            label="Window starts at posting",
            effect_in_scenario="The 10-minute window starts when the comment is posted",
        ),
        OutcomeProposal(
            label="Window starts at last edit",
            effect_in_scenario="The 10-minute window restarts after each edit",
        ),
    ]
    candidate = proposal(
        key="edit_window_start",
        anchor="edit comments within 10 minutes",
        summary="When the 10-minute editing window starts",
        divergence_scenario="A user edits a comment shortly before the window ends",
        outcomes=outcomes,
    )
    result = candidate_to_decision(
        candidate,
        req("Users can edit comments within 10 minutes."),
    )
    assert isinstance(result, Decision)


def test_implementation_layer_is_rejected():
    r = candidate_to_decision(proposal(layer=Layer.IMPLEMENTATION), req("Users can delete their posts."))
    assert isinstance(r, RejectedCandidate) and "implementation" in r.reasons[0]


def test_implementation_wording_is_rejected_even_if_layer_says_behaviour():
    outcomes = [
        OutcomeProposal(label="Use PostgreSQL deleted flag", effect_in_scenario="row kept"),
        OutcomeProposal(label="Remove the row", effect_in_scenario="row gone"),
    ]
    r = candidate_to_decision(proposal(outcomes=outcomes), req("Users can delete their posts."))
    assert isinstance(r, RejectedCandidate) and "implementation-level" in r.reasons[0]


def test_ungrounded_role_is_rejected_and_grounded_role_is_accepted():
    outcomes = [
        OutcomeProposal(label="Only the author can edit", effect_in_scenario="others are refused"),
        OutcomeProposal(label="Authors and administrators can edit", effect_in_scenario="admins succeed"),
    ]
    p = proposal(key="post_edit_permission", anchor="edit posts", category=Category.AUTHORIZATION,
                 outcomes=outcomes, summary="Who may edit a post")
    rejected = candidate_to_decision(p, req("Users can edit posts."))
    assert isinstance(rejected, RejectedCandidate)
    assert len(rejected.reasons) == 1
    assert rejected.reasons[0].startswith("role(s) not present in the requirement or context:")
    assert "admin" in rejected.reasons[0]
    assert isinstance(candidate_to_decision(p, req("Users and administrators can edit posts.")), Decision)


def test_duplicate_of_existing_key_is_rejected():
    r = candidate_to_decision(proposal(key="deletion_semantics"), req("Users can delete their posts."),
                              existing_keys=["post_deletion_semantics"])
    assert isinstance(r, RejectedCandidate) and "duplicate" in r.reasons[0]


def test_unusable_key_is_rejected():
    r = candidate_to_decision(proposal(key="!!!"), req("Users can delete their posts."))
    assert isinstance(r, RejectedCandidate)


def test_structural_problems_are_reported_in_plain_words():
    one = [OutcomeProposal(label="Only option", effect_in_scenario="x")]
    r = candidate_to_decision(proposal(outcomes=one), req("Users can delete their posts."))
    assert isinstance(r, RejectedCandidate)
    assert any("two outcomes" in reason for reason in r.reasons)

    same = [
        OutcomeProposal(label="A", effect_in_scenario="same effect"),
        OutcomeProposal(label="B", effect_in_scenario="same effect"),
    ]
    r = candidate_to_decision(proposal(outcomes=same), req("Users can delete their posts."))
    assert isinstance(r, RejectedCandidate) and any("differ" in reason for reason in r.reasons)


def test_parameters_on_a_choice_decision_are_blanked_not_fatal():
    d = candidate_to_decision(proposal(parameter_name="threshold", parameter_unit="attempts"),
                              req("Users can delete their posts."))
    assert isinstance(d, Decision) and d.parameter_name == ""


# ---------------------------------------------------------------------------
# Batches
# ---------------------------------------------------------------------------


def test_batch_rejects_duplicates_within_the_batch_and_keeps_order():
    accepted, rejected = convert_candidates(
        [proposal(), proposal(key="deletion_semantics"), lockout_proposal(key="unrelated_value", anchor="delete their posts")],
        req("Users can delete their posts."),
    )
    assert [d.key for d in accepted] == ["post_deletion_semantics", "unrelated_value"]
    assert len(rejected) == 1 and "duplicate" in rejected[0].reasons[0]


def test_batch_respects_existing_registry():
    accepted, rejected = convert_candidates([proposal()], req("Users can delete their posts."),
                                            existing_keys=["post_deletion_semantics"])
    assert accepted == [] and len(rejected) == 1


def test_batch_is_capped():
    many = [lockout_proposal(key=f"decision_number_{chr(97 + i) * 3}", anchor="reset their password",
                             parameter_name=f"quantity {chr(97 + i)}")
            for i in range(5)]
    accepted, rejected = convert_candidates(many, req("Users can reset their password."), max_candidates=3)
    assert len(accepted) == 3 and len(rejected) == 2
    assert "cap" in rejected[0].reasons[0]


def test_llm_proposes_python_decides_end_to_end():
    """FakeLLM returns one good and one bad candidate; only the good one survives."""
    llm = FakeLLM([AnalysisProposal.from_candidates([
        proposal(),
        proposal(key="storage_engine", layer=Layer.IMPLEMENTATION, summary="Which database stores posts"),
    ])])
    out = llm.generate_structured(system="s", user="Requirement: Users can delete their posts.", schema=AnalysisProposal)
    accepted, rejected = convert_candidates(out.candidates, req("Users can delete their posts."))
    assert [d.key for d in accepted] == ["post_deletion_semantics"]
    assert rejected[0].raw_key == "storage_engine"


# ---------------------------------------------------------------------------
# Anchors (Step 3)
# ---------------------------------------------------------------------------


def test_candidate_about_another_requirement_is_rejected_for_its_anchor():
    """Cross-requirement contamination: a lockout idea surfacing under a
    password-reset requirement has nothing in the text to anchor to."""
    r = candidate_to_decision(lockout_proposal(), req("Users can reset their password."))
    assert isinstance(r, RejectedCandidate)
    assert r.reasons == ("anchor not found verbatim in the requirement, context or user answers: "
                         "the candidate is not grounded",)


def test_anchor_is_stored_in_the_requirements_own_wording():
    d = candidate_to_decision(proposal(anchor='"DELETE   their posts."'), req("Users can delete their posts."))
    assert isinstance(d, Decision) and d.anchor == "delete their posts"


@pytest.mark.parametrize("anchor", ["", "a", "..", "remove content"])
def test_empty_short_or_paraphrased_anchor_is_rejected(anchor):
    r = candidate_to_decision(proposal(anchor=anchor), req("Users can delete their posts."))
    assert isinstance(r, RejectedCandidate) and "anchor" in r.reasons[0]


def test_anchor_may_be_grounded_in_a_user_answer():
    p = proposal(key="restore_window", anchor="30 days")
    requirement = req("Users can delete their posts.")
    assert isinstance(candidate_to_decision(p, requirement), RejectedCandidate)
    assert isinstance(candidate_to_decision(p, requirement, extra_sources=["recoverable for 30 days"]), Decision)


def test_numbers_from_user_answers_count_as_grounded():
    outcomes = [
        OutcomeProposal(label="Restorable for 30 days", effect_in_scenario="restore works"),
        OutcomeProposal(label="Restorable until emptied", effect_in_scenario="restore works longer"),
    ]
    p = proposal(key="restore_period", outcomes=outcomes)
    requirement = req("Users can delete their posts.")
    assert isinstance(candidate_to_decision(p, requirement), RejectedCandidate)
    assert isinstance(candidate_to_decision(p, requirement, extra_sources=["30 days please"]), Decision)


def test_more_than_three_outcomes_are_rejected():
    four = [OutcomeProposal(label=f"Behaviour {n}", effect_in_scenario=f"effect {n}") for n in "abcd"]
    r = candidate_to_decision(proposal(outcomes=four), req("Users can delete their posts."))
    assert isinstance(r, RejectedCandidate) and any("at most 3" in reason for reason in r.reasons)

def test_snake_case_identifiers_are_read_as_words():
    """Keyword rules must recognize words inside snake_case identifiers."""

    def candidate(parameter_name: str) -> CandidateProposal:
        return CandidateProposal(
            anchor="permanently delete their posts",
            key="deletion_retrieval_time",
            category=Category.TEMPORAL_SEQUENCE,
            decision_type=DecisionType.VALUE,
            layer=Layer.BEHAVIOUR,
            summary="How long it takes to fully remove a post after deletion",
            divergence_scenario="A user deletes a post and the removal speed differs",
            parameter_name=parameter_name,
            parameter_unit="seconds",
        )

    requirement = req("Users can permanently delete their posts.")

    snake = candidate_to_decision(
        candidate("post_deletion_retrieval_time"), requirement
    )
    spaced = candidate_to_decision(
        candidate("post deletion retrieval time"), requirement
    )

    assert isinstance(snake, RejectedCandidate)
    assert isinstance(spaced, RejectedCandidate)
    assert snake.reasons == spaced.reasons


def test_ungrounded_number_only_in_divergence_scenario_does_not_discard_decision():
    """Internal examples must not erase a valid unresolved trigger threshold."""
    candidate = proposal(
        key="failed_login_threshold",
        anchor="lock an account after failed login attempts",
        summary="How many failed login attempts trigger an account lock",
        divergence_scenario=(
            "An account is locked after 3 failed attempts in one behaviour "
            "but after 5 failed attempts in another"
        ),
        outcomes=[],
        decision_type="value",
        parameter_name="number of failed login attempts",
        parameter_unit="attempts",
    )
    result = candidate_to_decision(
        candidate,
        req("The system should lock an account after failed login attempts."),
    )
    assert isinstance(result, Decision)
