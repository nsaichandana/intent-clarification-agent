"""Tests for app/schemas.py -- no LLM involved.

They check that (a) valid objects can be built, (b) every invariant rejects
the invalid state it exists to prevent, and (c) the project's key examples
can be represented correctly.
"""

import pytest
from pydantic import ValidationError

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
    FinalSpec,
    ImpactLevel,
    Intent,
    Outcome,
    Phase,
    Question,
    QuestionOption,
    RejectedCandidate,
    RequirementInput,
    Session,
    StopReason,
    Turn,
    create_session,
)

# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------

O1 = Outcome(id="o1", label="Recoverable deletion", effect_in_scenario="Author can restore the post")
O2 = Outcome(id="o2", label="Permanent deletion", effect_in_scenario="Deleted post is gone for good")


def choice(**overrides) -> Decision:
    data = dict(
        key="post_deletion_semantics",
        anchor="delete their posts",
        category=Category.STATE,
        decision_type=DecisionType.CHOICE,
        summary="What happens to a post when its author deletes it",
        divergence_scenario="Author deletes a post, then changes their mind",
        outcomes=(O1, O2),
    )
    data.update(overrides)
    return Decision(**data)


def value(**overrides) -> Decision:
    data = dict(
        key="lockout_threshold",
        anchor="failed login attempts",
        category=Category.FAILURE,
        decision_type=DecisionType.VALUE,
        summary="How many failed logins trigger the lock",
        divergence_scenario="A user mistypes the password several times in a row",
        parameter_name="failed login attempts before lock",
        parameter_unit="attempts",
    )
    data.update(overrides)
    return Decision(**data)


def verified_evidence(text, quote, outcome="o2", source=EvidenceSource.REQUIREMENT, excludes=True):
    start = text.index(quote)
    return Evidence(
        quote=quote,
        source=source,
        supported_outcome_id=outcome,
        excludes_others=excludes,
        exclusion_reason="'permanently' rules out recovery",
        verified=True,
        start=start,
        end=start + len(quote),
    )


def unresolved_choice(**overrides) -> Decision:
    data = dict(
        evidence_verdict=EvidenceVerdict.NONE_FOUND,
        is_material=True,
        impact_level=ImpactLevel.HIGH,
        impact_reason="Recovery vs permanent loss is user-visible",
        status=DecisionStatus.UNRESOLVED,
    )
    data.update(overrides)
    return choice(**data)


def pick_question(key="post_deletion_semantics") -> Question:
    return Question(
        decision_key=key,
        text="How should deleting a post work?",
        answer_mode=AnswerMode.PICK,
        options=(
            QuestionOption(id="o1", label="Recoverable deletion"),
            QuestionOption(id="o2", label="Permanent deletion"),
        ),
    )


def answered_session() -> Session:
    """Session where the user picked option o1 for the deletion decision."""
    s = create_session("Users can delete their posts.")
    d = unresolved_choice()
    s = s.with_changes(
        decisions={d.key: d},
        phase=Phase.AWAITING_ANSWER,
        pending_question=pick_question(),
    )
    resolved = d.with_changes(status=DecisionStatus.RESOLVED_BY_USER, chosen_outcome_id="o1")
    turn = Turn(
        index=1,
        question=pick_question(),
        answer_kind=AnswerKind.OPTION,
        selected_option_id="o1",
        raw_answer="A",
    )
    return s.with_changes(
        decisions={d.key: resolved},
        turns=(turn,),
        pending_question=None,
        phase=Phase.ANALYSING,
    )


# ---------------------------------------------------------------------------
# RequirementInput / Intent / Outcome
# ---------------------------------------------------------------------------


def test_requirement_whitespace_is_normalised_once():
    r = RequirementInput(text="  Users   can\n delete  their posts.  ")
    assert r.text == "Users can delete their posts."
    assert r.context == ""


def test_requirement_rejects_blank_text():
    with pytest.raises(ValidationError):
        RequirementInput(text="   \n ")


def test_requirement_is_frozen():
    r = RequirementInput(text="Users can delete their posts.")
    with pytest.raises(ValidationError):
        r.text = "something else"


def test_intent_defaults_and_ignores_unknown_keys():
    i = Intent.model_validate({"actor": "users", "unexpected": 1})
    assert i.actor == "users" and i.conditions == ()


@pytest.mark.parametrize("bad_id", ["1", "O1", "o0", "outcome1", ""])
def test_outcome_id_format(bad_id):
    with pytest.raises(ValidationError):
        Outcome(id=bad_id, label="x", effect_in_scenario="y")


# ---------------------------------------------------------------------------
# Evidence
# ---------------------------------------------------------------------------


def test_verified_evidence_offsets_must_match_quote():
    text = "Users can permanently delete their posts."
    ev = verified_evidence(text, "permanently delete")
    assert text[ev.start : ev.end] == "permanently delete"
    with pytest.raises(ValidationError):
        ev.with_changes(end=ev.end + 3)


def test_unverified_evidence_cannot_carry_offsets():
    with pytest.raises(ValidationError):
        Evidence(quote="permanently", source=EvidenceSource.REQUIREMENT, start=0, end=11)


def test_verified_evidence_requires_offsets():
    with pytest.raises(ValidationError):
        Evidence(quote="permanently", source=EvidenceSource.REQUIREMENT, verified=True)


# ---------------------------------------------------------------------------
# Decision: structure
# ---------------------------------------------------------------------------


def test_valid_choice_candidate():
    d = choice()
    assert d.status is DecisionStatus.CANDIDATE


def test_valid_value_candidate_has_no_outcomes():
    d = value()
    assert d.outcomes == () and d.parameter_name


@pytest.mark.parametrize("key", ["Post Deletion", "1abc", "a", "has-dash", "UPPER", ""])
def test_bad_keys_rejected(key):
    with pytest.raises(ValidationError):
        choice(key=key)


def test_choice_needs_two_outcomes():
    with pytest.raises(ValidationError):
        choice(outcomes=(O1,))


def test_choice_outcomes_must_differ_in_scenario():
    same = O2.with_changes(effect_in_scenario=O1.effect_in_scenario)
    with pytest.raises(ValidationError):
        choice(outcomes=(O1, same))


def test_choice_outcome_ids_and_labels_unique():
    with pytest.raises(ValidationError):
        choice(outcomes=(O1, O2.with_changes(id="o1")))
    with pytest.raises(ValidationError):
        choice(outcomes=(O1, O2.with_changes(label="recoverable deletion")))


def test_choice_must_not_define_parameter():
    with pytest.raises(ValidationError):
        choice(parameter_name="threshold")


def test_value_must_not_have_outcomes_or_miss_parameter():
    with pytest.raises(ValidationError):
        value(outcomes=(O1, O2))
    with pytest.raises(ValidationError):
        value(parameter_name="")


def test_divergence_scenario_is_required():
    with pytest.raises(ValidationError):
        choice(divergence_scenario="")


# ---------------------------------------------------------------------------
# Decision: the project's key examples
# ---------------------------------------------------------------------------


def test_example1_delete_posts_can_be_unresolved():
    d = unresolved_choice()
    assert d.status is DecisionStatus.UNRESOLVED
    assert d.evidence is None


def test_example2_permanently_delete_resolved_by_text():
    text = "Users can permanently delete their posts."
    ev = verified_evidence(text, "permanently delete")
    d = choice(
        evidence=ev,
        evidence_verdict=EvidenceVerdict.RESOLVING,
        status=DecisionStatus.RESOLVED_BY_TEXT,
        chosen_outcome_id="o2",
    )
    assert d.status is DecisionStatus.RESOLVED_BY_TEXT


def test_example5_lockout_threshold_is_a_value_decision_without_invented_options():
    d = value(
        evidence_verdict=EvidenceVerdict.NONE_FOUND,
        is_material=True,
        impact_level=ImpactLevel.HIGH,
        status=DecisionStatus.UNRESOLVED,
    )
    assert d.outcomes == ()


# ---------------------------------------------------------------------------
# Decision: status invariants
# ---------------------------------------------------------------------------


def test_cannot_claim_resolved_by_text_without_verified_exclusive_evidence():
    text = "Users can delete their posts."
    # no evidence at all
    with pytest.raises(ValidationError):
        choice(status=DecisionStatus.RESOLVED_BY_TEXT, chosen_outcome_id="o2")
    # evidence exists but does not exclude the other outcomes
    weak = verified_evidence(text, "delete", excludes=False)
    with pytest.raises(ValidationError):
        choice(
            evidence=weak,
            evidence_verdict=EvidenceVerdict.RESOLVING,
            status=DecisionStatus.RESOLVED_BY_TEXT,
            chosen_outcome_id="o2",
        )


def test_resolved_by_text_chosen_outcome_must_match_evidence():
    text = "Users can permanently delete their posts."
    ev = verified_evidence(text, "permanently delete", outcome="o2")
    with pytest.raises(ValidationError):
        choice(
            evidence=ev,
            evidence_verdict=EvidenceVerdict.RESOLVING,
            status=DecisionStatus.RESOLVED_BY_TEXT,
            chosen_outcome_id="o1",
        )


def test_user_sourced_evidence_cannot_resolve_by_text():
    ev = verified_evidence("recoverable please", "recoverable", outcome="o1", source=EvidenceSource.USER_ANSWER)
    with pytest.raises(ValidationError):
        choice(
            evidence=ev,
            evidence_verdict=EvidenceVerdict.RESOLVING,
            status=DecisionStatus.RESOLVED_BY_TEXT,
            chosen_outcome_id="o1",
        )


def test_unresolved_requires_material_impact_and_unresolved_audit():
    # not material
    with pytest.raises(ValidationError):
        unresolved_choice(is_material=False)
    # no impact level
    with pytest.raises(ValidationError):
        unresolved_choice(impact_level=None)
    # audit already resolved it -> may not be asked
    text = "Users can permanently delete their posts."
    with pytest.raises(ValidationError):
        unresolved_choice(
            evidence=verified_evidence(text, "permanently delete"),
            evidence_verdict=EvidenceVerdict.RESOLVING,
        )
    # never audited
    with pytest.raises(ValidationError):
        unresolved_choice(evidence_verdict=None)


def test_unresolved_cannot_already_have_an_answer():
    with pytest.raises(ValidationError):
        unresolved_choice(chosen_outcome_id="o1")


def test_non_excluding_evidence_may_still_be_unresolved():
    text = "Users can delete their posts."
    weak = verified_evidence(text, "delete", excludes=False)
    d = unresolved_choice(evidence=weak, evidence_verdict=EvidenceVerdict.NON_EXCLUDING)
    assert d.status is DecisionStatus.UNRESOLVED


def test_candidate_cannot_be_resolved_or_judged():
    with pytest.raises(ValidationError):
        choice(chosen_outcome_id="o1")
    with pytest.raises(ValidationError):
        choice(is_material=True)


def test_not_material_must_say_so():
    ok = choice(
        evidence_verdict=EvidenceVerdict.NONE_FOUND,
        is_material=False,
        impact_level=ImpactLevel.LOW,
        status=DecisionStatus.NOT_MATERIAL,
    )
    assert ok.status is DecisionStatus.NOT_MATERIAL
    with pytest.raises(ValidationError):
        ok.with_changes(is_material=True)


def test_verdict_and_evidence_must_agree():
    with pytest.raises(ValidationError):
        choice(evidence_verdict=EvidenceVerdict.NONE_FOUND, evidence=verified_evidence("a permanently b", "permanently"))
    with pytest.raises(ValidationError):
        choice(evidence_verdict=EvidenceVerdict.RESOLVING)


def test_chosen_outcome_must_exist():
    with pytest.raises(ValidationError):
        unresolved_choice().with_changes(status=DecisionStatus.RESOLVED_BY_USER, chosen_outcome_id="o9")


def test_decision_is_frozen_and_with_changes_returns_new_object():
    d = unresolved_choice()
    with pytest.raises(ValidationError):
        d.status = DecisionStatus.NOT_MATERIAL
    d2 = d.with_changes(status=DecisionStatus.RESOLVED_BY_USER, chosen_outcome_id="o1")
    assert d.status is DecisionStatus.UNRESOLVED and d2.status is DecisionStatus.RESOLVED_BY_USER


def test_with_changes_rejects_unknown_field():
    with pytest.raises(ValueError):
        choice().with_changes(nonsense=1)


def test_custom_answer_can_resolve_a_choice_without_an_outcome():
    d = unresolved_choice().with_changes(
        status=DecisionStatus.RESOLVED_BY_USER,
        resolved_value="Recoverable for a limited period, then removed",
    )
    assert d.chosen_outcome_id is None


# ---------------------------------------------------------------------------
# Question / Turn
# ---------------------------------------------------------------------------


def test_pick_question_needs_two_options():
    with pytest.raises(ValidationError):
        Question(
            decision_key="post_deletion_semantics",
            text="?",
            answer_mode=AnswerMode.PICK,
            options=(QuestionOption(id="o1", label="only one"),),
        )


def test_value_question_must_not_prefill_options():
    with pytest.raises(ValidationError):
        Question(
            decision_key="lockout_threshold",
            text="How many failed attempts?",
            answer_mode=AnswerMode.VALUE_INPUT,
            options=(QuestionOption(id="o1", label="3"), QuestionOption(id="o2", label="5")),
        )
    q = Question(decision_key="lockout_threshold", text="How many failed attempts?", answer_mode=AnswerMode.VALUE_INPUT)
    assert q.options == ()


def test_turn_option_must_be_one_of_those_shown():
    with pytest.raises(ValidationError):
        Turn(index=1, question=pick_question(), answer_kind=AnswerKind.OPTION, selected_option_id="o7", raw_answer="G")


def test_turn_custom_text_rules():
    ok = Turn(index=1, question=pick_question(), answer_kind=AnswerKind.CUSTOM_TEXT, raw_answer="recoverable for 30 days")
    assert ok.selected_option_id is None
    with pytest.raises(ValidationError):
        Turn(index=1, question=pick_question(), answer_kind=AnswerKind.CUSTOM_TEXT, selected_option_id="o1", raw_answer="x")


def test_turn_value_only_for_value_questions():
    with pytest.raises(ValidationError):
        Turn(index=1, question=pick_question(), answer_kind=AnswerKind.VALUE, raw_answer="5")


def test_turn_requires_raw_answer_and_positive_index():
    with pytest.raises(ValidationError):
        Turn(index=1, question=pick_question(), answer_kind=AnswerKind.CUSTOM_TEXT, raw_answer="  ")
    with pytest.raises(ValidationError):
        Turn(index=0, question=pick_question(), answer_kind=AnswerKind.CUSTOM_TEXT, raw_answer="x")


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------


def test_new_session_defaults():
    s = create_session("Users can delete their posts.")
    assert s.phase is Phase.ANALYSING
    assert s.decisions == {} and s.turns == () and s.final_spec is None
    assert s.requirement.context == ""
    assert s.question_budget == 4


def test_state_isolation_between_sessions():
    a = create_session("The system should lock an account after failed login attempts.")
    b = create_session("Users can reset their password.")
    assert a.session_id != b.session_id
    assert a.decisions is not b.decisions
    d = value(evidence_verdict=EvidenceVerdict.NONE_FOUND, is_material=True,
              impact_level=ImpactLevel.HIGH, status=DecisionStatus.UNRESOLVED)
    a2 = a.with_changes(decisions={d.key: d})
    assert b.decisions == {} and a.decisions == {} and len(a2.decisions) == 1


def test_registry_key_must_match_decision_key():
    with pytest.raises(ValidationError, match="does not match"):
        create_session("Users can delete their posts.").with_changes(decisions={"wrong_key": choice()})


def test_pending_question_iff_awaiting_answer():
    s = create_session("Users can delete their posts.")
    d = unresolved_choice()
    with pytest.raises(ValidationError):
        s.with_changes(decisions={d.key: d}, pending_question=pick_question())  # phase not updated
    with pytest.raises(ValidationError):
        s.with_changes(decisions={d.key: d}, phase=Phase.AWAITING_ANSWER)  # no question


def test_pending_question_must_target_an_unresolved_decision():
    s = create_session("Users can delete their posts.")
    with pytest.raises(ValidationError):
        s.with_changes(decisions={"post_deletion_semantics": choice()},
                       phase=Phase.AWAITING_ANSWER, pending_question=pick_question())


def test_with_changes_is_atomic_and_leaves_original_untouched():
    s = create_session("Users can delete their posts.")
    d = unresolved_choice()
    s2 = s.with_changes(decisions={d.key: d}, phase=Phase.AWAITING_ANSWER, pending_question=pick_question())
    assert s2.phase is Phase.AWAITING_ANSWER
    assert s.phase is Phase.ANALYSING and s.decisions == {}


def test_answered_turn_requires_resolved_decision():
    s = create_session("Users can delete their posts.")
    d = unresolved_choice()
    turn = Turn(index=1, question=pick_question(), answer_kind=AnswerKind.OPTION, selected_option_id="o1", raw_answer="A")
    with pytest.raises(ValidationError):
        s.with_changes(decisions={d.key: d}, turns=(turn,))


def test_full_clarification_turn_is_representable():
    s = answered_session()
    assert s.decisions["post_deletion_semantics"].status is DecisionStatus.RESOLVED_BY_USER
    assert len(s.turns) == 1


def test_decision_asked_at_most_once():
    s = answered_session()
    t = s.turns[0]
    with pytest.raises(ValidationError):
        s.with_changes(turns=(t, t.with_changes(index=2)), question_budget=4)


def test_budget_is_enforced_including_the_pending_question():
    s = answered_session()
    with pytest.raises(ValidationError):
        s.with_changes(question_budget=1, decisions={
            **s.decisions,
            "lockout_threshold": value(anchor="delete their posts", evidence_verdict=EvidenceVerdict.NONE_FOUND,
                                        is_material=True, impact_level=ImpactLevel.HIGH,
                                        status=DecisionStatus.UNRESOLVED),
        }, phase=Phase.AWAITING_ANSWER, pending_question=Question(
            decision_key="lockout_threshold", text="?", answer_mode=AnswerMode.VALUE_INPUT))


def test_user_resolved_decision_needs_an_answer():
    s = create_session("Users can delete their posts.")
    resolved = unresolved_choice().with_changes(status=DecisionStatus.RESOLVED_BY_USER, chosen_outcome_id="o1")
    with pytest.raises(ValidationError):
        s.with_changes(decisions={resolved.key: resolved})


def test_stop_reason_no_unresolved_blocks_open_decisions():
    s = create_session("Users can delete their posts.")
    d = unresolved_choice()
    with pytest.raises(ValidationError):
        s.with_changes(decisions={d.key: d}, phase=Phase.FINALISING, stop_reason=StopReason.NO_UNRESOLVED)


def test_finalising_requires_stop_reason_and_complete_requires_final_spec():
    s = create_session("Users can permanently delete their posts.")
    with pytest.raises(ValidationError):
        s.with_changes(phase=Phase.FINALISING)
    with pytest.raises(ValidationError):
        s.with_changes(phase=Phase.COMPLETE, stop_reason=StopReason.NO_UNRESOLVED)


def test_session_completes_with_final_spec():
    s = answered_session()
    spec = FinalSpec(
        requirement_statement="Users can delete their posts; deleted posts remain recoverable.",
        acceptance_criteria=({"id": "AC1", "text": "A deleted post can be restored.", "decision_keys": ("post_deletion_semantics",)},),
        scenarios=({"id": "S1", "title": "Restore", "given": "a deleted post", "when": "the author restores it",
                    "then": "the post is visible again", "decision_keys": ("post_deletion_semantics",)},),
    )
    done = s.with_changes(phase=Phase.COMPLETE, stop_reason=StopReason.NO_UNRESOLVED, final_spec=spec)
    assert done.final_spec is not None


def test_budget_exhausted_requires_budget_used():
    s = answered_session()
    with pytest.raises(ValidationError):
        s.with_changes(phase=Phase.FINALISING, stop_reason=StopReason.BUDGET_EXHAUSTED)  # 1 of 4 used
    ok = s.with_changes(phase=Phase.FINALISING, stop_reason=StopReason.BUDGET_EXHAUSTED, question_budget=1)
    assert ok.phase is Phase.FINALISING


def test_session_budget_bounds():
    with pytest.raises(ValidationError):
        create_session("x y", question_budget=0)
    with pytest.raises(ValidationError):
        create_session("x y", question_budget=11)


# ---------------------------------------------------------------------------
# FinalSpec / RejectedCandidate
# ---------------------------------------------------------------------------


def test_final_spec_needs_criteria_scenarios_and_unique_ids():
    crit = {"id": "AC1", "text": "t"}
    scen = {"id": "S1", "title": "t", "given": "g", "when": "w", "then": "th"}
    with pytest.raises(ValidationError):
        FinalSpec(requirement_statement="r", acceptance_criteria=(), scenarios=(scen,))
    with pytest.raises(ValidationError):
        FinalSpec(requirement_statement="r", acceptance_criteria=(crit,), scenarios=())
    with pytest.raises(ValidationError):
        FinalSpec(requirement_statement="r", acceptance_criteria=(crit, crit), scenarios=(scen,))


def test_rejected_candidate_needs_a_reason():
    RejectedCandidate(raw_key="Use PostgreSQL!", reasons=("implementation term: PostgreSQL",))
    with pytest.raises(ValidationError):
        RejectedCandidate(raw_key="x", reasons=())


# ---------------------------------------------------------------------------
# Proposal models (untrusted LLM output)
# ---------------------------------------------------------------------------


def test_analysis_proposal_is_lenient_about_extras():
    p = AnalysisProposal.model_validate(
        {
            "choice_candidates": [],
            "value_candidates": [],
            "chatter": "ignored",
            "intent": {"actor": "x"},
        }
    )
    assert p.candidates == [] and not hasattr(p, "intent")


def test_candidate_proposal_does_not_judge_meaning():
    # Only one outcome: the proposal parses; validators.py (Step 2) rejects it.
    p = CandidateProposal.model_validate(
        {
            "anchor": "delete their posts",
            "key": "Post Deletion!",
            "category": "state",
            "decision_type": "choice",
            "layer": "behaviour",
            "summary": "s",
            "divergence_scenario": "d",
            "outcomes": [{"label": "a", "effect_in_scenario": "b"}],
        }
    )
    assert len(p.outcomes) == 1


def test_candidate_proposal_rejects_unknown_category():
    with pytest.raises(ValidationError):
        CandidateProposal.model_validate(
            {"anchor": "a b c", "key": "k_k", "category": "vibes", "decision_type": "choice",
             "layer": "behaviour", "summary": "s", "divergence_scenario": "d"}
        )


def test_proposal_json_schema_can_be_generated_for_structured_output():
    schema = AnalysisProposal.model_json_schema()

    assert "choice_candidates" in schema["properties"]
    assert "value_candidates" in schema["properties"]
    assert (
        schema["properties"]["choice_candidates"]["maxItems"]
        == 2
    )
    assert (
        schema["properties"]["value_candidates"]["maxItems"]
        == 2
    )


# ---------------------------------------------------------------------------
# Anchors and size caps (Step 3)
# ---------------------------------------------------------------------------

O3 = Outcome(id="o3", label="Archived deletion", effect_in_scenario="Post is hidden but kept")
O4 = Outcome(id="o4", label="Deferred deletion", effect_in_scenario="Post disappears after a delay")


def test_decision_requires_a_non_empty_anchor():
    with pytest.raises(ValidationError):
        choice(anchor="")
    data = choice().model_dump()
    del data["anchor"]
    with pytest.raises(ValidationError):
        Decision(**data)


def test_session_rejects_a_decision_whose_anchor_is_not_in_the_text():
    s = create_session("Users can reset their password.")
    with pytest.raises(ValidationError, match="anchor"):
        s.with_changes(decisions={"lockout_threshold": value()})  # anchor: "failed login attempts"


def test_anchor_match_ignores_case_and_spacing():
    s = create_session("Users can delete their posts.")
    d = choice(anchor="DELETE   their posts")
    assert s.with_changes(decisions={d.key: d}).decisions


def test_anchor_may_come_from_a_user_answer():
    base = answered_session()  # one answered turn
    custom = Turn(
        index=1,
        question=pick_question(),
        answer_kind=AnswerKind.CUSTOM_TEXT,
        raw_answer="recoverable for 30 days",
    )
    resolved = base.decisions["post_deletion_semantics"].with_changes(
        chosen_outcome_id=None, resolved_value="Recoverable for 30 days"
    )
    s = base.with_changes(decisions={resolved.key: resolved}, turns=(custom,))
    follow_up = value(key="restore_window", anchor="30 days", parameter_name="restore window")
    assert s.with_changes(decisions={**s.decisions, follow_up.key: follow_up})
    # the same anchor with no such answer in the session is ungrounded
    with pytest.raises(ValidationError, match="anchor"):
        base.with_changes(decisions={**base.decisions, follow_up.key: follow_up})


def test_choice_decision_allows_at_most_three_outcomes():
    assert len(choice(outcomes=(O1, O2, O3)).outcomes) == 3
    with pytest.raises(ValidationError, match="at most 3"):
        choice(outcomes=(O1, O2, O3, O4))


def test_candidate_proposal_requires_an_anchor():
    with pytest.raises(ValidationError):
        CandidateProposal.model_validate(
            {"key": "k_k", "category": "state", "decision_type": "choice", "layer": "behaviour",
             "summary": "s", "divergence_scenario": "d"}
        )



def test_analysis_schema_bounds_decoding_and_puts_the_anchor_first():
    schema = AnalysisProposal.model_json_schema()

    # Each candidate list has its own decoding limit.
    assert schema["properties"]["choice_candidates"]["maxItems"] == 2
    assert schema["properties"]["value_candidates"]["maxItems"] == 2

    # Choice candidates require 2-3 outcomes.
    choice = schema["$defs"]["ChoiceCandidateProposal"]
    assert choice["properties"]["outcomes"]["minItems"] == 2
    assert choice["properties"]["outcomes"]["maxItems"] == 3
    assert list(choice["properties"])[0] == "anchor"
    assert "outcomes" in choice["required"]

    # Value candidates require a parameter name and unit.
    value = schema["$defs"]["ValueCandidateProposal"]
    assert "parameter_name" in value["required"]
    assert "parameter_unit" in value["required"]
    assert "outcomes" not in value["properties"]
    assert list(value["properties"])[0] == "anchor"

    assert "intent" not in schema["properties"]

