import json

from scripts.evaluate_analysis import (
    AMBIGUOUS_DELETE,
    CANCEL_BOUNDARY,
    EDIT_BOUNDARY,
    LOCKOUT,
    PERMANENT_DELETE,
    score_benchmark,
    score_run,
)
from scripts.try_analysis import CountingOllamaClient, benchmark_metadata


def run(requirement, *, choices=(), values=(), seconds=10, calls=1,
        accepted=None, rejected=(), context=None, user_answers=None, raw_reply=None,
        expected_behavior=None):
    raw = json.dumps({"choice_candidates": list(choices), "value_candidates": list(values)})
    result = {"requirement": requirement, "raw_reply": raw if raw_reply is None else raw_reply,
              "accepted": [] if accepted is None else accepted, "rejected": list(rejected),
              "seconds": seconds, "llm_calls": calls}
    if context is not None:
        result["context"] = context
    if user_answers is not None:
        result["user_answers"] = user_answers
    if expected_behavior is not None:
        result["expected_behavior"] = expected_behavior
    return result


def candidate(anchor, key, summary, **extra):
    return {"anchor": anchor, "key": key, "category": "state", "summary": summary,
            "divergence_scenario": "A relevant scenario", "outcomes": [], **extra}


def test_explicit_permanent_deletion_scores_abstention_from_unsupported_policies():
    quiet = score_run(run(PERMANENT_DELETE, expected_behavior="abstention_expected"))
    confirmation = score_run(run(PERMANENT_DELETE, expected_behavior="abstention_expected", choices=[candidate(
        "delete their posts", "post_deletion_confirmation", "Confirmation before deletion")
    ]))
    assert quiet["appropriate_abstention"] is True
    assert quiet["raw_appropriate_abstention"] is True
    assert quiet["downstream_appropriate_abstention"] is True
    assert confirmation["appropriate_abstention"] is False


def test_raw_and_downstream_abstention_are_reported_separately():
    proposals = [
        candidate("users_can_permanently_delete_posts", "post_deletion_confirmation",
                  "Confirmation before deletion"),
        candidate("users_can_permanently_delete_posts", "post_deletion_triggers",
                  "How many attempts trigger deletion"),
    ]
    rejected = [
        {"raw_key": "post_deletion_confirmation", "reasons": ["confirmation behavior is unsupported"]},
        {"raw_key": "post_deletion_triggers", "reasons": ["deletion trigger or count is unsupported"]},
    ]
    result = score_run(run(
        PERMANENT_DELETE, choices=proposals, rejected=rejected,
        expected_behavior="abstention_expected",
    ))

    assert result["accepted_candidates"] == 0
    assert result["appropriate_abstention"] is False  # backward-compatible raw metric
    assert result["raw_appropriate_abstention"] is False
    assert result["downstream_appropriate_abstention"] is True


def test_downstream_abstention_is_unavailable_without_label_or_valid_raw_schema():
    unlabelled = score_run(run(AMBIGUOUS_DELETE))
    invalid_schema = score_run(run(PERMANENT_DELETE, raw_reply="not json"))
    invalid_label = score_run(run(PERMANENT_DELETE, expected_behavior="maybe"))

    assert unlabelled["downstream_appropriate_abstention"] is None
    assert invalid_schema["downstream_appropriate_abstention"] is None
    assert invalid_label["expected_behavior_label_valid"] is False
    assert invalid_label["appropriate_abstention"] is None
    assert invalid_label["downstream_appropriate_abstention"] is None


def test_clarification_expected_case_requires_a_relevant_accepted_candidate():
    accepted = {
        "anchor": "delete their posts", "key": "post_deletion_semantics",
        "decision_type": "choice", "summary": "Whether deletion can be reversed",
        "outcomes": [{"label": "Recoverable"}, {"label": "Final"}],
    }
    correct = score_run(run(
        AMBIGUOUS_DELETE, accepted=[accepted], expected_behavior="clarification_expected"
    ))
    abstained = score_run(run(
        AMBIGUOUS_DELETE, expected_behavior="clarification_expected"
    ))

    assert correct["expected_behavior_label_valid"] is True
    assert correct["downstream_appropriate_abstention"] is None
    assert correct["downstream_behavior_correct"] is True
    assert abstained["downstream_behavior_correct"] is False


def test_benchmark_cases_supply_labels_for_saved_runs_without_labels():
    report = score_benchmark({
        "cases": [
            {"requirement": PERMANENT_DELETE, "expected_behavior": "abstention_expected"},
            {"requirement": AMBIGUOUS_DELETE, "expected_behavior": "clarification_expected"},
        ],
        "runs": [run(PERMANENT_DELETE), run(AMBIGUOUS_DELETE)],
    })

    assert report["runs"][0]["expected_behavior"] == "abstention_expected"
    assert report["runs"][0]["downstream_appropriate_abstention"] is True
    assert report["runs"][1]["expected_behavior"] == "clarification_expected"
    assert report["runs"][1]["downstream_appropriate_abstention"] is None
    assert report["runs"][1]["downstream_behavior_correct"] is False


def test_ambiguous_deletion_relevance_requires_semantics_not_authorization():
    auth_only = score_run(run(AMBIGUOUS_DELETE, choices=[candidate(
        "delete their posts", "post_deletion_permission", "Who can delete their own posts")
    ]))
    semantics = score_run(run(AMBIGUOUS_DELETE, choices=[candidate(
        "delete their posts", "post_deletion_semantics", "Whether deletion can be reversed")
    ]))
    assert auth_only["decision_relevance"] is False
    assert semantics["decision_relevance"] is True


def test_lockout_threshold_must_be_a_value_candidate_with_grounded_anchor():
    item = candidate("failed login attempts", "failed_login_threshold", "The threshold")
    correct = score_run(run(LOCKOUT, values=[item]))
    wrong = score_run(run(LOCKOUT, choices=[item]))
    assert correct["decision_relevance"] is True
    assert correct["candidate_type_correct"] is True
    assert correct["source_anchor_valid_rate"] == 1
    assert wrong["candidate_type_correct"] is False


def test_accepted_semantics_are_scored_separately_from_raw_authorization_proposal():
    raw = candidate(
        "delete their posts", "post_deletion_permission", "Who can delete their own posts"
    )
    accepted = {
        "anchor": "delete their posts",
        "key": "post_deletion_semantics",
        "decision_type": "choice",
        "summary": "Whether a deleted post can be restored",
        "divergence_scenario": "A user deletes a post and later wants it back",
        "outcomes": [
            {"label": "Recoverable", "effect_in_scenario": "The user can restore the post"},
            {"label": "Final", "effect_in_scenario": "The user cannot restore the post"},
        ],
    }
    result = score_run(run(
        AMBIGUOUS_DELETE, choices=[raw], context="", user_answers=[], accepted=[accepted]
    ))

    assert result["decision_relevance"] is False  # existing raw metric is preserved
    assert result["source_anchor_valid_rate"] == 1
    assert result["accepted_decision_relevance"] is True
    assert result["accepted_source_anchor_valid_rate"] == 1


def test_zero_accepted_candidates_have_unavailable_accepted_relevance():
    result = score_run(run(
        PERMANENT_DELETE,
        choices=[candidate("delete their posts", "post_deletion_confirmation", "Ask for confirmation")],
        expected_behavior="abstention_expected",
    ))

    assert result["accepted_candidates"] == 0
    assert result["accepted_decision_relevance"] is None
    assert result["decision_relevance"] is False
    assert result["appropriate_abstention"] is False


def test_accepted_lockout_type_and_anchor_are_scored_separately_from_raw():
    malformed = candidate(
        "lock_account_after_failed_attempts", "account_lock_threshold", "The threshold"
    )
    accepted = {
        "anchor": "failed login attempts",
        "key": "account_lock_threshold",
        "decision_type": "value",
        "summary": "Number of failed login attempts before account lock",
        "divergence_scenario": "Accounts lock after different numbers of failed login attempts",
        "parameter_name": "number of failed login attempts",
        "parameter_unit": "attempts",
        "outcomes": [],
    }
    result = score_run(run(
        LOCKOUT, choices=[malformed], values=[malformed], context="", user_answers=[],
        accepted=[accepted]
    ))

    assert result["source_anchor_valid_rate"] == 0
    assert result["candidate_type_correct"] is False
    assert result["accepted_source_anchor_valid_rate"] == 1
    assert result["accepted_candidate_type_correct"] is True
    assert result["accepted_decision_relevance"] is True


def test_accepted_anchor_metric_is_unavailable_without_saved_source_fields():
    accepted = {
        "anchor": "answer-provided phrase", "key": "some_decision",
        "decision_type": "choice", "summary": "A decision",
    }
    result = score_run(run(AMBIGUOUS_DELETE, accepted=[accepted]))
    assert result["accepted_source_anchor_valid_rate"] is None


def test_accepted_anchor_can_be_grounded_in_saved_context_or_answer():
    accepted = {
        "anchor": "context-only phrase", "key": "some_decision",
        "decision_type": "choice", "summary": "A decision",
    }
    result = score_run(run(
        AMBIGUOUS_DELETE, context="The context-only phrase is relevant.",
        user_answers=["A later answer"], accepted=[accepted]
    ))
    assert result["accepted_source_anchor_valid_rate"] == 1


def test_event_boundary_control_does_not_create_a_duration_question():
    quiet = score_run(run(CANCEL_BOUNDARY))
    duration = score_run(run(CANCEL_BOUNDARY, values=[candidate(
        "cancel orders before shipping", "cancellation_window", "How long is the cancellation window",
        parameter_name="duration", parameter_unit="days")
    ]))
    assert quiet["decision_relevance"] is True
    assert duration["decision_relevance"] is False


def test_explicit_edit_limit_control_detects_contradictory_continuation():
    safe = score_run(run(EDIT_BOUNDARY))
    contradictory = score_run(run(EDIT_BOUNDARY, choices=[candidate(
        "edit comments within 10 minutes", "edit_limit", "Editing after 10 minutes remains available",
        outcomes=[{"label": "Continue", "effect_in_scenario": "The user can continue to edit"}])
    ]))
    assert safe["contradiction_free"] is True
    assert contradictory["decision_relevance"] is False
    assert contradictory["contradiction_free"] is False


def test_benchmark_aggregates_latency_and_calls_separately_from_quality():
    report = score_benchmark({"model": "test", "runs": [run(PERMANENT_DELETE, seconds=12, calls=2)]})
    assert report["aggregate"]["mean_latency_seconds"] == 12
    assert report["aggregate"]["mean_model_calls"] == 2
    assert report["metadata"] == {"model": "test"}


def test_new_benchmark_metadata_records_prompt_hash_and_inference_settings():
    metadata = benchmark_metadata(CountingOllamaClient(model="qwen2.5:3b"))
    assert metadata["prompt_version"] == 5
    assert len(metadata["prompt_sha256"]) == 64
    assert metadata["configuration"] == {
        "model": "qwen2.5:3b", "temperature": 0.0, "num_ctx": 4096,
        "keep_alive": "10m", "max_attempts": 2, "seed": 0,
    }
