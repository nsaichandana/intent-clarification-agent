"""Structural checks for the held-out human-reviewed workflow dataset."""

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "evaluation" / "held_out_workflow_cases.json"
REGRESSION_PATH = PROJECT_ROOT / "evaluation" / "analysis_benchmark_cases.json"


def _dataset():
    return json.loads(DATASET_PATH.read_text(encoding="utf-8"))


def test_held_out_dataset_is_separate_and_contains_realistic_case_count():
    dataset = _dataset()
    regression_cases = json.loads(REGRESSION_PATH.read_text(encoding="utf-8"))

    assert dataset["held_out"] is True
    assert dataset["separate_from"] == REGRESSION_PATH.name
    assert dataset["evaluation_mode"] == "human_review_required"
    assert dataset["automated_semantic_scoring"] is False
    assert 8 <= len(dataset["cases"]) <= 12
    assert {case["prompt"] for case in dataset["cases"]}.isdisjoint(
        {case["requirement"] for case in regression_cases}
    )


def test_each_case_has_complete_labels_and_human_review_rubric():
    dataset = _dataset()
    ids = [case["id"] for case in dataset["cases"]]
    required_rubric_sections = {
        "material_ambiguities_and_evidence",
        "acceptable_clarification_questions",
        "unnecessary_or_unsupported_questions",
        "answer_handling",
        "final_output_review",
        "manual_review_only",
    }

    assert len(ids) == len(set(ids))
    for case in dataset["cases"]:
        assert case["prompt"].strip()
        assert isinstance(case["domain"], str) and case["domain"].strip()
        assert isinstance(case["question_budget"], int)
        assert 1 <= case["question_budget"] <= 10

        behavior = case["expected_behavior"]
        assert set(behavior) == {
            "clarification_expected",
            "appropriate_abstention_expected",
        }
        assert all(type(value) is bool for value in behavior.values())
        assert behavior["clarification_expected"] != behavior[
            "appropriate_abstention_expected"
        ]

        assert case["coverage"]
        rubric = case["rubric"]
        assert required_rubric_sections <= set(rubric)
        ambiguity = rubric["material_ambiguities_and_evidence"]
        assert isinstance(ambiguity["items"], list)
        assert isinstance(ambiguity["sufficiently_specified_evidence"], list)
        for item in ambiguity["items"]:
            assert item["decision"].strip()
            assert item["evidence"]
            assert item["why_material"].strip()
        assert isinstance(rubric["acceptable_clarification_questions"], list)
        assert isinstance(rubric["unnecessary_or_unsupported_questions"], list)
        assert rubric["answer_handling"]["general_review"].strip()
        assert isinstance(rubric["answer_handling"]["answer_scenarios"], list)
        final_review = rubric["final_output_review"]
        for field in (
            "requirement_statement_should_preserve",
            "acceptance_criteria_should_cover",
            "verification_scenarios_should_cover",
            "unresolved_behavior_must_remain_explicit",
        ):
            assert isinstance(final_review[field], list)
        assert rubric["manual_review_only"]


def test_dataset_covers_required_workflow_situations():
    dataset = _dataset()
    coverage = {label for case in dataset["cases"] for label in case["coverage"]}

    assert {
        "material_ambiguity",
        "sufficiently_specified_behavior",
        "missing_quantitative_parameter",
        "conflicting_requirements",
        "answer_resolves_one_leaves_another",
        "question_budget_limit",
    } <= coverage

    partial_resolution = next(
        case for case in dataset["cases"]
        if "answer_resolves_one_leaves_another" in case["coverage"]
    )
    scenarios = partial_resolution["rubric"]["answer_handling"]["answer_scenarios"]
    assert any(item["must_remain_unresolved"] for item in scenarios)

    budget_case = next(
        case for case in dataset["cases"] if "question_budget_limit" in case["coverage"]
    )
    assert budget_case["question_budget"] < 4
