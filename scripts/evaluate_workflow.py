"""Interactively evaluate the held-out dataset through the real workflow.

Run from the project root with Ollama available:
    python scripts/evaluate_workflow.py

This records workflow outputs for human review; it does not automatically score
semantic quality or feed expected labels/rubrics to the model.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.llm.ollama_client import OllamaClient
from app.schemas import AnswerKind, AnswerMode, Phase, create_session
from app.stages.finalise import run_finalisation
from app.stages.orchestrate import run_orchestration, submit_answer


DEFAULT_DATASET = PROJECT_ROOT / "evaluation" / "held_out_workflow_cases.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "evaluation" / "held_out_workflow_run_latest.json"


def _diagnostic(error: Exception, llm: OllamaClient) -> dict:
    diagnostic = {"type": type(error).__name__, "message": str(error)}
    raw_output = getattr(llm, "last_raw", "")
    if raw_output:
        diagnostic["raw_model_output"] = raw_output
    return diagnostic


def _finalise_safely(llm: OllamaClient, session):
    """Return a finalised session or retain the finalising state and error."""
    try:
        return run_finalisation(llm, session), None
    except Exception as error:
        return session, _diagnostic(error, llm)


def _record(case: dict, session, error: dict | None = None) -> dict:
    return {
        "case_id": case["id"],
        "expected_behavior": case["expected_behavior"],
        "prompt": case["prompt"],
        "question_budget": case["question_budget"],
        "phase": session.phase.value,
        "stop_reason": session.stop_reason.value if session.stop_reason else None,
        "status": "failed" if error else (
            "completed" if session.final_spec is not None else "incomplete"
        ),
        "session": session.model_dump(mode="json"),
        "error": error,
    }


def _completed_run_ids(runs: list[dict]) -> set[str]:
    """Recognise current records and successful records from older artifacts."""
    return {
        run["case_id"]
        for run in runs
        if run.get("status") == "completed"
        or (
            "status" not in run
            and run.get("phase") == Phase.COMPLETE.value
            and not run.get("error")
        )
    }


def _save(
    path: Path,
    dataset_id: str,
    model: str,
    runs: list[dict],
    started_at_utc: str,
    evaluation_label: str,
    selected_case_ids: list[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset_id": dataset_id,
        "model": model,
        "evaluation_label": evaluation_label,
        "selected_case_ids": selected_case_ids,
        "started_at_utc": started_at_utc,
        "runs": runs,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _submit_interactive_answer(llm: OllamaClient, session):
    question = session.pending_question
    if question is None:
        raise ValueError("session is awaiting an answer but has no pending question")

    print(f"\nClarification ({question.decision_key}): {question.text}")
    answer_kind: AnswerKind
    selected_option_id = None
    if question.answer_mode is AnswerMode.PICK:
        for option in question.options:
            print(f"  {option.id}: {option.label}")
        print("Enter an option id/label or a custom answer.")
        raw_answer = input("Answer (:skip saves this case and continues; :quit saves and stops): ").strip()
        if raw_answer == ":quit":
            return session, True, None
        if raw_answer == ":skip":
            return session, "skip", None
        selected = next(
            (option for option in question.options
             if raw_answer.casefold() in {option.id.casefold(), option.label.casefold()}),
            None,
        )
        if selected:
            answer_kind = AnswerKind.OPTION
            selected_option_id = selected.id
            raw_answer = selected.label
        else:
            answer_kind = AnswerKind.CUSTOM_TEXT
    else:
        raw_answer = input("Value (:skip saves this case and continues; :quit saves and stops): ").strip()
        if raw_answer == ":quit":
            return session, True, None
        if raw_answer == ":skip":
            return session, "skip", None
        answer_kind = AnswerKind.VALUE

    updated, _report = submit_answer(
        llm,
        session,
        answer_kind=answer_kind,
        raw_answer=raw_answer,
        selected_option_id=selected_option_id,
    )
    # Reanalysis may select another unresolved material decision. Keep the
    # case in its pending phase so the caller can collect the next answer;
    # finalisation is only valid after the graph routes to FINALISING.
    if updated.phase is Phase.FINALISING:
        updated, error = _finalise_safely(llm, updated)
    else:
        error = None
    return updated, False, error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--case-id", help="run only one dataset case")
    selection.add_argument(
        "--case-ids", nargs="+", help="run only these dataset cases, in dataset order"
    )
    parser.add_argument(
        "--evaluation-label", default="held_out_human_review",
        help="label stored in the output artifact metadata",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue using records already present in --out",
    )
    parser.add_argument(
        "--incomplete",
        choices=("skip", "retry"),
        default="skip",
        help=(
            "when resuming, preserve and skip existing incomplete/failed cases "
            "(default), or explicitly retry them"
        ),
    )
    args = parser.parse_args()

    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    cases = dataset["cases"]
    if args.case_id:
        cases = [case for case in cases if case["id"] == args.case_id]
        if not cases:
            parser.error(f"unknown case id: {args.case_id}")
    elif args.case_ids:
        requested = set(args.case_ids)
        known = {case["id"] for case in cases}
        unknown = requested - known
        if unknown:
            parser.error("unknown case id(s): " + ", ".join(sorted(unknown)))
        cases = [case for case in cases if case["id"] in requested]

    llm = OllamaClient.from_env()
    runs: list[dict] = []
    started_at_utc = datetime.now(timezone.utc).isoformat()
    if args.resume and args.out.exists():
        previous = json.loads(args.out.read_text(encoding="utf-8"))
        if previous.get("dataset_id") != dataset["dataset_id"]:
            parser.error("cannot resume: output dataset_id does not match the selected dataset")
        if previous.get("model") != llm.model:
            parser.error("cannot resume: output model does not match the configured Ollama model")
        previous_label = previous.get("evaluation_label")
        if previous_label and previous_label != args.evaluation_label:
            parser.error("cannot resume: evaluation_label does not match the existing output")
        runs = previous.get("runs", [])
        started_at_utc = previous.get("started_at_utc", started_at_utc)
    elif args.out.exists():
        parser.error("output already exists; choose a new --out path or use --resume")

    successful_ids = _completed_run_ids(runs)
    existing_records = {run.get("case_id"): run for run in runs}
    stop_requested = False
    print(f"Model: {llm.model}; cases: {len(cases)}")
    print("Expected labels and rubrics are withheld from model prompts and used only for human review.")

    for case in cases:
        if case["id"] in successful_ids:
            print(f"\nSkipping completed case on resume: {case['id']}")
            continue
        previous_record = existing_records.get(case["id"])
        if args.resume and previous_record and args.incomplete == "skip":
            print(
                f"\nPreserving existing {previous_record.get('status', 'unfinished')} "
                f"record without rerunning: {case['id']}"
            )
            continue
        print("\n" + "=" * 76)
        print(f"Case: {case['id']} ({case['domain']})")
        print(case["prompt"])
        session = create_session(case["prompt"], question_budget=case["question_budget"])
        error = None
        try:
            session, _report = run_orchestration(llm, session)
            if session.phase is Phase.FINALISING:
                session, error = _finalise_safely(llm, session)

            while session.phase is Phase.AWAITING_ANSWER:
                print(f"Questions used: {len(session.turns) + 1}/{case['question_budget']}")
                session, stop_requested, error = _submit_interactive_answer(llm, session)
                if stop_requested or error:
                    break
        except Exception as exception:
            error = _diagnostic(exception, llm)

        print(f"Workflow result: {session.phase.value}; stop={session.stop_reason}")
        if error:
            print(f"Case failed during workflow evaluation: {error['type']}: {error['message']}")
        if session.final_spec:
            print("Final specification:")
            print(session.final_spec.model_dump_json(indent=2))
        record = _record(case, session, error)
        existing_index = next(
            (index for index, run in enumerate(runs) if run.get("case_id") == case["id"]),
            None,
        )
        if existing_index is None:
            runs.append(record)
        else:
            runs[existing_index] = record
        _save(
            args.out,
            dataset["dataset_id"],
            llm.model,
            runs,
            started_at_utc,
            args.evaluation_label,
            [case["id"] for case in cases],
        )
        if stop_requested is True:
            break

    print(f"\nSaved human-review records to: {args.out}")


if __name__ == "__main__":
    main()
