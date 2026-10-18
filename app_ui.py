
import streamlit as st

from app.llm.ollama_client import OllamaClient
from app.schemas import AnswerKind, AnswerMode, Phase, create_session
from app.stages.orchestrate import (
    run_workflow,
    submit_answer_and_continue,
)


st.set_page_config(
    page_title="Intent Clarification Agent",
    page_icon="🔎",
    layout="wide",
)

st.title("Intent Clarification Agent")
st.caption(
    "Turn an incomplete requirement into a clearer, testable specification."
)

# Keep the workflow session across Streamlit reruns.
if "workflow_session" not in st.session_state:
    st.session_state.workflow_session = None

if "llm_client" not in st.session_state:
    st.session_state.llm_client = None


def get_llm():
    if st.session_state.llm_client is None:
        st.session_state.llm_client = OllamaClient.from_env()
    return st.session_state.llm_client


def start_workflow(requirement: str, context: str, budget: int):
    llm = get_llm()
    session = create_session(
        text=requirement,
        context=context,
        question_budget=budget,
    )
    session, _report = run_workflow(llm, session)
    st.session_state.workflow_session = session


def answer_question(
    answer_kind: AnswerKind,
    raw_answer: str,
    selected_option_id: str | None = None,
):
    llm = get_llm()
    session = st.session_state.workflow_session

    session, _report = submit_answer_and_continue(
        llm,
        session,
        answer_kind=answer_kind,
        raw_answer=raw_answer,
        selected_option_id=selected_option_id,
    )
    st.session_state.workflow_session = session


def show_final_spec(session):
    spec = session.final_spec
    if spec is None:
        return

    st.subheader("Final specification")
    st.markdown("### Requirement")
    st.write(spec.requirement_statement)

    st.markdown("### Acceptance criteria")
    for criterion in spec.acceptance_criteria:
        st.markdown(f"**{criterion.id}** — {criterion.text}")

    st.markdown("### Verification scenarios")
    for scenario in spec.scenarios:
        with st.expander(f"{scenario.id}: {scenario.title}"):
            st.markdown(f"**Given:** {scenario.given}")
            st.markdown(f"**When:** {scenario.when}")
            st.markdown(f"**Then:** {scenario.then}")

    st.download_button(
        label="Download session JSON",
        data=session.model_dump_json(indent=2),
        file_name="intent_clarification_result.json",
        mime="application/json",
    )


# -------------------- New requirement --------------------

session = st.session_state.workflow_session

if session is None:
    st.subheader("Describe your requirement")

    with st.form("requirement_form"):
        requirement = st.text_area(
            "Requirement",
            placeholder=(
                "Example: Users can share playlists with other users."
            ),
            height=130,
        )

        context = st.text_area(
            "Additional context (optional)",
            placeholder="Add relevant business rules or constraints.",
            height=90,
        )

        budget = st.slider(
            "Maximum clarification questions",
            min_value=1,
            max_value=10,
            value=4,
        )

        submitted = st.form_submit_button(
            "Analyze requirement",
            type="primary",
        )

    if submitted:
        if not requirement.strip():
            st.error("Enter a requirement before continuing.")
        else:
            try:
                with st.spinner(
                    "Analyzing and validating possible ambiguities..."
                ):
                    start_workflow(requirement, context, budget)
                st.rerun()
            except Exception as exc:
                st.error(f"Workflow failed: {exc}")

# -------------------- Existing workflow --------------------

else:
    st.subheader("Your requirement")
    st.write(session.requirement.text)

    if session.requirement.context:
        with st.expander("Additional context"):
            st.write(session.requirement.context)

    st.caption(
        f"Questions answered: {len(session.turns)} / "
        f"{session.question_budget}"
    )

    if session.phase is Phase.AWAITING_ANSWER:
        question = session.pending_question

        st.divider()
        st.subheader("Clarification needed")
        st.write(question.text)

        with st.form(
            f"answer_form_{session.session_id}_{len(session.turns)}"
        ):
            selected_option_id = None
            raw_answer = ""
            answer_kind = None

            if question.answer_mode is AnswerMode.PICK:
                options = list(question.options)
                labels = {option.id: option.label for option in options}

                choices = list(labels.values())
                custom_label = "Other — enter my own answer"

                if question.allow_custom:
                    choices.append(custom_label)

                selected_label = st.radio(
                    "Choose the intended behavior",
                    choices,
                )

                if question.allow_custom and selected_label == custom_label:
                    raw_answer = st.text_input(
                        "Your answer",
                        placeholder="Describe the intended behavior",
                    )
                    answer_kind = AnswerKind.CUSTOM_TEXT
                else:
                    selected_option_id = next(
                        option_id
                        for option_id, label in labels.items()
                        if label == selected_label
                    )
                    raw_answer = selected_label
                    answer_kind = AnswerKind.OPTION

            else:
                raw_answer = st.text_input(
                    "Your answer",
                    placeholder="Enter a value or rule",
                )
                answer_kind = AnswerKind.VALUE

            submitted_answer = st.form_submit_button(
                "Submit answer",
                type="primary",
            )

        if submitted_answer:
            if not raw_answer.strip():
                st.warning("Enter an answer before continuing.")
            else:
                try:
                    with st.spinner(
                        "Applying your answer and continuing the workflow..."
                    ):
                        answer_question(
                            answer_kind=answer_kind,
                            raw_answer=raw_answer.strip(),
                            selected_option_id=selected_option_id,
                        )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not process the answer: {exc}")

    elif session.phase is Phase.COMPLETE:
        st.success("The clarification workflow is complete.")
        show_final_spec(session)

    else:
        st.info(f"Workflow status: {session.phase.value}")

    # Useful transparency for the project demonstration.
    with st.expander("Workflow details"):
        st.write("**Phase:**", session.phase.value)
        st.write("**Stop reason:**", session.stop_reason.value if session.stop_reason else "Not set")
        st.write("**Decisions recorded:**", len(session.decisions))
        st.write("**Rejected candidates:**", len(session.rejected))

        if session.decisions:
            st.markdown("**Decision audit trail**")
            for decision in session.decisions.values():
                with st.container(border=True):
                    st.markdown(f"**{decision.key}** — {decision.summary}")
                    st.caption(f"Status: {decision.status.value} · Category: {decision.category.value}")
                    if decision.evidence_verdict is not None:
                        st.write(f"Evidence verdict: {decision.evidence_verdict.value}")
                    if decision.is_material is not None:
                        st.write(f"Material: {decision.is_material}")
                        if decision.impact_reason:
                            st.write(f"Impact reasoning: {decision.impact_reason}")

        if session.rejected:
            st.markdown("**Why candidates were rejected**")
            for index, candidate in enumerate(session.rejected, start=1):
                title = candidate.summary or candidate.raw_key
                with st.expander(f"{index}. {title} ({candidate.raw_key})"):
                    for reason in candidate.reasons:
                        st.write(f"- {reason}")
                    st.caption(f"Analysis pass: {candidate.analysis_pass}")

        if session.turns:
            st.markdown("**Clarification history**")
            for turn in session.turns:
                st.markdown(f"**Q{turn.index}:** {turn.question.text}")
                st.markdown(f"**Answer:** {turn.raw_answer}")

    if st.button("Start a new requirement"):
        st.session_state.workflow_session = None
        st.rerun()
