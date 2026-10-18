# Intent Clarification Agent

**An AI-powered agent that identifies ambiguity in user requirements, asks targeted clarification questions, and generates structured specifications.**

## Overview

The Intent Clarification Agent helps transform incomplete or ambiguous user requests into clearer, structured software requirements.

Instead of immediately assuming missing details, the agent analyzes a request, identifies potentially important uncertainties, evaluates which uncertainties require clarification, and asks questions when necessary. It then incorporates the user's answers and produces a structured specification while preserving unresolved behavior explicitly.

The project combines local Large Language Models (LLMs), workflow orchestration, validation rules, and automated testing to build a more controlled requirement-clarification process.

## Problem Statement

Natural-language requirements often omit important details, such as permissions, thresholds, business rules, and expected system behavior.

If an AI system silently fills these gaps with assumptions, the resulting specification may not reflect the user's actual intent.

This project addresses that problem by introducing a clarification workflow that aims to:

- Detect potentially ambiguous or incomplete requirements.
- Identify which missing details materially affect system behavior.
- Ask focused questions instead of making unsupported assumptions.
- Process user answers and reassess the remaining uncertainties.
- Preserve unresolved behavior rather than inventing decisions.
- Generate structured acceptance criteria and verification scenarios.

## Key Features

- **Requirement analysis:** Extracts candidate decisions and potentially ambiguous behavior from natural-language requests.
- **Materiality assessment:** Evaluates whether an uncertainty needs clarification.
- **Targeted questions:** Selects clarification questions based on unresolved decisions and their priorities.
- **Answer handling:** Validates and incorporates user responses into the clarification workflow.
- **Iterative clarification:** Reanalyzes requirements after answers, including when new uncertainties emerge.
- **Structured finalisation:** Produces a requirement statement, acceptance criteria, and verification scenarios.
- **Validation safeguards:** Checks requirement coverage, decision consistency, and unsupported or contradictory behavior using validation rules.
- **Local LLM support:** Integrates with Ollama to run supported models locally.
- **Interactive interface:** Provides a Streamlit-based user interface.
- **Evaluation tooling:** Includes scripts and datasets for evaluating analysis and end-to-end workflow behavior.
- **Automated tests:** Covers individual stages, validators, orchestration, and workflow behavior.

## System Architecture

The application uses a staged workflow coordinated through LangGraph.

```text
User Requirement
       |
       v
Requirement Analysis
       |
       v
Evidence and Materiality Assessment
       |
       v
Audit and Decision Validation
       |
       v
Clarification Question Selection
       |
       v
Ask User / Receive Answer
       |
       v
Reanalyze and Update Decisions
       |
       +---- More clarification needed ----> Repeat
       |
       v
Final Specification Generation
       |
       v
Validation and Coverage Checks
       |
       v
Structured Requirement Specification
```

The workflow can stop asking questions when the available question budget is exhausted. In such cases, unresolved material behavior should remain explicitly unspecified rather than being silently decided.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application and workflow logic |
| LangGraph | Workflow orchestration |
| Ollama | Local LLM inference |
| Streamlit | Interactive user interface |
| Pydantic | Structured data models and schema validation |
| Pytest | Automated testing |

## Project Structure

```text
intent-clarification-agent/
├── app/
│   ├── llm/                 # LLM interfaces and Ollama integration
│   ├── prompts/             # Model prompts
│   ├── stages/              # Analysis, audit, question selection,
│   │                        # answer handling, and finalisation
│   ├── schemas.py           # Structured data models
│   ├── validators.py        # Validation rules
│   └── workflow_graph.py    # LangGraph workflow
├── evaluation/              # Evaluation datasets and result artifacts
├── scripts/                 # Evaluation and development scripts
├── tests/                   # Automated tests
├── app_ui.py                # Streamlit interface
├── requirements.txt         # Python dependencies
├── .env.example             # Example environment configuration
├── PROJECT_AUDIT.md         # Project audit and implementation notes
└── README.md
```

## Getting Started

### Prerequisites

Install the following before running the application:

- Python 3.13 or a compatible Python version.
- Git.
- Ollama, if you want to run the application with a local LLM.
- A compatible model downloaded through Ollama.

### 1. Clone the repository

```bash
git clone https://github.com/nsaichandana/intent-clarification-agent.git
cd intent-clarification-agent
```

### 2. Create a virtual environment

**Windows — PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell activation is restricted, you can use the environment's Python executable directly.

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure the environment

Review `.env.example` and configure any required environment variables according to the project's implementation.

Do not commit API keys, passwords, local credentials, or private configuration files.

### 5. Configure Ollama

Install and start Ollama, then download a model supported by the application.

For example, to download Qwen 2.5 3B:

```bash
ollama pull qwen2.5:3b
```

Make sure the configured model name matches the model available in your Ollama installation.

### 6. Launch the application

Run the Streamlit interface from the project root:

```bash
streamlit run app_ui.py
```

Follow the URL displayed in the terminal to access the application in your browser.

## Running Tests

Run the full automated test suite from the project root:

```bash
python -m pytest -q
```

The Version 2 implementation was verified locally with:

**372 tests passed.**

This result demonstrates that the automated test suite passed in the tested environment. It does not establish that every possible natural-language requirement will be handled correctly.

## Evaluation

The project includes evaluation datasets, scripts, and recorded results for examining both analysis-stage behavior and end-to-end clarification workflows.

The evaluation process considers aspects such as:

- Candidate decision relevance.
- Evidence and anchor validity.
- Decision-type correctness.
- Numeric grounding.
- Contradiction handling.
- Appropriate abstention when clarification is unnecessary.
- Clarification behavior and final specification generation.

Evaluation results should be interpreted in context. Small test sets and heuristic evaluation metrics do not establish general performance across all domains. Model behavior can also vary with the selected model, prompt, and requirement wording.

## Design Principles

### 1. Clarify before assuming

When a missing detail materially affects behavior, the agent should ask the user rather than silently inventing an answer.

### 2. Preserve user intent

Clarification answers should update the relevant decisions without unnecessarily changing unrelated requirements.

### 3. Keep unresolved behavior explicit

If a material decision remains unresolved, the final specification should identify that uncertainty instead of presenting an unsupported choice as a confirmed requirement.

### 4. Validate generated specifications

The application uses structured schemas and rule-based checks to identify certain inconsistencies, missing coverage, and unsupported behavior. These checks improve control but are not a guarantee of complete semantic correctness.

### 5. Test the workflow

Automated tests cover important workflow paths, validation behavior, and edge cases, including newly discovered uncertainties after the last permitted answer.

## Current Limitations

- LLM-generated decisions and questions may still be incorrect or incomplete.
- Rule-based validators cannot reliably detect every semantic error.
- Model quality, response time, and resource requirements depend on the chosen model and hardware.
- Evaluation results are based on the included datasets and should not be treated as proof of generalization.
- Complex requirements may need multiple clarification rounds or human review.

## Future Improvements

Potential directions for further development include:

- Improving semantic evaluation of clarification questions.
- Expanding held-out evaluation datasets.
- Measuring end-to-end completion quality across different local models.
- Improving prioritization of high-impact ambiguities.
- Adding richer requirement traceability and specification export.
- Enhancing user feedback and correction mechanisms.

## Contributing

Contributions, bug reports, and suggestions are welcome.

1. Fork the repository.
2. Create a feature branch.
3. Implement and test your changes.
4. Submit a pull request describing the changes and validation performed.

## Author

**Saichandana Nunna**

GitHub: [@nsaichandana](https://github.com/nsaichandana)

## License

Add the project's chosen open-source license before redistributing or reusing the code under specific licensing terms.
