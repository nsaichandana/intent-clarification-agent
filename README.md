# Minimal Intent Clarification Agent

Turn an incomplete software requirement into a clearer, testable specification.

The agent uses a staged workflow:

1. **Analysis** proposes potentially unresolved user-visible decisions.
2. **Python validators** reject malformed, ungrounded, duplicate, or unsupported candidates.
3. **Evidence audit** checks whether the requirement already settles a decision.
4. **Impact assessment and question selection** determine whether a remaining ambiguity is important enough to ask about.
5. **Answer application** records the user's choice and resumes the workflow.
6. **Finalisation** generates acceptance criteria and Given–When–Then scenarios.

The model proposes; deterministic Python checks enforce structural and grounding rules. Model output is still probabilistic, so generated specifications should be reviewed before being treated as authoritative requirements.

## Requirements

- Python 3.11 or newer (tested by the project author on Python 3.13)
- [Ollama](https://ollama.com/) running locally
- A model pulled locally, by default `gemma3:4b`

## Setup (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
ollama pull gemma3:4b
```

Make sure the Ollama application/server is running. Then launch the interface:

```powershell
python -m streamlit run app_ui.py
```

The first analysis can take a while on CPU-only systems. The UI keeps the current workflow in Streamlit session state; refreshes in the same browser session generally retain it, but it is not a durable database-backed session store.

## Configuration

Edit `.env` locally if needed:

```dotenv
OLLAMA_MODEL=gemma3:4b
OLLAMA_NUM_CTX=4096
# Optional, if Ollama is not listening at its default address:
# OLLAMA_HOST=http://localhost:11434
```

Do not commit `.env`, API keys, or other credentials. The current Ollama workflow does not require an OpenRouter API key.

## Run tests

```powershell
python -m pytest -q
```

The unit tests use fake/stub LLM responses and do not require a running model. For a real-model smoke test:

```powershell
python scripts/smoke_llm.py
```

Real-model results can vary by model and prompt. Review `evaluation/analysis_run_latest.json` after running the evaluation script; it is generated output and should not be treated as a deterministic test result.

## Important limitations

- The validator can enforce exact grounding, structural rules, duplicate detection, and several deterministic guards. It cannot fully prove that a proposed policy is semantically necessary.
- Final-spec validation checks schema and unresolved-decision references, but it cannot guarantee every generated criterion is a perfect paraphrase of the source. Review the output before using it as a formal contract.
- Rejected-candidate reasons are shown in the interface to help diagnose why a requirement resulted in no clarification questions.
