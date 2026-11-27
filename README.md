# Technical Task Evaluator

An LLM agent (Gemini) that checks a technical task / SRS against the requirement-quality criteria in [criteria/](criteria/) and writes a report in Russian to [report/](report/).

**Run (from the project folder, with `GEMINI_API_KEY` in `.env`):**

```powershell
python -m agent
```

## Criteria

| Level | Source | Codes |
| :--- | :--- | :--- |
| Individual requirement | ISO/IEC/IEEE 29148 §5.2.5 + IEEE 830 §4.3.1, 4.3.2, 4.3.3, 4.3.5, 4.3.6, 4.3.8 | `I-NEC` … `I-TRC` |
| Set of requirements | ISO/IEC/IEEE 29148 §5.2.6 + IEEE 830 §4.3.3, 4.3.4, 4.3.5, 4.3.7, 4.3.8 | `S-CMP` … `S-TRC` |

The catalog lives in [agent/schemas.py](agent/schemas.py). The full text of every `.md` file in `criteria/` goes into the prompt. A run stops if a clause the catalog references (for example `4.3.6`) is missing from those files.

## How it works

1. **Segmentation.** The document is split into requirements `R-01…`. Document IDs such as `Ф-1` are kept, and each requirement keeps a verbatim quote.
2. **Per-requirement check.** One LLM call per requirement covers all `I-*` criteria and runs in parallel (`--workers`).
3. **Set check.** One call covers all `S-*` criteria and cross-checks the document's parts against each other (requirements ↔ acceptance criteria ↔ API ↔ data).
4. **Verdict.** Readiness for development and testing, plus a list of priority fixes.

Every quote the model returns is matched against the source text, ignoring markdown, whitespace, and table pipes, and is mapped to line numbers (`стр. N`). A quote that is not found is marked `⚠ цитата не найдена` and counted in the summary. The counts and the critical-defect list are computed in code, not by the model.

## Setup and run

```powershell
pip install -r requirements.txt
# .env (git-ignored):
#   GEMINI_API_KEY=...
#   GEMINI_MODEL=gemini-4-hydrogen   # optional
python -m agent                                   # checks docs/requirements.md
python -m agent --doc path\to\other.md --model gemini-4-carbon --workers 6
python -m agent --list-models                     # models available for your key
```

Before the run, the agent checks that the requested model (`--model`, then `GEMINI_MODEL`, then `gemini-4-hydrogen`) is available for your key. If it is not available, for example because it was retired, the agent switches to the first available model in this order: `gemini-4-hydrogen`, `gemini-4-carbon`, `gemini-4-neon`, `gemini-3.5-flash-lite`. If none of those is available, it uses the newest available Gemini text model. The switch is printed to the console and recorded in the report's run passport.

Each run writes two files to `report/`: `<doc>_<YYYYmmdd-HHMMSS>.md` (the report) and a `.json` file with the raw results.

## Agent version

The run passport records `git describe --tags --always`. If `agent/` or `criteria/` has uncommitted changes, it says so. Commit or tag before a run you want to reproduce.

## Tests

```powershell
python -m pytest -q tests
```

The tests use a fake LLM and need no API key.
