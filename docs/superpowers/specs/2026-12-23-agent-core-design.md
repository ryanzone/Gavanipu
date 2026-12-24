# Gavanipu agent core: design

Date: 2026-12-23. Status: waiting for approval.

## Why

Patients in underserved communities leave hospital with instructions that are hard to follow. Gavanipu helps them organise and follow that care. It gives navigation and administrative help only, never diagnosis, prescribing or medication changes.

This document covers Ryan's part: the LLM integration, the LangGraph graph, the coordinator and two agents.

## Goals

- Talk to a local model through LM Studio.
- Turn document text into extracted instructions, each with a source quote.
- Turn those instructions into prioritised tasks and a timeline.
- Run both agents end to end under an LLM coordinator, on shared state.
- Leave clear places for teammates' code.

## Not in this part

- OCR, PDF parsing, FastAPI, PostgreSQL, deployment (Janavi)
- RAG, Qdrant, source verification against healthcare references (Shreyash)
- Priority rules, appointments, safety rules, AI evaluation (Syed)
- Translation into regional languages, reminders, profile agent, MCP, frontend (not assigned in this task)

## Would count as failure

- An instruction, dose or date in the output that is not in the document.
- A result that looks checked when verification or safety has not run.
- A run that loops or crashes on bad model output.

## Constraints

- Sample or de-identified documents only. No real patient data in the repo.
- Model: `qwen/qwen3.5-9b` in LM Studio, called with `reasoning_effort: "none"`. One test took 4.9 s against 74.4 s with thinking on. Extraction quality with thinking off has not been measured.
- Python 3.13, LangGraph, Pydantic.
- Added after approval: `LLM_PROVIDER=groq` uses `qwen/qwen3.8-27b` on Groq for the live demo. Document text then leaves the machine, so fictional documents only.
- The model name comes from `.env`, so a Llama model can be swapped in. No Llama model is installed now, so Llama is untested.

## Approaches

| Approach | Trade-off |
|---|---|
| A. Rule-based coordinator | Predictable, no extra model calls, each new path must be coded |
| **B. LLM coordinator (chosen)** | Adapts to open cases, slower, can choose badly |

Ryan chose B. The limits below are proposed to contain its risks.

## Coordinator

The coordinator is a LangGraph node. After every agent, control returns to it.

1. Code works out which moves are legal from the shared state.
2. If more than one is legal, the model picks one and gives a short reason, as JSON restricted to those options.
3. If only one is legal, code takes it without a model call.
4. Each choice and reason is appended to a trace in the state.

| State | Legal moves |
|---|---|
| No extraction yet | `extract` |
| Extraction failed | `extract` (one retry), `stop_for_review` |
| No instructions found | `stop_for_review` |
| Instructions, no plan | `plan`, `stop_for_review` |
| Planning failed | `plan` (one retry), `stop_for_review` |
| Tasks were rejected, not yet retried | `plan`, `verify` |
| Plan ready | `verify` |
| `verify` has run | `safety` |
| `safety` has run | `finish` |

"Has run" includes the placeholders. So the model cannot skip verification or safety. If its answer is invalid, or the call fails, the coordinator picks `stop_for_review`, or the only legal move. A cap of 10 coordinator turns ends the run as needing review.

`stop_for_review` still returns whatever was extracted, marked as needing human review.

## Agents

**Document Intelligence.** Input: document text, one or more documents. Output: a list of instructions, each with type (medication, follow-up, test, diet, activity, warning sign, other), text, date or frequency if stated, source document, exact quote, and an ambiguity note. It also lists conflicts between instructions.

Code then checks that each quote appears in its source document, ignoring differences in spacing and line breaks. Instructions that fail are removed from the plan's input and listed for review.

**Care Planning.** Input: the instructions that passed, and the patient profile. Output: tasks with title, plain-language description, due date or schedule, priority, and the ids of the instructions they come from; plus a timeline ordered by date.

Code rejects any task that cites no known instruction. Missing dates stay empty. The agent does not invent them.

A quote check proves the quote exists, not that the task or the extracted dose matches it. That gap is for verification and evaluation.

## Teammate slots

`verify(state)` and `safety(state)` start as placeholders. They change no content and set `verification: "not_run"` and `safety: "not_run"`. While either is `not_run`, the result's status is `unverified`.

Proposed split with Syed: the Care Planning Agent drafts tasks and timeline; Syed's priority and safety rules run on that draft.

## Shared state

One typed object: patient profile, documents, instructions, rejected instructions, conflicts, plan, verification, safety, flags, errors, attempt counts, trace. Agents communicate only through it.

## Flags and status

Ambiguous items, conflicts and warning signs are flagged for human review. Flagged instructions stay in the output and the plan, with the flag attached. Status is the first that applies: `needs_review` (run stopped early, or any flag or rejected item), `unverified` (verification or safety not run), `verified`.

## Entry point

```python
run_pipeline(documents: list[Document], profile: PatientProfile) -> CarePlanResult
```

`Document` has an id and text. `PatientProfile` has language, preferences and accessibility needs, all optional. `CarePlanResult` has status (`verified`, `unverified`, `needs_review`), instructions, tasks, timeline, flags and trace. Output is in English for now.

## Layout

Under `gavanipu-backend/`:

- `llm/`: `config.py` (reads `.env`), `client.py` (one function returning a validated Pydantic object), `prompts.py`. `llm.py` stays as a model test script.
- `schemas/`: `patient.py`, `care_plan.py` (renamed from `care-plan.py`, which Python cannot import)
- `agents/`: `coordinator.py`, `document_intelligence.py`, `care_planning.py`, `stubs.py`
- `graph/`: `state.py`, `build.py`
- `pipeline.py`, `tests/`, `samples/` (fictional discharge notes)

## Errors

Invalid JSON or a schema mismatch is retried once. Timeouts and an unreachable server produce a clear error in the result, not a crash.

## Testing

- Unit tests with a fake model: legal moves, quote check, task source check, turn cap, bad model output.
- One end-to-end run against LM Studio on a fictional discharge note.

## Left to the builder

Prompt wording, exact field names beyond those above, internal helpers, timeout values.
