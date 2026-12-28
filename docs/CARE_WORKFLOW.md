# Care workflow

The safety node runs after planning and source verification. It reprioritises the
existing tasks, rebuilds the timeline (placing prerequisite items such as
`"before that visit"` ahead of their matching follow-up visit without inventing
dates), separates repeating/ongoing items and conditional emergency warnings
into `recurring_items`, builds structured `appointments` (with explicit
`to_bring_or_do` items and non-advisory `questions_for_clinician`), and returns
a structured `safety_report`. The public pipeline result (`WorkflowCarePlanResult`)
exposes `safety_report`, `appointments`, and `recurring_items` alongside the
existing fields.

Frontend note: display **`appointments`** and **`recurring_items`** alongside
`timeline` and `flags` — daily medicines, ongoing habits, and conditional
emergency warnings live in `recurring_items`, not in `timeline`.

Use `run_pipeline` from the backend directory as before. Display the result
status and all flags. Hold failed plans for review. A report with status
`passed` can still contain warnings. An `unverified` result has not completed
source verification. Neither status constitutes clinical approval.

## Verification

From `gavanipu-backend`, run the following commands with the project environment
activated.

```text
python -m pytest -q
python -m eval.run_eval --offline
```

For real-model accuracy (Recall, Precision, and F1 for instructions, doses,
frequencies, and dates/timing, plus document-level safety verdict match), run:

```text
python -m eval.run_eval --live --report-dir eval/reports
```

Use LM Studio for the full 20-case run; on Groq's free tier, pass `--limit 2`
to stay under the daily request limit.

The offline cases exercise deterministic checks using fictional notes. They
include missing instructions, conflicting dates and doses, unsupported changes,
and swapped medication doses. The grounding metric checks that cited quotes
exist in their named documents. It does not establish that every task is
semantically supported by its quote.

Coverage and grounding averages include deliberately invalid plans. For example,
the orphan-task and empty-plan cases lower the aggregate scores even when the
expected findings are correct. Review the case breakdown alongside the targets.

## Limits and review

The rules use patterns and a limited medication vocabulary. They can miss
paraphrases, complex schedules, unknown drug names and interactions. They do
not diagnose, prescribe or establish medication safety. Have a qualified
clinician review rules, escalation pathways and representative cases before
any patient-facing use. Source verification remains a separate integration
responsibility.

For the reconciliation rationale, see the
[AHRQ medication reconciliation primer](https://psnet.ahrq.gov/primer/medication-reconciliation)
and [WHO guidance on medication safety in transitions of care](https://www.who.int/publications/i/item/WHO-UHC-SDS-2019.9).
