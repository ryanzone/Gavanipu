# Care workflow

The safety node runs after planning and source verification. It reprioritises the
existing tasks, rebuilds the timeline and returns a structured report. The public
pipeline result includes `safety_report` alongside the existing fields. Its
`enriched_tasks` contain priority reasons, timing precision and review flags.
Its `findings` and `escalations` describe issues for the care team.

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

For an end-to-end smoke run against the configured LLM endpoint once `.env`
is set up, run `python -m eval.run_eval --live --report-dir eval/reports`.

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
