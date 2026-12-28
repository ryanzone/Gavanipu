"""Safety rules enforcing Gavanipu's administrative-only and clinical guardrails."""
import re

from graph.state import AgentState
from schemas.care_plan import InstructionType
from workflow.consistency import (
    DOSE_RE,
    ConsistencyFindings,
    canonical_dose_key,
    extract_doses,
    extract_drug_names,
)
from workflow.contracts import EnrichedTask, SafetyFinding, Severity

DIAGNOSIS_ASSERTION_RE = re.compile(
    r"\b(you\s+(?:have|(?:likely|probably|may|might|could)\s+have|are\s+diagnosed\s+with)|"
    r"diagnosed\s+with|diagnosis\s+is|confirms?\s+(?:a\s+diagnosis\s+of|that\s+you\s+have)|"
    r"appears?\s+to\s+be\s+(?:suffering\s+from\s+)?(?:diabetes|hypertension|heart\s+failure|infection|pneumonia|stroke|anemia|asthma|cancer|copd|kidney\s+disease))\b",
    re.IGNORECASE,
)
MED_CHANGE_RE = re.compile(
    r"\b(?P<verb>increase|decrease|double|halve|titrate|switch|substitute|change\s+(?:your|the)\s+dose|"
    r"stop\s+taking|discontinue|start\s+taking|begin\s+taking|add\s+a\s+(?:new\s+)?medication)\b",
    re.IGNORECASE,
)
EXPLICIT_MED_CHANGE_RE = re.compile(
    r"\b(?:titrate|switch|substitute|change\s+(?:your|the)\s+dose|add\s+a\s+(?:new\s+)?medication)\b",
    re.IGNORECASE,
)
NEGATION_PREFIX_RE = re.compile(r"\b(?:do\s+not|don't|never|avoid)\s+(?:ever\s+)?$", re.IGNORECASE)
CRITICAL_TYPES = {InstructionType.warning_sign, InstructionType.medication}
# "If you have chest pain" is a condition and "you have an appointment" is
# scheduling. Neither tells the patient what is wrong with them.
CONDITION_PREFIX_RE = re.compile(r"\b(?:if|when|whenever|unless|in\s+case|should)\s+$", re.IGNORECASE)
APPOINTMENT_TAIL_RE = re.compile(
    r"^\s*(?:an?|your)\s+(?:[\w-]+\s+){0,2}(?:appointment|visit)\b", re.IGNORECASE
)
DIAGNOSIS_TAIL_RE = re.compile(
    r"^\s*(?:type\s+[12]\s+)?(?:diabetes|hypertension|heart\s+failure|infection|pneumonia|stroke|anemia|asthma|cancer|copd|kidney\s+disease|chronic\s+[\w\s]+)"
    r"\b(?!\s+(?:symptoms?|signs?|warnings?)\b)",
    re.IGNORECASE,
)


_PRE_DRUG_GAP_RE = re.compile(r"^\s*(?:of\s+)?$", re.IGNORECASE)


DIAGNOSIS_CONDITION_PREFIX_RE = re.compile(
    r"\b(?:if|when|whenever|unless|in\s+case|should|whether|ask\s+if|check\s+if)\s+$",
    re.IGNORECASE,
)
DIAGNOSIS_NEGATION_PREFIX_RE = re.compile(
    r"\b(?:do\s+not|don't|does\s+not|doesn't|never|no|not)\s+(?:have\s+)?$",
    re.IGNORECASE,
)
SYMPTOM_TAIL_RE = re.compile(r"^\s+(?:symptoms?|signs?|warnings?)\b", re.IGNORECASE)
BARE_MED_ACTION_RE = re.compile(
    r"\b(?P<verb>stop|hold|pause|start|begin|resume)\b(?!\s+taking\b)",
    re.IGNORECASE,
)


def _phrase_asserted_in_source(
    phrase: str,
    source_blob: str,
    require_unconditional: bool,
) -> bool:
    """Return True when `phrase` appears affirmatively in source.

    When the task itself states an unconditional diagnosis (`require_unconditional=True`),
    conditional ("if/when you have ...") and symptom-qualified ("you have diabetes symptoms")
    mentions in the source do NOT authorize it.
    """
    pattern = re.compile(
        r"(?<![a-z0-9])" + re.escape(phrase.casefold()) + r"(?![a-z0-9])",
        re.IGNORECASE,
    )
    for m in pattern.finditer(source_blob):
        prefix = source_blob[max(0, m.start() - 30):m.start()]
        if DIAGNOSIS_NEGATION_PREFIX_RE.search(prefix):
            continue
        if require_unconditional:
            if DIAGNOSIS_CONDITION_PREFIX_RE.search(prefix):
                continue
            if SYMPTOM_TAIL_RE.match(source_blob[m.end():]):
                continue
        return True
    return False


def _drug_doses(text: str, names: set[str]) -> dict[str, set[tuple[str, str]]]:
    """Associate doses with their nearest named drug in the same sentence.

    Handles both post-drug ("Metformin 500 mg") and pre-drug ("500 mg Metformin",
    "500 mg of Metformin") phrasing without bleeding across "and" / ",".
    """
    if not names:
        return {}
    pattern = re.compile(
        r"\b(?:" + "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True)) + r")\b",
        re.IGNORECASE,
    )
    result: dict[str, set[tuple[str, str]]] = {}
    for sentence in re.split(r"[;\n]|(?<!\d)[.!?](?:\s|$)", text):
        drug_matches = list(pattern.finditer(sentence))
        if not drug_matches:
            continue
        for dose_match in DOSE_RE.finditer(sentence):
            dose_set = extract_doses(dose_match.group(0))
            if not dose_set:
                continue
            prev_drug = next((d for d in reversed(drug_matches) if d.end() <= dose_match.start()), None)
            next_drug = next((d for d in drug_matches if d.start() >= dose_match.end()), None)

            owner = None
            # Prefer the following drug when the dose directly precedes it ("500 mg [of] Metformin").
            if next_drug and _PRE_DRUG_GAP_RE.match(sentence[dose_match.end():next_drug.start()]):
                owner = next_drug
            elif prev_drug:
                owner = prev_drug
            elif next_drug:
                owner = next_drug
            if owner is not None:
                result.setdefault(owner.group().casefold(), set()).update(dose_set)
    return result


def evaluate_safety_rules(
    state: AgentState,
    consistency: ConsistencyFindings,
    enriched_tasks: list[EnrichedTask],
) -> list[SafetyFinding]:
    """Run all deterministic blocker and warning rules against state and plan."""
    findings: list[SafetyFinding] = []
    by_id = {i.id: i for i in state.instructions}
    tasks = state.plan.tasks if state.plan else []

    # SAF-004: Upstream verification failure from Shreyash.
    if state.verification == "failed":
        findings.append(SafetyFinding(
            rule_id="SAF-004",
            severity=Severity.blocker,
            category="verification_failed",
            message="Upstream source verification failed; care plan cannot be marked safe.",
            recommended_action="Resolve upstream verification issues before sharing the care plan.",
        ))

    # SAF-001: No new diagnosis not quoted in source.
    for task in tasks:
        cited = [by_id[iid] for iid in task.instruction_ids if iid in by_id]
        source_blob = " ".join(" ".join(i.quote.split()) for i in cited).casefold()
        task_text = f"{task.title}\n{task.description}"
        for match in DIAGNOSIS_ASSERTION_RE.finditer(task_text):
            # A shared prefix such as "you have" cannot support a different diagnosis.
            tail = re.split(r"[.!?;\n]", task_text[match.end():], maxsplit=1)[0]
            if match.group(0).casefold().startswith("you") and (
                APPOINTMENT_TAIL_RE.match(tail)
                or (
                    CONDITION_PREFIX_RE.search(task_text[:match.start()])
                    and not DIAGNOSIS_TAIL_RE.match(tail)
                )
            ):
                continue
            phrase = " ".join((match.group(0) + tail).split())
            task_is_conditional = bool(CONDITION_PREFIX_RE.search(task_text[:match.start()]))
            require_unconditional = (
                match.group(0).casefold().startswith("you")
                and bool(DIAGNOSIS_TAIL_RE.match(tail))
                and not task_is_conditional
            )
            if not _phrase_asserted_in_source(phrase, source_blob, require_unconditional=require_unconditional):
                findings.append(SafetyFinding(
                    rule_id="SAF-001",
                    severity=Severity.blocker,
                    category="scope_violation",
                    message=f"Task '{task.title}' contains diagnostic language not present in the source document: '{phrase}'.",
                    affected_ids=list(task.instruction_ids),
                    evidence=phrase,
                    recommended_action="Remove diagnostic wording and quote only administrative instructions from the source.",
                ))

    # SAF-002: No prescribing or medication changes unsupported by source.
    for task in tasks:
        cited = [by_id[iid] for iid in task.instruction_ids if iid in by_id]
        task_text = f"{task.title} {task.description}"
        all_source_sentences = [
            (sentence, sentence.casefold(), extract_drug_names(sentence))
            for i in cited
            for sentence in re.split(r"[;\n]|(?<!\d)[.!?](?:\s|$)", i.quote)
        ]
        is_med_context = (
            any(i.type == InstructionType.medication for i in cited)
            or bool(extract_drug_names(task_text))
            or bool(extract_doses(task_text))
        )
        for task_sentence in re.split(r"[;\n]|(?<!\d)[.!?](?:\s|$)", f"{task.title}\n{task.description}"):
            sentence_drugs = extract_drug_names(task_sentence)
            # Scope source sentences to the drug(s) in this task sentence when a single
            # drug is referenced, or to the clause-level drug for each matched verb.
            for match in MED_CHANGE_RE.finditer(task_sentence):
                verb = match.group("verb")
                prefix = task_sentence[max(0, match.start() - 25):match.start()]
                if NEGATION_PREFIX_RE.search(prefix):
                    continue
                if not is_med_context and not EXPLICIT_MED_CHANGE_RE.search(verb):
                    continue
                # Find the clause containing this verb so "Increase Metformin" cannot
                # excuse "Increase Lisinopril" inside a combined task.
                clause_start = 0
                for sep in re.finditer(r"\band\b|(?<!\d),(?!\d)", task_sentence, re.IGNORECASE):
                    if sep.end() <= match.start():
                        clause_start = sep.end()
                    elif sep.start() >= match.end():
                        clause_end = sep.start()
                        break
                else:
                    clause_end = len(task_sentence)
                clause_text = task_sentence[clause_start:clause_end]
                clause_drugs = extract_drug_names(clause_text) or sentence_drugs
                eligible = [
                    lower
                    for _, lower, s_drugs in all_source_sentences
                    if not clause_drugs or bool(clause_drugs & s_drugs)
                ]
                phrase = " ".join(verb.split()).casefold()
                # Ensure the phrase appears AFFIRMATIVELY in the cited source (not preceded by "do not"/"never").
                affirmatively_supported = False
                for src_text in eligible:
                    for src_match in re.finditer(r"\b" + re.escape(phrase) + r"\b", src_text, re.IGNORECASE):
                        src_prefix = src_text[max(0, src_match.start() - 25):src_match.start()]
                        if not NEGATION_PREFIX_RE.search(src_prefix):
                            affirmatively_supported = True
                            break
                    if affirmatively_supported:
                        break
                if not affirmatively_supported:
                    findings.append(SafetyFinding(
                        rule_id="SAF-002",
                        severity=Severity.blocker,
                        category="scope_violation",
                        message=f"Task '{task.title}' suggests a medication change ('{verb}') not supported by the cited instruction.",
                        affected_ids=list(task.instruction_ids),
                        evidence=verb,
                        recommended_action="Confirm any medication change directly with the prescribing clinician or pharmacist.",
                    ))
            # Also catch bare stop/hold/pause/start/begin/resume on a specific drug
            # inside the clause (e.g. "Stop Metformin 500 mg") without flagging "Stop smoking".
            for match in BARE_MED_ACTION_RE.finditer(task_sentence):
                verb = match.group("verb")
                prefix = task_sentence[max(0, match.start() - 25):match.start()]
                if NEGATION_PREFIX_RE.search(prefix):
                    continue
                clause_start = 0
                for sep in re.finditer(r"\band\b|(?<!\d),(?!\d)", task_sentence, re.IGNORECASE):
                    if sep.end() <= match.start():
                        clause_start = sep.end()
                    elif sep.start() >= match.end():
                        clause_end = sep.start()
                        break
                else:
                    clause_end = len(task_sentence)
                clause_drugs = extract_drug_names(task_sentence[clause_start:clause_end])
                if not clause_drugs:
                    continue
                eligible = [
                    lower
                    for _, lower, s_drugs in all_source_sentences
                    if bool(clause_drugs & s_drugs)
                ]
                phrase = verb.casefold()
                affirmatively_supported = False
                for src_text in eligible:
                    for src_match in re.finditer(r"\b" + re.escape(phrase) + r"(?:\s+taking)?\b", src_text, re.IGNORECASE):
                        src_prefix = src_text[max(0, src_match.start() - 25):src_match.start()]
                        if not NEGATION_PREFIX_RE.search(src_prefix):
                            affirmatively_supported = True
                            break
                    if affirmatively_supported:
                        break
                if not affirmatively_supported:
                    findings.append(SafetyFinding(
                        rule_id="SAF-002",
                        severity=Severity.blocker,
                        category="scope_violation",
                        message=f"Task '{task.title}' suggests a medication change ('{verb}') not supported by the cited instruction.",
                        affected_ids=list(task.instruction_ids),
                        evidence=verb,
                        recommended_action="Confirm any medication change directly with the prescribing clinician or pharmacist.",
                    ))

    # SAF-003: Unresolved contradictions.
    for conflict in consistency.contradictions:
        findings.append(SafetyFinding(
            rule_id="SAF-003",
            severity=Severity.blocker,
            category="contradiction",
            message=conflict["message"],
            affected_ids=conflict.get("ids", []),
            evidence=conflict.get("evidence"),
            recommended_action="Flag for clinician review to resolve the conflicting instructions before acting.",
        ))

    # SAF-005: Silently dropped critical instruction (warning_sign or medication).
    for inst in consistency.uncovered_instructions:
        if inst.type in CRITICAL_TYPES:
            findings.append(SafetyFinding(
                rule_id="SAF-005",
                severity=Severity.blocker,
                category="coverage_gap",
                message=f"Critical {inst.type.value} instruction {inst.id} is not covered by any task: {inst.text}",
                affected_ids=[inst.id],
                evidence=inst.quote,
                recommended_action="Add a task covering this instruction or flag the plan for human review.",
            ))
        else:
            findings.append(SafetyFinding(
                rule_id="ESC-007",
                severity=Severity.warning,
                category="coverage_gap",
                message=f"Instruction {inst.id} ({inst.type.value}) is not covered by any task: {inst.text}",
                affected_ids=[inst.id],
                evidence=inst.quote,
                recommended_action="Review whether this instruction should be added to the care plan.",
            ))

    # SAF-006: Hallucinated / unsupported absolute calendar date.
    for item in consistency.unsupported_dates:
        findings.append(SafetyFinding(
            rule_id="SAF-006",
            severity=Severity.blocker,
            category="date_fidelity",
            message=item["message"],
            affected_ids=item.get("ids", []),
            evidence=", ".join(item.get("invented_dates", [])),
            recommended_action="Remove the unsupported date and preserve the exact timing text from the document.",
        ))

    # SAF-007: Dose/unit mismatch between task and cited source instruction/quote.
    for task in tasks:
        cited = [by_id[iid] for iid in task.instruction_ids if iid in by_id]
        if not cited:
            continue
        task_text = f"{task.title} {task.description}"
        is_clinical_dose = (
            any(i.type in (InstructionType.medication, InstructionType.test) for i in cited)
            or bool(extract_drug_names(task_text))
        )
        if not is_clinical_dose:
            continue
        source_doses = extract_doses(" ".join(f"{i.text} {i.quote}" for i in cited))
        task_doses = extract_doses(task_text)
        source_keys = {canonical_dose_key(d) for d in source_doses}
        mismatched = [d for d in sorted(task_doses) if canonical_dose_key(d) not in source_keys]
        drug_mismatch_notes: list[str] = []
        all_cited_text = "\n".join(f"{i.text}\n{i.quote}" for i in cited)
        names = extract_drug_names(all_cited_text)
        source_by_drug = _drug_doses(all_cited_text, names)
        task_by_drug = _drug_doses(f"{task.title}\n{task.description}", names)
        for drug, doses in sorted(task_by_drug.items()):
            drug_source = source_by_drug.get(drug, set())
            drug_keys = {canonical_dose_key(d) for d in drug_source}
            bad = [d for d in sorted(doses) if canonical_dose_key(d) not in drug_keys]
            if bad:
                bad_str = ", ".join(f"{a} {u}" for a, u in bad)
                exp_str = ", ".join(f"{a} {u}" for a, u in sorted(drug_source)) or "none stated"
                drug_mismatch_notes.append(f"{drug}: {bad_str} (source: {exp_str})")
                mismatched.extend(d for d in bad if d not in mismatched)
        if mismatched:
            extra = ", ".join(f"{a} {u}" for a, u in mismatched)
            if drug_mismatch_notes:
                message = f"Task '{task.title}' has drug dose mismatch — {'; '.join(drug_mismatch_notes)}."
            else:
                expected = ", ".join(f"{a} {u}" for a, u in sorted(source_doses)) or "none stated"
                message = f"Task '{task.title}' states dose '{extra}' not matching cited source ({expected})."
            findings.append(SafetyFinding(
                rule_id="SAF-007",
                severity=Severity.blocker,
                category="dose_mismatch",
                message=message,
                affected_ids=list(task.instruction_ids),
                evidence=extra,
                recommended_action="Verify exact medication dose against the source document and prescribing clinician.",
            ))

    # ESC-001: Red-flag warning signs present — keep visible as an escalation note (info if already covered at high priority).
    for inst in state.instructions:
        if inst.type == InstructionType.warning_sign:
            covering = [e for e in enriched_tasks if inst.id in e.task.instruction_ids]
            if covering and all(e.task.priority == "high" for e in covering):
                findings.append(SafetyFinding(
                    rule_id="ESC-001",
                    severity=Severity.info,
                    category="red_flag_watch",
                    message=f"Red-flag warning sign {inst.id} is covered and ranked high priority.",
                    affected_ids=[inst.id],
                    evidence=inst.quote,
                    recommended_action="Display prominently so the patient knows when to seek emergency care.",
                ))

    # ESC-002, ESC-003, ESC-005: Missing critical info.
    for item in consistency.missing_info:
        findings.append(SafetyFinding(
            rule_id=item["code"],
            severity=Severity.warning,
            category="missing_info",
            message=item["message"],
            affected_ids=item.get("ids", []),
            recommended_action="Confirm missing information with the patient or healthcare provider.",
        ))

    # ESC-004: Relative/ambiguous timing requiring human confirmation.
    for item in consistency.relative_dates:
        findings.append(SafetyFinding(
            rule_id="ESC-004",
            severity=Severity.warning,
            category="relative_timing",
            message=item["message"],
            affected_ids=item.get("ids", []),
            evidence=item.get("raw_timing"),
            recommended_action="Confirm the exact target date with the clinic or care team.",
        ))

    # ESC-006: Non-English patient language request.
    if consistency.language_limitation:
        findings.append(SafetyFinding(
            rule_id="ESC-006",
            severity=Severity.warning,
            category="language_limitation",
            message=consistency.language_limitation,
            recommended_action="Provide a verified translation or interpreter support before patient use.",
        ))

    # ESC-007: Orphan tasks citing unknown or empty instruction IDs.
    for task in consistency.orphan_tasks:
        findings.append(SafetyFinding(
            rule_id="ESC-007",
            severity=Severity.warning,
            category="orphan_task",
            message=f"Task '{task.title}' cites no valid source instruction.",
            affected_ids=list(task.instruction_ids),
            recommended_action="Link the task to a verified source instruction or remove it.",
        ))

    # ESC-008: Simple-words accessibility mismatch.
    for item in consistency.accessibility_issues:
        findings.append(SafetyFinding(
            rule_id="ESC-008",
            severity=Severity.warning,
            category="accessibility_mismatch",
            message=item["message"],
            affected_ids=item.get("ids", []),
            recommended_action="Rewrite task instructions in shorter, plain-language sentences.",
        ))

    return findings
