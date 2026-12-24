"""Detects missing or contradictory patient information across state and documents."""
import re
from collections import defaultdict

from pydantic import BaseModel, Field

from graph.state import AgentState
from schemas.care_plan import Instruction, InstructionType, Task
from workflow.prioritizer import EXACT_DATE_RE, RELATIVE_DATE_RE

MED_ACTION_RE = re.compile(
    r"\b(?P<action>stop|discontinue|hold|pause|avoid|start|begin|initiate|continue|resume|keep\s+taking|"
    r"increase|decrease|reduce|double|halve|switch)\b",
    re.IGNORECASE,
)
DOSE_RE = re.compile(
    r"\b(?P<amount>\d+(?:\.\d+)?)\s*(?P<unit>mg|mcg|µg|ug|g|ml|units?|iu)\b",
    re.IGNORECASE,
)
DRUG_NAME_RE = re.compile(
    r"\b([a-z][a-z\-]{2,}(?:\s+[a-z]{3,})?)\s+\d+(?:\.\d+)?\s*(?:mg|mcg|µg|ug|g|ml|units?|iu)\b",
    re.IGNORECASE,
)
KNOWN_DRUGS = {
    "metformin", "lisinopril", "amlodipine", "atorvastatin", "simvastatin", "aspirin",
    "ibuprofen", "naproxen", "diclofenac", "acetaminophen", "paracetamol", "warfarin",
    "apixaban", "rivaroxaban", "enoxaparin", "heparin", "clopidogrel", "insulin",
    "glimepiride", "empagliflozin", "dapagliflozin", "losartan", "enalapril",
    "furosemide", "metoprolol", "bisoprolol", "omeprazole", "pantoprazole",
    "amoxicillin", "azithromycin", "ciprofloxacin", "levothyroxine", "prednisone",
    "prednisolone", "gabapentin", "sertraline", "digoxin", "lithium", "methotrexate",
}
NSAID_DRUGS = {"ibuprofen", "naproxen", "diclofenac", "ketorolac", "meloxicam", "celecoxib", "indomethacin"}
NEGATIVE_ACTIONS = {"stop", "discontinue", "hold", "pause", "avoid"}
POSITIVE_ACTIONS = {"start", "begin", "initiate", "continue", "resume", "keep taking"}

LAB_TERM_RE = re.compile(r"\b(hba1c|a1c|inr|creatinine|egfr|potassium|sodium|hemoglobin|wbc|troponin|bnp|tsh)\b", re.IGNORECASE)
LAB_VALUE_RE = re.compile(
    r"\b(?:hba1c|a1c|inr|creatinine|egfr|potassium|sodium|hemoglobin|wbc|troponin|bnp|tsh)\s*(?:is|of|:|=)?\s*\d+(?:\.\d+)?\s*%?",
    re.IGNORECASE,
)
ALLERGY_HEADER_RE = re.compile(r"\ballerg(?:y|ies)\b", re.IGNORECASE)
RESULT_LINE_RE = re.compile(r"\bresults?\s*:\s*(.+)", re.IGNORECASE)
CLINIC_WORD_RE = re.compile(
    r"\b(?:(?P<modifier>[a-z]+)\s+)?(?P<role>clinic|doctor|dr\.?|physician|specialist|cardiolog\w*|diabet\w*|endocrin\w*|nephrol\w*|neurolog\w*|pcp|gp|primary\s+care|hospital|ward|department|nurse)\b",
    re.IGNORECASE,
)
_GENERIC_MODIFIERS = {"the", "a", "an", "your", "our", "this", "that", "to", "with", "at", "visit", "see", "return", "follow", "for", "my", "on"}
ENGLISH_CODES = {"en", "eng", "english"}
SIMPLE_LANG_RE = re.compile(r"\b(simple\s+words?|plain\s+language|easy\s+read|low\s+literacy|simple\s+language)\b", re.IGNORECASE)
JARGON_TERMS = {
    "hypertension", "hypoglycemia", "hyperglycemia", "tachycardia", "bradycardia",
    "dyspnea", "edema", "contraindicated", "titrate", "subcutaneous", "prophylaxis",
    "anticoagulation", "nephropathy", "neuropathy", "exacerbation", "etiology",
}


class ConsistencyFindings(BaseModel):
    uncovered_instructions: list[Instruction] = Field(default_factory=list)
    orphan_tasks: list[Task] = Field(default_factory=list)
    contradictions: list[dict] = Field(default_factory=list)
    unsupported_dates: list[dict] = Field(default_factory=list)
    relative_dates: list[dict] = Field(default_factory=list)
    missing_info: list[dict] = Field(default_factory=list)
    language_limitation: str | None = None
    accessibility_issues: list[dict] = Field(default_factory=list)


def _norm_unit(unit: str) -> str:
    u = unit.lower()
    if u in ("µg", "ug"):
        return "mcg"
    if u == "units":
        return "unit"
    return u


def _extract_doses(text: str) -> set[tuple[str, str]]:
    found = set()
    for match in DOSE_RE.finditer(text):
        amount = match.group("amount").rstrip("0").rstrip(".") if "." in match.group("amount") else match.group("amount")
        found.add((amount, _norm_unit(match.group("unit"))))
    return found


def _extract_drug_names(text: str) -> set[str]:
    lower = text.lower()
    found = {drug for drug in KNOWN_DRUGS if re.search(rf"\b{re.escape(drug)}\b", lower)}
    for match in DRUG_NAME_RE.finditer(text):
        candidate = match.group(1).strip().lower().split()[-1]
        if candidate not in {"take", "use", "give", "dose", "about", "total", "daily", "only"}:
            found.add(candidate)
    return found


def _action_polarity(text: str) -> set[str]:
    actions = {re.sub(r"\s+", " ", m.group("action").lower()) for m in MED_ACTION_RE.finditer(text)}
    polarity = set()
    if actions & NEGATIVE_ACTIONS:
        polarity.add("negative")
    if actions & POSITIVE_ACTIONS:
        polarity.add("positive")
    return polarity


def _norm_date(text: str) -> str:
    return re.sub(r"[\s,]+", " ", text.strip().lower())


def _extract_dates(text: str) -> set[str]:
    return {_norm_date(m.group(0)) for m in EXACT_DATE_RE.finditer(text)}


def _check_medication_contradictions(instructions: list[Instruction]) -> list[dict]:
    issues: list[dict] = []
    by_drug: dict[str, list[Instruction]] = defaultdict(list)
    nsaid_avoid: list[Instruction] = []

    for inst in instructions:
        text = f"{inst.text} {inst.quote}"
        drugs = _extract_drug_names(text)
        for drug in drugs:
            by_drug[drug].append(inst)
        if re.search(r"\bavoid\s+nsaids?\b|\bno\s+nsaids?\b|\bstop\s+nsaids?\b", text, re.IGNORECASE):
            nsaid_avoid.append(inst)

    # Stop/hold/avoid vs start/continue and dose mismatches on the same drug.
    for drug, items in by_drug.items():
        if len(items) < 2:
            continue
        pos = [i for i in items if "positive" in _action_polarity(f"{i.text} {i.quote}")]
        neg = [i for i in items if "negative" in _action_polarity(f"{i.text} {i.quote}")]
        if pos and neg:
            ids = sorted({i.id for i in pos + neg if i.id})
            issues.append({
                "kind": "medication_action_conflict",
                "ids": ids,
                "message": f"Conflicting instructions for '{drug}': both continue/start and stop/hold/avoid appear.",
                "evidence": "; ".join(f"{i.id}: {i.text}" for i in pos + neg),
            })

        dose_map: dict[tuple[str, str], list[Instruction]] = defaultdict(list)
        for item in items:
            for dose in _extract_doses(f"{item.text} {item.quote}"):
                dose_map[dose].append(item)
        if len(dose_map) > 1:
            ids = sorted({i.id for group in dose_map.values() for i in group if i.id})
            dose_labels = ", ".join(f"{amt} {unit}" for amt, unit in sorted(dose_map.keys()))
            issues.append({
                "kind": "medication_dose_conflict",
                "ids": ids,
                "message": f"Conflicting doses found for '{drug}': {dose_labels}.",
                "evidence": "; ".join(f"{i.id}: {i.text}" for i in items),
            })

    # Drug-class conflict: "avoid NSAIDs" vs specific NSAID instruction.
    if nsaid_avoid:
        for drug in NSAID_DRUGS:
            for inst in by_drug.get(drug, []):
                if "negative" not in _action_polarity(f"{inst.text} {inst.quote}"):
                    ids = sorted({i.id for i in nsaid_avoid + [inst] if i.id})
                    issues.append({
                        "kind": "drug_class_conflict",
                        "ids": ids,
                        "message": f"Potential NSAID conflict: instructions say avoid NSAIDs but also reference '{drug}'.",
                        "evidence": "; ".join(f"{i.id}: {i.text}" for i in nsaid_avoid + [inst]),
                    })

    return issues


def _clinic_key(text: str) -> str | None:
    match = CLINIC_WORD_RE.search(text)
    if not match:
        return None
    role = match.group("role").lower().rstrip(".")
    mod = (match.group("modifier") or "").lower().strip()
    if mod and mod not in _GENERIC_MODIFIERS:
        return f"{mod} {role}"
    return role


def _check_followup_date_conflicts(instructions: list[Instruction]) -> list[dict]:
    issues: list[dict] = []
    by_clinic: dict[str, dict[str, list[Instruction]]] = defaultdict(lambda: defaultdict(list))
    for inst in instructions:
        if inst.type != InstructionType.follow_up:
            continue
        clinic_key = _clinic_key(f"{inst.text} {inst.quote}")
        dates = _extract_dates(" ".join(filter(None, [inst.when, inst.text, inst.quote])))
        if clinic_key and dates:
            for d in dates:
                by_clinic[clinic_key][d].append(inst)

    for clinic, date_map in by_clinic.items():
        if len(date_map) > 1:
            ids = sorted({i.id for grp in date_map.values() for i in grp if i.id})
            dates_str = ", ".join(sorted(date_map.keys()))
            issues.append({
                "kind": "followup_date_conflict",
                "ids": ids,
                "message": f"Multiple different follow-up dates found for '{clinic}': {dates_str}.",
                "evidence": "; ".join(f"{i.id}: {i.text} ({i.when})" for grp in date_map.values() for i in grp),
            })
    return issues


def analyze_consistency(state: AgentState) -> ConsistencyFindings:
    findings = ConsistencyFindings()
    by_id = {i.id: i for i in state.instructions}
    docs_by_id = {d.id: d.text for d in state.documents}
    all_doc_text = "\n".join(d.text for d in state.documents)

    # 1. Coverage and orphan tasks.
    tasks = state.plan.tasks if state.plan else []
    covered_ids: set[str] = set()
    for task in tasks:
        if not task.instruction_ids or any(iid not in by_id for iid in task.instruction_ids):
            findings.orphan_tasks.append(task)
        else:
            covered_ids.update(task.instruction_ids)

    if state.plan is not None:
        findings.uncovered_instructions = [i for i in state.instructions if i.id not in covered_ids]

    # 2. Existing upstream conflicts + deterministic contradiction scans.
    for conflict in state.conflicts:
        findings.contradictions.append({
            "kind": "upstream_conflict",
            "ids": list(conflict.instruction_ids),
            "message": conflict.description,
            "evidence": conflict.description,
        })
    findings.contradictions.extend(_check_medication_contradictions(state.instructions))
    findings.contradictions.extend(_check_followup_date_conflicts(state.instructions))

    # 3. Unsupported concrete dates and unresolved relative dates.
    for task in tasks:
        cited = [by_id[iid] for iid in task.instruction_ids if iid in by_id]
        # Scope date validation to cited instruction text/quote/when so a date from an
        # unrelated sentence in the same document cannot justify a hallucinated task date.
        if cited:
            source_text = " ".join(
                [i.quote for i in cited]
                + [i.when or "" for i in cited]
                + [i.text for i in cited]
            )
        else:
            source_text = all_doc_text
        source_dates = _extract_dates(source_text)
        task_dates = _extract_dates(f"{task.due or ''} {task.description}")
        invented = sorted(task_dates - source_dates)
        if invented and (cited or all_doc_text.strip()):
            findings.unsupported_dates.append({
                "task_title": task.title,
                "ids": list(task.instruction_ids),
                "invented_dates": invented,
                "source_timing": [i.when for i in cited if i.when],
                "message": f"Task '{task.title}' introduces date(s) not present in source text: {', '.join(invented)}.",
            })

        timing_blob = " ".join(filter(None, [task.due] + [i.when for i in cited]))
        if RELATIVE_DATE_RE.search(timing_blob) and not _extract_dates(task.due or ""):
            findings.relative_dates.append({
                "task_title": task.title,
                "ids": list(task.instruction_ids),
                "raw_timing": task.due or next((i.when for i in cited if i.when), None),
                "message": f"Task '{task.title}' uses relative timing without an exact calendar date — confirm scheduling.",
            })

    # 4. Missing critical information checks.
    has_meds = any(i.type == InstructionType.medication for i in state.instructions)
    if has_meds:
        if all_doc_text.strip() and not ALLERGY_HEADER_RE.search(all_doc_text):
            findings.missing_info.append({
                "code": "ESC-002",
                "ids": [i.id for i in state.instructions if i.type == InstructionType.medication],
                "message": "No allergy status documented despite medication instructions; confirm allergies with clinician.",
            })
        elif all_doc_text.strip() and not any(ALLERGY_HEADER_RE.search(f"{i.text} {i.quote}") for i in state.instructions):
            findings.missing_info.append({
                "code": "ESC-002",
                "ids": [],
                "message": "Allergies appear in the source document but are not captured in structured instructions.",
            })

    # Referenced lab/test results missing values.
    inst_blob = " ".join(f"{i.text} {i.quote}" for i in state.instructions)
    for result_line in RESULT_LINE_RE.finditer(all_doc_text):
        snippet = result_line.group(1).strip()
        if snippet and snippet.casefold() not in inst_blob.casefold():
            findings.missing_info.append({
                "code": "ESC-003",
                "ids": [],
                "message": f"Test result in source document is not captured in structured instructions: '{snippet}'.",
            })

    for inst in state.instructions:
        if inst.type == InstructionType.test:
            if re.search(r"\breview\b|\bcheck\s+result\b|\bdiscuss\b", inst.text, re.IGNORECASE):
                if LAB_TERM_RE.search(inst.text) and not LAB_VALUE_RE.search(f"{inst.text} {all_doc_text}"):
                    findings.missing_info.append({
                        "code": "ESC-003",
                        "ids": [inst.id],
                        "message": f"Instruction references a lab result without a recorded value ({inst.id}).",
                    })
        if inst.type == InstructionType.follow_up:
            has_clinic = bool(CLINIC_WORD_RE.search(f"{inst.text} {inst.quote}"))
            has_when = bool(inst.when and inst.when.strip())
            if not has_clinic or not has_when:
                missing_parts = []
                if not has_clinic:
                    missing_parts.append("clinic/provider")
                if not has_when:
                    missing_parts.append("date/timeframe")
                findings.missing_info.append({
                    "code": "ESC-005",
                    "ids": [inst.id],
                    "message": f"Follow-up instruction {inst.id} is missing {', '.join(missing_parts)}.",
                })
        if inst.type == InstructionType.medication:
            has_dose = bool(DOSE_RE.search(f"{inst.text} {inst.quote}"))
            has_when = bool(inst.when and inst.when.strip())
            if not has_dose or not has_when:
                missing_parts = []
                if not has_dose:
                    missing_parts.append("dose/unit")
                if not has_when:
                    missing_parts.append("frequency/timing")
                findings.missing_info.append({
                    "code": "ESC-005",
                    "ids": [inst.id],
                    "message": f"Medication instruction {inst.id} is missing {', '.join(missing_parts)}.",
                })

    # 5. Patient profile language & accessibility checks.
    lang = (state.profile.language or "").strip().lower()
    if lang and lang.split("-")[0] not in ENGLISH_CODES:
        findings.language_limitation = (
            f"Requested language '{state.profile.language}' is not supported yet; output is English-only."
        )

    wants_simple = any(SIMPLE_LANG_RE.search(need) for need in state.profile.accessibility_needs)
    if wants_simple:
        for task in tasks:
            desc_lower = task.description.lower()
            jargon_hit = sorted(term for term in JARGON_TERMS if re.search(rf"\b{term}\b", desc_lower))
            word_count = len(task.description.split())
            if jargon_hit or word_count > 35:
                details = []
                if jargon_hit:
                    details.append(f"medical jargon ({', '.join(jargon_hit)})")
                if word_count > 35:
                    details.append(f"long description ({word_count} words)")
                findings.accessibility_issues.append({
                    "task_title": task.title,
                    "ids": list(task.instruction_ids),
                    "message": f"Task '{task.title}' may not meet 'simple words' preference: {', '.join(details)}.",
                })

    return findings
