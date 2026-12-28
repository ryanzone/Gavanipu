"""Detects missing or contradictory patient information across state and documents."""
import re
from collections import defaultdict

from pydantic import BaseModel, Field

from graph.state import AgentState
from schemas.care_plan import Instruction, InstructionType, Task
from workflow.prioritizer import EXACT_DATE_RE, SCHEDULING_RELATIVE_RE, parse_timeline_date

MED_ACTION_RE = re.compile(
    r"\b(?P<action>stop|discontinue|hold|pause|avoid|start|begin|initiate|continue|resume|keep\s+taking|"
    r"increase|decrease|reduce|double|halve|switch)\b",
    re.IGNORECASE,
)
DOSE_RE = re.compile(
    r"\b(?P<amount>\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(?P<unit>mg|mcg|µg|ug|g|ml|units?|iu)\b",
    re.IGNORECASE,
)
DRUG_NAME_RE = re.compile(
    r"\b([a-z][a-z\-]{2,}(?:\s+[a-z]{3,})?)\s+(?:\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(?:mg|mcg|µg|ug|g|ml|units?|iu)\b",
    re.IGNORECASE,
)
DRUG_STOPWORDS = {
    "take", "use", "give", "dose", "about", "total", "daily", "only",
    "to", "of", "at", "by", "for", "from", "with", "without", "over", "under",
    "above", "below", "less", "more", "than", "around", "up", "per", "into",
    "or", "and", "as", "on", "in", "is", "are", "was", "be", "the", "a", "an",
    "eat", "drink", "add", "limit", "reduce", "avoid", "keep", "consume", "stay",
    "water", "fluid", "fluids", "salt", "sodium", "sugar", "fiber", "fibre",
    "protein", "carbs", "calories", "fat", "weight", "blood", "tablet", "tablets",
    "capsule", "capsules", "pill", "pills", "drop", "drops", "twice", "once",
    "every", "each", "max", "maximum", "min", "minimum", "target", "goal", "range",
    "approximately", "approx", "least", "most", "still", "need", "needs", "your",
}
DOCTOR_NAME_RE = re.compile(
    r"\b(?P<prefix>(?i:dr\.?|doctor))\s+(?:[a-zA-Z]\.\s*)?(?P<surname>[a-zA-Z][a-zA-Z\-']+)\b",
)
_NOT_DOCTOR_NAMES = {
    "at", "on", "in", "for", "about", "today", "tomorrow", "next", "before", "after",
    "to", "and", "or", "the", "visit", "office", "clinic", "soon", "as", "if", "when",
    "is", "will", "should", "may", "follow", "again", "every", "who", "with", "within",
    "once", "twice", "says", "said", "told", "gave", "recommended", "prescribed",
    "reviewed", "first", "later", "immediately", "regularly", "directly",
}
KNOWN_DRUGS = {
    "metformin", "lisinopril", "amlodipine", "atorvastatin", "simvastatin", "rosuvastatin",
    "aspirin", "ibuprofen", "naproxen", "diclofenac", "acetaminophen", "paracetamol",
    "warfarin", "apixaban", "rivaroxaban", "edoxaban", "dabigatran", "enoxaparin", "heparin",
    "clopidogrel", "ticagrelor", "insulin", "glimepiride", "gliclazide", "sitagliptin",
    "vildagliptin", "linagliptin", "pioglitazone", "empagliflozin", "dapagliflozin",
    "losartan", "enalapril", "ramipril", "telmisartan", "olmesartan", "valsartan",
    "furosemide", "spironolactone", "metoprolol", "bisoprolol", "carvedilol", "atenolol",
    "nifedipine", "diltiazem", "verapamil", "amiodarone", "digoxin", "omeprazole", "pantoprazole",
    "amoxicillin", "azithromycin", "ciprofloxacin", "doxycycline", "ceftriaxone", "vancomycin",
    "fluconazole", "acyclovir", "levothyroxine", "prednisone", "prednisolone", "alendronate",
    "gabapentin", "sertraline", "lithium", "methotrexate", "montelukast", "salbutamol",
    "albuterol", "budesonide", "fluticasone", "cetirizine", "ondansetron", "tramadol",
    "morphine", "oxycodone", "etoricoxib", "piroxicam", "ketoprofen",
}
NSAID_DRUGS = {
    "ibuprofen", "naproxen", "diclofenac", "ketorolac", "meloxicam",
    "celecoxib", "indomethacin", "etoricoxib", "piroxicam", "ketoprofen",
}
NEGATIVE_ACTIONS = {"stop", "discontinue", "hold", "pause", "avoid"}
POSITIVE_ACTIONS = {"start", "begin", "initiate", "continue", "resume", "keep taking"}

LAB_TERM_RE = re.compile(r"\b(hba1c|a1c|inr|creatinine|egfr|potassium|sodium|hemoglobin|wbc|troponin|bnp|tsh)\b", re.IGNORECASE)
ALLERGY_HEADER_RE = re.compile(r"\ballerg(?:y|ies)\b", re.IGNORECASE)
ALLERGY_LINE_RE = re.compile(r"\ballerg(?:y|ies)\s*:\s*([^\n]+)", re.IGNORECASE)
RESULT_LINE_RE = re.compile(r"\b(?:lab\s+results?|results?|labs?)\s*:\s*([^\n]+)", re.IGNORECASE)
NO_VALUE_RE = re.compile(
    r"^(?:none(?:\s+(?:known|reported|documented|recorded|available))?|no\s+known(?:\s+drug|\s+medication)?\s+allerg(?:y|ies)|"
    r"no\s+results?|n\.?k\.?(?:d\.?)?a\.?|nil|negative|denies|not\s+applicable|n/?a)$",
    re.IGNORECASE,
)
NSAID_AVOID_RE = re.compile(
    r"\b(?:(?:avoid|no|stop|do\s+not\s+take|don't\s+take|never\s+take)\s+(?:all\s+|any\s+|further\s+)?nsaids?|"
    r"(?<!not\s)(?<!no\s)allergic\s+to\s+(?:[^\n.;]*\b)?nsaids?)\b",
    re.IGNORECASE,
)
_NSAID_WORD_RE = re.compile(r"\bnsaids?\b", re.IGNORECASE)
_NEG_NSAID_WORD_RE = re.compile(r"\b(?:not|no|denies|negative\s+for)\s+(?:allergic\s+to\s+)?$", re.IGNORECASE)


def extract_header_values(text: str, pattern: re.Pattern[str]) -> list[str]:
    """Extract single-sentence header values (stops at ';', newline, or non-decimal '.')."""
    values: list[str] = []
    for match in pattern.finditer(text):
        raw = match.group(1).strip()
        snippet = re.split(r";|(?<!\d)\.(?:\s|$)", raw, maxsplit=1)[0].strip().rstrip(".,; ")
        if snippet:
            values.append(snippet)
    return values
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


_NEG_ACTION_PREFIX_RE = re.compile(r"\b(?:do\s+not|don't|never)\s+(?:ever\s+)?$", re.IGNORECASE)
_NEG_TAKE_RE = re.compile(r"\b(?:do\s+not|don't|never)\s+(?:ever\s+)?(?:take|use)\b", re.IGNORECASE)


def extract_doses(text: str) -> set[tuple[str, str]]:
    found = set()
    for match in DOSE_RE.finditer(text):
        raw_amount = match.group("amount").replace(",", "")
        amount = raw_amount.rstrip("0").rstrip(".") if "." in raw_amount else raw_amount
        found.add((amount, _norm_unit(match.group("unit"))))
    return found


def canonical_dose_key(dose: tuple[str, str]) -> tuple[str, str]:
    """Normalize equivalent mass units (g, mg, mcg) for conflict comparison."""
    amount_str, unit = dose
    try:
        val = float(amount_str)
    except ValueError:
        return dose
    if unit == "g":
        mg = val * 1000.0
    elif unit == "mcg":
        mg = val / 1000.0
    elif unit == "mg":
        mg = val
    else:
        return dose
    norm = f"{mg:.6f}".rstrip("0").rstrip(".")
    return (norm, "mg")


def extract_drug_names(text: str) -> set[str]:
    lower = text.lower()
    found = {drug for drug in KNOWN_DRUGS if re.search(rf"\b{re.escape(drug)}\b", lower)}
    for match in DRUG_NAME_RE.finditer(text):
        candidate = match.group(1).strip().lower().split()[-1]
        if candidate not in DRUG_STOPWORDS and len(candidate) >= 3:
            found.add(candidate)
    return found


def _action_polarity(text: str) -> set[str]:
    polarity = set()
    for match in MED_ACTION_RE.finditer(text):
        action = re.sub(r"\s+", " ", match.group("action").lower())
        prefix = text[max(0, match.start() - 25):match.start()]
        negated = bool(_NEG_ACTION_PREFIX_RE.search(prefix))
        if action in NEGATIVE_ACTIONS:
            polarity.add("positive" if negated else "negative")
        elif action in POSITIVE_ACTIONS:
            polarity.add("negative" if negated else "positive")
    if _NEG_TAKE_RE.search(text):
        polarity.add("negative")
    return polarity


def _drug_polarity(text: str, drug: str) -> set[str]:
    """Polarity towards one drug, scoped to clauses that mention it (or 'it' right after)."""
    name = re.escape(drug)
    drug_re = re.compile(rf"\b{name}\b", re.IGNORECASE)
    take_re = re.compile(
        rf"\b(?:take|use)\s+(?:your\s+)?(?:(?:\d{{1,3}}(?:,\d{{3}})+|\d+(?:\.\d+)?)\s*(?:mg|mcg|µg|ug|g|ml|units?|iu)\s+(?:of\s+)?)?{name}\b",
        re.IGNORECASE,
    )
    polarity: set[str] = set()
    prev_single_drug: str | None = None
    for clause in re.split(r"[;\n]|(?<!\d),(?!\d)|(?<!\d)[.!?](?:\s|$)|\band\b|\bbut\b", text, flags=re.IGNORECASE):
        clause = clause.strip()
        if not clause:
            continue
        clause_drugs = extract_drug_names(clause)
        targets_drug = bool(drug_re.search(clause))
        if not targets_drug and not clause_drugs and prev_single_drug == drug.lower():
            if re.search(r"\bit\b", clause, re.IGNORECASE):
                targets_drug = True
        if len(clause_drugs) == 1:
            prev_single_drug = next(iter(clause_drugs))
        elif clause_drugs:
            prev_single_drug = None
        if not targets_drug:
            continue
        polarity.update(_action_polarity(clause))
        for match in take_re.finditer(clause):
            if not _NEG_ACTION_PREFIX_RE.search(clause[max(0, match.start() - 25):match.start()]):
                polarity.add("positive")
    return polarity


def _norm_date(text: str) -> str:
    parsed = parse_timeline_date(text)
    if parsed is not None:
        return parsed.isoformat()
    return re.sub(r"[\s,]+", " ", text.strip().lower())


def _extract_dates(text: str) -> set[str]:
    return {_norm_date(m.group(0)) for m in EXACT_DATE_RE.finditer(text)}


def _dedupe_instructions(items: list[Instruction]) -> list[Instruction]:
    seen: set[tuple[str, str, str, str]] = set()
    unique: list[Instruction] = []
    for item in items:
        key = (item.id, item.source_doc, item.text, item.quote)
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def _check_medication_contradictions(
    instructions: list[Instruction],
    all_doc_text: str = "",
) -> list[dict]:
    issues: list[dict] = []
    by_drug: dict[str, list[Instruction]] = defaultdict(list)
    nsaid_avoid: list[Instruction] = []

    for inst in instructions:
        text = f"{inst.text} {inst.quote}"
        drugs = extract_drug_names(text)
        for drug in drugs:
            by_drug[drug].append(inst)
        has_nsaid_allergy_header = any(
            _NSAID_WORD_RE.search(val) and not NO_VALUE_RE.match(val)
            for val in extract_header_values(text, ALLERGY_LINE_RE)
        )
        if NSAID_AVOID_RE.search(text) or has_nsaid_allergy_header:
            nsaid_avoid.append(inst)

    doc_nsaid_allergy = any(
        (m := _NSAID_WORD_RE.search(val))
        and not NO_VALUE_RE.match(val)
        and not _NEG_NSAID_WORD_RE.search(val[max(0, m.start() - 25):m.start()])
        for val in extract_header_values(all_doc_text, ALLERGY_LINE_RE)
    )

    # Stop/hold/avoid vs start/continue and dose mismatches on the same drug.
    for drug, items in by_drug.items():
        if len(items) < 2:
            continue
        pos = [i for i in items if "positive" in _drug_polarity(f"{i.text}. {i.quote}", drug)]
        neg = [i for i in items if "negative" in _drug_polarity(f"{i.text}. {i.quote}", drug)]
        if pos and neg:
            combined = _dedupe_instructions(pos + neg)
            ids = sorted({i.id for i in combined if i.id})
            issues.append({
                "kind": "medication_action_conflict",
                "ids": ids,
                "message": f"Conflicting instructions for '{drug}': both continue/start and stop/hold/avoid appear.",
                "evidence": "; ".join(f"{i.id}: {i.text}" for i in combined),
            })

        dose_map: dict[tuple[str, str], list[Instruction]] = defaultdict(list)
        dose_display: dict[tuple[str, str], str] = {}
        for item in items:
            for dose in extract_doses(f"{item.text} {item.quote}"):
                key = canonical_dose_key(dose)
                dose_map[key].append(item)
                dose_display.setdefault(key, f"{dose[0]} {dose[1]}")
        if len(dose_map) > 1:
            ids = sorted({i.id for group in dose_map.values() for i in group if i.id})
            dose_labels = ", ".join(dose_display[k] for k in sorted(dose_map.keys()))
            issues.append({
                "kind": "medication_dose_conflict",
                "ids": ids,
                "message": f"Conflicting doses found for '{drug}': {dose_labels}.",
                "evidence": "; ".join(f"{i.id}: {i.text}" for i in items),
            })

    # Drug-class conflict: "avoid NSAIDs" / NSAID allergy vs specific NSAID instruction.
    if nsaid_avoid or doc_nsaid_allergy:
        for drug in NSAID_DRUGS:
            for inst in by_drug.get(drug, []):
                if "negative" not in _drug_polarity(f"{inst.text}. {inst.quote}", drug):
                    combined = _dedupe_instructions(nsaid_avoid + [inst])
                    ids = sorted({i.id for i in combined if i.id})
                    reason = "avoid NSAIDs" if nsaid_avoid else "NSAID allergy documented"
                    issues.append({
                        "kind": "drug_class_conflict",
                        "ids": ids,
                        "message": f"Potential NSAID conflict: notes state {reason} but also reference '{drug}'.",
                        "evidence": "; ".join(f"{i.id}: {i.text}" for i in combined),
                    })

    return issues


def _clinic_key(text: str) -> str | None:
    doc_match = DOCTOR_NAME_RE.search(text)
    if doc_match:
        prefix = doc_match.group("prefix").lower().rstrip(".")
        surname_raw = doc_match.group("surname")
        surname = surname_raw.lower().rstrip(".")
        if surname not in _NOT_DOCTOR_NAMES and (prefix == "dr" or surname_raw[0].isupper()):
            return f"dr {surname}"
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
    findings.contradictions.extend(_check_medication_contradictions(state.instructions, all_doc_text))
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
        task_dates = _extract_dates(f"{task.title} {task.due or ''} {task.description}")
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
        is_warning_only = bool(cited) and all(i.type == InstructionType.warning_sign for i in cited)
        if not is_warning_only and SCHEDULING_RELATIVE_RE.search(timing_blob) and not _extract_dates(task.due or ""):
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
    for snippet in extract_header_values(all_doc_text, RESULT_LINE_RE):
        if NO_VALUE_RE.match(snippet):
            continue
        if snippet.casefold() not in inst_blob.casefold():
            findings.missing_info.append({
                "code": "ESC-003",
                "ids": [],
                "message": f"Test result in source document is not captured in structured instructions: '{snippet}'.",
            })

    for inst in state.instructions:
        if inst.type == InstructionType.test:
            if re.search(r"\breview\b|\bcheck\s+result\b|\bdiscuss\b", inst.text, re.IGNORECASE):
                lab_hits = [m.group(0) for m in LAB_TERM_RE.finditer(inst.text)]
                search_blob = f"{inst.text} {all_doc_text}"
                for lab_term in dict.fromkeys(t.lower() for t in lab_hits):
                    term_val_re = re.compile(
                        rf"\b{re.escape(lab_term)}\s*(?:is|of|:|=|<=|>=|<|>)?\s*\d+(?:\.\d+)?\s*%?",
                        re.IGNORECASE,
                    )
                    if not term_val_re.search(search_blob):
                        findings.missing_info.append({
                            "code": "ESC-003",
                            "ids": [inst.id],
                            "message": f"Instruction references lab '{lab_term}' without a recorded value ({inst.id}).",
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
