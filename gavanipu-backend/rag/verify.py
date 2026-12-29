import re

DOSE = re.compile(r"(\d+(?:\.\d+)?)\s*(mg|mcg|µg|g|ml|iu|units?|tablets?|%)(?![a-z])", re.I)


def doses(text):
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    return {(float(n), u.lower().rstrip("s")) for n, u in DOSE.findall(text)}


# Times per day, per week, or an hourly interval. Specific wordings only.
FREQUENCIES = [
    (r"(?:once|one time|1 time) (?:a|per|each|every) week|weekly", "1/week"),
    (r"(?:twice|two times|2 times) (?:a|per|each|every) week", "2/week"),
    (r"(?:three times|thrice|3 times) (?:a|per|each|every) week", "3/week"),
    (r"(?:once|one time|1 time) (?:daily|(?:a|per|each|every) day)|od", "1/day"),
    (r"(?:twice|two times|2 times) (?:daily|(?:a|per|each|every) day)|bid|bd|bds", "2/day"),
    (r"(?:three times|thrice|3 times) (?:daily|(?:a|per|each|every) day)|tid|tds", "3/day"),
    (r"(?:four times|4 times) (?:daily|(?:a|per|each|every) day)|qid", "4/day"),
    (r"morning and (?:night|evening)", "2/day"),
    (r"morning, afternoon,? and (?:night|evening)", "3/day"),
]

def frequencies(text):
    text = " ".join(text.lower().replace("-", " ").split())
    found = {f"every {n} hours" for n in re.findall(r"\bevery (\d+) (?:hours?|hrs?)\b", text)}
    for pattern, label in FREQUENCIES:
        if re.search(rf"\b(?:{pattern})\b", text):
            found.add(label)
    # A bare "daily" means once, unless the same text says how many times.
    if not found and re.search(r"\b(?:daily|every day|each day)\b", text):
        found.add("1/day")
    return found


def verify_node(state):
    problems = []
    quotes = {i.id: i.quote for i in state.instructions}
    medicines = {i.id for i in state.instructions if i.type.value == "medication"}

    for i in state.instructions:
        if doses(f"{i.text} {i.when or ''}") - doses(i.quote):
            problems.append(f"Dose not in source: {i.text}")
        if i.id in medicines and frequencies(f"{i.text} {i.when or ''}") - frequencies(i.quote):
            problems.append(f"Frequency not in source: {i.text}")

    tasks = state.plan.tasks if state.plan else []
    for t in tasks:
        source = " ".join(quotes.get(x, "") for x in t.instruction_ids)
        if doses(f"{t.title} {t.description}") - doses(source):
            problems.append(f"Dose not in source: {t.title}")
        if medicines & set(t.instruction_ids) and (
            frequencies(f"{t.title} {t.description}") - frequencies(source)
        ):
            problems.append(f"Frequency not in source: {t.title}")

    if not state.instructions:
        problems.append("Nothing to verify")

    return {
        "verification": "failed" if problems else "not_run",
        "flags": state.flags + problems,
    }