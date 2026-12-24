import re

DOSE = re.compile(r"(\d+(?:\.\d+)?)\s*(mg|mcg|µg|g|ml|iu|units?|tablets?|%)(?![a-z])", re.I)


def doses(text):
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    return {(float(n), u.lower().rstrip("s")) for n, u in DOSE.findall(text)}


def verify_node(state):
    problems = []
    quotes = {i.id: i.quote for i in state.instructions}

    for i in state.instructions:
        if doses(f"{i.text} {i.when or ''}") - doses(i.quote):
            problems.append(f"Dose not in source: {i.text}")

    tasks = state.plan.tasks if state.plan else []
    for t in tasks:
        source = " ".join(quotes.get(x, "") for x in t.instruction_ids)
        if doses(f"{t.title} {t.description}") - doses(source):
            problems.append(f"Dose not in source: {t.title}")

    if not state.instructions:
        problems.append("Nothing to verify")

    return {
        "verification": "failed" if problems else "not_run",
        "flags": state.flags + problems,
    }