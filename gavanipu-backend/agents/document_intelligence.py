"""Turns document text into instructions that each quote their source."""
from graph.state import AgentState
from llm.client import LLMError
from llm.prompts import DOCUMENT_SYSTEM
from schemas.care_plan import Extraction, InstructionType


def quote_in_document(quote: str, text: str) -> bool:
    """True if the quote is in the text, ignoring spacing and line breaks only."""
    needle = " ".join(quote.split())
    return bool(needle) and needle in " ".join(text.split())


def run_extraction(state: AgentState, client, model: str) -> dict:
    attempts = state.extract_attempts + 1
    documents = [d for d in state.documents if d.text.strip()]
    if not documents:
        return {"extracted": True, "instructions": [], "extract_attempts": attempts}

    user = "\n\n".join(f'<document id="{d.id}">\n{d.text}\n</document>' for d in documents)
    try:
        found = client.structured(model, DOCUMENT_SYSTEM, user, Extraction)
    except LLMError as error:
        return {
            "extracted": False,
            "extract_attempts": attempts,
            "errors": state.errors + [f"Extraction failed: {error}"],
        }

    texts = {d.id: d.text for d in documents}
    accepted, rejected, flags = [], [], list(state.flags)
    for number, item in enumerate(found.instructions, start=1):
        item = item.model_copy(update={"id": f"i{number}"})
        if not quote_in_document(item.quote, texts.get(item.source_doc, "")):
            rejected.append(item)
            flags.append(f"{item.id}: quote not found in its document: {item.text}")
            continue
        accepted.append(item)
        if item.ambiguity:
            flags.append(f"{item.id}: unclear: {item.ambiguity}")
        if item.type == InstructionType.warning_sign:
            flags.append(f"{item.id}: Warning sign: {item.text}")

    for conflict in found.conflicts:
        flags.append(f"Conflict ({', '.join(conflict.instruction_ids)}): {conflict.description}")

    return {
        "extracted": True,
        "extract_attempts": attempts,
        "instructions": accepted,
        "rejected": rejected,
        "conflicts": found.conflicts,
        "flags": flags,
    }
