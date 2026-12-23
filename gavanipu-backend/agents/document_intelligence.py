"""Turns document text into instructions that each quote their source."""
import re

from graph.state import AgentState
from llm.client import LLMError
from llm.prompts import DOCUMENT_SYSTEM
from schemas.care_plan import Extraction, InstructionType


def quote_in_document(quote: str, text: str) -> bool:
    """True if the quote is in the text, ignoring spacing and line breaks only.

    A quote may not start or end inside a word or number: "5 mg" is not in "2.5 mg".
    """
    needle = " ".join(quote.split())
    if not needle:
        return False
    pattern = re.escape(needle)
    if re.match(r"\w", needle[0]):
        pattern = r"(?<!\w)(?<!\d[.,])" + pattern
    if re.match(r"\w", needle[-1]):
        pattern += r"(?!\w)(?![.,]\d)"
    return re.search(pattern, " ".join(text.split())) is not None


def _normalise(text: str) -> str:
    return " ".join(text.split()).casefold()


def run_extraction(state: AgentState, client, model: str) -> dict:
    attempts = state.extract_attempts + 1
    documents = [d for d in state.documents if d.text.strip()]
    blank = [f"Document {d.id} has no readable text." for d in state.documents if not d.text.strip()]
    flags = state.flags + [f for f in blank if f not in state.flags]
    if not documents:
        return {"extracted": True, "instructions": [], "extract_attempts": attempts, "flags": flags}

    user = "\n\n".join(f'<document id="{d.id}">\n{d.text}\n</document>' for d in documents)
    try:
        found = client.structured(model, DOCUMENT_SYSTEM, user, Extraction)
    except LLMError as error:
        return {
            "extracted": False,
            "extract_attempts": attempts,
            "flags": flags,
            "errors": state.errors + [f"Extraction failed: {error}"],
        }

    texts = {d.id: d.text for d in documents}
    accepted, rejected = [], []
    for number, item in enumerate(found.instructions, start=1):
        item = item.model_copy(update={"id": f"i{number}"})
        if not quote_in_document(item.quote, texts.get(item.source_doc, "")):
            rejected.append(item)
            flags.append(f"{item.id}: quote not found in its document: {item.text}")
            continue
        if item.when and _normalise(item.when) not in _normalise(texts[item.source_doc]):
            flags.append(f"{item.id}: date or frequency not in the document, removed: {item.when}")
            item = item.model_copy(update={"when": None})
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
