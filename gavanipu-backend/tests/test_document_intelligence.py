from agents.document_intelligence import quote_in_document, run_extraction
from graph.state import AgentState
from llm.client import LLMError
from schemas.care_plan import Conflict, Extraction, Instruction
from schemas.patient import Document, PatientProfile
from tests.fakes import FakeClient

TEXT = "Take Metformin 500 mg\n   twice daily. Return if you have chest pain."


def state(text=TEXT):
    return AgentState(profile=PatientProfile(), documents=[Document(id="d1", text=text)])


def instruction(quote="Take Metformin", source="d1", type="medication", ambiguity=None):
    return Instruction(type=type, text=quote, when=None, source_doc=source, quote=quote, ambiguity=ambiguity)


def extraction(*instructions, conflicts=()):
    return Extraction(instructions=list(instructions), conflicts=list(conflicts))


def test_quote_check():
    assert quote_in_document("500 mg twice", "500 mg\n   twice daily")
    assert not quote_in_document("Metformin", "metformin")
    assert not quote_in_document("500mg.", "500 mg")
    assert not quote_in_document("  ", "500 mg")


def test_assigns_ids_and_rejects_bad_quotes():
    client = FakeClient([extraction(instruction(), instruction(quote="Take Aspirin"), instruction(source="d9"))])
    update = run_extraction(state(), client, "m")
    assert update["extracted"] is True
    assert [i.id for i in update["instructions"]] == ["i1"]
    assert [i.id for i in update["rejected"]] == ["i2", "i3"]
    assert len([f for f in update["flags"] if "not found" in f]) == 2


def test_flags():
    client = FakeClient([
        extraction(
            instruction(ambiguity="no dose time"),
            instruction(quote="chest pain", type="warning_sign"),
            conflicts=[Conflict(instruction_ids=["i1", "i2"], description="they disagree")],
        )
    ])
    update = run_extraction(state(), client, "m")
    assert len(update["instructions"]) == 2
    flags = " | ".join(update["flags"])
    assert "no dose time" in flags and "they disagree" in flags and "Warning sign" in flags


def test_blank_documents():
    client = FakeClient([])
    update = run_extraction(state("  \n "), client, "m")
    assert update["extracted"] is True and update["instructions"] == []
    assert client.calls == []


def test_failure():
    update = run_extraction(state(), FakeClient([LLMError("boom")]), "m")
    assert update["extracted"] is False
    assert update["extract_attempts"] == 1
    assert "boom" in update["errors"][-1]


def test_quote_cannot_start_or_end_inside_a_number():
    assert not quote_in_document("5 mg daily", "Take 15 mg daily")
    assert not quote_in_document("5 mg daily", "Take 2.5 mg daily")
    assert not quote_in_document("Take 1", "Take 10 mg")
    assert quote_in_document("15 mg daily", "Take 15 mg daily.")


def test_blank_document_among_others_is_flagged():
    both = AgentState(profile=PatientProfile(), documents=[
        Document(id="d1", text=TEXT), Document(id="page2", text=" \n")])
    update = run_extraction(both, FakeClient([extraction(instruction())]), "m")
    assert any("page2" in f for f in update["flags"])


def test_unstated_when_is_removed_and_flagged():
    item = instruction().model_copy(update={"when": "3 March"})
    update = run_extraction(state(), FakeClient([extraction(item)]), "m")
    assert update["instructions"][0].when is None
    assert any("3 March" in f for f in update["flags"])
