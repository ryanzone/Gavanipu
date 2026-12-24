from agents.stubs import safety
from graph.state import AgentState
from schemas.care_plan import Instruction, Plan, Task
from schemas.patient import Document, PatientProfile


def test_safety_stub_preserves_flags_and_updates_plan():
    state = AgentState(
        profile=PatientProfile(),
        documents=[Document(id="d1", text="Allergies: none. Take Warfarin 5 mg once daily. Walk daily.")],
        instructions=[
            Instruction(id="i1", type="medication", text="Take Warfarin 5 mg", when="once daily", source_doc="d1", quote="Take Warfarin 5 mg once daily.", ambiguity=None),
            Instruction(id="i2", type="activity", text="Walk daily", when="daily", source_doc="d1", quote="Walk daily.", ambiguity=None),
        ],
        plan=Plan(
            tasks=[
                Task(title="Walk", description="Walk daily.", due="daily", priority="high", instruction_ids=["i2"]),
                Task(title="Warfarin", description="Take Warfarin 5 mg once daily.", due="once daily", priority="low", instruction_ids=["i1"]),
            ],
            timeline=[],
        ),
        verification="passed",
        flags=["[VERIFY] Source quote checked"],
    )
    update = safety(state)
    assert update["safety"] == "passed"
    assert update["flags"][0] == "[VERIFY] Source quote checked"
    assert [t.title for t in update["plan"].tasks] == ["Warfarin", "Walk"]
    assert update["plan"].tasks[0].priority == "high"
    assert update["plan"].tasks[1].priority == "low"


def test_safety_stub_propagates_verification_failure():
    state = AgentState(
        profile=PatientProfile(),
        documents=[Document(id="d1", text="See clinic doctor on 5 January 2027.")],
        instructions=[
            Instruction(id="i1", type="follow_up", text="See clinic doctor", when="5 January 2027", source_doc="d1", quote="See clinic doctor on 5 January 2027.", ambiguity=None)
        ],
        plan=Plan(
            tasks=[Task(title="Visit", description="See clinic doctor.", due="5 January 2027", priority="medium", instruction_ids=["i1"])],
            timeline=[],
        ),
        verification="failed",
        flags=["[VERIFY] failed check"],
    )
    update = safety(state)
    assert update["safety"] == "failed"
    assert "[VERIFY] failed check" in update["flags"]
    assert any("SAF-004" in f for f in update["flags"])
