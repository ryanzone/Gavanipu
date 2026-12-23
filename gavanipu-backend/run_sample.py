"""Run the fictional sample note through the pipeline. Needs LM Studio running."""
import time
from pathlib import Path

from pipeline import run_pipeline
from schemas.patient import Document, PatientProfile

note = Path(__file__).parent / "samples" / "discharge_note.txt"

start = time.time()
result = run_pipeline(
    [Document(id="discharge", text=note.read_text(encoding="utf-8"))],
    PatientProfile(accessibility_needs=["simple words"]),
)
print(result.model_dump_json(indent=2))
print(f"Elapsed: {time.time() - start:.1f} s")
