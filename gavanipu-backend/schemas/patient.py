from pydantic import BaseModel


class Document(BaseModel):
    id: str
    text: str


class PatientProfile(BaseModel):
    language: str | None = None
    preferences: list[str] = []
    accessibility_needs: list[str] = []
