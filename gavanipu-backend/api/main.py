
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from pipeline import run_pipeline
from schemas.patient import Document, PatientProfile


app = FastAPI(
    title="Gavanipu Care Plan API",
    description="Administrative assistance for fictional or de-identified care documents.",
    version="1.0.0",
)


# Restrict this to the real frontend origin when the team provides it.
# Local development only for now.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


MAX_DOCUMENT_CHARS = 20000


class CarePlanRequest(BaseModel):
    documents: list[Document] = Field(min_length=1)
    profile: PatientProfile = Field(default_factory=PatientProfile)

    @field_validator("documents")
    @classmethod
    def validate_documents(cls, documents):
        if not documents:
            raise ValueError("At least one document is required.")

        for document in documents:
            if not document.text or not document.text.strip():
                raise ValueError(
                    f"Document '{document.id}' is empty. "
                    "Please provide readable text."
                )

        total_chars = sum(len(document.text) for document in documents)

        if total_chars > MAX_DOCUMENT_CHARS:
            raise ValueError(
                f"Documents are too long ({total_chars} characters). "
                f"Please keep the combined text under "
                f"{MAX_DOCUMENT_CHARS} characters."
            )

        return documents


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "gavanipu-care-plan-api",
    }


@app.post("/care-plan")
def create_care_plan(request: CarePlanRequest):
    try:
        result = run_pipeline(request.documents, request.profile)
        return result.model_dump(mode="json")

    except ValueError as error:
        if "Document ids must be unique" in str(error):
            raise HTTPException(
                status_code=400,
                detail="Document ids must be unique.",
            )

        raise HTTPException(
            status_code=400,
            detail="The submitted documents or profile could not be processed.",
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="The care plan could not be generated. Please try again later.",
        )
