
from types import SimpleNamespace

from fastapi.testclient import TestClient

import api.main as api


client = TestClient(api.app)


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_care_plan_success(monkeypatch):
    expected = {
        "status": "needs_review",
        "instructions": [],
        "tasks": [],
        "timeline": [],
        "flags": [],
        "trace": [],
        "safety_report": None,
        "appointments": [],
        "recurring_items": [],
    }

    monkeypatch.setattr(
        api,
        "run_pipeline",
        lambda documents, profile: SimpleNamespace(
            model_dump=lambda mode: expected
        ),
    )

    response = client.post(
        "/care-plan",
        json={
            "documents": [
                {"id": "doc1", "text": "Fictional discharge note"}
            ],
            "profile": {"language": "en"},
        },
    )

    assert response.status_code == 200
    assert response.json() == expected


def test_duplicate_document_ids():
    response = client.post(
        "/care-plan",
        json={
            "documents": [
                {"id": "doc1", "text": "First document"},
                {"id": "doc1", "text": "Second document"},
            ],
            "profile": {},
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Document ids must be unique."


def test_empty_document():
    response = client.post(
        "/care-plan",
        json={
            "documents": [
                {"id": "doc1", "text": "   "}
            ],
            "profile": {},
        },
    )

    assert response.status_code == 422


def test_document_too_long():
    response = client.post(
        "/care-plan",
        json={
            "documents": [
                {"id": "doc1", "text": "A" * 20001}
            ],
            "profile": {},
        },
    )

    assert response.status_code == 422
