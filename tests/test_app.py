from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from openai import OpenAIError

from app import app, get_openai_client


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_chat_returns_model_response(client):
    create = AsyncMock(return_value=SimpleNamespace(output_text="Hello!"))
    fake_client = SimpleNamespace(responses=SimpleNamespace(create=create))

    async def override_openai_client():
        yield fake_client

    app.dependency_overrides[get_openai_client] = override_openai_client

    response = client.post("/chat", json={"message": "  Hi there  "})

    assert response.status_code == 200
    assert response.json() == {"response": "Hello!"}
    create.assert_awaited_once_with(model="gpt-4.1-mini", input="Hi there")


def test_chat_rejects_blank_message(client):
    response = client.post("/chat", json={"message": "   "})

    assert response.status_code == 422


def test_chat_reports_missing_api_key(client, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    response = client.post("/chat", json={"message": "Hi"})

    assert response.status_code == 503
    assert "OPENAI_API_KEY" in response.json()["detail"]


def test_chat_reports_provider_failure(client):
    create = AsyncMock(side_effect=OpenAIError("provider unavailable"))
    fake_client = SimpleNamespace(responses=SimpleNamespace(create=create))

    async def override_openai_client():
        yield fake_client

    app.dependency_overrides[get_openai_client] = override_openai_client

    response = client.post("/chat", json={"message": "Hi"})

    assert response.status_code == 502
    assert response.json()["detail"] == "The upstream AI provider request failed."
