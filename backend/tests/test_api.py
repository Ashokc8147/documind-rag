from collections.abc import AsyncIterator, Sequence

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.generation import AnswerGenerator
from app.main import Runtime, create_app
from app.providers import ChatModel
from app.retrieval import ChunkRecord, HybridRetriever
from app.storage import Catalog, DocumentVectorStore


class FakeModels:
    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


class FakeChat:
    async def stream(self, prompt: str) -> AsyncIterator[str]:
        yield "Retention is 30 days [S1]."


class FakeVectors(DocumentVectorStore):
    def __init__(self) -> None:
        self.points: dict[str, tuple[str, str, list[float]]] = {}

    def upsert(self, chunks: list[ChunkRecord], vectors: list[list[float]]) -> None:
        for item, vector in zip(chunks, vectors, strict=True):
            self.points[item.point_id] = (item.owner_id, item.document_id, vector)

    def search(self, owner_id: str, vector: list[float], limit: int) -> list[tuple[str, float]]:
        return [
            (point_id, 0.9)
            for point_id, (owner, _, _) in self.points.items()
            if owner == owner_id
        ][:limit]

    def delete_document(self, owner_id: str, document_id: str) -> None:
        self.points = {
            point_id: point
            for point_id, point in self.points.items()
            if point[:2] != (owner_id, document_id)
        }


@pytest.fixture
def api_client(tmp_path) -> TestClient:
    catalog = Catalog(str(tmp_path / "catalog.sqlite3"))
    catalog.initialize()
    vectors = FakeVectors()
    models = FakeModels()
    chat: ChatModel = FakeChat()
    generator = AnswerGenerator(HybridRetriever(models, vectors), chat)
    runtime = Runtime(catalog, vectors, models, chat, generator)
    app = create_app(
        Settings(
            api_keys="alice-token:alice,bob-token:bob",
            database_path=str(tmp_path / "catalog.sqlite3"),
            embedding_dimension=2,
            max_upload_bytes=1024,
        ),
        runtime,
    )
    with TestClient(app) as test_client:
        yield test_client


def headers(token: str = "alice-token") -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def upload(client: TestClient, filename: str = "policy.md") -> dict:
    response = client.post(
        "/api/documents",
        headers=headers(),
        files={"file": (filename, b"# Policy\nRetention is 30 days.", "text/markdown")},
    )
    assert response.status_code == 201, response.text
    return response.json()


def test_upload_duplicate_list_and_delete_are_scoped(api_client: TestClient) -> None:
    document = upload(api_client)
    duplicate = api_client.post(
        "/api/documents",
        headers=headers(),
        files={"file": ("renamed.md", b"# Policy\nRetention is 30 days.", "text/markdown")},
    )

    assert duplicate.status_code == 409
    assert len(api_client.get("/api/documents", headers=headers()).json()) == 1
    assert api_client.get("/api/documents", headers=headers("bob-token")).json() == []
    assert (
        api_client.delete(
            f"/api/documents/{document['id']}", headers=headers("bob-token")
        ).status_code
        == 404
    )
    deleted = api_client.delete(f"/api/documents/{document['id']}", headers=headers())
    assert deleted.status_code == 204
    assert api_client.get("/api/documents", headers=headers()).json() == []


def test_ask_stream_includes_grounded_answer_and_clickable_citation(
    api_client: TestClient,
) -> None:
    document = upload(api_client)

    response = api_client.post(
        "/api/ask",
        headers=headers(),
        json={"question": "How long is retention?"},
    )

    assert response.status_code == 200
    assert '"content": "Retention is 30 days [S1]."' in response.text
    assert '"filename": "policy.md"' in response.text
    assert f'"document_id": "{document["id"]}"' in response.text
    assert '"page_type": "logical"' in response.text
    assert '"type": "done"' in response.text


def test_auth_upload_validation_and_document_scope(api_client: TestClient) -> None:
    unauthenticated = api_client.get("/api/documents")
    assert unauthenticated.status_code == 401, unauthenticated.text
    assert unauthenticated.headers["www-authenticate"] == "Bearer"
    assert api_client.get("/api/documents", headers=headers("wrong")).status_code == 401
    assert (
        api_client.post(
            "/api/documents",
            headers=headers(),
            files={"file": ("readme.txt", b"no", "text/plain")},
        ).status_code
        == 422
    )
    upload(api_client)
    assert (
        api_client.post(
            "/api/ask",
            headers=headers(),
            json={"question": "What is in it?", "document_ids": ["unknown-id"]},
        ).status_code
        == 404
    )


def test_upload_byte_limit_and_request_id(api_client: TestClient) -> None:
    too_large = api_client.post(
        "/api/documents",
        headers=headers(),
        files={"file": ("large.md", b"x" * 1025, "text/markdown")},
    )

    assert too_large.status_code == 413
    health = api_client.get("/health")
    assert health.headers["x-request-id"]
