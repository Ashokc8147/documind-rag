"""SQLite document catalog and Qdrant vector index adapters."""

from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

from app.retrieval import ChunkRecord, VectorIndex


@dataclass(frozen=True)
class DocumentRecord:
    id: str
    owner_id: str
    filename: str
    content_hash: str
    created_at: str
    chunk_count: int


class Catalog:
    def __init__(self, path: str) -> None:
        self.path = Path(path)

    def _connect(self) -> sqlite3.Connection:
        if self.path != Path(":memory:"):
            self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(self.path), timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 15000")
        return connection

    def initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    owner_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    UNIQUE(owner_id, content_hash)
                );
                CREATE INDEX IF NOT EXISTS idx_documents_owner
                    ON documents(owner_id, created_at DESC);
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    owner_id TEXT NOT NULL,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    filename TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    page_type TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_owner_doc
                    ON chunks(owner_id, document_id, chunk_index);
                """
            )

    def count_documents(self, owner_id: str) -> int:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS count FROM documents WHERE owner_id = ?", (owner_id,)
            ).fetchone()
            return int(row["count"])

    def find_duplicate(self, owner_id: str, content_hash: str) -> DocumentRecord | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE owner_id = ? AND content_hash = ?",
                (owner_id, content_hash),
            ).fetchone()
            return self._document(row) if row else None

    def add_document(
        self,
        document_id: str,
        owner_id: str,
        filename: str,
        content_hash: str,
        chunks: list[ChunkRecord],
    ) -> DocumentRecord:
        created_at = datetime.now(UTC).isoformat()
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO documents
                   (id, owner_id, filename, content_hash, created_at, chunk_count)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (document_id, owner_id, filename, content_hash, created_at, len(chunks)),
            )
            connection.executemany(
                """INSERT INTO chunks
                   (id, owner_id, document_id, filename, page_number, page_type, chunk_index, text)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    (
                        chunk.point_id,
                        chunk.owner_id,
                        chunk.document_id,
                        chunk.filename,
                        chunk.page_number,
                        chunk.page_type,
                        chunk.chunk_index,
                        chunk.text,
                    )
                    for chunk in chunks
                ],
            )
        return DocumentRecord(
            id=document_id,
            owner_id=owner_id,
            filename=filename,
            content_hash=content_hash,
            created_at=created_at,
            chunk_count=len(chunks),
        )

    def list_documents(self, owner_id: str) -> list[DocumentRecord]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM documents WHERE owner_id = ? ORDER BY created_at DESC",
                (owner_id,),
            ).fetchall()
            return [self._document(row) for row in rows]

    def get_document(self, owner_id: str, document_id: str) -> DocumentRecord | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE owner_id = ? AND id = ?",
                (owner_id, document_id),
            ).fetchone()
            return self._document(row) if row else None

    def list_chunks(
        self, owner_id: str, document_ids: list[str] | None = None
    ) -> list[ChunkRecord]:
        query = "SELECT * FROM chunks WHERE owner_id = ?"
        parameters: list[Any] = [owner_id]
        if document_ids is not None:
            if not document_ids:
                return []
            placeholders = ",".join("?" for _ in document_ids)
            query += f" AND document_id IN ({placeholders})"
            parameters.extend(document_ids)
        query += " ORDER BY document_id, chunk_index"
        with self._connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
            return [
                ChunkRecord(
                    point_id=row["id"],
                    owner_id=row["owner_id"],
                    document_id=row["document_id"],
                    filename=row["filename"],
                    page_number=row["page_number"],
                    page_type=row["page_type"],
                    chunk_index=row["chunk_index"],
                    text=row["text"],
                )
                for row in rows
            ]

    def delete_document(self, owner_id: str, document_id: str) -> bool:
        with self._connect() as connection:
            result = connection.execute(
                "DELETE FROM documents WHERE owner_id = ? AND id = ?",
                (owner_id, document_id),
            )
            return result.rowcount > 0

    @staticmethod
    def _document(row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            id=row["id"],
            owner_id=row["owner_id"],
            filename=row["filename"],
            content_hash=row["content_hash"],
            created_at=row["created_at"],
            chunk_count=row["chunk_count"],
        )


class DocumentVectorStore(VectorIndex):
    def upsert(self, chunks: list[ChunkRecord], vectors: list[list[float]]) -> None: ...

    def delete_document(self, owner_id: str, document_id: str) -> None: ...

    def reset_collection(self) -> None: ...


class QdrantVectorIndex(DocumentVectorStore):
    def __init__(
        self,
        base_url: str,
        collection: str,
        vector_size: int,
        api_key: str = "",
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not collection or any(
            not (char.isalnum() or char in "-_") for char in collection
        ):
            raise ValueError("Qdrant collection name contains unsupported characters.")
        self.collection = collection
        self.vector_size = vector_size
        self._collection_url = f"/collections/{quote(collection, safe='')}"
        headers = {"api-key": api_key} if api_key else {}
        self.client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers=headers,
            timeout=15,
            transport=transport,
        )
        response = self.client.get(self._collection_url)
        if response.status_code == 404:
            response = self.client.put(
                self._collection_url,
                json={"vectors": {"size": vector_size, "distance": "Cosine"}},
            )
        response.raise_for_status()

    def upsert(self, chunks: list[ChunkRecord], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("Each chunk must have exactly one embedding.")
        response = self.client.put(
            f"{self._collection_url}/points",
            params={"wait": "true"},
            json={
                "points": [
                    {
                        "id": chunk.point_id,
                        "vector": vector,
                        "payload": {
                            "owner_id": chunk.owner_id,
                            "document_id": chunk.document_id,
                        },
                    }
                    for chunk, vector in zip(chunks, vectors, strict=True)
                ]
            },
        )
        response.raise_for_status()

    def search(self, owner_id: str, vector: list[float], limit: int) -> list[tuple[str, float]]:
        response = self.client.post(
            f"{self._collection_url}/points/query",
            json={
                "query": vector,
                "filter": {"must": [{"key": "owner_id", "match": {"value": owner_id}}]},
                "limit": limit,
                "with_payload": False,
                "with_vector": False,
            },
        )
        response.raise_for_status()
        points = response.json().get("result", {}).get("points", [])
        return [(str(point["id"]), float(point["score"])) for point in points]

    def delete_document(self, owner_id: str, document_id: str) -> None:
        response = self.client.post(
            f"{self._collection_url}/points/delete",
            params={"wait": "true"},
            json={
                "filter": {
                    "must": [
                        {"key": "owner_id", "match": {"value": owner_id}},
                        {"key": "document_id", "match": {"value": document_id}},
                    ]
                }
            },
        )
        response.raise_for_status()

    def reset_collection(self) -> None:
        response = self.client.delete(self._collection_url)
        response.raise_for_status()
        response = self.client.put(
            self._collection_url,
            json={"vectors": {"size": self.vector_size, "distance": "Cosine"}},
        )
        response.raise_for_status()

    def close(self) -> None:
        self.client.close()


def new_document_ids(chunk_count: int) -> tuple[str, list[str]]:
    return str(uuid.uuid4()), [str(uuid.uuid4()) for _ in range(chunk_count)]
