import json

import httpx

from app.retrieval import ChunkRecord
from app.storage import QdrantVectorIndex


def test_qdrant_rest_adapter_creates_scoped_collection_and_queries() -> None:
    requests: list[httpx.Request] = []
    point_id = "00000000-0000-0000-0000-000000000001"

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "GET":
            return httpx.Response(404, json={"status": "not found"}, request=request)
        if request.method == "POST" and request.url.path.endswith("/points/query"):
            return httpx.Response(
                200,
                json={"result": {"points": [{"id": point_id, "score": 0.8}]}},
                request=request,
            )
        return httpx.Response(200, json={"result": {"status": "ok"}}, request=request)

    index = QdrantVectorIndex(
        "http://qdrant.test",
        "test_collection",
        vector_size=3,
        api_key="private-api-key",
        transport=httpx.MockTransport(handler),
    )
    chunk = ChunkRecord(
        point_id=point_id,
        owner_id="user-1",
        document_id="doc-1",
        filename="guide.md",
        page_number=2,
        page_type="logical",
        chunk_index=0,
        text="Retention is 30 days.",
    )

    index.upsert([chunk], [[0.1, 0.2, 0.3]])
    matches = index.search("user-1", [0.1, 0.2, 0.3], limit=5)
    index.delete_document("user-1", "doc-1")
    index.reset_collection()

    assert matches == [(point_id, 0.8)]
    assert requests[0].headers["api-key"] == "private-api-key"
    assert json.loads(requests[1].content)["vectors"] == {"size": 3, "distance": "Cosine"}
    assert json.loads(requests[2].content)["points"][0]["payload"]["owner_id"] == "user-1"
    query = json.loads(requests[3].content)
    assert query["filter"]["must"][0]["match"]["value"] == "user-1"
    delete = json.loads(requests[4].content)
    assert delete["filter"]["must"][1]["match"]["value"] == "doc-1"
    assert requests[5].method == "DELETE"
    assert requests[5].url.path.endswith("/collections/test_collection")
    assert json.loads(requests[6].content)["vectors"] == {"size": 3, "distance": "Cosine"}
    index.close()
