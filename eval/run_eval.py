"""Reproducible local retrieval benchmark; no hosted model or API key required."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import statistics
import sys
import time
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "backend"))

from app.retrieval import ChunkRecord, HybridRetriever, LexicalReranker, tokenize

DIMENSIONS = 256
TOP_K = 5
ABSTENTION_THRESHOLD = 0.005


class HashingEmbeddings:
    """Deterministic feature hashing for an offline, reproducible benchmark."""

    async def embed(
        self, texts: Sequence[str], *, task_type: str = "RETRIEVAL_DOCUMENT"
    ) -> list[list[float]]:
        return [self.vectorize(text) for text in texts]

    @staticmethod
    def vectorize(text: str) -> list[float]:
        values = [0.0] * DIMENSIONS
        for token in tokenize(text):
            slot = int.from_bytes(hashlib.sha256(token.encode()).digest()[:4], "big") % DIMENSIONS
            values[slot] += 1.0
        magnitude = math.sqrt(sum(value * value for value in values)) or 1.0
        return [value / magnitude for value in values]


class InMemoryVectorIndex:
    def __init__(self, chunks: list[ChunkRecord], embeddings: HashingEmbeddings) -> None:
        self.chunks = {chunk.point_id: chunk for chunk in chunks}
        vectors = [embeddings.vectorize(chunk.text) for chunk in chunks]
        self.vectors = dict(zip(self.chunks, vectors, strict=True))

    def search(self, owner_id: str, vector: list[float], limit: int) -> list[tuple[str, float]]:
        ranked = [
            (point_id, sum(left * right for left, right in zip(vector, candidate, strict=True)))
            for point_id, candidate in self.vectors.items()
            if self.chunks[point_id].owner_id == owner_id
        ]
        return sorted(ranked, key=lambda result: result[1], reverse=True)[:limit]


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]


def support_recall(answer: str, retrieved: list[ChunkRecord]) -> float:
    expected = set(tokenize(answer))
    if not expected:
        return 0.0
    evidence_terms = {
        term
        for chunk in retrieved
        for term in tokenize(chunk.text)
    }
    return len(expected & evidence_terms) / len(expected)


async def evaluate() -> dict:
    corpus_json = load_jsonl(ROOT / "corpus.jsonl")
    questions = load_jsonl(ROOT / "questions.jsonl")
    chunks = [
        ChunkRecord(
            point_id=row["id"],
            owner_id=row["owner_id"],
            document_id=row["document_id"],
            filename=row["filename"],
            page_number=row["page_number"],
            page_type=row["page_type"],
            chunk_index=index,
            text=row["text"],
        )
        for index, row in enumerate(corpus_json)
    ]
    embeddings = HashingEmbeddings()
    vector_index = InMemoryVectorIndex(chunks, embeddings)
    hybrid = HybridRetriever(
        embeddings,
        vector_index,
        LexicalReranker(),
        dense_candidates=15,
        lexical_candidates=15,
    )
    by_id = {chunk.point_id: chunk for chunk in chunks}
    answerable = [question for question in questions if not question["unanswerable"]]
    unanswerable = [question for question in questions if question["unanswerable"]]
    metrics: dict[str, dict[str, float | int]] = {}

    for pipeline in ("vector_only", "hybrid_reranked"):
        hits = 0
        reciprocal_ranks: list[float] = []
        supports: list[float] = []
        latencies: list[float] = []
        false_accepts = 0
        for item in questions:
            started = time.perf_counter()
            if pipeline == "vector_only":
                query_vector = (await embeddings.embed([item["question"]]))[0]
                dense_results = vector_index.search("benchmark", query_vector, TOP_K)
                retrieved = [by_id[point_id] for point_id, _ in dense_results]
                ranked = LexicalReranker().rerank(item["question"], retrieved)
            else:
                results = await hybrid.retrieve(
                    item["question"], "benchmark", chunks, limit=TOP_K
                )
                retrieved = [result.chunk for result in results]
                ranked = [(result.chunk, result.score) for result in results]
            latencies.append((time.perf_counter() - started) * 1000)

            if item["unanswerable"]:
                score = ranked[0][1] if ranked else 0.0
                false_accepts += score >= ABSTENTION_THRESHOLD
                continue

            expected_ids = set(item["expected_chunk_ids"])
            rank = next(
                (position for position, chunk in enumerate(retrieved, start=1) if chunk.point_id in expected_ids),
                None,
            )
            hits += rank is not None
            reciprocal_ranks.append(1 / rank if rank else 0.0)
            supports.append(support_recall(item["answer"], retrieved))

        answerable_count = len(answerable)
        metrics[pipeline] = {
            "hit_rate_at_5": round(hits / answerable_count, 4),
            "mrr_at_5": round(statistics.mean(reciprocal_ranks), 4),
            "faithfulness_support_proxy": round(statistics.mean(supports), 4),
            "unanswerable_false_accept_rate": round(false_accepts / len(unanswerable), 4),
            "latency_ms_median": round(statistics.median(latencies), 3),
            "latency_ms_p95": round(percentile(latencies, 0.95), 3),
            "queries": len(questions),
            "answerable_queries": answerable_count,
            "unanswerable_queries": len(unanswerable),
        }

    return {
        "benchmark": "DocuMind local retrieval benchmark v1",
        "embedding": "deterministic SHA-256 feature hashing (256 dimensions), no learned model",
        "faithfulness_note": (
            "Lexical recall of gold-answer tokens in retrieved evidence; this is a support "
            "proxy, not an LLM faithfulness judge."
        ),
        "latency_note": "In-process retrieval only; excludes network, parsing, generation, and reranker model loading.",
        "top_k": TOP_K,
        "corpus_chunks": len(chunks),
        "results": metrics,
    }


def main() -> None:
    result = asyncio.run(evaluate())
    output = ROOT / "results.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"\nWrote {output}")


if __name__ == "__main__":
    main()
