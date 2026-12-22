"""Hybrid retrieval, rank fusion, and bounded relevance reranking."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from rank_bm25 import BM25Okapi

from app.providers import EmbeddingProvider

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "did", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "me", "of", "on", "or", "our",
    "the", "their", "them", "there", "these", "this", "to", "was", "were", "what",
    "when", "where", "which", "who", "why", "with", "you", "your",
}

DENSE_FALLBACK_MINIMUM_SCORE = 0.3


@dataclass(frozen=True)
class ChunkRecord:
    point_id: str
    owner_id: str
    document_id: str
    filename: str
    page_number: int
    page_type: str
    chunk_index: int
    text: str


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: ChunkRecord
    score: float
    citation_id: str


class VectorIndex(Protocol):
    def search(self, owner_id: str, vector: list[float], limit: int) -> list[tuple[str, float]]: ...


class Reranker(Protocol):
    def rerank(
        self, query: str, candidates: Sequence[ChunkRecord]
    ) -> list[tuple[ChunkRecord, float]]: ...


def tokenize(text: str) -> list[str]:
    return [
        term
        for term in re.findall(r"[\w'-]+", text.casefold())
        if term not in STOP_WORDS
    ]


class LexicalReranker:
    """CPU-light fallback reranker; can be replaced by a cross-encoder implementation."""

    def rerank(
        self, query: str, candidates: Sequence[ChunkRecord]
    ) -> list[tuple[ChunkRecord, float]]:
        query_terms = set(tokenize(query))
        scored: list[tuple[ChunkRecord, float]] = []
        for candidate in candidates:
            terms = tokenize(candidate.text)
            if not query_terms or not terms:
                score = 0.0
            else:
                counts = {term: terms.count(term) for term in query_terms}
                score = sum(counts.values()) / (len(query_terms) * len(terms) ** 0.5)
            scored.append((candidate, score))
        return sorted(scored, key=lambda item: item[1], reverse=True)


class CrossEncoderReranker:
    """Optional Hugging Face cross-encoder reranker for higher-quality deployments."""

    def __init__(self, model_name: str) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError(
                "Install DocuMind with the 'rerank' extra to use the cross-encoder."
            ) from exc
        self.model = CrossEncoder(model_name, device="cpu")

    def rerank(
        self, query: str, candidates: Sequence[ChunkRecord]
    ) -> list[tuple[ChunkRecord, float]]:
        pairs = [(query, candidate.text) for candidate in candidates]
        scores = self.model.predict(pairs, show_progress_bar=False)
        return sorted(
            zip(candidates, (float(score) for score in scores), strict=True),
            key=lambda item: item[1],
            reverse=True,
        )


class HybridRetriever:
    def __init__(
        self,
        embeddings: EmbeddingProvider,
        vector_index: VectorIndex,
        reranker: Reranker | None = None,
        *,
        dense_candidates: int = 20,
        lexical_candidates: int = 20,
        rrf_k: int = 60,
    ) -> None:
        if min(dense_candidates, lexical_candidates, rrf_k) < 1:
            raise ValueError("Retrieval candidate counts and rrf_k must be positive.")
        self.embeddings = embeddings
        self.vector_index = vector_index
        self.reranker = reranker or LexicalReranker()
        self.dense_candidates = dense_candidates
        self.lexical_candidates = lexical_candidates
        self.rrf_k = rrf_k

    async def retrieve(
        self,
        query: str,
        owner_id: str,
        corpus: Sequence[ChunkRecord],
        *,
        limit: int = 5,
    ) -> list[RetrievedChunk]:
        if limit < 1 or not query.strip() or not corpus:
            return []
        owned_corpus = [chunk for chunk in corpus if chunk.owner_id == owner_id]
        if not owned_corpus:
            return []

        vector = (
            await self.embeddings.embed([query], task_type="RETRIEVAL_QUERY")
        )[0]
        dense_ids = self.vector_index.search(owner_id, vector, self.dense_candidates)
        chunks_by_id = {chunk.point_id: chunk for chunk in owned_corpus}
        dense = [
            (chunks_by_id[point_id], score)
            for point_id, score in dense_ids
            if point_id in chunks_by_id
        ]

        tokenized = [tokenize(chunk.text) for chunk in owned_corpus]
        bm25 = BM25Okapi(tokenized)
        query_tokens = set(tokenize(query))
        lexical_scores = bm25.get_scores(list(query_tokens))
        lexical_ranked = sorted(
            (
                (chunk, score)
                for chunk, terms, score in zip(
                    owned_corpus, tokenized, lexical_scores, strict=True
                )
                if query_tokens.intersection(terms)
            ),
            key=lambda item: item[1],
            reverse=True,
        )[: self.lexical_candidates]

        fused: dict[str, float] = {}
        candidates: dict[str, ChunkRecord] = {}
        for rank, (chunk, _) in enumerate(dense, start=1):
            candidates[chunk.point_id] = chunk
            fused[chunk.point_id] = fused.get(chunk.point_id, 0.0) + 1 / (self.rrf_k + rank)
        for rank, (chunk, _) in enumerate(lexical_ranked, start=1):
            candidates[chunk.point_id] = chunk
            fused[chunk.point_id] = fused.get(chunk.point_id, 0.0) + 1 / (self.rrf_k + rank)

        shortlist = sorted(candidates.values(), key=lambda item: fused[item.point_id], reverse=True)
        reranked = self.reranker.rerank(
            query, shortlist[: max(limit, self.dense_candidates, self.lexical_candidates)]
        )
        if reranked and all(score == 0 for _, score in reranked):
            dense_ranked = sorted(dense, key=lambda item: item[1], reverse=True)
            reranked = (
                dense_ranked
                if dense_ranked
                and dense_ranked[0][1] >= DENSE_FALLBACK_MINIMUM_SCORE
                else []
            )
        return [
            RetrievedChunk(chunk=chunk, score=score, citation_id=f"S{rank}")
            for rank, (chunk, score) in enumerate(reranked[:limit], start=1)
        ]
