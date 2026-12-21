# DocuMind architecture

## System diagram

```mermaid
flowchart LR
  Browser["React + Vite browser"] -->|Bearer token, REST / SSE| API["FastAPI API"]
  API --> Auth["Token auth, ownership, limits"]
  API --> Ingest["Parse → logical pages → chunks"]
  Ingest --> Catalog["SQLite catalog + chunk text"]
  Ingest --> Embed["EmbeddingProvider"]
  Embed --> Ollama["Ollama /api/embed"]
  Ingest --> Qdrant["Qdrant vector collection"]
  API --> Retrieve["Dense + BM25 → RRF → cross-encoder rerank"]
  Retrieve --> Qdrant
  Retrieve --> Catalog
  Retrieve --> Generate["Grounded generation"]
  Generate --> Chat["ChatModel"]
  Chat --> OllamaChat["Ollama /api/chat (streaming)"]
  Generate -->|SSE tokens, then citations| Browser
```

## Proposed structure

```text
backend/
  app/
    api/                 upload, document, ask and health routes
    core/                configuration, authentication and request limits
    models/              request/response schemas
    services/            parsing, chunking, retrieval, generation, evaluation
    storage/             SQLite catalog and Qdrant adapters
  tests/
  pyproject.toml
frontend/
  src/                   React application, API client and styles
  package.json
docs/
  architecture.md
  interview-prep.md
eval/
  questions.jsonl
  run_eval.py
.github/workflows/       lint, tests and frontend build
docker-compose.yml
```

## Request and data flow

1. Authenticate a request to an API route and resolve its immutable user ID.
2. Validate upload type, size, content, and per-user document limits before parsing.
3. Extract PDF physical pages; create explicitly labeled logical pages for DOCX and
   Markdown, which do not have stable physical pagination. Chunk while retaining
   document ID, filename, content hash, page number/type, and chunk ordinal.
4. Persist document/chunk metadata and text in SQLite and dense vectors plus
   ownership metadata in Qdrant. Content hashes are unique per user, so retries
   cannot create duplicate documents.
5. Search Qdrant and the user's BM25 corpus independently, fuse ranked lists with
   reciprocal-rank fusion, and rerank a bounded candidate set. Retrieve only
   chunks owned by the authenticated user.
6. If evidence does not meet the configured relevance threshold, return an
   explicit abstention. Otherwise stream an instruction-constrained answer and
   finish the SSE stream with citations built from retrieved metadata.

## Key trade-offs

- **Ollama-backed, swappable model interfaces:** no paid model API is required for
  local use, and chat/embedding providers can be replaced independently. The
  default local models require a machine with enough RAM and an initial download.
- **Qdrant + SQLite:** Qdrant supplies persistent vector search; SQLite is a
  compact source of truth for document ownership, exact chunk text, and BM25.
  Compose persists both. SQLite is intentionally a single-instance choice, not
  a horizontally scalable catalog.
- **Dense + BM25 + reciprocal-rank fusion + cross-encoder:** dense search handles
  semantic paraphrases; BM25 recovers exact terms; rank fusion avoids comparing
  incompatible raw scores; reranking spends extra CPU on a bounded candidate set.
- **Citation fidelity:** PDF citations use physical, 1-based page numbers.
  DOCX/Markdown have no stable page layout, so their citations use labeled
  logical page numbers (chunked reading units), never fabricated physical pages.
- **Deployability versus durability:** a low-cost single-instance deployment is
  simplest, but local files on free web hosts may be ephemeral and free services
  can sleep. Public deployments must use persistent external storage and a
  reachable model provider; a free hosting tier is not represented as production
  durable or always-on.
- **Evaluation:** compare dense-only with the hybrid/reranked path on the same
  versioned question set. Report retrieval metrics, latency, and a transparent
  lexical evidence-support proxy; the latter is not a substitute for human or
  model-judge faithfulness evaluation.

## Documentation checked

Official references consulted on 2026-12-21:

- [FastAPI documentation](https://fastapi.tiangolo.com/)
- [Qdrant local quickstart and security notes](https://qdrant.tech/documentation/quickstart/)
- [Ollama model library](https://ollama.com/library)
- [Render free service limitations](https://render.com/docs/free)
- [Vite guide and Node requirements](https://vite.dev/guide/)
- [React Learn](https://react.dev/learn)

The public hosting option needs particular care: Render documents that free web
services spin down after inactivity and lose local filesystem changes on restart,
redeploy, or spin-down. It is suitable for a demo, not durable document storage.
