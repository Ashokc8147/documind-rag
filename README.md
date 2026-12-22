# DocuMind

DocuMind is a document-grounded question-answering application. Upload PDF,
DOCX, or Markdown documents, ask questions about your own files, and receive
streamed answers with clickable file/page citations. If retrieval does not find
sufficient evidence, the API abstains.

## Features

- Page-aware extraction and overlapping chunks; PDF pages are physical, while
  DOCX and Markdown citations are labeled logical pages.
- Dense and BM25 retrieval fused with reciprocal-rank fusion, followed by a
  configurable reranker, with a guarded dense fallback for queries without
  lexical overlap.
- Ollama chat and embedding providers behind swappable Python protocols.
- FastAPI bearer-token authentication, per-user document ownership, upload and
  question limits, and request rate limiting.
- React/Vite document library and streaming chat with clickable citations.
- SQLite metadata catalog and Qdrant vector index.

## Run locally with Docker Compose

Requirements: Docker with the Compose plugin and enough disk/RAM for Qdrant,
Ollama, and the selected local models. The first start downloads `qwen3:4b` and
`nomic-embed-text` and can take several minutes.

```powershell
Copy-Item .env.example .env
docker compose up --build
```

Open [http://localhost](http://localhost). The checked-in `.env.example` uses a
development-only demo token, `local-demo-key`; replace it before sharing the
app. Configure comma-separated `API_KEYS` entries as `token:user_id`. Production
mode refuses tokens shorter than 32 characters. Keep `.env` private; it is
ignored by Git.

Persistent Compose volumes hold the SQLite catalog, Qdrant index, and Ollama
models. To stop the services without deleting data, run `docker compose down`.

## API

Send `Authorization: Bearer <token>` for protected endpoints:

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Health check |
| `POST` | `/api/documents` | Upload a PDF, DOCX, or Markdown file |
| `GET` | `/api/documents` | List the authenticated user's documents |
| `DELETE` | `/api/documents/{document_id}` | Delete an owned document |
| `POST` | `/api/ask` | Ask a question; returns server-sent events |

Default limits are 10 MiB per upload, 100 documents per user, 2,000 question
characters, and 30 authenticated requests per minute. Configure these through
the environment; see `.env.example`.

## Development and validation

From the repository root, with Python 3.11+ and Node.js 22+:

```powershell
python -m venv backend/.venv
Set-Location backend
.\.venv\Scripts\python -m pip install -e ".[dev]"
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\ruff check app tests ..\eval
Set-Location ..
Set-Location frontend
npm ci
npm run build
Set-Location ..
backend\.venv\Scripts\python eval\run_eval.py
```

The evaluation is deterministic and offline; it does not call a live LLM,
Qdrant, or a hosted embedding service. GitHub Actions runs backend tests/lint,
the frontend build, and backend/frontend Docker image builds.

## Evaluation results

The benchmark ran on 30 questions (25 answerable and 5 unanswerable), with
25 corpus chunks and `top_k=5`. Current results from `eval/results.json`:

| Metric | Dense-only baseline | Hybrid + lexical reranker |
|---|---:|---:|
| Hit rate @ 5 | 0.9200 | 0.9200 |
| MRR @ 5 | 0.7733 | 0.9000 |
| Evidence-support proxy | 0.9200 | 0.9200 |
| False-accept rate on unanswerables | 0/5 (0%) | 0/5 (0%) |
| Median retrieval latency | 0.454 ms | 0.891 ms |
| p95 retrieval latency | 0.595 ms | 1.098 ms |

The offline baseline uses deterministic SHA-256 feature hashing rather than a
learned embedding model. The evidence-support score is lexical recall of
gold-answer terms in retrieved chunks, not an LLM faithfulness judgment.
Latency is in-process retrieval only and excludes network, parsing, generation,
and model-loading costs. The hybrid path improves ranking quality in this small
benchmark at higher retrieval latency; these numbers are not production
performance claims.

## Security and deployment limitations

Authentication is static API-key-to-user mapping intended for a small deployment,
not a replacement for a full identity provider or key rotation workflow. Rate
limits are process-local and reset on restart; use a shared limiter for a
multi-instance deployment. SQLite is intended for a single backend instance.
Prompt instructions and structured JSON serialization reduce injection risk,
but model behavior is not a hard security boundary.

No public deployment is included. A durable hosted deployment needs a GitHub
remote and authenticated push access, a host account, persistent storage for
SQLite/Qdrant, and a reachable Ollama or compatible model service. Docker and
hosted CI were not executable from the authoring environment. Current no-card
hosting constraints and external data-processing implications are documented in
[docs/deployment.md](docs/deployment.md).

## Project notes

- Architecture and design trade-offs: [docs/architecture.md](docs/architecture.md)
- Interview preparation: [docs/interview-prep.md](docs/interview-prep.md)
- Deployment assessment: [docs/deployment.md](docs/deployment.md)
- Phase-by-phase evidence and blockers: [PROGRESS.md](PROGRESS.md)

No screenshot is included: a running end-to-end Docker deployment was not
available to capture, and no placeholder image is presented as a real product
screenshot.
