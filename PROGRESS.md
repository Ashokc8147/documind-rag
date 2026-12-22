# DocuMind build progress

## Phase status

| Phase | Status | Evidence / notes |
|---|---|---|
| 1. Architecture plan | Complete | `docs/architecture.md` records components, flows, layout, pagination, persistence, retrieval, evaluation, and hosting trade-offs. Official FastAPI, Qdrant, Ollama, Render, React, Vite, PyPI, and npm sources checked. |
| 2. Ingestion | Complete | PDF physical pages; DOCX/Markdown logical pages; bounded overlapping chunking; SHA-256 content identity; malformed/empty/unsupported input rejection; per-user duplicate enforcement now wired to the catalog. |
| 3. Retrieval and generation | Complete | Ollama model adapters behind protocols; owner-filtered dense + BM25 retrieval, reciprocal-rank fusion, lexical fallback/cross-encoder reranker seam, prompt injection instructions, citation IDs, and retrieval-score abstention. |
| 4. API | Complete | Authenticated upload, SSE ask endpoint, list/delete; SQLite catalog and Qdrant REST vector adapter; per-user duplicate and ownership checks. Security hardening/rate limits continue in Phase 7. |
| 5. Frontend | Complete | Responsive React/Vite document library, bearer-token input, upload/delete, streamed chat, source cards, and answer citation links that jump to file/page evidence. |
| 6. Evaluation | Complete | 30 questions (25 answerable, 5 unanswerable), 25 fact chunks; deterministic offline dense-only vs dense+BM25+RRF+lexical-reranker benchmark and regression test. |
| 7. Security and reliability | Complete | API-key authentication, owner-scoped catalog/vector retrieval, per-user limits, production key validation, filename/content safeguards, prompt-injection boundaries, request IDs and structured error logging; API tests cover isolation and configured limits. |
| 8. Tests, Docker and CI | Complete, CI pending | 23 backend tests, Ruff, frontend build, Dockerfiles and Compose; GitHub Actions includes backend/frontend Docker builds. Docker and hosted Actions cannot be run without Docker or a GitHub remote. |
| 9. Deployment | Blocked | GitHub remote exists but push is waiting on user Git Credential Manager sign-in. No host is selected; free hosting options have ephemeral storage or paid Docker requirements. Hosted inference sends document excerpts to a third party and needs explicit approval. Details in `docs/deployment.md`. |
| 10. Documentation | Complete | README setup, measured results and limitations; 20 interview Q&As and three evidence-backed resume bullets. No screenshot fabricated; no end-to-end deployment was available to capture. |

## Environment notes

- Workspace started empty and was not a Git repository.
- Python 3.11, Node.js/npm and Git are available.
- Docker is not installed/available here; Compose execution cannot be validated in this environment.
- No Git remote, hosted model credentials, or hosting account has been provided.

## Validation and release log

Validation commands, test outcomes, metric results, commits, and any deployment blockers
will be recorded here as each phase is completed. No benchmark or deployment result is
claimed until it has actually been run.

- Phase 1 commit: `17d57df` (`docs: define DocuMind architecture and build plan`).
- Phase 2 validation: `python -m pytest` — 7 passed; `ruff check backend/app backend/tests` — passed.
- Phase 3 validation: `python -m pytest` — 10 passed; `ruff check backend/app backend/tests` — passed. Tests use fake model/vector adapters; no live Ollama/Qdrant calls made.
- Phase 4 validation: `python -m pytest` — 14 passed; `ruff check backend/app backend/tests` — passed. Qdrant REST contract is covered with an HTTP mock; no external services were available.
- Phase 5 validation: `npm run build` — passed (Vite 8.4.4); backend regression `python -m pytest` — 14 passed; Ruff — passed. React 19.3.1, Vite 8.4.4, and plugin-react 6.3.1 resolved from npm registry metadata. No external font assets are loaded.
- Phase 6 validation: evaluation runner completed; `python -m pytest` — 16 passed; Ruff — passed. On this in-process deterministic-hash benchmark, vector-only vs hybrid hit@5 was 0.92 vs 0.92, MRR@5 was 0.7733 vs 0.9000, evidence-support proxy was 0.92 vs 0.92, and unanswerable false-accept rate was 0/5 for both. Median latency was 4.383 ms vs 13.123 ms; p95 was 16.596 ms vs 27.687 ms. These are local retrieval-only measurements, not live LLM or production results; details are in `eval/results.json`.
- Security validation: `python -m pytest` — 20 passed; Ruff — passed; `npm run build` — passed.
- Security audit follow-up: API tests now cover per-user document caps, question-size limits, rejection of foreign document IDs, no cross-user answer leakage, and JSON-serialized injection-shaped evidence. `python -m pytest -q` — 23 passed.
- Evaluation rerun: 30 questions (25 answerable, 5 unanswerable), 25 chunks. Dense-only vs hybrid hit@5 0.9200 vs 0.9200, MRR@5 0.7733 vs 0.9000, support proxy 0.9200 vs 0.9200, false accepts 0/5 vs 0/5, median 0.454 vs 0.891 ms, p95 0.595 vs 1.098 ms. Results are offline retrieval-only measurements in `eval/results.json`.
- Final local validation rerun: `python -m pytest -q` — 27 passed from the repository root; Ruff — all checks passed; `npm run build` — frontend production build passed.
- Runtime RAG follow-up: dense fallback handles queries without lexical overlap when cosine similarity is at least 0.3; weaker matches still abstain. Ollama Qwen3 generation disables thinking output and caps answers at 192 tokens. Live summary request returned a generated answer with two citations.
- Documentation: `README.md` and `docs/interview-prep.md` added. No screenshot is included because a running end-to-end deployment was not available.
- CI follow-up: added backend and frontend container image builds to GitHub Actions. Workflow results and Docker image builds remain unverified because there is no Git remote and Docker is unavailable locally.
