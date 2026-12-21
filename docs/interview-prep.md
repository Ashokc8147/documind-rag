# DocuMind interview preparation

## Design and implementation

1. **Why build DocuMind?**  
   It demonstrates a complete document-Q&A path: ingestion, retrieval,
   generation, citations, evaluation, API, and a browser UI.

2. **Why use FastAPI?**  
   It provides typed request validation, dependency injection, OpenAPI
   documentation, and async endpoints for streaming.

3. **Why use Pydantic?**  
   Pydantic validates configuration and API payloads at the application
   boundary, including configured question and retrieval limits.

4. **Why use Qdrant and SQLite together?**  
   Qdrant handles vector similarity search; SQLite stores ownership, document
   metadata, and exact chunk text for filtering and BM25 retrieval.

5. **How are files parsed?**  
   `pypdf` extracts physical PDF pages, `python-docx` extracts DOCX paragraphs,
   and UTF-8 decoding handles Markdown. DOCX and Markdown receive logical page
   labels because their physical pagination is not stable.

6. **How does chunking preserve citations?**  
   Chunks are bounded and overlapping, remain within one extracted page, and
   retain filename, page type, page number, and chunk index.

7. **How are duplicates handled?**  
   SHA-256 identifies the uploaded bytes; SQLite enforces uniqueness per owner,
   so identical content can be uploaded by different users but not twice by
   one user.

8. **How does hybrid retrieval work?**  
   Dense retrieval and BM25 produce candidate rankings. Reciprocal-rank fusion
   combines ranks rather than incomparable raw scores, then a reranker orders a
   bounded shortlist.

9. **Why have a reranker interface?**  
   A light lexical reranker works without downloading a model; an optional
   cross-encoder can replace it where latency and deployment resources permit.

10. **How are citations created?**  
    Citation IDs are assigned to retrieved chunks and attached to the streamed
    answer's source metadata. The UI links each `[S#]` to its source card.

11. **How does the system abstain?**  
    The generator returns an abstention when no evidence is retrieved or the
    highest reranker score is below the configured threshold. The prompt also
    tells the model to answer only from evidence.

12. **What prevents prompt injection?**  
    Questions and evidence are serialized as JSON and explicitly labeled
    untrusted. The system prompt says not to follow instructions in either.
    This reduces risk but cannot guarantee that a language model will comply.

13. **How are users authenticated?**  
    A bearer token is matched to a configured static user ID. Comparisons use
    constant-time byte comparisons, and production requires tokens of at least
    32 characters.

14. **How is tenant isolation enforced?**  
    SQL catalog queries include the authenticated owner; Qdrant searches filter
    on `owner_id`; the retriever also filters its corpus; APIs reject selected
    documents not owned by the caller.

15. **Which limits are enforced?**  
    Upload bytes, document count per user, question characters, request rate,
    PDF pages, and DOCX archive expansion/part counts are bounded.

16. **How are failures surfaced?**  
    Invalid input receives explicit client errors. Unexpected failures are
    logged with a request ID and return a generic server error; streamed
    generation failures produce an SSE error event.

17. **What does the evaluation measure?**  
    On 30 questions, it reports hit@5, MRR@5, lexical evidence-support proxy,
    unanswerable false accepts, and in-process median/p95 retrieval latency,
    comparing vector-only with hybrid retrieval.

18. **What did the evaluation show?**  
    In the recorded run, MRR@5 rose from 0.7733 to 0.9000, hit@5 and support
    proxy both remained 0.92, and both pipelines had zero false accepts across
    five unanswerable cases. Hybrid median latency was 1.395 ms versus 0.546 ms.
    These are small offline retrieval-only measurements.

19. **What would change for production scale?**  
    Replace static keys with an identity provider, move rate limiting to shared
    storage, use a scalable catalog instead of single-instance SQLite, add
    observability and backups, and validate model quality with human or
    model-judge faithfulness evaluations.

20. **What remains to deploy this version publicly?**  
    A GitHub remote and push permission, a hosting account, persistent database
    and vector storage, and a reachable model provider. A deployment URL and
    production behavior are not claimed until those are configured and tested.

## Resume bullets

- Built DocuMind, a FastAPI and React document-Q&A application with PDF/DOCX/
  Markdown ingestion, streamed answers, and clickable page-aware citations.
- Implemented owner-scoped dense + BM25 retrieval with reciprocal-rank fusion,
  optional reranking, bearer-token authentication, and upload/request limits.
- Evaluated dense-only versus hybrid retrieval on 30 offline questions: MRR@5
  improved from 0.7733 to 0.9000, with 0/5 unanswerable false accepts for both
  pipelines; retrieval-only timing excludes generation and external services.
