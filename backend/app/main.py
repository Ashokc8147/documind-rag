"""FastAPI application and document/ask endpoints."""

import asyncio
import hmac
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path, PurePath, PureWindowsPath
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles

from app.api_models import (
    AskRequest,
    CitationResponse,
    DocumentResponse,
    HealthResponse,
    SessionResponse,
)
from app.config import Settings
from app.generation import ABSTENTION, AnswerGenerator
from app.ingestion import chunk_pages, content_digest, extract_pages, read_upload
from app.providers import ChatModel, EmbeddingProvider, GeminiProvider, OllamaProvider
from app.retrieval import (
    ChunkRecord,
    CrossEncoderReranker,
    HybridRetriever,
    LexicalReranker,
    Reranker,
)
from app.security import UserRateLimiter, create_guest_token, verify_guest_token
from app.storage import (
    Catalog,
    DocumentRecord,
    DocumentVectorStore,
    QdrantVectorIndex,
    new_document_ids,
)

logger = logging.getLogger("documind")
bearer_scheme = HTTPBearer(auto_error=False)


@dataclass
class Runtime:
    catalog: Catalog
    vectors: DocumentVectorStore
    embeddings: EmbeddingProvider
    chat: ChatModel
    generator: AnswerGenerator


def build_runtime(settings: Settings) -> Runtime:
    catalog = Catalog(settings.database_path)
    catalog_was_missing = (
        settings.database_path != ":memory:" and not catalog.path.exists()
    )
    catalog.initialize()
    vectors = QdrantVectorIndex(
        settings.qdrant_url,
        settings.qdrant_collection,
        settings.embedding_dimension,
        settings.qdrant_api_key,
    )
    if settings.model_provider == "gemini":
        provider = GeminiProvider(
            settings.gemini_api_key,
            settings.gemini_chat_model,
            settings.gemini_embedding_model,
            settings.embedding_dimension,
        )
    else:
        provider = OllamaProvider(
            settings.ollama_base_url,
            settings.chat_model,
            settings.embedding_model,
        )
    if settings.reset_vectors_on_empty_catalog and catalog_was_missing:
        vectors.reset_collection()
    reranker: Reranker
    if settings.reranker_enabled:
        reranker = CrossEncoderReranker(settings.reranker_model)
    else:
        reranker = LexicalReranker()
    retriever = HybridRetriever(provider, vectors, reranker)
    return Runtime(catalog, vectors, provider, provider, AnswerGenerator(retriever, provider))


def _document_response(document: DocumentRecord) -> DocumentResponse:
    return DocumentResponse(
        id=document.id,
        filename=document.filename,
        created_at=document.created_at,
        chunk_count=document.chunk_count,
    )


def _safe_filename(filename: str | None) -> str:
    if not filename:
        raise HTTPException(status_code=400, detail="A filename is required.")
    normalized = filename.replace("\x00", "")
    safe = PureWindowsPath(normalized).name
    safe = PurePath(safe).name.strip()
    if not safe or len(safe) > 180 or safe in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    return safe


def create_app(settings: Settings | None = None, runtime: Runtime | None = None) -> FastAPI:
    config = settings or Settings()
    api_keys = config.api_key_entries()
    if config.app_env.strip().casefold() == "production":
        if (not api_keys and not config.guest_sessions_enabled) or any(
            len(token) < 32 for token in api_keys
        ):
            raise ValueError(
                "Production requires API keys with at least 32 characters "
                "or enabled signed guest sessions."
            )
    if config.model_provider == "gemini" and not config.gemini_api_key.strip():
        raise ValueError("GEMINI_API_KEY is required for the Gemini provider.")
    if config.guest_sessions_enabled and len(config.session_signing_key.encode("utf-8")) < 32:
        raise ValueError("Guest sessions require SESSION_SIGNING_KEY of at least 32 characters.")
    rate_limiter = UserRateLimiter(config.rate_limit_per_minute)
    session_limiter = UserRateLimiter(config.guest_session_rate_limit_per_minute)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.runtime = runtime or build_runtime(config)
        yield
        if runtime is None:
            app.state.runtime.vectors.close()

    app = FastAPI(title="DocuMind API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.cors_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @app.middleware("http")
    async def request_logging(request: Request, call_next):
        request_id = uuid.uuid4().hex
        request.state.request_id = request_id
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "request_complete request_id=%s method=%s path=%s status=%d duration_ms=%.2f",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - started) * 1000,
        )
        return response

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", "unavailable")
        logger.exception(
            "request_failed request_id=%s method=%s path=%s",
            request_id,
            request.method,
            request.url.path,
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error.", "request_id": request_id},
            headers={"X-Request-ID": request_id},
        )

    def current_user(
        credentials: Annotated[
            HTTPAuthorizationCredentials | None, Depends(bearer_scheme)
        ],
    ) -> str:
        if credentials is None or credentials.scheme.lower() != "bearer":
            raise HTTPException(
                status_code=401,
                detail="Bearer token required.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        for token, owner_id in api_keys.items():
            if hmac.compare_digest(
                credentials.credentials.encode("utf-8"), token.encode("ascii")
            ):
                rate_limiter.check(owner_id)
                return owner_id
        guest_owner = verify_guest_token(
            credentials.credentials,
            config.session_signing_key,
        )
        if guest_owner is not None:
            rate_limiter.check(guest_owner)
            return guest_owner
        raise HTTPException(
            status_code=401,
            detail="Invalid bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    def get_runtime(request: Request) -> Runtime:
        return request.app.state.runtime

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @app.get("/api/config")
    async def public_config() -> dict[str, bool]:
        return {
            "guest_sessions_enabled": config.guest_sessions_enabled,
            "cloud_model_warning": config.model_provider == "gemini",
        }

    if config.guest_sessions_enabled:

        @app.post("/api/session", response_model=SessionResponse)
        async def create_session(request: Request) -> SessionResponse:
            client_ip = request.client.host if request.client else "unknown"
            session_limiter.check(client_ip)
            token, owner_id = create_guest_token(
                config.session_signing_key,
                config.guest_session_lifetime_seconds,
            )
            logger.info("guest_session_created owner_id=%s", owner_id)
            return SessionResponse(token=token)

    static_dir = Path(__file__).resolve().parents[1] / "static"
    assets_dir = static_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    if (static_dir / "index.html").is_file():

        @app.get("/", include_in_schema=False)
        async def frontend_index() -> FileResponse:
            return FileResponse(static_dir / "index.html")

    @app.post("/api/documents", response_model=DocumentResponse, status_code=201)
    async def upload_document(
        user_id: Annotated[str, Depends(current_user)],
        app_runtime: Annotated[Runtime, Depends(get_runtime)],
        file: Annotated[UploadFile, File()],
    ) -> DocumentResponse:
        filename = _safe_filename(file.filename)
        content = await read_upload(file, config.max_upload_bytes)
        digest = content_digest(content)
        duplicate = await asyncio.to_thread(app_runtime.catalog.find_duplicate, user_id, digest)
        if duplicate:
            raise HTTPException(status_code=409, detail="This file has already been uploaded.")
        count = await asyncio.to_thread(app_runtime.catalog.count_documents, user_id)
        if count >= config.max_documents_per_user:
            raise HTTPException(status_code=429, detail="Document limit reached.")
        try:
            pages = extract_pages(filename, content)
            parsed_chunks = chunk_pages(pages)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        document_id, chunk_ids = new_document_ids(len(parsed_chunks))
        chunks = [
            ChunkRecord(
                point_id=point_id,
                owner_id=user_id,
                document_id=document_id,
                filename=filename,
                page_number=chunk.page_number,
                page_type=chunk.page_type,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
            )
            for point_id, chunk in zip(chunk_ids, parsed_chunks, strict=True)
        ]
        try:
            vectors: list[list[float]] = []
            for offset in range(0, len(chunks), 64):
                batch = chunks[offset : offset + 64]
                vectors.extend(
                    await app_runtime.embeddings.embed(
                        [chunk.text for chunk in batch],
                        task_type="RETRIEVAL_DOCUMENT",
                    )
                )
            if any(len(vector) != config.embedding_dimension for vector in vectors):
                raise RuntimeError("Embedding dimensions do not match Qdrant collection settings.")
            await asyncio.to_thread(app_runtime.vectors.upsert, chunks, vectors)
            document = await asyncio.to_thread(
                app_runtime.catalog.add_document,
                document_id,
                user_id,
                filename,
                digest,
                chunks,
            )
        except Exception as exc:
            logger.exception("Document ingestion failed for owner %s", user_id)
            try:
                await asyncio.to_thread(app_runtime.vectors.delete_document, user_id, document_id)
            except Exception:
                logger.exception("Failed to roll back Qdrant points for document %s", document_id)
            if isinstance(exc, HTTPException):
                raise
            raise HTTPException(status_code=503, detail="Document ingestion failed.") from exc
        return _document_response(document)

    @app.get("/api/documents", response_model=list[DocumentResponse])
    async def list_documents(
        user_id: Annotated[str, Depends(current_user)],
        app_runtime: Annotated[Runtime, Depends(get_runtime)],
    ) -> list[DocumentResponse]:
        documents = await asyncio.to_thread(app_runtime.catalog.list_documents, user_id)
        return [_document_response(document) for document in documents]

    @app.delete("/api/documents/{document_id}", status_code=204)
    async def delete_document(
        document_id: str,
        user_id: Annotated[str, Depends(current_user)],
        app_runtime: Annotated[Runtime, Depends(get_runtime)],
    ) -> None:
        document = await asyncio.to_thread(app_runtime.catalog.get_document, user_id, document_id)
        if document is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        await asyncio.to_thread(app_runtime.vectors.delete_document, user_id, document_id)
        deleted = await asyncio.to_thread(
            app_runtime.catalog.delete_document, user_id, document_id
        )
        if not deleted:
            raise HTTPException(status_code=503, detail="Document deletion did not complete.")

    @app.post("/api/ask")
    async def ask(
        payload: AskRequest,
        user_id: Annotated[str, Depends(current_user)],
        app_runtime: Annotated[Runtime, Depends(get_runtime)],
    ) -> StreamingResponse:
        if len(payload.question) > config.max_question_chars:
            raise HTTPException(status_code=413, detail="Question exceeds the character limit.")
        if payload.document_ids is not None:
            if len(payload.document_ids) > config.max_documents_per_user:
                raise HTTPException(status_code=422, detail="Too many document IDs.")
            selected = {
                document.id
                for document in await asyncio.to_thread(
                    app_runtime.catalog.list_documents, user_id
                )
            }
            if not set(payload.document_ids).issubset(selected):
                raise HTTPException(status_code=404, detail="One or more documents were not found.")
        corpus = await asyncio.to_thread(
            app_runtime.catalog.list_chunks, user_id, payload.document_ids
        )
        try:
            answer, stream = await app_runtime.generator.answer(
                payload.question, user_id, corpus, limit=payload.top_k
            )
        except Exception as exc:
            logger.exception("Retrieval failed for owner %s", user_id)
            raise HTTPException(status_code=503, detail="Question retrieval failed.") from exc

        async def events() -> AsyncIterator[str]:
            if answer.abstained or stream is None:
                yield _sse(
                    {
                        "type": "token",
                        "content": ABSTENTION,
                    }
                )
            else:
                try:
                    async for token in stream:
                        yield _sse({"type": "token", "content": token})
                except Exception:
                    logger.exception("Answer generation failed for owner %s", user_id)
                    yield _sse(
                        {
                            "type": "error",
                            "message": "Answer generation failed; please retry.",
                        }
                    )
                    return
            citations = [
                CitationResponse(
                    id=item.citation_id,
                    document_id=item.chunk.document_id,
                    filename=item.chunk.filename,
                    page_number=item.chunk.page_number,
                    page_type=item.chunk.page_type,
                    excerpt=item.chunk.text[:500],
                ).model_dump()
                for item in answer.chunks
            ]
            yield _sse({"type": "sources", "citations": citations})
            yield _sse({"type": "done"})

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


def _sse(payload: dict[str, object]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


app = create_app()
