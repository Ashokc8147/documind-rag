"""Typed application configuration."""

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = "development"
    api_keys: str = ""
    model_provider: Literal["ollama", "gemini"] = "ollama"
    gemini_api_key: str = ""
    gemini_chat_model: str = "gemini-2.5-flash"
    gemini_embedding_model: str = "gemini-embedding-001"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "documind_chunks"
    database_path: str = "./data/documind.sqlite3"
    ollama_base_url: str = "http://localhost:11434"
    chat_model: str = "qwen3:4b"
    embedding_model: str = "nomic-embed-text"
    embedding_dimension: int = Field(default=768, gt=0)
    reranker_enabled: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    max_upload_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    max_documents_per_user: int = Field(default=100, gt=0)
    max_question_chars: int = Field(default=2000, gt=0, le=2000)
    rate_limit_per_minute: int = Field(default=30, gt=0)
    guest_sessions_enabled: bool = False
    session_signing_key: str = ""
    guest_session_rate_limit_per_minute: int = Field(default=5, gt=0)
    guest_session_lifetime_seconds: int = Field(default=30 * 24 * 60 * 60, gt=0)
    reset_vectors_on_empty_catalog: bool = False
    allowed_origins: str = "http://localhost:5173"

    def api_key_entries(self) -> dict[str, str]:
        entries: dict[str, str] = {}
        for item in self.api_keys.split(","):
            if not item.strip():
                continue
            token, separator, owner_id = item.strip().partition(":")
            if (
                not separator
                or not token
                or not owner_id
                or not token.isascii()
                or any(char.isspace() for char in token)
                or ":" in owner_id
                or any(ord(char) < 32 for char in owner_id)
            ):
                raise ValueError("API_KEYS entries must use token:user_id format.")
            if token in entries:
                raise ValueError("API_KEYS contains a duplicate token.")
            entries[token] = owner_id
        return entries

    def cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]
