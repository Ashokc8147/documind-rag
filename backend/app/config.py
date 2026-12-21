"""Typed application configuration."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = "development"
    api_keys: str = ""
    auth_secret: str = ""
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "documind_chunks"
    database_path: str = "./data/documind.sqlite3"
    ollama_base_url: str = "http://localhost:11434"
    chat_model: str = "qwen3:4b"
    embedding_model: str = "nomic-embed-text"
    embedding_dimension: int = 768
    reranker_enabled: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    max_upload_bytes: int = 10 * 1024 * 1024
    max_documents_per_user: int = 100
    max_question_chars: int = 2000
    rate_limit_per_minute: int = 30
    allowed_origins: str = "http://localhost:5173"

    def api_key_entries(self) -> dict[str, str]:
        entries: dict[str, str] = {}
        for item in self.api_keys.split(","):
            if not item.strip():
                continue
            token, separator, owner_id = item.strip().partition(":")
            if not separator or not token or not owner_id:
                raise ValueError("API_KEYS entries must use token:user_id format.")
            entries[token] = owner_id
        return entries

    def cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]
