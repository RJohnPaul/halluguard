import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    app_name: str = os.getenv("APP_NAME", "hallucination-api")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    database_url: str = os.getenv(
        "DATABASE_URL",
        # Docker Compose exposes Postgres on localhost:5433 (see docker-compose.yml)
        "postgresql+psycopg://app:app@localhost:5433/hallu",
    )
    celery_broker_url: str = os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/0")
    celery_result_backend: str = os.getenv("CELERY_RESULT_BACKEND", "redis://localhost:6379/1")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_gen_model: str = os.getenv("OLLAMA_GEN_MODEL", "mistral:7b")
    ollama_embed_model: str = os.getenv("OLLAMA_EMBED_MODEL", "mxbai-embed-large")
    ollama_nli_model: str = os.getenv("OLLAMA_NLI_MODEL", "phi3:medium")
    risk_threshold_deliver: float = float(os.getenv("RISK_THRESHOLD_DELIVER", "0.3"))
    risk_threshold_rewrite: float = float(os.getenv("RISK_THRESHOLD_REWRITE", "0.6"))
    risk_threshold_disclaimer: float = float(os.getenv("RISK_THRESHOLD_DISCLAIMER", "0.8"))
    retrieval_min_score: float = float(os.getenv("RETRIEVAL_MIN_SCORE", "0.35"))
    cors_origins: str = os.getenv("CORS_ORIGINS", "*")


CONFIG = Config()
