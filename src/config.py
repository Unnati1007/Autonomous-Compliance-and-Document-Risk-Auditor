"""Centralized environment-backed configuration for the Compliance & Risk Auditor."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True,
    )

    # Application
    APP_ENV: str = "development"
    LOG_LEVEL: str = "INFO"
    MAX_UPLOAD_SIZE_MB: int = 50

    # Paths
    RAW_DATA_DIR: Path = Path("data/raw")
    PROCESSED_DATA_DIR: Path = Path("data/processed")
    REPORTS_DIR: Path = Path("reports/evaluation")
    LOCAL_UPLOAD_STORAGE_DIR: Path = Path("data/uploads")
    RULES_CONFIG_PATH: Path = Path("configs/contract_rules.yaml")
    CUAD_CATEGORIES_CONFIG_PATH: Path = Path("configs/cuad_categories.yaml")

    # Dataset URLs (Configurable via environment variables)
    CUAD_ZENODO_URL: str = "https://zenodo.org/api/records/4595826/files/CUAD_v1.zip/content"
    CUAD_GITHUB_DATA_URL: str = "https://raw.githubusercontent.com/The-Atticus-Project/cuad/main/data.zip"
    CUAD_ZENODO_RECORD_URL: str = "https://doi.org/10.5281/zenodo.4595826"
    CONTRACT_NLI_DATASET_URL: str = "https://stanfordnlp.github.io/contract-nli/resources/contract-nli.zip"
    CONTRACT_NLI_HF_REPO: str = "kiddothe2b/contract-nli"
    ICAT_HF_DATASET_URL: str = "https://huggingface.co/datasets/schematise/ICAT-version1"

    # Database
    DATABASE_URL: str = "sqlite:///data/processed/auditor_dev.db"
    DB_ECHO: bool = False

    # LLM Provider
    LLM_PROVIDER: str = ""
    LLM_MODEL: str = "gpt-4o-mini"
    LLM_TEMPERATURE: float = 0.0
    LLM_TIMEOUT_SECONDS: int = 60
    OPENAI_API_KEY: Optional[str] = Field(default=None)
    ANTHROPIC_API_KEY: Optional[str] = Field(default=None)
    GEMINI_API_KEY: Optional[str] = Field(default=None)
    GOOGLE_API_KEY: Optional[str] = Field(default=None)
    OLLAMA_BASE_URL: str = "http://localhost:11434"

    # Embeddings
    EMBEDDING_PROVIDER: str = "tfidf_local"
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    EMBEDDING_DIMENSIONS: int = 384

    # Ingestion & Retrieval
    CHUNK_MAX_CHARS: int = 1200
    CHUNK_OVERLAP_CHARS: int = 150
    RETRIEVAL_TOP_K: int = 5
    RRF_K_CONSTANT: int = 60
    BM25_WEIGHT: float = 0.5
    DENSE_WEIGHT: float = 0.5

    # Verification & Evaluation
    VERIFIER_FUZZY_THRESHOLD: float = 85.0
    EVAL_IOU_THRESHOLD: float = 0.5
    SPLIT_RANDOM_SEED: int = 42


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Returns a cached Settings instance loaded from `.env` and environment."""
    return Settings()
