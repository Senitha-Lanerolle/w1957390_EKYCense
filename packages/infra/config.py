"""Centralized application configuration via pydantic-settings."""
from __future__ import annotations

import os
from pydantic import field_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """EKYCense application settings.

    Values are loaded from environment variables and ``.env`` file.
    """

    APP_NAME: str = "EKYCense"
    ENV: str = "dev"
    DEMO_MODE: bool = False

    # Data
    SANCTIONS_NAMES_PARQUET: str = "data/interim/sanctions_names_synth.parquet"

    # Backend Switch
    VERIFY_BACKEND: str = "pandas_legacy"  # "pandas_legacy" or "qdrant_engine"

    # Qdrant (single source of truth for remote connection; used by EkycenseBaselineEngine)
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_API_KEY: str = ""
    QDRANT_COLLECTION: str = "ekycense_v3_train_v2"
    RETRIEVAL_K: int = 1024

    # Cross-Encoder (CE)
    CE_ENABLED: bool = True
    CE_MODEL_PATH: str = "models/stage1/cross_encoder/ce_v1_minilm_20260327_233730/best_model"
    CE_BATCH_SIZE: int = 32
    CE_DEVICE: str = "auto"
    CE_RERANK_K: int = 50

    # Observability
    EVIDENCE_MODE: bool = False

    # Runtime Hardening
    QDRANT_TIMEOUT_MS: int = 30000
    CE_TIMEOUT_MS: int = 30000
    QDRANT_SEARCH_EF: int = 128
    CACHE_ENABLED: bool = True

    # Models
    LEXICAL_MODEL_PATH: str = "models/lexical_baseline.joblib"
    EMBEDDER_MODEL_PATH: str = "models/xlmr_name_embedder"
    HYBRID_MODEL_PATH: str = "models/hybrid_model.joblib"

    # Fuzzy thresholds
    MATCH_THRESHOLD: float = 0.80
    PARTIAL_THRESHOLD: float = 0.45

    # Recovery / Tuning Manifest
    THRESHOLD_MANIFEST_PATH: str = ""

    # Database
    DATABASE_URL: str = ""

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

    @field_validator("LEXICAL_MODEL_PATH", "HYBRID_MODEL_PATH", mode="after")
    @classmethod
    def validate_model_paths(cls, v: str) -> str:
        """Ensure model files exist if they are set."""
        if v and not os.path.exists(v):
            # We log a warning instead of raising to allow partial startup
            # Actual usage will fail with a more specific error
            import logging
            logging.getLogger("config").warning(f"Configured model path does not exist: {v}")
        return v


settings = Settings()
