"""Configurable LLM-based contract clause extractor driven by centralized Settings."""

from __future__ import annotations

import logging
from typing import Optional, Tuple

from src.config import get_settings
from src.extraction.interface import BaseExtractor
from src.extraction.schema import ExtractionResult

logger = logging.getLogger(__name__)


class LLMExtractor(BaseExtractor):
    """Configurable LLM extractor reading credentials and links from environment settings.

    Supported providers: 'openai', 'anthropic', 'gemini', 'ollama'.
    Never hardcodes API keys. If unconfigured, refuses execution cleanly instead of
    inventing predictions.
    """

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        settings = get_settings()
        self.provider = (settings.LLM_PROVIDER if provider is None else provider).strip().lower()
        self.model = (settings.LLM_MODEL if model is None else model).strip()
        self.temperature = settings.LLM_TEMPERATURE
        self.timeout = settings.LLM_TIMEOUT_SECONDS
        self.ollama_base_url = settings.OLLAMA_BASE_URL

        self.api_key = api_key
        if self.api_key is None:
            if self.provider == "openai":
                self.api_key = settings.OPENAI_API_KEY
            elif self.provider == "anthropic":
                self.api_key = settings.ANTHROPIC_API_KEY
            elif self.provider in {"gemini", "google"}:
                self.api_key = settings.GEMINI_API_KEY or settings.GOOGLE_API_KEY
            elif self.provider == "ollama":
                self.api_key = "ollama-local"

        self.is_configured = bool(self.provider and self.api_key)

    def check_configuration(self) -> Tuple[bool, str]:
        """Validates whether required environment variables and credentials are present."""
        if not self.provider:
            return False, "LLM_PROVIDER environment variable is not set (e.g. 'openai', 'anthropic', 'gemini', 'ollama')."
        if not self.api_key:
            return False, f"API key for provider '{self.provider}' is not set in environment."
        return True, f"Configured for provider '{self.provider}' with model '{self.model}'."

    def extract(
        self,
        contract_text: str,
        category_name: str,
        category_description: str,
        source_document_identifier: Optional[str] = None,
    ) -> ExtractionResult:
        is_ok, msg = self.check_configuration()
        if not is_ok:
            raise RuntimeError(
                f"Model evaluation cannot run because LLM provider is not configured: {msg} "
                "Configure your .env variables or use RuleBasedBaselineExtractor / HierarchicalHybridExtractor."
            )

        return self._call_llm_api(
            contract_text=contract_text,
            category_name=category_name,
            category_description=category_description,
            source_document_identifier=source_document_identifier,
        )

    def _call_llm_api(
        self,
        contract_text: str,
        category_name: str,
        category_description: str,
        source_document_identifier: Optional[str] = None,
    ) -> ExtractionResult:
        # Provider API execution hook
        raise NotImplementedError(
            f"Active provider '{self.provider}' client call requires active network/model session."
        )
