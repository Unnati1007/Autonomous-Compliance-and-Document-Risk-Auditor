"""Stage 7: Programmatic verbatim citation verification engine (Anti-Hallucination Gate)."""

from __future__ import annotations

import re
from typing import Optional, Tuple
from rapidfuzz import fuzz

from src.config import get_settings
from src.extraction.schema import ExtractionResult, ExtractionStatus


def _collapse_ws(text: str) -> str:
    return " ".join(text.split())


class VerbatimCitationVerifier:
    """Verifies that AI-proposed evidence and clause text genuinely appear in the contract.

    Implements the principle: 'The AI proposes, code verifies, a human decides.'
    - Exact substring match (whitespace-normalized) -> 100.0 score, exact char offsets.
    - Fuzzy partial match via rapidfuzz -> verified if >= threshold.
    - If unverified, downgrades status from FOUND to UNCERTAIN and flags is_verified=False.
    """

    def __init__(self, fuzzy_threshold: Optional[float] = None):
        settings = get_settings()
        self.fuzzy_threshold = (
            fuzzy_threshold if fuzzy_threshold is not None else settings.VERIFIER_FUZZY_THRESHOLD
        )

    def verify(self, result: ExtractionResult, source_text: str) -> ExtractionResult:
        """Validates an ExtractionResult's quoted evidence against the contract source_text."""
        if not result.is_found():
            return result

        # Candidate citations to verify (prefer verbatim evidence list, fallback to clause_text)
        candidates = [ev for ev in result.evidence if ev and ev.strip()]
        if not candidates and result.clause_text:
            candidates = [result.clause_text]

        if not candidates:
            return self._downgrade_unverified(result, score=0.0, reason="No evidence text provided.")

        norm_source = _collapse_ws(source_text).lower()
        best_score = 0.0
        matched_offsets: Optional[Tuple[int, int]] = None

        for quote in candidates:
            quote_clean = quote.strip()
            if not quote_clean:
                continue

            # 1. Exact raw substring match (fastest, resolves exact offsets)
            if quote_clean in source_text:
                start = source_text.index(quote_clean)
                matched_offsets = (start, start + len(quote_clean))
                best_score = 100.0
                break

            # 2. Whitespace-collapsed case-insensitive match
            norm_quote = _collapse_ws(quote_clean).lower()
            if norm_quote and norm_quote in norm_source:
                best_score = max(best_score, 99.0)
                continue

            # 3. Fuzzy partial ratio for minor OCR / punctuation differences
            if norm_quote and norm_source:
                score = float(fuzz.partial_ratio(norm_quote, norm_source))
                best_score = max(best_score, score)

        updated = result.model_copy()
        updated.verification_score = round(best_score, 2)
        updated.char_offsets = matched_offsets

        if best_score >= self.fuzzy_threshold:
            updated.is_verified = True
            return updated

        return self._downgrade_unverified(
            updated,
            score=best_score,
            reason=f"Evidence could not be verified in source text (score={best_score:.1f} < {self.fuzzy_threshold}).",
        )

    def _downgrade_unverified(
        self, result: ExtractionResult, score: float, reason: str
    ) -> ExtractionResult:
        downgraded = result.model_copy()
        downgraded.is_verified = False
        downgraded.verification_score = round(score, 2)
        downgraded.status = ExtractionStatus.UNCERTAIN
        downgraded.confidence = min(downgraded.confidence, 0.45)
        downgraded.metadata = {**downgraded.metadata, "verification_warning": reason}
        return downgraded
