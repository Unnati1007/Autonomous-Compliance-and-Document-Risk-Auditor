"""Stage 3 & 5: Hybrid BM25 + Dense Vector Retriever with Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import re
from typing import Dict, List, Optional
import numpy as np
from pydantic import BaseModel
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import get_settings
from src.ingestion.parser import ParsedSection


def _tokenize_legal(text: str) -> List[str]:
    """Tokenizes legal text preserving hyphenated terms and numbers."""
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


class RetrievedChunk(BaseModel):
    """Ranked section retrieved by HybridSectionRetriever."""

    section: ParsedSection
    rrf_score: float
    bm25_rank: Optional[int] = None
    dense_rank: Optional[int] = None
    bm25_score: float = 0.0
    dense_score: float = 0.0


class HybridSectionRetriever:
    """Combines BM25 lexical search with dense/semantic similarity using Reciprocal Rank Fusion.

    - BM25 ensures exact legal terms of art ('liquidated damages', 'subrogation', 'dpdp') are captured.
    - Dense cosine similarity captures conceptual phrasing ('terminate without cause' <-> 'convenience').
    - RRF merges rankings robustly without sensitive score scaling.
    """

    def __init__(
        self,
        sections: List[ParsedSection],
        rrf_k: Optional[int] = None,
        bm25_weight: Optional[float] = None,
        dense_weight: Optional[float] = None,
    ):
        settings = get_settings()
        self.sections = sections
        self.rrf_k = rrf_k if rrf_k is not None else settings.RRF_K_CONSTANT
        self.bm25_weight = bm25_weight if bm25_weight is not None else settings.BM25_WEIGHT
        self.dense_weight = dense_weight if dense_weight is not None else settings.DENSE_WEIGHT

        self._corpus_texts = [sec.formatted_context() for sec in sections]
        self._tokenized_corpus = [_tokenize_legal(t) for t in self._corpus_texts]

        if self._tokenized_corpus and any(self._tokenized_corpus):
            self._bm25 = BM25Okapi(self._tokenized_corpus)
            self._vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=4096,
                stop_words="english",
            )
            try:
                self._dense_matrix = self._vectorizer.fit_transform(self._corpus_texts)
            except ValueError:
                self._dense_matrix = None
        else:
            self._bm25 = None
            self._vectorizer = None
            self._dense_matrix = None

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        extra_keywords: Optional[List[str]] = None,
    ) -> List[RetrievedChunk]:
        """Retrieves the top-K most relevant contract sections using Hybrid RRF."""
        if not self.sections or self._bm25 is None:
            return []

        settings = get_settings()
        k = top_k or settings.RETRIEVAL_TOP_K

        expanded_query = query
        if extra_keywords:
            expanded_query = f"{query} {' '.join(extra_keywords)}"

        # 1. BM25 Lexical Ranking
        query_tokens = _tokenize_legal(expanded_query)
        bm25_scores = (
            self._bm25.get_scores(query_tokens)
            if query_tokens
            else np.zeros(len(self.sections))
        )
        bm25_order = np.argsort(-bm25_scores)
        bm25_ranks: Dict[int, int] = {int(idx): rank + 1 for rank, idx in enumerate(bm25_order)}

        # 2. Dense Similarity Ranking
        if self._dense_matrix is not None and self._vectorizer is not None:
            q_vec = self._vectorizer.transform([expanded_query])
            dense_scores = cosine_similarity(q_vec, self._dense_matrix).flatten()
        else:
            dense_scores = np.zeros(len(self.sections))

        dense_order = np.argsort(-dense_scores)
        dense_ranks: Dict[int, int] = {int(idx): rank + 1 for rank, idx in enumerate(dense_order)}

        # 3. Reciprocal Rank Fusion
        fused: List[RetrievedChunk] = []
        for idx, sec in enumerate(self.sections):
            r_bm25 = bm25_ranks[idx]
            r_dense = dense_ranks[idx]
            score = (
                self.bm25_weight * (1.0 / (self.rrf_k + r_bm25))
                + self.dense_weight * (1.0 / (self.rrf_k + r_dense))
            )
            fused.append(
                RetrievedChunk(
                    section=sec,
                    rrf_score=round(float(score), 6),
                    bm25_rank=r_bm25,
                    dense_rank=r_dense,
                    bm25_score=round(float(bm25_scores[idx]), 4),
                    dense_score=round(float(dense_scores[idx]), 4),
                )
            )

        fused.sort(key=lambda item: item.rrf_score, reverse=True)
        return fused[:k]
