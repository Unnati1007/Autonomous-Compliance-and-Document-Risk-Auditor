"""Hierarchical Hybrid RAG + Self-Verifying Extraction Engine."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Union
import yaml

from src.config import get_settings
from src.extraction.baseline import RuleBasedBaselineExtractor
from src.extraction.hybrid_retriever import HybridSectionRetriever
from src.extraction.interface import BaseExtractor
from src.extraction.schema import ExtractionResult
from src.extraction.verifier import VerbatimCitationVerifier
from src.ingestion.parser import HierarchicalContractParser


def _load_rule_keywords(config_path: Union[str, Path]) -> Dict[str, List[str]]:
    path = Path(config_path)
    if not path.is_file():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    keywords_map: Dict[str, List[str]] = {}
    for rule in data.get("rules", []):
        name = rule.get("name")
        kws = rule.get("keywords", [])
        if name:
            keywords_map[name.lower()] = kws
        if rule.get("cuad_mapping"):
            keywords_map[rule["cuad_mapping"].lower()] = kws
    return keywords_map


class HierarchicalHybridExtractor(BaseExtractor):
    """Enterprise extraction pipeline combining:
    1. Hierarchical Structural Parsing (Articles -> Sections)
    2. Hybrid BM25 + Dense Retrieval with Reciprocal Rank Fusion
    3. Inner Extractor (RuleBasedBaseline or configured LLMExtractor) on top-K sections
    4. Programmatic Verbatim Citation Verification (Anti-Hallucination Gate)
    """

    def __init__(
        self,
        inner_extractor: Optional[BaseExtractor] = None,
        rules_config_path: Optional[Union[str, Path]] = None,
        top_k: Optional[int] = None,
    ):
        settings = get_settings()
        self.inner_extractor = inner_extractor or RuleBasedBaselineExtractor()
        self.parser = HierarchicalContractParser()
        self.verifier = VerbatimCitationVerifier()
        self.top_k = top_k or settings.RETRIEVAL_TOP_K
        cfg_path = rules_config_path or settings.RULES_CONFIG_PATH
        self.rule_keywords = _load_rule_keywords(cfg_path)

    def extract(
        self,
        contract_text: str,
        category_name: str,
        category_description: str,
        source_document_identifier: Optional[str] = None,
    ) -> ExtractionResult:
        if not contract_text or not contract_text.strip():
            return ExtractionResult.not_found(category_name, source_document_identifier)

        # 1. Structural Parsing into Sections
        sections = self.parser.parse_text(contract_text)
        if not sections:
            return ExtractionResult.not_found(category_name, source_document_identifier)

        # 2. Hybrid Retrieval (BM25 + Dense Cosine + RRF)
        retriever = HybridSectionRetriever(sections)
        extra_kws = self.rule_keywords.get(category_name.strip().lower(), [])
        query = f"{category_name}: {category_description}"
        retrieved = retriever.retrieve(query, top_k=self.top_k, extra_keywords=extra_kws)

        if not retrieved:
            return ExtractionResult.not_found(category_name, source_document_identifier)

        # Build retrieved context preserving preamble + top-K ranked sections
        context_blocks: List[str] = []
        seen_indices = set()
        # Always include first section (Preamble) for Parties / Dates context
        if sections[0].section_index not in seen_indices:
            context_blocks.append(sections[0].formatted_context())
            seen_indices.add(sections[0].section_index)

        for chunk in retrieved:
            if chunk.section.section_index not in seen_indices:
                context_blocks.append(chunk.section.formatted_context())
                seen_indices.add(chunk.section.section_index)

        focused_context = "\n\n---\n\n".join(context_blocks)

        # 3. Run inner extractor on focused retrieved context
        raw_result = self.inner_extractor.extract(
            contract_text=focused_context,
            category_name=category_name,
            category_description=category_description,
            source_document_identifier=source_document_identifier,
        )

        # Attach page metadata from highest ranked section
        if raw_result.is_found() and retrieved:
            raw_result.page_number = retrieved[0].section.page_start
            raw_result.metadata = {
                **raw_result.metadata,
                "retrieval_strategy": "hierarchical_hybrid_rrf",
                "sections_indexed": len(sections),
                "sections_retrieved": len(retrieved),
            }

        # 4. Stage 7: Programmatic Verbatim Verification against full contract text
        verified_result = self.verifier.verify(raw_result, source_text=contract_text)
        return verified_result
