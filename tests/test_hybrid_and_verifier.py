"""Unit tests for Hybrid BM25+Dense Retriever, Verbatim Verifier, Hybrid Extractor & Risk Scorer."""

from src.evaluation.risk_scorer import DeterministicRiskScorer
from src.extraction.hybrid_extractor import HierarchicalHybridExtractor
from src.extraction.hybrid_retriever import HybridSectionRetriever
from src.extraction.schema import ExtractionResult, ExtractionStatus
from src.extraction.verifier import VerbatimCitationVerifier
from src.ingestion.parser import HierarchicalContractParser


SAMPLE_CONTRACT = (
    "SERVICE AGREEMENT\n"
    "This Agreement is dated as of October 10, 2025, by and between Acme Pvt Ltd and Beta Tech LLC.\n\n"
    "Section 1. Services\n"
    "Vendor shall provide cloud compliance software services.\n\n"
    "Section 2. Governing Law\n"
    "This Agreement shall be governed by the laws of the State of Delaware.\n\n"
    "Section 3. Cap on Liability\n"
    "In no event shall Vendor's aggregate liability exceed USD 500,000.\n\n"
    "Section 4. Anti-Assignment\n"
    "Neither party may assign this agreement without prior written consent.\n"
)


def test_hybrid_section_retriever_rrf():
    parser = HierarchicalContractParser()
    sections = parser.parse_text(SAMPLE_CONTRACT)
    retriever = HybridSectionRetriever(sections)

    results = retriever.retrieve(
        query="Cap on Liability: maximum aggregate monetary limit on damages",
        top_k=2,
        extra_keywords=["aggregate liability", "exceed", "cap"],
    )
    assert len(results) == 2
    top_sec = results[0].section
    assert "Cap on Liability" in (top_sec.heading or "") or "500,000" in top_sec.content
    assert results[0].rrf_score > 0


def test_verbatim_citation_verifier_anti_hallucination():
    verifier = VerbatimCitationVerifier(fuzzy_threshold=85.0)

    # Genuine verbatim quote passes verification with exact char offsets
    real_res = ExtractionResult(
        category="Anti-Assignment",
        extracted_value="Yes",
        clause_text="Neither party may assign this agreement without prior written consent.",
        evidence=["Neither party may assign this agreement without prior written consent."],
        confidence=0.90,
        status=ExtractionStatus.FOUND,
    )
    verified = verifier.verify(real_res, SAMPLE_CONTRACT)
    assert verified.is_verified is True
    assert verified.verification_score == 100.0
    assert verified.status == ExtractionStatus.FOUND
    assert verified.char_offsets is not None
    start, end = verified.char_offsets
    assert SAMPLE_CONTRACT[start:end] == "Neither party may assign this agreement without prior written consent."

    # Hallucinated quote is caught and downgraded to UNCERTAIN
    fake_res = ExtractionResult(
        category="Insurance",
        extracted_value="Yes",
        clause_text="Vendor must carry $10M umbrella cyber insurance under Section 99.",
        evidence=["Vendor must carry $10M umbrella cyber insurance under Section 99."],
        confidence=0.92,
        status=ExtractionStatus.FOUND,
    )
    caught = verifier.verify(fake_res, SAMPLE_CONTRACT)
    assert caught.is_verified is False
    assert caught.status == ExtractionStatus.UNCERTAIN
    assert caught.confidence <= 0.45
    assert "verification_warning" in caught.metadata


def test_hierarchical_hybrid_extractor_end_to_end():
    extractor = HierarchicalHybridExtractor()
    res = extractor.extract(
        contract_text=SAMPLE_CONTRACT,
        category_name="Governing Law",
        category_description="Which state or country's law governs interpretation?",
        source_document_identifier="SAMPLE_01",
    )
    assert res.status == ExtractionStatus.FOUND
    assert res.extracted_value == "Delaware"
    assert res.is_verified is True
    assert res.metadata.get("retrieval_strategy") == "hierarchical_hybrid_rrf"


def test_deterministic_risk_scorer():
    scorer = DeterministicRiskScorer()
    findings = [
        ExtractionResult(
            category="Cap on Liability",
            extracted_value="USD 500,000",
            confidence=0.9,
            status=ExtractionStatus.FOUND,
            is_verified=True,
        ),
        ExtractionResult(
            category="Uncapped Liability",
            extracted_value="Yes",
            confidence=0.95,
            status=ExtractionStatus.FOUND,
            is_verified=True,
        ),
        ExtractionResult.not_found("Indemnification Scope", "DOC_1"),
    ]
    score = scorer.score("DOC_1", findings)
    assert 0.0 <= score.overall_score <= 100.0
    assert score.critical_flags >= 2
    assert score.risk_tier == "CRITICAL"
    assert len(score.breakdown) >= 2
