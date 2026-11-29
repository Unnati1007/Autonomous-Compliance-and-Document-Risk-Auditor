"""Unit tests for Stage 0 safety checks, text extraction, and Stage 2 hierarchical parser."""

from pathlib import Path
import pytest

from src.ingestion.extractor import DocumentTextExtractor, PageContent, validate_file_safety
from src.ingestion.parser import HierarchicalContractParser


def test_file_safety_validation(tmp_path: Path):
    # Valid plain text contract
    txt_file = tmp_path / "agreement.txt"
    txt_file.write_text("This Master Services Agreement is entered into on Jan 1, 2026.", encoding="utf-8")
    res = validate_file_safety(txt_file)
    assert res.is_valid is True
    assert res.detected_mime_type == "text/plain"
    assert len(res.file_hash_sha256) == 64

    # Spoofed PDF extension containing executable/random bytes
    fake_pdf = tmp_path / "spoofed.pdf"
    fake_pdf.write_bytes(b"MZ_FAKE_EXE_HEADER_NOT_A_PDF")
    bad_res = validate_file_safety(fake_pdf)
    assert bad_res.is_valid is False
    assert "Unsupported or spoofed file type" in bad_res.error_message

    # Empty file rejected
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("", encoding="utf-8")
    empty_res = validate_file_safety(empty_file)
    assert empty_res.is_valid is False


def test_document_text_extractor_txt(tmp_path: Path):
    txt_file = tmp_path / "contract.txt"
    txt_file.write_text("Section 1. Governing Law\nLaws of India apply.", encoding="utf-8")
    extractor = DocumentTextExtractor()
    val, pages = extractor.extract(txt_file)
    assert val.is_valid is True
    assert len(pages) == 1
    assert "Laws of India" in pages[0].text


def test_hierarchical_contract_parser():
    contract = (
        "MASTER SERVICES AGREEMENT\n"
        "Entered into by Alpha Pvt Ltd and Beta Corp.\n\n"
        "ARTICLE I: GENERAL TERMS\n"
        "1.1 Definitions\n"
        "Confidential Information means all non-public business data.\n\n"
        "ARTICLE II: LIABILITY AND RISK\n"
        "2.1 Cap on Liability\n"
        "In no event shall aggregate liability exceed INR 50,00,000.\n"
        "2.2 Uncapped Carve-Outs\n"
        "The cap shall not apply to breach of confidentiality or IP infringement.\n"
    )
    parser = HierarchicalContractParser(max_chars=500, overlap_chars=50)
    sections = parser.parse_text(contract)

    assert len(sections) >= 5
    cap_secs = [s for s in sections if s.heading and "Cap on Liability" in s.heading]
    assert len(cap_secs) == 1
    assert cap_secs[0].section_number == "Section 2.1"
    assert "Article II" in (cap_secs[0].parent_heading or "")
    assert "INR 50,00,000" in cap_secs[0].content
    assert "Article II" in cap_secs[0].formatted_context()


def test_parser_preserves_page_numbers():
    pages = [
        PageContent(page_number=1, text="1.1 Parties\nAlpha and Beta."),
        PageContent(page_number=2, text="2.1 Governing Law\nGoverned by Delaware law."),
    ]
    parser = HierarchicalContractParser()
    sections = parser.parse_pages(pages)
    assert sections[0].page_start == 1
    assert sections[1].page_start == 2
