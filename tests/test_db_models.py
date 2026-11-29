"""Unit tests for SQLAlchemy + pgvector ORM models and repository operations."""

from pathlib import Path
from sqlalchemy import select

from src.db.connection import get_db_session, get_engine, init_db
from src.db.models import AuditLog, ComplianceRule, Document, DocumentSection, ExtractionFinding
from src.db.repository import append_audit_log, register_document, sync_rules_from_yaml


def test_db_initialization_and_crud(tmp_path: Path):
    db_path = tmp_path / "test_auditor.db"
    engine = get_engine(database_url=f"sqlite:///{db_path}")
    init_db(engine)

    with get_db_session(engine) as session:
        # 1. Sync rules from expanded YAML
        count = sync_rules_from_yaml(session, Path("configs/contract_rules.yaml"))
        assert count == 32

        rules_in_db = session.scalars(select(ComplianceRule)).all()
        assert len(rules_in_db) == 32

        # 2. Register document & test SHA-256 idempotent deduplication
        doc1 = register_document(
            session=session,
            file_hash_sha256="abc123sha256",
            filename="vendor_msa.pdf",
            file_size_bytes=10240,
            mime_type="application/pdf",
            storage_path="data/uploads/vendor_msa.pdf",
            jurisdiction="India",
        )
        doc1_dup = register_document(
            session=session,
            file_hash_sha256="abc123sha256",
            filename="vendor_msa_copy.pdf",
            file_size_bytes=10240,
            mime_type="application/pdf",
            storage_path="data/uploads/vendor_msa_copy.pdf",
        )
        assert doc1.id == doc1_dup.id

        # 3. Store section with embedding vector
        sample_vec = [0.1] * 384
        sec = DocumentSection(
            document_id=doc1.id,
            section_index=0,
            section_number="Section 8.1",
            heading="Limitation of Liability",
            page_start=4,
            page_end=4,
            char_start=100,
            char_end=350,
            content="Total aggregate liability shall not exceed USD 100,000.",
            token_count=9,
            embedding=sample_vec,
        )
        session.add(sec)
        session.flush()

        # 4. Store verified finding & audit log
        finding = ExtractionFinding(
            document_id=doc1.id,
            rule_code="ATTR-FIN-01",
            category="Cap on Liability",
            status="FOUND",
            extracted_value="USD 100,000",
            clause_text=sec.content,
            quoted_evidence_json=["Total aggregate liability shall not exceed USD 100,000."],
            section_id=sec.id,
            page_number=4,
            confidence=0.95,
            is_verified=True,
        )
        session.add(finding)
        append_audit_log(session, "extraction_verified", {"rule": "ATTR-FIN-01"}, document_id=doc1.id)

    # Read back in fresh session to verify persistence & vector round-trip
    with get_db_session(engine) as session:
        loaded_doc = session.scalar(select(Document).where(Document.file_hash_sha256 == "abc123sha256"))
        assert loaded_doc is not None
        assert loaded_doc.jurisdiction == "India"
        assert len(loaded_doc.sections) == 1
        assert len(loaded_doc.sections[0].embedding) == 384
        assert abs(loaded_doc.sections[0].embedding[0] - 0.1) < 1e-6
        assert len(loaded_doc.findings) == 1
        assert loaded_doc.findings[0].is_verified is True

        logs = session.scalars(select(AuditLog)).all()
        assert len(logs) == 2  # upload + extraction_verified
