"""Repository operations for documents, sections, rules, findings, and audit logs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.db.models import (
    AuditLog,
    ComplianceRule,
    Document,
    DocumentSection,
    ExtractionFinding,
)


def sync_rules_from_yaml(session: Session, yaml_path: Path) -> int:
    """Loads rules from YAML configuration and upserts them into compliance_rules."""
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    rules = data.get("rules", [])
    upserted = 0
    for r in rules:
        code = r["rule_code"]
        existing = session.scalar(select(ComplianceRule).where(ComplianceRule.rule_code == code))
        if existing:
            existing.name = r["name"]
            existing.tier = r["tier"]
            existing.severity = r["severity"]
            existing.jurisdiction = r.get("jurisdiction", "Global")
            existing.task_type = r["task_type"]
            existing.description = r["description"]
            existing.rule_definition_json = r
        else:
            session.add(
                ComplianceRule(
                    rule_code=code,
                    name=r["name"],
                    tier=r["tier"],
                    severity=r["severity"],
                    jurisdiction=r.get("jurisdiction", "Global"),
                    task_type=r["task_type"],
                    description=r["description"],
                    rule_definition_json=r,
                )
            )
        upserted += 1
    session.flush()
    return upserted


def register_document(
    session: Session,
    file_hash_sha256: str,
    filename: str,
    file_size_bytes: int,
    mime_type: str,
    storage_path: str,
    org_id: str = "default_org",
    jurisdiction: str = "Global",
    source_dataset: Optional[str] = None,
    page_count: int = 1,
    ocr_applied: bool = False,
    metadata: Optional[Dict[str, Any]] = None,
) -> Document:
    """Registers a document by SHA-256 fingerprint (idempotent deduplication)."""
    existing = session.scalar(select(Document).where(Document.file_hash_sha256 == file_hash_sha256))
    if existing:
        return existing

    doc = Document(
        org_id=org_id,
        file_hash_sha256=file_hash_sha256,
        filename=filename,
        file_size_bytes=file_size_bytes,
        mime_type=mime_type,
        storage_path=storage_path,
        jurisdiction=jurisdiction,
        source_dataset=source_dataset,
        page_count=page_count,
        ocr_applied=ocr_applied,
        processing_status="uploaded",
        metadata_json=metadata or {},
    )
    session.add(doc)
    session.flush()
    append_audit_log(
        session,
        event_type="document_uploaded",
        document_id=doc.id,
        payload={"filename": filename, "sha256": file_hash_sha256},
    )
    return doc


def append_audit_log(
    session: Session,
    event_type: str,
    payload: Dict[str, Any],
    document_id: Optional[str] = None,
    actor_id: str = "system",
) -> AuditLog:
    """Appends an immutable entry to audit_logs."""
    entry = AuditLog(
        document_id=document_id,
        actor_id=actor_id,
        event_type=event_type,
        payload_json=payload,
    )
    session.add(entry)
    session.flush()
    return entry
