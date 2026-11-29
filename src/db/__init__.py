"""Database engine, ORM models, and repository helpers for PostgreSQL + pgvector."""

from src.db.connection import get_engine, get_session_factory, get_db_session, init_db
from src.db.models import (
    Base,
    Document,
    DocumentSection,
    ComplianceRule,
    ExtractionFinding,
    RiskAssessment,
    AuditLog,
)

__all__ = [
    "Base",
    "Document",
    "DocumentSection",
    "ComplianceRule",
    "ExtractionFinding",
    "RiskAssessment",
    "AuditLog",
    "get_engine",
    "get_session_factory",
    "get_db_session",
    "init_db",
]
