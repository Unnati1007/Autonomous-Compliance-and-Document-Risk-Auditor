"""Database connection and session lifecycle management."""

from __future__ import annotations

from contextlib import contextmanager
import logging
from pathlib import Path
from typing import Generator, Optional

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from src.config import get_settings
from src.db.models import Base

logger = logging.getLogger(__name__)


def get_engine(database_url: Optional[str] = None, echo: Optional[bool] = None) -> Engine:
    """Creates a SQLAlchemy Engine from environment settings or explicit URL."""
    settings = get_settings()
    url = database_url or settings.DATABASE_URL
    use_echo = settings.DB_ECHO if echo is None else echo

    connect_args = {}
    if url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
        # Ensure directory exists for file-backed SQLite
        db_file = url.replace("sqlite:///", "")
        if db_file and db_file != ":memory:":
            Path(db_file).parent.mkdir(parents=True, exist_ok=True)

    return create_engine(url, echo=use_echo, connect_args=connect_args, future=True)


def get_session_factory(engine: Optional[Engine] = None) -> sessionmaker[Session]:
    """Returns a configured SQLAlchemy sessionmaker."""
    eng = engine or get_engine()
    return sessionmaker(bind=eng, autoflush=False, autocommit=False, expire_on_commit=False)


@contextmanager
def get_db_session(engine: Optional[Engine] = None) -> Generator[Session, None, None]:
    """Context manager yielding a transactional database session."""
    factory = get_session_factory(engine)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db(engine: Optional[Engine] = None) -> Engine:
    """Initializes database schema (and enables pgvector extension on PostgreSQL)."""
    eng = engine or get_engine()
    if eng.dialect.name == "postgresql":
        with eng.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            logger.info("Ensured PostgreSQL pgvector extension is enabled.")

    Base.metadata.create_all(bind=eng)
    logger.info("Database schema initialized successfully on dialect '%s'.", eng.dialect.name)
    return eng
