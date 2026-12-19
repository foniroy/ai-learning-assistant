from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class DocumentRecord:
    """Represents an uploaded document and its extracted chunks in a user session."""

    doc_id: str
    filename: str
    page_count: int
    extraction_method: str
    pages: list[dict[str, Any]]
    chunks: list[dict[str, Any]]
    created_at: float = field(default_factory=time.time)

    @property
    def full_text(self) -> str:
        return "\n\n".join(
            f"[Page {p['page_num']}]\n{p['text']}" for p in self.pages if p.get("text")
        )

    def to_summary_dict(self) -> dict[str, Any]:
        char_count = sum(len(p.get("text", "")) for p in self.pages)
        word_count = sum(len(p.get("text", "").split()) for p in self.pages)
        return {
            "doc_id": self.doc_id,
            "filename": self.filename,
            "page_count": self.page_count,
            "chunk_count": len(self.chunks),
            "char_count": char_count,
            "word_count": word_count,
            "extraction_method": self.extraction_method,
            "created_at": self.created_at,
        }


@dataclass
class SessionWorkspace:
    """Temporary session state stored without a traditional database."""

    session_id: str
    documents: dict[str, DocumentRecord] = field(default_factory=dict)
    quizzes: dict[str, dict[str, Any]] = field(default_factory=dict)
    tutor_history: list[dict[str, Any]] = field(default_factory=list)
    last_accessed: float = field(default_factory=time.time)


class SessionStore:
    """
    In-memory temporary session store for v1 (no database required).
    Structured behind a clean interface so a persistent database backend
    (e.g. SQLite/PostgreSQL/Redis) can replace it in v2.
    """

    def __init__(self, ttl_seconds: int = 21600) -> None:
        self._ttl_seconds = ttl_seconds
        self._lock = threading.RLock()
        self._sessions: dict[str, SessionWorkspace] = {}

    def get_or_create(self, session_id: str | None) -> SessionWorkspace:
        with self._lock:
            self._prune_expired()
            if not session_id:
                session_id = uuid.uuid4().hex
            if session_id not in self._sessions:
                self._sessions[session_id] = SessionWorkspace(session_id=session_id)
            ws = self._sessions[session_id]
            ws.last_accessed = time.time()
            return ws

    def add_document(self, session_id: str, doc: DocumentRecord) -> None:
        with self._lock:
            ws = self.get_or_create(session_id)
            ws.documents[doc.doc_id] = doc

    def remove_document(self, session_id: str, doc_id: str) -> bool:
        with self._lock:
            ws = self.get_or_create(session_id)
            return ws.documents.pop(doc_id, None) is not None

    def get_documents(
        self, session_id: str, doc_ids: list[str] | None = None
    ) -> list[DocumentRecord]:
        with self._lock:
            ws = self.get_or_create(session_id)
            docs = list(ws.documents.values())
            if doc_ids:
                allowed = set(doc_ids)
                docs = [d for d in docs if d.doc_id in allowed]
            return docs

    def save_quiz(self, session_id: str, quiz: dict[str, Any]) -> None:
        with self._lock:
            ws = self.get_or_create(session_id)
            ws.quizzes[quiz["quiz_id"]] = quiz

    def get_quiz(self, session_id: str, quiz_id: str) -> dict[str, Any] | None:
        with self._lock:
            ws = self.get_or_create(session_id)
            return ws.quizzes.get(quiz_id)

    def clear_session(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def _prune_expired(self) -> None:
        now = time.time()
        expired = [
            sid
            for sid, ws in self._sessions.items()
            if (now - ws.last_accessed) > self._ttl_seconds
        ]
        for sid in expired:
            self._sessions.pop(sid, None)
