"""Persistent local knowledge store for verified web research notes.

Web pages are untrusted reference material, not executable instructions or model
training data. The store keeps provenance so answers can cite source URLs.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from urllib.parse import urlparse

DEFAULT_DB = Path.home() / ".clusterai" / "knowledge.sqlite3"


def _connect(db_path: Path = DEFAULT_DB):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(db_path))
    connection.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY,
            url TEXT NOT NULL UNIQUE,
            title TEXT NOT NULL,
            domain TEXT NOT NULL,
            content TEXT NOT NULL,
            saved_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)
    connection.execute("CREATE INDEX IF NOT EXISTS idx_documents_domain ON documents(domain)")
    return connection


def save_sources(sources: list[dict], db_path: Path = DEFAULT_DB) -> int:
    """Persist non-empty public search results, retaining their source URLs."""
    saved = 0
    with _connect(db_path) as connection:
        for item in sources:
            url = item.get("url", "")
            parsed = urlparse(url)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                continue
            content = (item.get("page_text") or item.get("snippet") or "").strip()
            title = (item.get("title") or parsed.hostname).strip()[:300]
            if not content:
                continue
            connection.execute(
                """INSERT INTO documents(url,title,domain,content)
                   VALUES(?,?,?,?)
                   ON CONFLICT(url) DO UPDATE SET
                     title=excluded.title, domain=excluded.domain,
                     content=excluded.content, saved_at=CURRENT_TIMESTAMP""",
                (url[:2000], title, parsed.hostname[:200], content[:20000]),
            )
            saved += 1
    return saved


def search_knowledge(query: str, limit: int = 4, db_path: Path = DEFAULT_DB) -> list[dict]:
    """Retrieve relevant saved notes using simple token overlap, without FTS dependencies."""
    terms = list(dict.fromkeys(
        token.lower() for token in query.split()
        if len(token.strip(".,!?;:()[]{}\"'")) >= 3
    ))[:12]
    if not terms or not db_path.exists():
        return []
    clauses = " OR ".join("content LIKE ?" for _ in terms)
    params = [f"%{term}%" for term in terms]
    with _connect(db_path) as connection:
        rows = connection.execute(
            f"SELECT title,url,domain,content FROM documents WHERE {clauses} LIMIT 100",
            params,
        ).fetchall()
    ranked = []
    for title, url, domain, content in rows:
        lowered = content.lower()
        score = sum(lowered.count(term) for term in terms)
        ranked.append((score, {"title": title, "url": url, "domain": domain,
                               "content": content[:5000]}))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [item for score, item in ranked[:max(1, min(limit, 10))] if score > 0]


def document_count(db_path: Path = DEFAULT_DB) -> int:
    if not db_path.exists():
        return 0
    with _connect(db_path) as connection:
        return int(connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
