"""Persistent SQLite cache for HTTP responses, canonical papers, citation edges, and snippets."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from litpipe.models import CanonicalPaper, CitationEdge, ScoreBreakdown, TextSnippet


def make_http_cache_key(
    method: str,
    url: str,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
) -> str:
    payload = {
        "method": method.upper(),
        "url": url,
        "params": params or {},
        "body": json_body or {},
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class SQLiteCache:
    """SQLite-backed store for HTTP response caching and deduplicated literature graph state."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self.conn:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS http_cache (
                    cache_key TEXT PRIMARY KEY,
                    service TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    status_code INTEGER NOT NULL,
                    response_json TEXT NOT NULL,
                    fetched_at TEXT NOT NULL,
                    ttl_sec INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS papers (
                    canonical_id TEXT PRIMARY KEY,
                    s2_paper_id TEXT,
                    corpus_id INTEGER,
                    doi TEXT,
                    arxiv_id TEXT,
                    pmid TEXT,
                    pmcid TEXT,
                    openalex_id TEXT,
                    url TEXT,
                    title TEXT NOT NULL,
                    year INTEGER,
                    publication_date TEXT,
                    venue TEXT,
                    citation_count INTEGER NOT NULL DEFAULT 0,
                    influential_citation_count INTEGER NOT NULL DEFAULT 0,
                    reference_count INTEGER NOT NULL DEFAULT 0,
                    abstract TEXT,
                    tldr TEXT,
                    is_open_access INTEGER NOT NULL DEFAULT 0,
                    open_access_pdf_url TEXT,
                    fields_json TEXT NOT NULL DEFAULT '[]',
                    pub_types_json TEXT NOT NULL DEFAULT '[]',
                    authors_json TEXT NOT NULL DEFAULT '[]',
                    external_ids_json TEXT NOT NULL DEFAULT '{}',
                    embedding_json TEXT,
                    bibtex TEXT,
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    pillars_json TEXT NOT NULL DEFAULT '[]',
                    is_seed INTEGER NOT NULL DEFAULT 0,
                    seed_index INTEGER,
                    score_json TEXT,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_papers_s2 ON papers(s2_paper_id);
                CREATE INDEX IF NOT EXISTS idx_papers_doi ON papers(doi);
                CREATE INDEX IF NOT EXISTS idx_papers_arxiv ON papers(arxiv_id);

                CREATE TABLE IF NOT EXISTS edges (
                    src_id TEXT NOT NULL,
                    dst_id TEXT NOT NULL,
                    edge_type TEXT NOT NULL,
                    is_influential INTEGER NOT NULL DEFAULT 0,
                    intents_json TEXT NOT NULL DEFAULT '[]',
                    contexts_json TEXT NOT NULL DEFAULT '[]',
                    PRIMARY KEY (src_id, dst_id, edge_type)
                );

                CREATE TABLE IF NOT EXISTS snippets (
                    snippet_id TEXT PRIMARY KEY,
                    paper_id TEXT NOT NULL,
                    corpus_id INTEGER,
                    paper_title TEXT NOT NULL,
                    query TEXT NOT NULL,
                    pillar TEXT NOT NULL DEFAULT '',
                    section TEXT,
                    snippet_kind TEXT,
                    text TEXT NOT NULL,
                    score REAL NOT NULL DEFAULT 0.0
                );
                """
            )

    def close(self) -> None:
        self.conn.close()

    # ---- HTTP Cache ----

    def get_http(self, cache_key: str) -> tuple[int, Any] | None:
        row = self.conn.execute(
            "SELECT status_code, response_json, fetched_at, ttl_sec FROM http_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        if row is None:
            return None
        fetched = datetime.fromisoformat(row["fetched_at"])
        age = (datetime.now(UTC) - fetched).total_seconds()
        if row["ttl_sec"] > 0 and age > row["ttl_sec"]:
            return None
        return int(row["status_code"]), json.loads(row["response_json"])

    def set_http(
        self,
        cache_key: str,
        service: str,
        endpoint: str,
        status_code: int,
        data: Any,
        ttl_sec: int = 86400 * 14,
    ) -> None:
        now = datetime.now(UTC).isoformat()
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO http_cache
                (cache_key, service, endpoint, status_code, response_json, fetched_at, ttl_sec)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (cache_key, service, endpoint, status_code, json.dumps(data), now, ttl_sec),
            )

    # ---- Papers ----

    def _row_to_paper(self, row: sqlite3.Row) -> CanonicalPaper:
        return CanonicalPaper(
            canonical_id=row["canonical_id"],
            s2_paper_id=row["s2_paper_id"],
            corpus_id=row["corpus_id"],
            doi=row["doi"],
            arxiv_id=row["arxiv_id"],
            pmid=row["pmid"],
            pmcid=row["pmcid"],
            openalex_id=row["openalex_id"],
            url=row["url"],
            title=row["title"],
            year=row["year"],
            publication_date=row["publication_date"],
            venue=row["venue"],
            citation_count=row["citation_count"],
            influential_citation_count=row["influential_citation_count"],
            reference_count=row["reference_count"],
            abstract=row["abstract"],
            tldr=row["tldr"],
            is_open_access=bool(row["is_open_access"]),
            open_access_pdf_url=row["open_access_pdf_url"],
            fields_of_study=json.loads(row["fields_json"]),
            publication_types=json.loads(row["pub_types_json"]),
            authors=json.loads(row["authors_json"]),
            external_ids=json.loads(row["external_ids_json"]),
            embedding=json.loads(row["embedding_json"]) if row["embedding_json"] else None,
            bibtex=row["bibtex"],
            sources=json.loads(row["sources_json"]),
            pillars=json.loads(row["pillars_json"]),
            is_seed=bool(row["is_seed"]),
            seed_index=row["seed_index"],
            score=ScoreBreakdown.model_validate_json(row["score_json"])
            if row["score_json"]
            else None,
        )

    def find_existing_paper(self, paper: CanonicalPaper) -> CanonicalPaper | None:
        row = self.conn.execute(
            "SELECT * FROM papers WHERE canonical_id = ?", (paper.canonical_id,)
        ).fetchone()
        if row:
            return self._row_to_paper(row)
        if paper.s2_paper_id:
            row = self.conn.execute(
                "SELECT * FROM papers WHERE s2_paper_id = ?", (paper.s2_paper_id,)
            ).fetchone()
            if row:
                return self._row_to_paper(row)
        if paper.doi:
            row = self.conn.execute(
                "SELECT * FROM papers WHERE doi = ?", (paper.doi,)
            ).fetchone()
            if row:
                return self._row_to_paper(row)
        if paper.arxiv_id:
            row = self.conn.execute(
                "SELECT * FROM papers WHERE arxiv_id = ?", (paper.arxiv_id,)
            ).fetchone()
            if row:
                return self._row_to_paper(row)
        return None

    def upsert_paper(self, paper: CanonicalPaper) -> CanonicalPaper:
        existing = self.find_existing_paper(paper)
        if existing is not None:
            merged = existing.merge_from(paper)
        else:
            merged = paper
        now = datetime.now(UTC).isoformat()
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO papers (
                    canonical_id, s2_paper_id, corpus_id, doi, arxiv_id, pmid, pmcid, openalex_id,
                    url, title, year, publication_date, venue, citation_count,
                    influential_citation_count, reference_count, abstract, tldr, is_open_access,
                    open_access_pdf_url, fields_json, pub_types_json, authors_json,
                    external_ids_json, embedding_json, bibtex, sources_json, pillars_json,
                    is_seed, seed_index, score_json, updated_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?
                )
                """,
                (
                    merged.canonical_id,
                    merged.s2_paper_id,
                    merged.corpus_id,
                    merged.doi,
                    merged.arxiv_id,
                    merged.pmid,
                    merged.pmcid,
                    merged.openalex_id,
                    merged.url,
                    merged.title,
                    merged.year,
                    merged.publication_date,
                    merged.venue,
                    merged.citation_count,
                    merged.influential_citation_count,
                    merged.reference_count,
                    merged.abstract,
                    merged.tldr,
                    1 if merged.is_open_access else 0,
                    merged.open_access_pdf_url,
                    json.dumps(merged.fields_of_study),
                    json.dumps(merged.publication_types),
                    json.dumps(merged.authors),
                    json.dumps(merged.external_ids),
                    json.dumps(merged.embedding) if merged.embedding is not None else None,
                    merged.bibtex,
                    json.dumps(merged.sources),
                    json.dumps(merged.pillars),
                    1 if merged.is_seed else 0,
                    merged.seed_index,
                    merged.score.model_dump_json() if merged.score else None,
                    now,
                ),
            )
        return merged

    def list_papers(self) -> list[CanonicalPaper]:
        rows = self.conn.execute("SELECT * FROM papers").fetchall()
        return [self._row_to_paper(r) for r in rows]

    # ---- Edges ----

    def upsert_edge(self, edge: CitationEdge) -> None:
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO edges
                (src_id, dst_id, edge_type, is_influential, intents_json, contexts_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    edge.src_id,
                    edge.dst_id,
                    edge.edge_type,
                    1 if edge.is_influential else 0,
                    json.dumps(edge.intents),
                    json.dumps(edge.contexts),
                ),
            )

    def list_edges(self) -> list[CitationEdge]:
        rows = self.conn.execute("SELECT * FROM edges").fetchall()
        return [
            CitationEdge(
                src_id=r["src_id"],
                dst_id=r["dst_id"],
                edge_type=r["edge_type"],
                is_influential=bool(r["is_influential"]),
                intents=json.loads(r["intents_json"]),
                contexts=json.loads(r["contexts_json"]),
            )
            for r in rows
        ]

    # ---- Snippets ----

    def upsert_snippet(self, snippet: TextSnippet) -> None:
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO snippets
                (snippet_id, paper_id, corpus_id, paper_title, query, pillar, section, snippet_kind, text, score)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snippet.snippet_id,
                    snippet.paper_id,
                    snippet.corpus_id,
                    snippet.paper_title,
                    snippet.query,
                    snippet.pillar,
                    snippet.section,
                    snippet.snippet_kind,
                    snippet.text,
                    snippet.score,
                ),
            )

    def list_snippets(self) -> list[TextSnippet]:
        rows = self.conn.execute("SELECT * FROM snippets").fetchall()
        return [
            TextSnippet(
                snippet_id=r["snippet_id"],
                paper_id=r["paper_id"],
                corpus_id=r["corpus_id"],
                paper_title=r["paper_title"],
                query=r["query"],
                pillar=r["pillar"],
                section=r["section"],
                snippet_kind=r["snippet_kind"],
                text=r["text"],
                score=r["score"],
            )
            for r in rows
        ]

    def stats(self) -> dict[str, int]:
        return {
            "http_cache_entries": int(
                self.conn.execute("SELECT COUNT(*) FROM http_cache").fetchone()[0]
            ),
            "papers": int(self.conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]),
            "edges": int(self.conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0]),
            "snippets": int(self.conn.execute("SELECT COUNT(*) FROM snippets").fetchone()[0]),
        }
