"""Tests for SQLiteCache HTTP caching, paper merging, edges, and snippets."""

from __future__ import annotations

from pathlib import Path

from litpipe.cache import SQLiteCache, make_http_cache_key
from litpipe.models import CanonicalPaper, CitationEdge, TextSnippet


def test_http_cache_roundtrip(tmp_path: Path) -> None:
    cache = SQLiteCache(tmp_path / "test.sqlite")
    key = make_http_cache_key("GET", "https://api.semanticscholar.org/graph/v1/paper/search", {"query": "allostery"})
    assert cache.get_http(key) is None
    cache.set_http(key, "graph", "/paper/search", 200, {"data": [{"paperId": "abc"}]})
    hit = cache.get_http(key)
    assert hit == (200, {"data": [{"paperId": "abc"}]})
    cache.close()


def test_paper_upsert_and_merge(tmp_path: Path) -> None:
    cache = SQLiteCache(tmp_path / "test.sqlite")
    p1 = CanonicalPaper(
        canonical_id="doi:10.1000/xyz",
        doi="10.1000/xyz",
        title="Quantum Walk Allostery",
        year=2025,
        citation_count=5,
        sources=["arxiv"],
        pillars=["P2"],
    )
    p2 = CanonicalPaper(
        canonical_id="doi:10.1000/xyz",
        s2_paper_id="s2abc123",
        doi="10.1000/xyz",
        title="Quantum Walk Allostery in Proteins",
        citation_count=12,
        tldr="Quantum walks identify allosteric pathways.",
        embedding=[0.1, 0.2, 0.3],
        sources=["s2_bulk"],
        pillars=["P1"],
    )
    cache.upsert_paper(p1)
    merged = cache.upsert_paper(p2)
    assert merged.s2_paper_id == "s2abc123"
    assert merged.citation_count == 12
    assert merged.tldr == "Quantum walks identify allosteric pathways."
    assert merged.embedding == [0.1, 0.2, 0.3]
    assert set(merged.sources) == {"arxiv", "s2_bulk"}
    assert set(merged.pillars) == {"P1", "P2"}

    cache.upsert_edge(CitationEdge(src_id="a", dst_id="b", edge_type="citation", is_influential=True))
    cache.upsert_snippet(TextSnippet(snippet_id="s1", paper_id="doi:10.1000/xyz", query="q", text="excerpt"))
    stats = cache.stats()
    assert stats["papers"] == 1
    assert stats["edges"] == 1
    assert stats["snippets"] == 1
    cache.close()
