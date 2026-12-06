"""Unit tests for SemanticScholarClient using respx mocks (no live network)."""

from __future__ import annotations

from pathlib import Path

import httpx
import respx

from litpipe.cache import SQLiteCache
from litpipe.s2_client import (
    DATASETS_BASE,
    GRAPH_BASE,
    REC_BASE,
    SemanticScholarClient,
)


@respx.mock
def test_api_key_header_and_429_retry(tmp_path: Path) -> None:
    route = respx.get(f"{GRAPH_BASE}/paper/search").mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "0"}, text="rate limited"),
            httpx.Response(200, json={"total": 1, "data": [{"paperId": "p1", "title": "Allostery"}]}),
        ]
    )
    cache = SQLiteCache(tmp_path / "s2.sqlite")
    with SemanticScholarClient(api_key="test-secret-key", cache=cache, max_retries=2) as client:
        res = client.search_papers("allostery", limit=5)
        assert res["data"][0]["paperId"] == "p1"
        assert route.call_count == 2
        assert route.calls[0].request.headers["x-api-key"] == "test-secret-key"
        # Second call hits SQLite cache with zero extra HTTP requests
        res2 = client.search_papers("allostery", limit=5)
        assert res2 == res
        assert route.call_count == 2
        assert client.metrics["cache_hits"] == 1
    cache.close()


@respx.mock
def test_bulk_token_pagination_and_match_404() -> None:
    bulk_route = respx.get(f"{GRAPH_BASE}/paper/search/bulk").mock(
        side_effect=[
            httpx.Response(200, json={"token": "tok2", "data": [{"paperId": "p1", "title": "A"}]}),
            httpx.Response(200, json={"token": None, "data": [{"paperId": "p2", "title": "B"}]}),
        ]
    )
    respx.get(f"{GRAPH_BASE}/paper/search/match").mock(
        return_value=httpx.Response(404, json={"error": "Title match not found"})
    )
    with SemanticScholarClient(api_key="k") as client:
        rows = client.search_papers_bulk(query="allostery +quantum", max_results=10)
        assert [r["paperId"] for r in rows] == ["p1", "p2"]
        assert bulk_route.call_count == 2
        assert client.match_paper("Nonexistent Paper Title") is None


@respx.mock
def test_batch_chunking_with_embeddings_and_authors() -> None:
    paper_route = respx.post(f"{GRAPH_BASE}/paper/batch").mock(
        return_value=httpx.Response(200, json=[{"paperId": "x"}])
    )
    author_route = respx.post(f"{GRAPH_BASE}/author/batch").mock(
        return_value=httpx.Response(200, json=[{"authorId": "a"}])
    )
    with SemanticScholarClient(api_key="k") as client:
        # 150 IDs with embedding.specter_v2 -> must chunk into 2 calls (100 + 50)
        client.get_papers_batch([f"id{i}" for i in range(150)], fields="title,embedding.specter_v2")
        assert paper_route.call_count == 2
        # 1200 author IDs -> must chunk into 2 calls (1000 + 200)
        client.get_authors_batch([f"au{i}" for i in range(1200)])
        assert author_route.call_count == 2


@respx.mock
def test_snippet_recommendations_and_datasets() -> None:
    respx.get(f"{GRAPH_BASE}/snippet/search").mock(
        return_value=httpx.Response(
            200,
            json={"data": [{"score": 0.9, "snippet": {"text": "allosteric quantum walk"}, "paper": {"corpusId": 42}}]},
        )
    )
    respx.post(f"{REC_BASE}/papers/").mock(
        return_value=httpx.Response(200, json={"recommendedPapers": [{"paperId": "r1", "title": "Rec"}]})
    )
    respx.get(f"{REC_BASE}/papers/forpaper/p1").mock(
        return_value=httpx.Response(200, json={"recommendedPapers": [{"paperId": "r2", "title": "Rec2"}]})
    )
    respx.get(f"{DATASETS_BASE}/release/").mock(
        return_value=httpx.Response(200, json=["2026-01-01", "2026-02-01"])
    )
    respx.get(f"{DATASETS_BASE}/release/latest").mock(
        return_value=httpx.Response(200, json={"release_id": "2026-02-01", "datasets": []})
    )
    with SemanticScholarClient(api_key="k") as client:
        snips = client.search_snippets("allosteric quantum walk", limit=5)
        assert snips[0]["paper"]["corpusId"] == 42
        recs = client.recommend_from_lists(["p1"], negative_paper_ids=["p2"])
        assert recs[0]["paperId"] == "r1"
        recs2 = client.recommend_for_paper("p1")
        assert recs2[0]["paperId"] == "r2"
        assert client.list_releases() == ["2026-01-01", "2026-02-01"]
        assert client.get_release("latest")["release_id"] == "2026-02-01"
