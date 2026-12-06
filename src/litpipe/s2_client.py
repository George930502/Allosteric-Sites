"""Complete, spec-verified Semantic Scholar API client (Graph v1, Recommendations v1, Datasets v1)."""

from __future__ import annotations

import logging
import os
import random
import time
from typing import Any, Self

import httpx
from dotenv import load_dotenv

from litpipe.cache import SQLiteCache, make_http_cache_key
from litpipe.models import (
    CanonicalPaper,
    compute_canonical_id,
    normalize_arxiv,
    normalize_doi,
)
from litpipe.rate_limit import GlobalRateLimiter

logger = logging.getLogger(__name__)

GRAPH_BASE = "https://api.semanticscholar.org/graph/v1"
REC_BASE = "https://api.semanticscholar.org/recommendations/v1"
DATASETS_BASE = "https://api.semanticscholar.org/datasets/v1"

# Safe fields accepted by /paper/search, /paper/search/bulk, /paper/search/match, /recommendations/v1
S2_BASE_PAPER_FIELDS = (
    "paperId,corpusId,externalIds,url,title,abstract,venue,publicationVenue,"
    "year,referenceCount,citationCount,influentialCitationCount,isOpenAccess,"
    "openAccessPdf,fieldsOfStudy,s2FieldsOfStudy,publicationTypes,publicationDate,journal,authors"
)

# Enriched fields supported by /paper/{id} and POST /paper/batch
S2_ENRICHED_PAPER_FIELDS = f"{S2_BASE_PAPER_FIELDS},tldr,embedding.specter_v2,citationStyles"

# Edge fields for /paper/{id}/citations and /paper/{id}/references
S2_EDGE_FIELDS = (
    "contexts,intents,isInfluential,contextsWithIntent,"
    "paperId,corpusId,externalIds,url,title,abstract,venue,year,"
    "citationCount,influentialCitationCount,isOpenAccess,openAccessPdf,authors"
)


def parse_s2_paper(
    raw: dict[str, Any],
    source_tag: str = "s2",
    pillar: str | None = None,
) -> CanonicalPaper | None:
    """Convert a raw Semantic Scholar paper JSON object into a CanonicalPaper."""
    if not raw or not isinstance(raw, dict):
        return None
    title = (raw.get("title") or "").strip()
    s2_id = raw.get("paperId")
    if not title and not s2_id:
        return None

    ext = raw.get("externalIds") or {}
    doi = normalize_doi(ext.get("DOI"))
    arxiv_id = normalize_arxiv(ext.get("ArXiv"))
    pmid = str(ext.get("PubMed")) if ext.get("PubMed") else None
    pmcid = str(ext.get("PubMedCentral")) if ext.get("PubMedCentral") else None
    if pmcid and not pmcid.upper().startswith("PMC"):
        pmcid = f"PMC{pmcid}"

    year = raw.get("year")
    canonical_id = compute_canonical_id(
        doi=doi,
        arxiv_id=arxiv_id,
        pmid=pmid,
        s2_paper_id=s2_id,
        title=title,
        year=year,
    )

    oa_pdf_obj = raw.get("openAccessPdf") or {}
    oa_pdf_url = oa_pdf_obj.get("url") if isinstance(oa_pdf_obj, dict) else None
    tldr_obj = raw.get("tldr")
    tldr_text = tldr_obj.get("text") if isinstance(tldr_obj, dict) else None

    emb_obj = raw.get("embedding")
    emb_vec = None
    if isinstance(emb_obj, dict) and isinstance(emb_obj.get("vector"), list):
        emb_vec = [float(x) for x in emb_obj["vector"]]

    cit_styles = raw.get("citationStyles") or {}
    bibtex = cit_styles.get("bibtex") if isinstance(cit_styles, dict) else None

    authors_raw = raw.get("authors") or []
    authors = [
        a.get("name", "").strip()
        for a in authors_raw
        if isinstance(a, dict) and a.get("name")
    ]

    fos: list[str] = []
    if isinstance(raw.get("fieldsOfStudy"), list):
        fos.extend([str(x) for x in raw["fieldsOfStudy"] if x])
    if isinstance(raw.get("s2FieldsOfStudy"), list):
        for item in raw["s2FieldsOfStudy"]:
            if isinstance(item, dict) and item.get("category"):
                fos.append(str(item["category"]))

    venue = raw.get("venue")
    if not venue and isinstance(raw.get("journal"), dict):
        venue = raw["journal"].get("name")
    if not venue and isinstance(raw.get("publicationVenue"), dict):
        venue = raw["publicationVenue"].get("name")

    return CanonicalPaper(
        canonical_id=canonical_id,
        s2_paper_id=s2_id,
        corpus_id=raw.get("corpusId"),
        doi=doi,
        arxiv_id=arxiv_id,
        pmid=pmid,
        pmcid=pmcid,
        url=raw.get("url") or (f"https://www.semanticscholar.org/paper/{s2_id}" if s2_id else None),
        title=title,
        year=int(year) if isinstance(year, int) else None,
        publication_date=raw.get("publicationDate"),
        venue=venue,
        citation_count=int(raw.get("citationCount") or 0),
        influential_citation_count=int(raw.get("influentialCitationCount") or 0),
        reference_count=int(raw.get("referenceCount") or 0),
        abstract=raw.get("abstract"),
        tldr=tldr_text,
        is_open_access=bool(raw.get("isOpenAccess")),
        open_access_pdf_url=oa_pdf_url,
        fields_of_study=sorted(set(fos)),
        publication_types=[str(x) for x in (raw.get("publicationTypes") or []) if x],
        authors=authors,
        external_ids=ext,
        embedding=emb_vec,
        bibtex=bibtex,
        sources=[source_tag],
        pillars=[pillar] if pillar else [],
    )


class SemanticScholarError(RuntimeError):
    """Raised on non-recoverable Semantic Scholar API errors."""


class SemanticScholarClient:
    """Rate-limited, cached client covering Semantic Scholar Graph, Recommendations, and Datasets APIs."""

    def __init__(
        self,
        api_key: str | None = None,
        rate_limiter: GlobalRateLimiter | None = None,
        cache: SQLiteCache | None = None,
        timeout_sec: float = 45.0,
        max_retries: int = 5,
        http_client: httpx.Client | None = None,
    ) -> None:
        load_dotenv()
        self._api_key = api_key if api_key is not None else os.getenv("SEMANTIC_SCHOLAR_API_KEY")
        self.rate_limiter = rate_limiter
        self.cache = cache
        self.max_retries = max_retries
        self._owns_client = http_client is None
        headers = {"Accept": "application/json", "User-Agent": "litpipe/0.1.0"}
        if self._api_key:
            headers["x-api-key"] = self._api_key
        self._client = http_client or httpx.Client(headers=headers, timeout=timeout_sec)
        self.metrics = {"live_requests": 0, "cache_hits": 0, "retries": 0}

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _request(
        self,
        method: str,
        service: str,
        url: str,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        allow_404: bool = False,
        use_cache: bool = True,
    ) -> Any:
        clean_params = {k: v for k, v in (params or {}).items() if v is not None}
        cache_key = make_http_cache_key(method, url, clean_params, json_body)
        if use_cache and self.cache is not None:
            cached = self.cache.get_http(cache_key)
            if cached is not None:
                status_code, data = cached
                self.metrics["cache_hits"] += 1
                if status_code == 404 and allow_404:
                    return None
                return data

        backoff = 1.5
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            if self.rate_limiter is not None:
                self.rate_limiter.acquire()
            try:
                self.metrics["live_requests"] += 1
                resp = self._client.request(
                    method=method,
                    url=url,
                    params=clean_params,
                    json=json_body,
                )
            except httpx.HTTPError as exc:
                last_err = exc
                if attempt < self.max_retries:
                    self.metrics["retries"] += 1
                    time.sleep(backoff + random.uniform(0.1, 0.5))
                    backoff = min(backoff * 2.0, 20.0)
                    continue
                raise SemanticScholarError(f"Network error calling {url}: {exc}") from exc

            if resp.status_code == 200:
                data = resp.json()
                if use_cache and self.cache is not None:
                    self.cache.set_http(cache_key, service, url, 200, data)
                return data

            if resp.status_code == 404 and allow_404:
                if use_cache and self.cache is not None:
                    self.cache.set_http(cache_key, service, url, 404, {"not_found": True})
                return None

            if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                self.metrics["retries"] += 1
                retry_after = resp.headers.get("Retry-After")
                wait = float(retry_after) if retry_after and retry_after.isdigit() else backoff
                wait = max(wait, 1.5) + random.uniform(0.15, 0.6)
                logger.warning(
                    "S2 %s %s returned %s; retrying in %.2fs (attempt %d/%d)",
                    method,
                    url,
                    resp.status_code,
                    wait,
                    attempt + 1,
                    self.max_retries,
                )
                time.sleep(wait)
                backoff = min(backoff * 2.0, 30.0)
                continue

            body_preview = resp.text[:400]
            raise SemanticScholarError(
                f"S2 API {method} {url} failed with HTTP {resp.status_code}: {body_preview}"
            )

        raise SemanticScholarError(f"S2 API {method} {url} exhausted retries: {last_err}")

    # ---------------- Graph v1: Papers ----------------

    def search_papers(
        self,
        query: str,
        fields: str = S2_BASE_PAPER_FIELDS,
        limit: int = 25,
        offset: int = 0,
        year: str | None = None,
        publication_types: str | None = None,
        open_access_pdf: bool = False,
        min_citation_count: int | None = None,
        fields_of_study: str | None = None,
        venue: str | None = None,
        publication_date_or_year: str | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "query": query,
            "fields": fields,
            "limit": min(limit, 100),
            "offset": offset,
            "year": year,
            "publicationTypes": publication_types,
            "minCitationCount": min_citation_count,
            "fieldsOfStudy": fields_of_study,
            "venue": venue,
            "publicationDateOrYear": publication_date_or_year,
        }
        if open_access_pdf:
            params["openAccessPdf"] = ""
        return self._request("GET", "graph", f"{GRAPH_BASE}/paper/search", params=params)

    def search_papers_bulk(
        self,
        query: str | None = None,
        fields: str = S2_BASE_PAPER_FIELDS,
        sort: str | None = None,
        year: str | None = None,
        publication_types: str | None = None,
        open_access_pdf: bool = False,
        min_citation_count: int | None = None,
        fields_of_study: str | None = None,
        venue: str | None = None,
        publication_date_or_year: str | None = None,
        max_results: int = 100,
    ) -> list[dict[str, Any]]:
        """Bulk boolean paper search using continuation tokens (stops only when token is None or max_results reached)."""
        results: list[dict[str, Any]] = []
        token: str | None = None
        while len(results) < max_results:
            params: dict[str, Any] = {
                "query": query,
                "fields": fields,
                "sort": sort,
                "year": year,
                "publicationTypes": publication_types,
                "minCitationCount": min_citation_count,
                "fieldsOfStudy": fields_of_study,
                "venue": venue,
                "publicationDateOrYear": publication_date_or_year,
                "token": token,
            }
            if open_access_pdf:
                params["openAccessPdf"] = ""
            payload = self._request("GET", "graph", f"{GRAPH_BASE}/paper/search/bulk", params=params)
            batch = payload.get("data") or []
            results.extend(batch)
            token = payload.get("token")
            if not token:
                break
        return results[:max_results]

    def match_paper(
        self,
        query: str,
        fields: str = S2_BASE_PAPER_FIELDS,
        year: str | None = None,
        publication_types: str | None = None,
        open_access_pdf: bool = False,
        min_citation_count: int | None = None,
    ) -> dict[str, Any] | None:
        params: dict[str, Any] = {
            "query": query,
            "fields": fields,
            "year": year,
            "publicationTypes": publication_types,
            "minCitationCount": min_citation_count,
        }
        if open_access_pdf:
            params["openAccessPdf"] = ""
        res = self._request(
            "GET", "graph", f"{GRAPH_BASE}/paper/search/match", params=params, allow_404=True
        )
        if not res:
            return None
        data = res.get("data")
        if isinstance(data, list) and data:
            return data[0]
        return res if isinstance(res, dict) and res.get("paperId") else None

    def autocomplete_paper(self, query: str) -> list[dict[str, Any]]:
        res = self._request(
            "GET", "graph", f"{GRAPH_BASE}/paper/autocomplete", params={"query": query}
        )
        return res.get("matches") or []

    def get_paper(
        self, paper_id: str, fields: str = S2_ENRICHED_PAPER_FIELDS
    ) -> dict[str, Any] | None:
        return self._request(
            "GET",
            "graph",
            f"{GRAPH_BASE}/paper/{paper_id}",
            params={"fields": fields},
            allow_404=True,
        )

    def get_papers_batch(
        self,
        ids: list[str],
        fields: str = S2_ENRICHED_PAPER_FIELDS,
    ) -> list[dict[str, Any] | None]:
        """Batch lookup papers via POST /paper/batch.

        Chunks to <=100 when requesting embeddings (to stay below S2's 10 MB payload cap),
        otherwise <=500 (S2's hard ID cap).
        """
        if not ids:
            return []
        chunk_size = 100 if "embedding" in fields else 500
        out: list[dict[str, Any] | None] = []
        for i in range(0, len(ids), chunk_size):
            chunk = ids[i : i + chunk_size]
            res = self._request(
                "POST",
                "graph",
                f"{GRAPH_BASE}/paper/batch",
                params={"fields": fields},
                json_body={"ids": chunk},
            )
            if isinstance(res, list):
                out.extend(res)
        return out

    def get_paper_citations(
        self,
        paper_id: str,
        fields: str = S2_EDGE_FIELDS,
        limit: int = 100,
        offset: int = 0,
        max_results: int = 50,
        publication_date_or_year: str | None = None,
    ) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        cur_offset = offset
        while len(items) < max_results:
            page_limit = min(limit, max_results - len(items), 1000)
            res = self._request(
                "GET",
                "graph",
                f"{GRAPH_BASE}/paper/{paper_id}/citations",
                params={
                    "fields": fields,
                    "limit": page_limit,
                    "offset": cur_offset,
                    "publicationDateOrYear": publication_date_or_year,
                },
                allow_404=True,
            )
            if not res:
                break
            batch = res.get("data") or []
            items.extend(batch)
            nxt = res.get("next")
            if nxt is None or not batch:
                break
            cur_offset = int(nxt)
        return items[:max_results]

    def get_paper_references(
        self,
        paper_id: str,
        fields: str = S2_EDGE_FIELDS,
        limit: int = 100,
        offset: int = 0,
        max_results: int = 50,
    ) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        cur_offset = offset
        while len(items) < max_results:
            page_limit = min(limit, max_results - len(items), 1000)
            res = self._request(
                "GET",
                "graph",
                f"{GRAPH_BASE}/paper/{paper_id}/references",
                params={"fields": fields, "limit": page_limit, "offset": cur_offset},
                allow_404=True,
            )
            if not res:
                break
            batch = res.get("data") or []
            items.extend(batch)
            nxt = res.get("next")
            if nxt is None or not batch:
                break
            cur_offset = int(nxt)
        return items[:max_results]

    def get_paper_authors(
        self,
        paper_id: str,
        fields: str = "authorId,name,affiliations,paperCount,citationCount,hIndex",
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        res = self._request(
            "GET",
            "graph",
            f"{GRAPH_BASE}/paper/{paper_id}/authors",
            params={"fields": fields, "limit": limit, "offset": offset},
            allow_404=True,
        )
        return (res or {}).get("data") or []

    # ---------------- Graph v1: Snippets ----------------

    def search_snippets(
        self,
        query: str,
        fields: str = "snippet.text,snippet.snippetKind,snippet.section",
        paper_ids: list[str] | None = None,
        authors: list[str] | None = None,
        fields_of_study: str | None = None,
        min_citation_count: int | None = None,
        year: str | None = None,
        venue: str | None = None,
        limit: int = 15,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "query": query,
            "fields": fields,
            "paperIds": ",".join(paper_ids) if paper_ids else None,
            "authors": ",".join(authors) if authors else None,
            "fieldsOfStudy": fields_of_study,
            "minCitationCount": min_citation_count,
            "year": year,
            "venue": venue,
            "limit": min(limit, 1000),
        }
        res = self._request("GET", "graph", f"{GRAPH_BASE}/snippet/search", params=params)
        return (res or {}).get("data") or []

    # ---------------- Graph v1: Authors ----------------

    def search_authors(
        self,
        query: str,
        fields: str = "authorId,name,affiliations,paperCount,citationCount,hIndex",
        limit: int = 20,
        offset: int = 0,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            "graph",
            f"{GRAPH_BASE}/author/search",
            params={"query": query, "fields": fields, "limit": limit, "offset": offset},
        )

    def get_author(
        self,
        author_id: str,
        fields: str = "authorId,name,affiliations,paperCount,citationCount,hIndex",
    ) -> dict[str, Any] | None:
        return self._request(
            "GET",
            "graph",
            f"{GRAPH_BASE}/author/{author_id}",
            params={"fields": fields},
            allow_404=True,
        )

    def get_author_papers(
        self,
        author_id: str,
        fields: str = S2_BASE_PAPER_FIELDS,
        limit: int = 50,
        offset: int = 0,
        publication_date_or_year: str | None = None,
    ) -> list[dict[str, Any]]:
        res = self._request(
            "GET",
            "graph",
            f"{GRAPH_BASE}/author/{author_id}/papers",
            params={
                "fields": fields,
                "limit": limit,
                "offset": offset,
                "publicationDateOrYear": publication_date_or_year,
            },
            allow_404=True,
        )
        return (res or {}).get("data") or []

    def get_authors_batch(
        self,
        ids: list[str],
        fields: str = "authorId,name,affiliations,paperCount,citationCount,hIndex",
    ) -> list[dict[str, Any] | None]:
        if not ids:
            return []
        out: list[dict[str, Any] | None] = []
        for i in range(0, len(ids), 1000):
            chunk = ids[i : i + 1000]
            res = self._request(
                "POST",
                "graph",
                f"{GRAPH_BASE}/author/batch",
                params={"fields": fields},
                json_body={"ids": chunk},
            )
            if isinstance(res, list):
                out.extend(res)
        return out

    # ---------------- Recommendations v1 ----------------

    def recommend_for_paper(
        self,
        paper_id: str,
        fields: str = S2_BASE_PAPER_FIELDS,
        limit: int = 50,
        from_pool: str = "recent",
    ) -> list[dict[str, Any]]:
        res = self._request(
            "GET",
            "recommendations",
            f"{REC_BASE}/papers/forpaper/{paper_id}",
            params={"fields": fields, "limit": min(limit, 500), "from": from_pool},
            allow_404=True,
        )
        return (res or {}).get("recommendedPapers") or []

    def recommend_from_lists(
        self,
        positive_paper_ids: list[str],
        negative_paper_ids: list[str] | None = None,
        fields: str = S2_BASE_PAPER_FIELDS,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        if not positive_paper_ids:
            return []
        res = self._request(
            "POST",
            "recommendations",
            f"{REC_BASE}/papers/",
            params={"fields": fields, "limit": min(limit, 500)},
            json_body={
                "positivePaperIds": positive_paper_ids,
                "negativePaperIds": negative_paper_ids or [],
            },
        )
        return (res or {}).get("recommendedPapers") or []

    # ---------------- Datasets v1 ----------------

    def list_releases(self) -> list[str]:
        res = self._request("GET", "datasets", f"{DATASETS_BASE}/release/")
        return res if isinstance(res, list) else []

    def get_release(self, release_id: str = "latest") -> dict[str, Any]:
        return self._request("GET", "datasets", f"{DATASETS_BASE}/release/{release_id}")

    def get_dataset_links(self, release_id: str, dataset_name: str) -> dict[str, Any]:
        return self._request(
            "GET",
            "datasets",
            f"{DATASETS_BASE}/release/{release_id}/dataset/{dataset_name}",
        )

    def get_dataset_diffs(
        self, start_release_id: str, end_release_id: str, dataset_name: str
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            "datasets",
            f"{DATASETS_BASE}/diffs/{start_release_id}/to/{end_release_id}/{dataset_name}",
        )
