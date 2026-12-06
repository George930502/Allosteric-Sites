"""Pydantic data models, canonical ID normalization, and review configuration schemas."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from pydantic import BaseModel, Field


def normalize_doi(doi: str | None) -> str | None:
    if not doi:
        return None
    cleaned = doi.strip()
    cleaned = re.sub(r"^https?://(dx\.)?doi\.org/", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^doi:\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.strip().rstrip(".").lower()
    return cleaned or None


def normalize_arxiv(arxiv_id: str | None) -> str | None:
    if not arxiv_id:
        return None
    cleaned = arxiv_id.strip()
    cleaned = re.sub(r"^https?://arxiv\.org/(abs|pdf)/", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^arxiv:\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\.pdf$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"v\d+$", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip().lower() or None


def normalize_title(title: str | None) -> str:
    if not title:
        return ""
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def compute_canonical_id(
    doi: str | None = None,
    arxiv_id: str | None = None,
    pmid: str | None = None,
    s2_paper_id: str | None = None,
    title: str | None = None,
    year: int | None = None,
) -> str:
    ndoi = normalize_doi(doi)
    if ndoi:
        return f"doi:{ndoi}"
    narxiv = normalize_arxiv(arxiv_id)
    if narxiv:
        return f"arxiv:{narxiv}"
    if pmid and str(pmid).strip():
        return f"pmid:{str(pmid).strip()}"
    if s2_paper_id and s2_paper_id.strip():
        return f"s2:{s2_paper_id.strip()}"
    ntitle = normalize_title(title)
    yr = str(year or "")
    digest = hashlib.sha256(f"{ntitle}|{yr}".encode()).hexdigest()[:16]
    return f"title:{digest}"


class ScoreBreakdown(BaseModel):
    total: float = 0.0
    specter_sim: float = 0.0
    graph_signal: float = 0.0
    recency_impact: float = 0.0
    challenge_fit: float = 0.0
    oa_bonus: float = 0.0
    seed_bonus: float = 0.0
    primary_pillar: str = "unassigned"
    rationale: str = ""


class CanonicalPaper(BaseModel):
    canonical_id: str
    s2_paper_id: str | None = None
    corpus_id: int | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    pmid: str | None = None
    pmcid: str | None = None
    openalex_id: str | None = None
    url: str | None = None
    title: str = ""
    year: int | None = None
    publication_date: str | None = None
    venue: str | None = None
    citation_count: int = 0
    influential_citation_count: int = 0
    reference_count: int = 0
    abstract: str | None = None
    tldr: str | None = None
    is_open_access: bool = False
    open_access_pdf_url: str | None = None
    fields_of_study: list[str] = Field(default_factory=list)
    publication_types: list[str] = Field(default_factory=list)
    authors: list[str] = Field(default_factory=list)
    external_ids: dict[str, Any] = Field(default_factory=dict)
    embedding: list[float] | None = None
    bibtex: str | None = None
    sources: list[str] = Field(default_factory=list)
    pillars: list[str] = Field(default_factory=list)
    is_seed: bool = False
    seed_index: int | None = None
    score: ScoreBreakdown | None = None

    def merge_from(self, other: CanonicalPaper) -> CanonicalPaper:
        """Non-destructively merge metadata from another record representing the same paper."""
        self.s2_paper_id = self.s2_paper_id or other.s2_paper_id
        self.corpus_id = self.corpus_id or other.corpus_id
        self.doi = self.doi or other.doi
        self.arxiv_id = self.arxiv_id or other.arxiv_id
        self.pmid = self.pmid or other.pmid
        self.pmcid = self.pmcid or other.pmcid
        self.openalex_id = self.openalex_id or other.openalex_id
        self.url = self.url or other.url
        if len(other.title) > len(self.title):
            self.title = other.title
        self.year = self.year or other.year
        self.publication_date = self.publication_date or other.publication_date
        self.venue = self.venue or other.venue
        self.citation_count = max(self.citation_count, other.citation_count)
        self.influential_citation_count = max(
            self.influential_citation_count, other.influential_citation_count
        )
        self.reference_count = max(self.reference_count, other.reference_count)
        if other.abstract and (not self.abstract or len(other.abstract) > len(self.abstract)):
            self.abstract = other.abstract
        self.tldr = self.tldr or other.tldr
        self.is_open_access = self.is_open_access or other.is_open_access
        self.open_access_pdf_url = self.open_access_pdf_url or other.open_access_pdf_url
        self.fields_of_study = sorted(set(self.fields_of_study) | set(other.fields_of_study))
        self.publication_types = sorted(
            set(self.publication_types) | set(other.publication_types)
        )
        if len(other.authors) > len(self.authors):
            self.authors = other.authors
        merged_ext = dict(self.external_ids)
        for k, v in other.external_ids.items():
            if v is not None and k not in merged_ext:
                merged_ext[k] = v
        self.external_ids = merged_ext
        if self.embedding is None and other.embedding is not None:
            self.embedding = other.embedding
        self.bibtex = self.bibtex or other.bibtex
        self.sources = sorted(set(self.sources) | set(other.sources))
        self.pillars = sorted(set(self.pillars) | set(other.pillars))
        self.is_seed = self.is_seed or other.is_seed
        if self.seed_index is None and other.seed_index is not None:
            self.seed_index = other.seed_index
        return self

    def best_identifier(self) -> str:
        if self.doi:
            return f"DOI:{self.doi}"
        if self.arxiv_id:
            return f"ARXIV:{self.arxiv_id}"
        if self.pmcid:
            return f"PMCID:{self.pmcid}"
        if self.pmid:
            return f"PMID:{self.pmid}"
        if self.s2_paper_id:
            return self.s2_paper_id
        return self.canonical_id

    def has_accessible_fulltext(self) -> bool:
        return bool(self.open_access_pdf_url or self.arxiv_id or self.pmcid or self.is_open_access)

    def format_bibtex(self) -> str:
        if self.bibtex and self.bibtex.strip():
            return self.bibtex.strip()
        first_author = (self.authors[0].split()[-1] if self.authors else "Unknown").lower()
        first_author = re.sub(r"[^a-z0-9]", "", first_author) or "paper"
        yr = self.year or "nd"
        key_word = (normalize_title(self.title).split() or ["work"])[0]
        cite_key = f"{first_author}{yr}{key_word}"
        authors_str = " and ".join(self.authors) if self.authors else "Unknown"
        lines = [
            f"@article{{{cite_key},",
            f"  title = {{{self.title}}},",
            f"  author = {{{authors_str}}},",
        ]
        if self.year:
            lines.append(f"  year = {{{self.year}}},")
        if self.venue:
            lines.append(f"  journal = {{{self.venue}}},")
        if self.doi:
            lines.append(f"  doi = {{{self.doi}}},")
        if self.url:
            lines.append(f"  url = {{{self.url}}},")
        lines.append("}")
        return "\n".join(lines)


class CitationEdge(BaseModel):
    src_id: str
    dst_id: str
    edge_type: str  # "citation" (src cites dst) or "reference"
    is_influential: bool = False
    intents: list[str] = Field(default_factory=list)
    contexts: list[str] = Field(default_factory=list)


class TextSnippet(BaseModel):
    snippet_id: str
    paper_id: str
    corpus_id: int | None = None
    paper_title: str = ""
    query: str
    pillar: str = ""
    section: str | None = None
    snippet_kind: str | None = None
    text: str = ""
    score: float = 0.0


# ---- YAML Review Config Models ----


class SeedPaperConfig(BaseModel):
    index: int
    title: str
    doi: str | None = None
    year: int | None = None
    pillar: str
    snowball: bool = False


class S2BulkQueryConfig(BaseModel):
    query: str
    pillar: str
    sort: str = "citationCount:desc"
    year: str | None = None
    min_citation_count: int | None = None
    max_results: int = 40


class S2RelevanceQueryConfig(BaseModel):
    query: str
    pillar: str
    year: str | None = None
    limit: int = 25


class S2SnippetQueryConfig(BaseModel):
    query: str
    pillar: str
    limit: int = 10


class ExternalQueryConfig(BaseModel):
    query: str
    pillar: str
    max_results: int = 20
    sort_by: str | None = None


class PillarQuotaConfig(BaseModel):
    id: str
    name: str
    target_shortlist_count: int = 10
    positive_keywords: list[str] = Field(default_factory=list)
    negative_keywords: list[str] = Field(default_factory=list)


class SnowballConfig(BaseModel):
    max_citations_per_seed: int = 25
    max_references_per_seed: int = 20
    recommendations_per_pillar: int = 35
    enable_recommendations: bool = True


class ScoringConfig(BaseModel):
    weight_specter: float = 0.35
    weight_graph: float = 0.25
    weight_recency_impact: float = 0.18
    weight_challenge_fit: float = 0.17
    weight_oa: float = 0.05
    seed_bonus: float = 0.18
    max_candidates_to_enrich: int = 400
    shortlist_size: int = 38
    global_positive_keywords: list[str] = Field(default_factory=list)
    global_negative_keywords: list[str] = Field(default_factory=list)


class ReviewConfig(BaseModel):
    name: str
    description: str = ""
    cache_db: str = "data/cache/litpipe.sqlite"
    rate_limit_lock: str = "data/cache/.s2_rate.lock"
    min_interval_sec: float = 1.15
    output_dir: str = "data/corpus"
    pillars: list[PillarQuotaConfig] = Field(default_factory=list)
    seeds: list[SeedPaperConfig] = Field(default_factory=list)
    s2_bulk_queries: list[S2BulkQueryConfig] = Field(default_factory=list)
    s2_relevance_queries: list[S2RelevanceQueryConfig] = Field(default_factory=list)
    s2_snippet_queries: list[S2SnippetQueryConfig] = Field(default_factory=list)
    arxiv_queries: list[ExternalQueryConfig] = Field(default_factory=list)
    europepmc_queries: list[ExternalQueryConfig] = Field(default_factory=list)
    openalex_queries: list[ExternalQueryConfig] = Field(default_factory=list)
    snowball: SnowballConfig = Field(default_factory=SnowballConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
