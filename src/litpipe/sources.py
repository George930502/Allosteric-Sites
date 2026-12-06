"""Pluggable adapters wrapping installed Antigravity scientific-literature skill CLIs."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from litpipe.models import (
    CanonicalPaper,
    compute_canonical_id,
    normalize_arxiv,
    normalize_doi,
)

logger = logging.getLogger(__name__)

SKILLS_ROOT = Path(
    os.environ.get(
        "LITPIPE_SKILLS_ROOT",
        str(Path.home() / ".gemini/config/plugins/scientific-literature/skills"),
    )
)


def _stamp_license(workspace_root: Path, filename: str, notice_text: str) -> None:
    lic_dir = workspace_root / ".licenses"
    lic_dir.mkdir(parents=True, exist_ok=True)
    lic_path = lic_dir / filename
    if not lic_path.exists():
        ts = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        lic_path.write_text(f"{notice_text}\nRecorded: {ts}\n", encoding="utf-8")


def _query_hash(prefix: str, query: str, extra: str = "") -> str:
    h = hashlib.sha256(f"{prefix}|{query}|{extra}".encode()).hexdigest()[:12]
    return f"{prefix}_{h}.json"


class ArxivAdapter:
    """Wraps literature-search-arxiv/scripts/search_arxiv.py (enforces arXiv 1 req/3s rule)."""

    SCRIPT = SKILLS_ROOT / "literature_search_arxiv/scripts/search_arxiv.py"
    TERMS_NOTICE = (
        "arXiv API terms: https://info.arxiv.org/help/api/index.html — "
        "always check individual paper licenses for restrictions."
    )

    def __init__(self, workspace_root: Path, work_dir: Path) -> None:
        self.workspace_root = workspace_root
        self.work_dir = work_dir / "arxiv"
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def search(
        self,
        query: str,
        pillar: str,
        max_results: int = 20,
        sort_by: str = "relevance",
    ) -> list[CanonicalPaper]:
        _stamp_license(self.workspace_root, "literature_search_arxiv_LICENSE.txt", self.TERMS_NOTICE)
        out_file = self.work_dir / _query_hash("arxiv", query, f"{max_results}_{sort_by}")
        if not out_file.exists():
            cmd = [
                "uv",
                "run",
                str(self.SCRIPT),
                "--query",
                query,
                "--max_results",
                str(max_results),
                "--sort_by",
                sort_by,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=90, check=False)
            if res.returncode != 0 or not res.stdout.strip():
                logger.warning("arXiv adapter failed for %r: %s", query, res.stderr[:300])
                return []
            out_file.write_text(res.stdout, encoding="utf-8")

        try:
            data = json.loads(out_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []

        papers: list[CanonicalPaper] = []
        for item in data.get("papers") or []:
            arxiv_id = normalize_arxiv(item.get("id"))
            doi = normalize_doi(item.get("doi"))
            published = item.get("published") or ""
            year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else None
            title = (item.get("title") or "").strip().replace("\n", " ")
            cid = compute_canonical_id(doi=doi, arxiv_id=arxiv_id, title=title, year=year)
            papers.append(
                CanonicalPaper(
                    canonical_id=cid,
                    doi=doi,
                    arxiv_id=arxiv_id,
                    url=f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else None,
                    title=title,
                    year=year,
                    publication_date=published[:10] if len(published) >= 10 else None,
                    venue=item.get("journal_ref") or f"arXiv:{item.get('primary_category', 'preprint')}",
                    abstract=(item.get("summary") or "").strip(),
                    is_open_access=True,
                    open_access_pdf_url=item.get("pdf_url")
                    or (f"https://arxiv.org/pdf/{arxiv_id}.pdf" if arxiv_id else None),
                    authors=[str(a) for a in (item.get("authors") or [])],
                    external_ids={k: v for k, v in {"ArXiv": arxiv_id, "DOI": doi}.items() if v},
                    sources=["arxiv"],
                    pillars=[pillar],
                )
            )
        return papers


class EuropePMCAdapter:
    """Wraps literature-search-europepmc/scripts/europepmc_api.py (OA life-science literature)."""

    SCRIPT = SKILLS_ROOT / "literature_search_europepmc/scripts/europepmc_api.py"
    TERMS_NOTICE = (
        "Europe PMC terms: https://europepmc.org/ — "
        "always check individual paper licenses for restrictions."
    )

    def __init__(self, workspace_root: Path, work_dir: Path) -> None:
        self.workspace_root = workspace_root
        self.work_dir = work_dir / "europepmc"
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def search(
        self,
        query: str,
        pillar: str,
        max_results: int = 20,
        sort: str | None = "CITED desc",
    ) -> list[CanonicalPaper]:
        _stamp_license(
            self.workspace_root, "literature_search_europepmc_LICENSE.txt", self.TERMS_NOTICE
        )
        out_file = self.work_dir / _query_hash("epmc", query, f"{max_results}_{sort}")
        if not out_file.exists():
            cmd = [
                "uv",
                "run",
                str(self.SCRIPT),
                "search",
                query,
                "--max_results",
                str(max_results),
                "--output",
                str(out_file),
            ]
            if sort:
                cmd.extend(["--sort", sort])
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=90, check=False)
            if res.returncode != 0 or not out_file.exists():
                logger.warning("EuropePMC adapter failed for %r: %s", query, res.stderr[:300])
                return []

        try:
            data = json.loads(out_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []

        papers: list[CanonicalPaper] = []
        for item in data.get("results") or []:
            doi = normalize_doi(item.get("doi"))
            pmid = str(item.get("pmid")) if item.get("pmid") else None
            pmcid = str(item.get("pmcid")) if item.get("pmcid") else None
            year_raw = item.get("pubYear")
            year = int(year_raw) if year_raw and str(year_raw).isdigit() else None
            title = (item.get("title") or "").strip().rstrip(".")
            cid = compute_canonical_id(doi=doi, pmid=pmid, title=title, year=year)
            author_str = item.get("authorString") or ""
            authors = [a.strip() for a in author_str.split(",") if a.strip()]
            oa_url = (
                f"https://europepmc.org/articles/{pmcid}?pdf=render" if pmcid else None
            )
            papers.append(
                CanonicalPaper(
                    canonical_id=cid,
                    doi=doi,
                    pmid=pmid,
                    pmcid=pmcid,
                    url=(
                        f"https://europepmc.org/article/PMC/{pmcid}"
                        if pmcid
                        else (f"https://doi.org/{doi}" if doi else None)
                    ),
                    title=title,
                    year=year,
                    venue=item.get("journalTitle"),
                    citation_count=int(item.get("citedByCount") or 0),
                    abstract=item.get("abstractText"),
                    is_open_access=True,
                    open_access_pdf_url=oa_url,
                    authors=authors,
                    external_ids={
                        k: v
                        for k, v in {"DOI": doi, "PubMed": pmid, "PubMedCentral": pmcid}.items()
                        if v
                    },
                    sources=["europepmc"],
                    pillars=[pillar],
                )
            )
        return papers


class OpenAlexAdapter:
    """Wraps literature-search-openalex/scripts/openalex_cli.py."""

    SCRIPT = SKILLS_ROOT / "literature_search_openalex/scripts/openalex_cli.py"
    TERMS_NOTICE = (
        "OpenAlex terms: https://help.openalex.org/ — "
        "always check individual paper licenses for restrictions."
    )

    def __init__(self, workspace_root: Path, work_dir: Path) -> None:
        self.workspace_root = workspace_root
        self.work_dir = work_dir / "openalex"
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def search(
        self,
        query: str,
        pillar: str,
        max_results: int = 15,
        sort: str = "cited_by_count:desc",
    ) -> list[CanonicalPaper]:
        _stamp_license(
            self.workspace_root, "literature_search_openalex_LICENSE.txt", self.TERMS_NOTICE
        )
        out_file = self.work_dir / _query_hash("oa", query, f"{max_results}_{sort}")
        if not out_file.exists():
            cmd = [
                "uv",
                "run",
                str(self.SCRIPT),
                "filter",
                "works",
                "--search",
                query,
                "--sort",
                sort,
                "--per-page",
                str(min(max_results, 50)),
                "--select",
                "id,doi,display_name,publication_year,cited_by_count,open_access,primary_location,authorships",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=90, check=False)
            if res.returncode != 0 or not res.stdout.strip():
                logger.warning("OpenAlex adapter failed for %r: %s", query, res.stderr[:300])
                return []
            out_file.write_text(res.stdout, encoding="utf-8")

        try:
            data = json.loads(out_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []

        papers: list[CanonicalPaper] = []
        for item in data.get("results") or []:
            doi = normalize_doi(item.get("doi"))
            oa_id_raw = item.get("id") or ""
            oa_id = oa_id_raw.rsplit("/", 1)[-1] if oa_id_raw else None
            year = item.get("publication_year")
            title = (item.get("display_name") or "").strip()
            cid = compute_canonical_id(doi=doi, title=title, year=year)
            oa_info = item.get("open_access") or {}
            prim_loc = item.get("primary_location") or {}
            source_obj = prim_loc.get("source") or {}
            authors = [
                (a.get("author") or {}).get("display_name", "").strip()
                for a in (item.get("authorships") or [])
                if isinstance(a, dict) and (a.get("author") or {}).get("display_name")
            ]
            papers.append(
                CanonicalPaper(
                    canonical_id=cid,
                    doi=doi,
                    openalex_id=oa_id,
                    url=oa_id_raw or (f"https://doi.org/{doi}" if doi else None),
                    title=title,
                    year=int(year) if isinstance(year, int) else None,
                    venue=source_obj.get("display_name") if isinstance(source_obj, dict) else None,
                    citation_count=int(item.get("cited_by_count") or 0),
                    is_open_access=bool(oa_info.get("is_oa")),
                    open_access_pdf_url=prim_loc.get("pdf_url") or oa_info.get("oa_url"),
                    authors=authors,
                    external_ids={k: v for k, v in {"DOI": doi, "OpenAlex": oa_id}.items() if v},
                    sources=["openalex"],
                    pillars=[pillar],
                )
            )
        return papers


class PaperFinderAdapter:
    """Prepares TargetPaper JSON and invokes paper-finder/scripts/get_papers.py (for Stage 5)."""

    SCRIPT = SKILLS_ROOT / "paper_finder/scripts/get_papers.py"

    @staticmethod
    def build_target_list(
        papers: list[CanonicalPaper],
        content_needed: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        needed = content_needed or ["fulltext_any", "fulltext_pdf"]
        targets: list[dict[str, Any]] = []
        for p in papers:
            entry: dict[str, Any] = {"content_needed": needed}
            if p.doi:
                entry["doi"] = p.doi
            if p.arxiv_id:
                entry["arxiv"] = p.arxiv_id
            if p.pmcid:
                entry["pmcid"] = p.pmcid
            if p.pmid:
                entry["pmid"] = p.pmid
            if p.openalex_id:
                entry["openalex"] = p.openalex_id
            if p.title:
                entry["title"] = p.title
            for pref in ("doi", "arxiv", "pmcid", "pmid", "openalex", "title"):
                if pref in entry:
                    entry["name_by"] = pref
                    break
            targets.append(entry)
        return targets


class PaperProcessingAdapter:
    """Invokes paper-processing/scripts/process_paper.py on a downloaded paper directory (Stage 5)."""

    SCRIPT = SKILLS_ROOT / "paper_processing/scripts/process_paper.py"

    @classmethod
    def process_directory(cls, paper_dir: Path, output_dir: Path | None = None) -> int:
        out = output_dir or (paper_dir / "processed")
        cmd = [
            "uv",
            "run",
            str(cls.SCRIPT),
            "--paper_dir",
            str(paper_dir),
            "--output_dir",
            str(out),
        ]
        res = subprocess.run(cmd, check=False)
        return res.returncode
