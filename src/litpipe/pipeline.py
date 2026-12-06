"""Multi-stage systematic literature review pipeline: discovery, snowballing, ranking, and export."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from litpipe.cache import SQLiteCache
from litpipe.models import (
    CanonicalPaper,
    CitationEdge,
    PillarQuotaConfig,
    ReviewConfig,
    ScoreBreakdown,
    TextSnippet,
    compute_canonical_id,
    normalize_doi,
)
from litpipe.rate_limit import GlobalRateLimiter
from litpipe.s2_client import (
    S2_BASE_PAPER_FIELDS,
    S2_EDGE_FIELDS,
    S2_ENRICHED_PAPER_FIELDS,
    SemanticScholarClient,
    SemanticScholarError,
    parse_s2_paper,
)
from litpipe.sources import ArxivAdapter, EuropePMCAdapter, OpenAlexAdapter

logger = logging.getLogger(__name__)


def load_review_config(path: str | Path) -> ReviewConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return ReviewConfig.model_validate(raw)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0 or va.shape != vb.shape:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


class ReviewPipeline:
    """Orchestrates seed resolution, multi-source discovery, snowballing, SPECTER2 scoring, and exports."""

    def __init__(
        self,
        config: ReviewConfig,
        workspace_root: Path | None = None,
        s2_client: SemanticScholarClient | None = None,
    ) -> None:
        self.config = config
        self.workspace_root = (workspace_root or Path.cwd()).resolve()
        self.cache = SQLiteCache(self.workspace_root / config.cache_db)
        self.rate_limiter = GlobalRateLimiter(
            self.workspace_root / config.rate_limit_lock,
            min_interval_sec=config.min_interval_sec,
        )
        self._owns_client = s2_client is None
        self.s2 = s2_client or SemanticScholarClient(
            rate_limiter=self.rate_limiter,
            cache=self.cache,
        )
        adapter_dir = self.workspace_root / "data/cache/adapters"
        self.arxiv = ArxivAdapter(self.workspace_root, adapter_dir)
        self.epmc = EuropePMCAdapter(self.workspace_root, adapter_dir)
        self.openalex = OpenAlexAdapter(self.workspace_root, adapter_dir)
        self.raw_hits_by_source: Counter[str] = Counter()
        self.warnings: list[str] = []

    def close(self) -> None:
        if self._owns_client:
            self.s2.close()
        self.cache.close()

    # ---------------- Stage A: Seed Resolution ----------------

    def resolve_seeds(self) -> list[CanonicalPaper]:
        logger.info("Resolving %d seed papers via S2 batch...", len(self.config.seeds))
        doi_seeds = [s for s in self.config.seeds if s.doi]
        query_ids = [f"DOI:{normalize_doi(s.doi)}" for s in doi_seeds]
        batch_res = self.s2.get_papers_batch(query_ids, fields=S2_ENRICHED_PAPER_FIELDS)

        resolved: list[CanonicalPaper] = []
        missing_seeds = []
        for seed, raw in zip(doi_seeds, batch_res):
            paper = parse_s2_paper(raw, source_tag="s2_seed", pillar=seed.pillar) if raw else None
            if paper is None:
                missing_seeds.append(seed)
                continue
            paper.is_seed = True
            paper.seed_index = seed.index
            saved = self.cache.upsert_paper(paper)
            resolved.append(saved)
            self.raw_hits_by_source["s2_seed"] += 1

        # Fallback title match for any DOI not resolved in batch
        for seed in missing_seeds + [s for s in self.config.seeds if not s.doi]:
            try:
                raw = self.s2.match_paper(seed.title, fields=S2_BASE_PAPER_FIELDS)
            except SemanticScholarError as exc:
                self.warnings.append(f"Seed match failed for #{seed.index}: {exc}")
                raw = None
            if raw and raw.get("paperId"):
                full = self.s2.get_paper(raw["paperId"], fields=S2_ENRICHED_PAPER_FIELDS) or raw
                paper = parse_s2_paper(full, source_tag="s2_seed", pillar=seed.pillar)
                if paper:
                    paper.is_seed = True
                    paper.seed_index = seed.index
                    resolved.append(self.cache.upsert_paper(paper))
                    self.raw_hits_by_source["s2_seed"] += 1
            else:
                self.warnings.append(f"Seed #{seed.index} ({seed.doi or seed.title}) unresolved in S2")
        return resolved

    # ---------------- Stage B: Multi-Source Discovery ----------------

    def run_s2_searches(self) -> None:
        for q in self.config.s2_bulk_queries:
            try:
                rows = self.s2.search_papers_bulk(
                    query=q.query,
                    fields=S2_BASE_PAPER_FIELDS,
                    sort=q.sort,
                    year=q.year,
                    min_citation_count=q.min_citation_count,
                    max_results=q.max_results,
                )
            except SemanticScholarError as exc:
                self.warnings.append(f"S2 bulk query failed ({q.pillar}): {exc}")
                continue
            for raw in rows:
                p = parse_s2_paper(raw, source_tag="s2_bulk", pillar=q.pillar)
                if p:
                    self.cache.upsert_paper(p)
                    self.raw_hits_by_source["s2_bulk"] += 1

        for q in self.config.s2_relevance_queries:
            try:
                res = self.s2.search_papers(
                    query=q.query,
                    fields=S2_BASE_PAPER_FIELDS,
                    limit=q.limit,
                    year=q.year,
                )
            except SemanticScholarError as exc:
                self.warnings.append(f"S2 relevance query failed ({q.pillar}): {exc}")
                continue
            for raw in res.get("data") or []:
                p = parse_s2_paper(raw, source_tag="s2_search", pillar=q.pillar)
                if p:
                    self.cache.upsert_paper(p)
                    self.raw_hits_by_source["s2_search"] += 1

        snippet_corpus_ids: list[tuple[int, str]] = []
        for q in self.config.s2_snippet_queries:
            try:
                items = self.s2.search_snippets(query=q.query, limit=q.limit)
            except SemanticScholarError as exc:
                self.warnings.append(f"S2 snippet query failed ({q.pillar}): {exc}")
                continue
            for idx, item in enumerate(items):
                paper_info = item.get("paper") or {}
                snip_info = item.get("snippet") or {}
                corpus_id = paper_info.get("corpusId")
                title = (paper_info.get("title") or "").strip()
                text = (snip_info.get("text") or "").strip()
                if not text:
                    continue
                sid = hashlib.sha256(
                    f"{q.query}|{corpus_id}|{idx}|{text[:80]}".encode()
                ).hexdigest()[:16]
                pid = f"CorpusId:{corpus_id}" if corpus_id else compute_canonical_id(title=title)
                self.cache.upsert_snippet(
                    TextSnippet(
                        snippet_id=sid,
                        paper_id=pid,
                        corpus_id=int(corpus_id) if corpus_id else None,
                        paper_title=title,
                        query=q.query,
                        pillar=q.pillar,
                        section=snip_info.get("section"),
                        snippet_kind=snip_info.get("snippetKind"),
                        text=text,
                        score=float(item.get("score") or 0.0),
                    )
                )
                self.raw_hits_by_source["s2_snippet"] += 1
                if corpus_id:
                    snippet_corpus_ids.append((int(corpus_id), q.pillar))

        # Resolve snippet corpus IDs into canonical papers via single batch call
        if snippet_corpus_ids:
            pillar_by_cid: dict[int, set[str]] = defaultdict(set)
            for cid, pil in snippet_corpus_ids:
                pillar_by_cid[cid].add(pil)
            unique_cids = list(pillar_by_cid.keys())
            try:
                batch = self.s2.get_papers_batch(
                    [f"CorpusId:{c}" for c in unique_cids], fields=S2_BASE_PAPER_FIELDS
                )
                for cid, raw in zip(unique_cids, batch):
                    if not raw:
                        continue
                    for pil in pillar_by_cid[cid]:
                        p = parse_s2_paper(raw, source_tag="s2_snippet", pillar=pil)
                        if p:
                            self.cache.upsert_paper(p)
            except SemanticScholarError as exc:
                self.warnings.append(f"Snippet CorpusId batch resolution failed: {exc}")

    def run_external_adapters(self) -> None:
        for q in self.config.arxiv_queries:
            papers = self.arxiv.search(
                query=q.query,
                pillar=q.pillar,
                max_results=q.max_results,
                sort_by=q.sort_by or "relevance",
            )
            for p in papers:
                self.cache.upsert_paper(p)
                self.raw_hits_by_source["arxiv"] += 1

        for q in self.config.europepmc_queries:
            papers = self.epmc.search(
                query=q.query,
                pillar=q.pillar,
                max_results=q.max_results,
                sort=q.sort_by or "CITED desc",
            )
            for p in papers:
                self.cache.upsert_paper(p)
                self.raw_hits_by_source["europepmc"] += 1

        for q in self.config.openalex_queries:
            papers = self.openalex.search(
                query=q.query,
                pillar=q.pillar,
                max_results=q.max_results,
                sort=q.sort_by or "cited_by_count:desc",
            )
            for p in papers:
                self.cache.upsert_paper(p)
                self.raw_hits_by_source["openalex"] += 1

    # ---------------- Stage C: Snowballing & SPECTER2 Recommendations ----------------

    def run_snowball_and_recommendations(self) -> None:
        papers = self.cache.list_papers()
        seed_by_index = {p.seed_index: p for p in papers if p.is_seed and p.seed_index is not None}
        snowball_seeds = [
            (cfg, seed_by_index[cfg.index])
            for cfg in self.config.seeds
            if cfg.snowball and cfg.index in seed_by_index and seed_by_index[cfg.index].s2_paper_id
        ]

        for cfg, seed_paper in snowball_seeds:
            assert seed_paper.s2_paper_id is not None
            # Forward citations
            try:
                cits = self.s2.get_paper_citations(
                    seed_paper.s2_paper_id,
                    fields=S2_EDGE_FIELDS,
                    max_results=self.config.snowball.max_citations_per_seed,
                )
            except SemanticScholarError as exc:
                self.warnings.append(f"Citations failed for seed #{cfg.index}: {exc}")
                cits = []
            for item in cits:
                cp_raw = item.get("citingPaper")
                cp = parse_s2_paper(cp_raw, source_tag="s2_citation", pillar=cfg.pillar)
                if cp:
                    saved = self.cache.upsert_paper(cp)
                    self.raw_hits_by_source["s2_citation"] += 1
                    self.cache.upsert_edge(
                        CitationEdge(
                            src_id=saved.canonical_id,
                            dst_id=seed_paper.canonical_id,
                            edge_type="citation",
                            is_influential=bool(item.get("isInfluential")),
                            intents=[str(x) for x in (item.get("intents") or [])],
                            contexts=[str(x) for x in (item.get("contexts") or [])[:3]],
                        )
                    )

            # Backward references
            try:
                refs = self.s2.get_paper_references(
                    seed_paper.s2_paper_id,
                    fields=S2_EDGE_FIELDS,
                    max_results=self.config.snowball.max_references_per_seed,
                )
            except SemanticScholarError as exc:
                self.warnings.append(f"References failed for seed #{cfg.index}: {exc}")
                refs = []
            for item in refs:
                rp_raw = item.get("citedPaper")
                rp = parse_s2_paper(rp_raw, source_tag="s2_reference", pillar=cfg.pillar)
                if rp:
                    saved = self.cache.upsert_paper(rp)
                    self.raw_hits_by_source["s2_reference"] += 1
                    self.cache.upsert_edge(
                        CitationEdge(
                            src_id=seed_paper.canonical_id,
                            dst_id=saved.canonical_id,
                            edge_type="reference",
                            is_influential=bool(item.get("isInfluential")),
                            intents=[str(x) for x in (item.get("intents") or [])],
                            contexts=[str(x) for x in (item.get("contexts") or [])[:3]],
                        )
                    )

        # Multi-seed SPECTER2 Recommendations per pillar
        if self.config.snowball.enable_recommendations:
            all_papers = self.cache.list_papers()
            for pillar_cfg in self.config.pillars:
                pos_ids = [
                    p.s2_paper_id
                    for p in all_papers
                    if p.s2_paper_id and pillar_cfg.id in p.pillars and p.is_seed
                ]
                # If a pillar has few seeds (e.g. P2 or P4), also include top non-seed S2 hits
                if len(pos_ids) < 3:
                    extra = sorted(
                        [
                            p
                            for p in all_papers
                            if p.s2_paper_id
                            and pillar_cfg.id in p.pillars
                            and p.s2_paper_id not in pos_ids
                        ],
                        key=lambda x: (len(x.sources), x.citation_count),
                        reverse=True,
                    )
                    for p in extra[: 4 - len(pos_ids)]:
                        if p.s2_paper_id:
                            pos_ids.append(p.s2_paper_id)
                if not pos_ids:
                    continue
                try:
                    recs = self.s2.recommend_from_lists(
                        positive_paper_ids=pos_ids[:5],
                        negative_paper_ids=[],
                        fields=S2_BASE_PAPER_FIELDS,
                        limit=self.config.snowball.recommendations_per_pillar,
                    )
                except SemanticScholarError as exc:
                    self.warnings.append(f"Recommendations failed for {pillar_cfg.id}: {exc}")
                    continue
                for raw in recs:
                    p = parse_s2_paper(raw, source_tag="s2_recommend", pillar=pillar_cfg.id)
                    if p:
                        self.cache.upsert_paper(p)
                        self.raw_hits_by_source["s2_recommend"] += 1

    # ---------------- Stage D: Batch Enrichment ----------------

    def enrich_candidates(self) -> None:
        """Batch-enrich top candidates with tldr, embedding.specter_v2, and BibTeX."""
        papers = self.cache.list_papers()
        need_enrich = [
            p
            for p in papers
            if (p.embedding is None or p.tldr is None or p.bibtex is None)
            and (p.s2_paper_id or p.doi or p.arxiv_id or p.pmid)
        ]
        # Prioritize seeds, multi-source hits, recent papers, and higher-cited hits
        need_enrich.sort(
            key=lambda p: (
                1 if p.is_seed else 0,
                len(p.sources),
                1 if (p.year or 0) >= 2022 else 0,
                p.citation_count,
            ),
            reverse=True,
        )
        to_enrich = need_enrich[: self.config.scoring.max_candidates_to_enrich]
        if not to_enrich:
            return

        lookup_ids: list[str] = []
        for p in to_enrich:
            if p.s2_paper_id:
                lookup_ids.append(p.s2_paper_id)
            elif p.doi:
                lookup_ids.append(f"DOI:{p.doi}")
            elif p.arxiv_id:
                lookup_ids.append(f"ARXIV:{p.arxiv_id}")
            elif p.pmid:
                lookup_ids.append(f"PMID:{p.pmid}")

        try:
            enriched_rows = self.s2.get_papers_batch(lookup_ids, fields=S2_ENRICHED_PAPER_FIELDS)
        except SemanticScholarError as exc:
            self.warnings.append(f"Batch enrichment failed: {exc}")
            return

        for orig, raw in zip(to_enrich, enriched_rows):
            if not raw:
                continue
            parsed = parse_s2_paper(raw, source_tag="s2_enriched")
            if parsed:
                # Preserve existing sources/pillars/seed flags via merge
                orig.merge_from(parsed)
                self.cache.upsert_paper(orig)

    # ---------------- Stage E: Scoring, Shortlisting & Export ----------------

    def score_and_shortlist(self) -> tuple[list[CanonicalPaper], list[CanonicalPaper]]:
        papers = self.cache.list_papers()
        edges = self.cache.list_edges()
        cfg = self.config.scoring
        pillar_map: dict[str, PillarQuotaConfig] = {p.id: p for p in self.config.pillars}

        # Build graph connectivity stats
        edge_neighbors: dict[str, int] = Counter()
        influential_links: dict[str, int] = Counter()
        seed_ids = {p.canonical_id for p in papers if p.is_seed}
        for e in edges:
            if e.src_id in seed_ids:
                edge_neighbors[e.dst_id] += 1
                if e.is_influential:
                    influential_links[e.dst_id] += 1
            if e.dst_id in seed_ids:
                edge_neighbors[e.src_id] += 1
                if e.is_influential:
                    influential_links[e.src_id] += 1

        # Build SPECTER2 pillar reference embeddings (from seeds + top multi-source papers with embeddings)
        pillar_ref_embs: dict[str, list[list[float]]] = defaultdict(list)
        all_seed_embs: list[list[float]] = []
        for p in papers:
            if p.embedding is not None and p.is_seed:
                all_seed_embs.append(p.embedding)
                for pil in p.pillars:
                    pillar_ref_embs[pil].append(p.embedding)
        for pil_cfg in self.config.pillars:
            if len(pillar_ref_embs[pil_cfg.id]) < 2:
                extras = [
                    p.embedding
                    for p in papers
                    if p.embedding is not None and pil_cfg.id in p.pillars
                ]
                pillar_ref_embs[pil_cfg.id].extend(extras[:5])

        # Compute score breakdown for each paper
        scored: list[CanonicalPaper] = []
        for p in papers:
            text_blob = f"{p.title} {p.abstract or ''} {p.tldr or ''}".lower()

            # Determine best primary pillar
            best_pillar = p.pillars[0] if p.pillars else "P1"
            best_pillar_fit = -1.0
            for pil_cfg in self.config.pillars:
                pos_hits = sum(1 for kw in pil_cfg.positive_keywords if kw.lower() in text_blob)
                neg_hits = sum(1 for kw in pil_cfg.negative_keywords if kw.lower() in text_blob)
                assigned_boost = 1.5 if pil_cfg.id in p.pillars else 0.0
                fit = pos_hits - 0.5 * neg_hits + assigned_boost
                if fit > best_pillar_fit:
                    best_pillar_fit = fit
                    best_pillar = pil_cfg.id

            # 1. SPECTER2 similarity (0..1)
            specter_sim = 0.0
            if p.embedding is not None:
                refs = pillar_ref_embs.get(best_pillar) or all_seed_embs
                if refs:
                    sims = sorted((cosine_similarity(p.embedding, r) for r in refs), reverse=True)
                    top_k = sims[:3]
                    specter_sim = max(0.0, min(1.0, float(sum(top_k) / len(top_k))))

            # 2. Graph & multi-source provenance signal (0..1)
            unique_sources = {s for s in p.sources if s != "s2_enriched"}
            src_score = min(1.0, (len(unique_sources) - 1) * 0.35 + (0.25 if "s2_recommend" in unique_sources else 0.0))
            edge_score = min(1.0, edge_neighbors[p.canonical_id] * 0.25 + influential_links[p.canonical_id] * 0.35)
            graph_signal = min(1.0, max(src_score, edge_score, 0.5 * (src_score + edge_score)))

            # 3. Recency-adjusted citation impact (0..1)
            weighted_cites = p.citation_count + 3 * p.influential_citation_count
            cite_norm = min(1.0, math.log1p(weighted_cites) / math.log1p(1500))
            yr = p.year or 2018
            recency_boost = 0.35 if yr >= 2024 else (0.25 if yr >= 2022 else (0.12 if yr >= 2019 else 0.0))
            recency_impact = min(1.0, cite_norm * 0.75 + recency_boost)

            # 4. Challenge constraint & pillar keyword fit (0..1)
            pil_cfg = pillar_map.get(best_pillar)
            pos_kws = list(cfg.global_positive_keywords) + (pil_cfg.positive_keywords if pil_cfg else [])
            neg_kws = list(cfg.global_negative_keywords) + (pil_cfg.negative_keywords if pil_cfg else [])
            pos_count = sum(1 for kw in set(pos_kws) if kw.lower() in text_blob)
            neg_count = sum(1 for kw in set(neg_kws) if kw.lower() in text_blob)
            challenge_fit = max(0.0, min(1.0, (pos_count / 6.0) - 0.12 * neg_count))

            # 5. Open-access availability tie-breaker (0..1)
            oa_bonus = 1.0 if p.has_accessible_fulltext() else 0.0

            # 6. Seed bonus
            seed_bonus = cfg.seed_bonus if p.is_seed else 0.0

            total = (
                cfg.weight_specter * specter_sim
                + cfg.weight_graph * graph_signal
                + cfg.weight_recency_impact * recency_impact
                + cfg.weight_challenge_fit * challenge_fit
                + cfg.weight_oa * oa_bonus
                + seed_bonus
            )

            reasons: list[str] = []
            if p.is_seed:
                reasons.append(f"Challenge Seed #{p.seed_index}")
            if specter_sim >= 0.72:
                reasons.append(f"High SPECTER2 sim ({specter_sim:.2f})")
            if influential_links[p.canonical_id] > 0:
                reasons.append(f"{influential_links[p.canonical_id]} influential seed link(s)")
            elif edge_neighbors[p.canonical_id] > 0:
                reasons.append(f"{edge_neighbors[p.canonical_id]} citation-graph link(s)")
            if len(unique_sources) >= 2:
                reasons.append(f"Multi-source ({', '.join(sorted(unique_sources))})")
            elif "s2_recommend" in unique_sources:
                reasons.append("S2 Recommendations")
            if yr >= 2023:
                reasons.append(f"Frontier ({yr})")
            if not reasons:
                reasons.append(f"Matched {', '.join(sorted(unique_sources))}")

            p.score = ScoreBreakdown(
                total=round(total, 4),
                specter_sim=round(specter_sim, 4),
                graph_signal=round(graph_signal, 4),
                recency_impact=round(recency_impact, 4),
                challenge_fit=round(challenge_fit, 4),
                oa_bonus=round(oa_bonus, 4),
                seed_bonus=round(seed_bonus, 4),
                primary_pillar=best_pillar,
                rationale="; ".join(reasons),
            )
            self.cache.upsert_paper(p)
            scored.append(p)

        scored.sort(key=lambda x: x.score.total if x.score else 0.0, reverse=True)

        # Pillar-balanced shortlist selection
        shortlist: list[CanonicalPaper] = []
        picked_ids: set[str] = set()
        for pil_cfg in self.config.pillars:
            pil_candidates = [
                p
                for p in scored
                if p.score
                and p.score.primary_pillar == pil_cfg.id
                and p.canonical_id not in picked_ids
                and p.title
            ]
            # Filter out obvious off-topic context-only seeds (like Eroom's Law or generic Qiskit paper)
            # unless needed
            for p in pil_candidates[: pil_cfg.target_shortlist_count]:
                shortlist.append(p)
                picked_ids.add(p.canonical_id)

        # Fill remaining slots up to shortlist_size by overall score
        for p in scored:
            if len(shortlist) >= cfg.shortlist_size:
                break
            if p.canonical_id not in picked_ids and p.title:
                shortlist.append(p)
                picked_ids.add(p.canonical_id)

        return scored, shortlist

    def export_outputs(
        self,
        candidates: list[CanonicalPaper],
        shortlist: list[CanonicalPaper],
    ) -> dict[str, Any]:
        out_dir = self.workspace_root / self.config.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        def slim_dict(p: CanonicalPaper) -> dict[str, Any]:
            d = p.model_dump(exclude={"embedding"})
            d["has_embedding"] = p.embedding is not None
            d["has_accessible_fulltext"] = p.has_accessible_fulltext()
            return d

        (out_dir / "candidates.json").write_text(
            json.dumps([slim_dict(p) for p in candidates], indent=2), encoding="utf-8"
        )
        (out_dir / "shortlist.json").write_text(
            json.dumps([slim_dict(p) for p in shortlist], indent=2), encoding="utf-8"
        )
        (out_dir / "references.bib").write_text(
            "\n\n".join(p.format_bibtex() for p in shortlist) + "\n", encoding="utf-8"
        )
        (out_dir / "paper_ids.txt").write_text(
            "\n".join(p.best_identifier() for p in shortlist) + "\n", encoding="utf-8"
        )

        # Human-readable Markdown shortlist grouped by pillar
        pillar_names = {p.id: p.name for p in self.config.pillars}
        md_lines = [
            f"# Candidate Shortlist — {self.config.name}",
            "",
            f"- **Total Deduplicated Candidates:** {len(candidates)}",
            f"- **Shortlisted Core Papers:** {len(shortlist)}",
            f"- **Open-Access / Direct Full-Text Available (Shortlist):** {sum(1 for p in shortlist if p.has_accessible_fulltext())}/{len(shortlist)}",
            "",
        ]
        by_pillar: dict[str, list[CanonicalPaper]] = defaultdict(list)
        for p in shortlist:
            pil = p.score.primary_pillar if p.score else "other"
            by_pillar[pil].append(p)

        idx = 1
        for pil_cfg in self.config.pillars:
            group = by_pillar.get(pil_cfg.id, [])
            md_lines.append(f"## {pil_cfg.id}: {pillar_names.get(pil_cfg.id, pil_cfg.id)} ({len(group)} papers)")
            md_lines.append("")
            md_lines.append("| # | Title & Authors | Year | Cites | OA | Score | Rationale / TLDR |")
            md_lines.append("| :-: | :--- | :-: | :-: | :-: | :-: | :--- |")
            for p in group:
                auth = f"{p.authors[0]} et al." if len(p.authors) > 1 else (p.authors[0] if p.authors else "Unknown")
                title_clean = p.title.replace("|", "\\|")
                link = f"[{title_clean}]({p.url})" if p.url else title_clean
                oa = "Yes" if p.has_accessible_fulltext() else "No"
                sc = f"{p.score.total:.3f}" if p.score else "0.000"
                tldr = (p.tldr or "").replace("|", "\\|").replace("\n", " ")
                rat = (p.score.rationale if p.score else "").replace("|", "\\|")
                note = f"{rat}" + (f" — *TLDR:* {tldr[:180]}" if tldr else "")
                md_lines.append(f"| {idx} | {link} ({auth}) | {p.year or '—'} | {p.citation_count} | {oa} | {sc} | {note} |")
                idx += 1
            md_lines.append("")

        (out_dir / "shortlist.md").write_text("\n".join(md_lines), encoding="utf-8")

        # Pipeline statistics
        source_counts: Counter[str] = Counter()
        pillar_counts: Counter[str] = Counter()
        for p in candidates:
            for s in p.sources:
                if s != "s2_enriched":
                    source_counts[s] += 1
            if p.score:
                pillar_counts[p.score.primary_pillar] += 1

        shortlist_pillar_counts = Counter(
            p.score.primary_pillar for p in shortlist if p.score
        )
        stats = {
            "config_name": self.config.name,
            "deduplicated_candidates": len(candidates),
            "shortlist_count": len(shortlist),
            "seeds_resolved": sum(1 for p in candidates if p.is_seed),
            "seeds_configured": len(self.config.seeds),
            "raw_hits_by_source": dict(self.raw_hits_by_source),
            "unique_papers_by_source": dict(source_counts),
            "candidates_by_pillar": dict(pillar_counts),
            "shortlist_by_pillar": dict(shortlist_pillar_counts),
            "candidates_with_embeddings": sum(1 for p in candidates if p.embedding is not None),
            "shortlist_oa_available": sum(1 for p in shortlist if p.has_accessible_fulltext()),
            "sqlite_counts": self.cache.stats(),
            "s2_metrics": dict(self.s2.metrics),
            "warnings": self.warnings,
        }
        (out_dir / "pipeline_stats.json").write_text(
            json.dumps(stats, indent=2), encoding="utf-8"
        )
        return stats

    def run_discover(self) -> dict[str, Any]:
        self.resolve_seeds()
        self.run_s2_searches()
        self.run_external_adapters()
        self.run_snowball_and_recommendations()
        self.enrich_candidates()
        candidates, shortlist = self.score_and_shortlist()
        return self.export_outputs(candidates, shortlist)

    def run_export_only(self) -> dict[str, Any]:
        candidates, shortlist = self.score_and_shortlist()
        return self.export_outputs(candidates, shortlist)
