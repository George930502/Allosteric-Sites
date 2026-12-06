"""Tests for deduplication, SPECTER2 cosine scoring, pillar-balanced shortlisting, and export."""

from __future__ import annotations

import json
from pathlib import Path

from litpipe.models import (
    CanonicalPaper,
    CitationEdge,
    PillarQuotaConfig,
    ReviewConfig,
    ScoringConfig,
    compute_canonical_id,
)
from litpipe.pipeline import ReviewPipeline, cosine_similarity


def test_canonical_id_normalization() -> None:
    a = compute_canonical_id(doi="https://doi.org/10.1038/NATURE13001.")
    b = compute_canonical_id(doi="DOI:10.1038/nature13001")
    assert a == b == "doi:10.1038/nature13001"
    c = compute_canonical_id(arxiv_id="https://arxiv.org/abs/2405.08810v2")
    d = compute_canonical_id(arxiv_id="arXiv:2405.08810")
    assert c == d == "arxiv:2405.08810"


def test_cosine_similarity_and_pillar_shortlist(tmp_path: Path) -> None:
    assert abs(cosine_similarity([1.0, 0.0], [1.0, 0.0]) - 1.0) < 1e-6
    assert abs(cosine_similarity([1.0, 0.0], [0.0, 1.0])) < 1e-6

    cfg = ReviewConfig(
        name="Unit Test Review",
        cache_db="cache.sqlite",
        rate_limit_lock="rate.lock",
        output_dir="out",
        pillars=[
            PillarQuotaConfig(id="P1", name="ENM", target_shortlist_count=2, positive_keywords=["elastic network", "allostery"]),
            PillarQuotaConfig(id="P2", name="Quantum", target_shortlist_count=2, positive_keywords=["quantum walk", "oscillator"]),
        ],
        scoring=ScoringConfig(shortlist_size=4),
    )
    pipe = ReviewPipeline(cfg, workspace_root=tmp_path)
    try:
        # Seed papers with embeddings
        pipe.cache.upsert_paper(
            CanonicalPaper(
                canonical_id="doi:10.1/p1seed",
                title="Elastic network allostery seed",
                year=2014,
                citation_count=400,
                embedding=[1.0, 0.0, 0.0],
                sources=["s2_seed"],
                pillars=["P1"],
                is_seed=True,
                seed_index=1,
            )
        )
        pipe.cache.upsert_paper(
            CanonicalPaper(
                canonical_id="doi:10.1/p2seed",
                title="Quantum walk oscillator seed",
                year=2024,
                citation_count=50,
                embedding=[0.0, 1.0, 0.0],
                sources=["s2_seed"],
                pillars=["P2"],
                is_seed=True,
                seed_index=2,
            )
        )
        # Candidate papers
        pipe.cache.upsert_paper(
            CanonicalPaper(
                canonical_id="doi:10.1/p1cand",
                title="Perturbation response in elastic network allostery",
                year=2023,
                citation_count=30,
                embedding=[0.95, 0.05, 0.0],
                is_open_access=True,
                sources=["s2_bulk", "europepmc"],
                pillars=["P1"],
            )
        )
        pipe.cache.upsert_paper(
            CanonicalPaper(
                canonical_id="arxiv:2401.00001",
                arxiv_id="2401.00001",
                title="Continuous-time quantum walk on protein networks",
                year=2025,
                citation_count=10,
                embedding=[0.05, 0.98, 0.0],
                is_open_access=True,
                sources=["arxiv", "s2_recommend"],
                pillars=["P2"],
            )
        )
        pipe.cache.upsert_edge(
            CitationEdge(src_id="arxiv:2401.00001", dst_id="doi:10.1/p2seed", edge_type="citation", is_influential=True)
        )

        stats = pipe.run_export_only()
        assert stats["deduplicated_candidates"] == 4
        assert stats["shortlist_count"] == 4
        assert stats["shortlist_by_pillar"] == {"P1": 2, "P2": 2}
        assert (tmp_path / "out/shortlist.md").exists()
        assert (tmp_path / "out/references.bib").exists()
        assert (tmp_path / "out/paper_ids.txt").exists()
        sl = json.loads((tmp_path / "out/shortlist.json").read_text())
        assert len(sl) == 4
    finally:
        pipe.close()
