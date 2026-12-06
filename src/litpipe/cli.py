"""Typer CLI for the litpipe literature review pipeline and Semantic Scholar utilities."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from litpipe.cache import SQLiteCache
from litpipe.pipeline import ReviewPipeline, load_review_config
from litpipe.rate_limit import GlobalRateLimiter
from litpipe.s2_client import S2_BASE_PAPER_FIELDS, SemanticScholarClient

app = typer.Typer(help="Reusable Semantic Scholar & multi-source scientific literature review CLI.")
console = Console()


def _make_s2_client(
    cache_db: str = "data/cache/litpipe.sqlite",
    lock_path: str = "data/cache/.s2_rate.lock",
    min_interval: float = 1.15,
) -> SemanticScholarClient:
    cache = SQLiteCache(cache_db)
    limiter = GlobalRateLimiter(lock_path, min_interval_sec=min_interval)
    return SemanticScholarClient(rate_limiter=limiter, cache=cache)


@app.command()
def run(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to YAML review config")],
    stage: Annotated[str, typer.Option("--stage", help="Pipeline stage: discover | export")] = "discover",
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Execute the configured literature review pipeline."""
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    cfg = load_review_config(config)
    pipe = ReviewPipeline(cfg)
    try:
        if stage == "discover":
            stats = pipe.run_discover()
        elif stage == "export":
            stats = pipe.run_export_only()
        else:
            raise typer.BadParameter(f"Unknown stage: {stage}. Use 'discover' or 'export'.")
        console.print_json(json.dumps(stats))
    finally:
        pipe.close()


@app.command()
def export(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to YAML review config")],
) -> None:
    """Re-score and re-export all corpus artifacts from the local SQLite cache (0 API calls)."""
    cfg = load_review_config(config)
    pipe = ReviewPipeline(cfg)
    try:
        stats = pipe.run_export_only()
        console.print_json(json.dumps(stats))
    finally:
        pipe.close()


@app.command()
def stats(
    cache_db: Annotated[Path, typer.Option("--cache-db")] = Path("data/cache/litpipe.sqlite"),
) -> None:
    """Show local SQLite cache and corpus counts."""
    cache = SQLiteCache(cache_db)
    try:
        console.print_json(json.dumps(cache.stats()))
    finally:
        cache.close()


@app.command("s2-search")
def s2_search(
    query: Annotated[str, typer.Argument()],
    limit: Annotated[int, typer.Option("--limit", "-n")] = 10,
    year: Annotated[str | None, typer.Option("--year")] = None,
) -> None:
    """Run an ad-hoc Semantic Scholar relevance search."""
    with _make_s2_client() as client:
        res = client.search_papers(query=query, fields=S2_BASE_PAPER_FIELDS, limit=limit, year=year)
        console.print_json(json.dumps(res))


@app.command("s2-bulk")
def s2_bulk(
    query: Annotated[str, typer.Argument()],
    max_results: Annotated[int, typer.Option("--max-results", "-n")] = 25,
    sort: Annotated[str, typer.Option("--sort")] = "citationCount:desc",
    year: Annotated[str | None, typer.Option("--year")] = None,
) -> None:
    """Run an ad-hoc Semantic Scholar boolean bulk search."""
    with _make_s2_client() as client:
        res = client.search_papers_bulk(
            query=query, fields=S2_BASE_PAPER_FIELDS, sort=sort, year=year, max_results=max_results
        )
        console.print_json(json.dumps(res))


@app.command("s2-snippet")
def s2_snippet(
    query: str = typer.Argument(...),
    limit: int = typer.Option(10, "--limit", "-n"),
) -> None:
    """Run a Semantic Scholar full-text snippet search."""
    with _make_s2_client() as client:
        res = client.search_snippets(query=query, limit=limit)
        console.print_json(json.dumps(res))


@app.command("s2-recommend")
def s2_recommend(
    positive: Annotated[list[str], typer.Option("--pos", help="Positive seed S2 paper ID(s)")],
    negative: Annotated[list[str] | None, typer.Option("--neg", help="Optional negative seed S2 paper ID(s)")] = None,
    limit: Annotated[int, typer.Option("--limit", "-n")] = 20,
) -> None:
    """Fetch SPECTER2 recommendations for positive/negative seed papers."""
    with _make_s2_client() as client:
        res = client.recommend_from_lists(
            positive_paper_ids=positive,
            negative_paper_ids=negative or [],
            fields=S2_BASE_PAPER_FIELDS,
            limit=limit,
        )
        console.print_json(json.dumps(res))


@app.command("s2-citations")
def s2_citations(
    paper_id: str = typer.Argument(...),
    max_results: int = typer.Option(20, "--max-results", "-n"),
) -> None:
    """Fetch forward citations (with contexts & intents) for a paper."""
    with _make_s2_client() as client:
        res = client.get_paper_citations(paper_id=paper_id, max_results=max_results)
        console.print_json(json.dumps(res))


@app.command("s2-datasets")
def s2_datasets(
    release_id: str = typer.Option("latest", "--release"),
) -> None:
    """Inspect Semantic Scholar Datasets API releases."""
    with _make_s2_client() as client:
        res = client.get_release(release_id=release_id)
        console.print_json(json.dumps(res))


if __name__ == "__main__":
    app()
