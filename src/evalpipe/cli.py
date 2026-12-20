"""Typer CLI for the scientific-neutral evaluation and comparison harness (evalpipe)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal

import typer
from rich.console import Console
from rich.table import Table

from evalpipe._validation import loads_json_no_duplicate_keys as _loads_json_no_duplicate_keys
from evalpipe._version import HARNESS_VERSION
from evalpipe.compare import compare_runs, render_comparison_rich_table
from evalpipe.connectivity import compare_connectivity_directories
from evalpipe.contract import (
    EvaluationRunReport,
    HybridSubtype,
    SpecificityReport,
    TaxonomyGroup,
)
from evalpipe.exporter import evaluate_predictions_file, export_tier_inputs
from evalpipe.hygiene import build_structural_graph, load_and_clean_structure
from evalpipe.manifests import verify_manifest_hashes
from evalpipe.models import BenchmarkTier
from evalpipe.runner import evaluate_solver, load_solver
from evalpipe.scaffold import scaffold_solver
from evalpipe.specificity import evaluate_specificity, evaluate_specificity_predictions

app = typer.Typer(
    name="evalpipe",
    help=(
        f"Scientific-neutral evaluation harness and team comparison CLI (evalpipe v{HARNESS_VERSION} / Protocol v3.5)."
    ),
    add_completion=False,
)
console = Console()


def default_repo_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parent.parent.parent


def _resolve_input_path(path: Path, root: Path) -> Path:
    """Resolve an input path: absolute as-is, else existing CWD path, else relative to repo root."""
    if path.is_absolute() or path.exists():
        return path
    return root / path


def _resolve_output_path(path: Path, root: Path) -> Path:
    """Resolve an output path consistently: absolute as-is, else relative to repo root."""
    return path if path.is_absolute() else (root / path)


def _render_eval_summary_table(
    report: EvaluationRunReport,
    title_prefix: str = "Evaluation Summary",
) -> Table:
    """Build a consistent Rich summary table for ``evaluate`` and ``evaluate-predictions``."""
    overall = report.aggregate_summary.get("overall", {})
    table = Table(
        title=(
            f"{title_prefix} (evalpipe v{report.harness_version}): {report.solver_metadata.solver_name} "
            f"(Track {report.solver_metadata.track}, tier={report.tier}, mode={report.eval_mode})"
        )
    )
    table.add_column("Metric", style="bold")
    table.add_column("Value")
    table.add_row(
        "Targets (ok / blind / failed / total)",
        f"{report.n_evaluated} / {report.n_blind} / {report.n_failed} / {report.n_targets_total}",
    )
    mean_pr = overall.get("mean_pr_auc")
    mean_au = overall.get("mean_auroc")
    mean_ji = overall.get("mean_max_ji_top5")
    top5_hr = overall.get("top5_hit_rate")
    table.add_row("Mean PR-AUC", f"{mean_pr:.4f}" if mean_pr is not None else "N/A")
    table.add_row("Mean AUROC", f"{mean_au:.4f}" if mean_au is not None else "N/A")
    table.add_row("Mean max-JI@Top-5", f"{mean_ji:.4f}" if mean_ji is not None else "N/A")
    table.add_row("Top-5 Hit Rate", f"{top5_hr:.2%}" if top5_hr is not None else "N/A")
    table.add_row("Mean Runtime (s)", f"{report.aggregate_summary.get('mean_runtime_sec', 0.0):.4f}")
    if report.invariance_check is not None:
        table.add_row(
            "SE(3)+Perm Invariance",
            f"passed={report.invariance_check.get('passed')} "
            f"(max_drift={report.invariance_check.get('max_abs_score_drift')})",
        )
    return table


@app.command("verify-manifests")
def verify_manifests(
    hashes_path: Annotated[
        Path,
        typer.Option(
            "--hashes-path",
            help="Path to manifest_hashes.json.",
        ),
    ] = Path("data/benchmarks/manifest_hashes.json"),
) -> None:
    """Verify SHA-256 hashes of all locked benchmark tier manifests."""
    root = default_repo_root()
    hp = _resolve_input_path(hashes_path, root)
    if not hp.exists():
        console.print(f"[red]Missing manifest hashes file:[/red] {hp}")
        raise typer.Exit(code=1)

    results = verify_manifest_hashes(hp, base_dir=root)
    table = Table(title="Benchmark Manifest SHA-256 Verification")
    table.add_column("Manifest")
    table.add_column("Status")
    for rel_path, ok in sorted(results.items()):
        table.add_row(rel_path, "[green]OK[/green]" if ok else "[red]MISMATCH[/red]")
    console.print(table)

    if not results or not all(results.values()):
        raise typer.Exit(code=1)


@app.command("inspect-structure")
def inspect_structure(
    cif_path: Annotated[Path, typer.Argument(help="Path to an mmCIF structure file.")],
    chains: Annotated[
        str | None,
        typer.Option(
            "--chains",
            "-c",
            help="Comma-separated chain IDs to retain (e.g. 'A,B').",
        ),
    ] = None,
    min_seq: Annotated[
        int | None,
        typer.Option("--min-seq", help="Optional minimum auth_seq_id."),
    ] = None,
    max_seq: Annotated[
        int | None,
        typer.Option("--max-seq", help="Optional maximum auth_seq_id."),
    ] = None,
) -> None:
    """Inspect a cleaned apo mmCIF structure, its R1/R2/R3 tier, B-factor validity, and graph stats."""
    root = default_repo_root()
    resolved = _resolve_input_path(cif_path, root)
    if not resolved.exists():
        console.print(f"[red]Structure not found:[/red] {resolved}")
        raise typer.Exit(code=1)

    chain_list = [c.strip() for c in chains.split(",") if c.strip()] if chains else None
    struct = load_and_clean_structure(
        resolved,
        chains=chain_list,
        min_seq=min_seq,
        max_seq=max_seq,
    )
    graph = build_structural_graph(struct, beta=0.5)

    table = Table(title=f"Structure Inspection: {struct.pdb_id}")
    table.add_column("Property", style="bold")
    table.add_column("Value")
    table.add_row("CIF Path", str(resolved))
    table.add_row("Chains", ", ".join(struct.chains))
    table.add_row("Method", struct.method)
    table.add_row("Resolution (Å)", str(struct.resolution_A))
    table.add_row("Resolution Tier", struct.resolution_tier.value)
    table.add_row("B-Factor Valid", f"{struct.b_factor_valid} ({struct.b_factor_reason})")
    table.add_row("Polymer Residues", str(len(struct.residues)))
    table.add_row("Stripped HET", str(struct.stripped_het_counts))
    table.add_row("Heavy-Atom Edges", str(graph.heavy_atom_edge_count))
    table.add_row("Edge Classes", str(graph.edge_class_counts))
    console.print(table)


@app.command("evaluate")
def evaluate_cmd(
    solver: Annotated[
        str,
        typer.Option(
            "--solver",
            "-s",
            help="Solver spec: 'path/to/file.py:ClassName' or 'pkg.module:ClassName'.",
        ),
    ],
    tier: Annotated[
        BenchmarkTier,
        typer.Option("--tier", "-t", help="Locked benchmark tier to evaluate."),
    ] = "tier1_dev",
    mode: Annotated[
        Literal["fast", "full"],
        typer.Option("--mode", "-m", help="Evaluation mode: 'fast' (200 draws) or 'full' (10k draws + Nulls)."),
    ] = "fast",
    beta: Annotated[
        float,
        typer.Option("--beta", help="Inverse temperature beta for canonical GraphBundle."),
    ] = 0.5,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Deterministic random seed."),
    ] = 42,
    timeout_sec: Annotated[
        float,
        typer.Option(
            "--timeout-sec",
            help="Hard per-target compute ceiling in seconds (default 7200.0).",
        ),
    ] = 7200.0,
    stall_timeout_sec: Annotated[
        float,
        typer.Option(
            "--stall-timeout-sec",
            help="CPU/GPU-progress liveness stall timeout in seconds (default 300.0).",
        ),
    ] = 300.0,
    n_null_graph_replicates: Annotated[
        int,
        typer.Option(
            "--n-null-graph-replicates",
            help="Replicate budget for N1/N2 canonical graph nulls in full mode (default 25).",
        ),
    ] = 25,
    n_null_seed_replicates: Annotated[
        int,
        typer.Option(
            "--n-null-seed-replicates",
            help="Replicate budget for N4 random-seed nulls in full mode (default 10).",
        ),
    ] = 10,
    save_connectivity_dir: Annotated[
        Path | None,
        typer.Option(
            "--save-connectivity-dir",
            help="Optional directory to save per-target connectivity .npz files for Axis 5 compare-connectivity.",
        ),
    ] = None,
    verify_invariance: Annotated[
        bool,
        typer.Option(
            "--verify-invariance", help="Run SE(3) + permutation invariance spot-check (scores + connectivity_matrix)."
        ),
    ] = False,
    confirm_one_shot_holdout: Annotated[
        bool,
        typer.Option(
            "--confirm-one-shot-holdout",
            help="Explicitly confirm one-shot blind evaluation on tier2_holdout.",
        ),
    ] = False,
    unlock_tier3: Annotated[
        bool,
        typer.Option("--unlock-tier3", help="Explicitly unlock tier3_challenge."),
    ] = False,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional JSON path to save EvaluationRunReport."),
    ] = None,
) -> None:
    """Evaluate an AllostericSolver blindly on a locked benchmark tier."""
    root = default_repo_root()
    try:
        solver_obj, solver_sha = load_solver(solver, base_dir=root)
        report = evaluate_solver(
            solver_obj,
            tier=tier,
            mode=mode,
            beta=beta,
            seed=seed,
            timeout_sec=timeout_sec,
            stall_timeout_sec=stall_timeout_sec,
            n_null_graph_replicates=n_null_graph_replicates,
            n_null_seed_replicates=n_null_seed_replicates,
            save_connectivity_dir=save_connectivity_dir,
            verify_invariance=verify_invariance,
            confirm_one_shot_holdout=confirm_one_shot_holdout,
            unlock_tier3=unlock_tier3,
            base_dir=root,
            solver_spec=solver,
            solver_sha256=solver_sha,
            output_path=output,
        )
    except (
        ImportError,
        AttributeError,
        PermissionError,
        ValueError,
        TypeError,
        FileNotFoundError,
        RuntimeError,
    ) as exc:
        console.print(f"[red]Evaluation blocked/failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(_render_eval_summary_table(report, title_prefix="Evaluation Summary"))
    if output is not None:
        console.print(f"Report written to: {_resolve_output_path(output, root)}")


def _parse_target_list_option(raw: str | None) -> list[str] | None:
    """Parse comma-separated target IDs or a path to a JSON list / newline-delimited file."""
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped:
        return []
    p = Path(stripped)
    if p.is_file():
        text = p.read_text(encoding="utf-8").strip()
        if not text:
            return []
        if p.suffix.lower() == ".json" or text.startswith(("[", "{")):
            data = _loads_json_no_duplicate_keys(text)
            if isinstance(data, list):
                return [str(x).strip() for x in data if str(x).strip()]
            if isinstance(data, dict) and isinstance(data.get("target_ids"), list):
                return [str(x).strip() for x in data["target_ids"] if str(x).strip()]
            raise ValueError(
                f"JSON target file '{p}' must contain a JSON list of target IDs "
                "(or an object with a 'target_ids' list)."
            )
        items: list[str] = []
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            for tok in line.split(","):
                tok = tok.strip()
                if tok:
                    items.append(tok)
        return items
    if stripped.endswith((".json", ".txt")) or "/" in stripped or "\\" in stripped:
        raise FileNotFoundError(f"Target list file not found: {stripped}")
    return [tok.strip() for tok in stripped.split(",") if tok.strip()]


@app.command("compare")
def compare_cmd(
    candidates: Annotated[
        list[Path],
        typer.Argument(help="One or more candidate EvaluationRunReport JSON files."),
    ],
    baseline: Annotated[
        Path,
        typer.Option("--baseline", "-b", help="Baseline EvaluationRunReport JSON file."),
    ],
    target_ids: Annotated[
        str | None,
        typer.Option(
            "--target-ids",
            help="Comma-separated target IDs or path to a JSON list / newline-delimited file to include.",
        ),
    ] = None,
    exclude_targets: Annotated[
        str | None,
        typer.Option(
            "--exclude-targets",
            help="Comma-separated target IDs or path to a JSON list / newline-delimited file to exclude.",
        ),
    ] = None,
    taxonomy_group: Annotated[
        str | None,
        typer.Option(
            "--taxonomy-group",
            help=(
                "Filter candidates by MECE 5-Paradigm taxonomy group "
                "(all|classical|traditional_ml|deep_learning|quantum|hybrid|sanity_control)."
            ),
        ),
    ] = None,
    holm_family_size: Annotated[
        int | None,
        typer.Option(
            "--holm-family-size",
            help="Optional explicit within-paradigm Holm-Bonferroni family size m (defaults to number of comparable candidates).",
        ),
    ] = None,
    global_holm_family_size: Annotated[
        int | None,
        typer.Option(
            "--global-holm-family-size",
            help="Optional global cross-paradigm Holm-Bonferroni family size m_global to co-report alongside within-paradigm p_Holm.",
        ),
    ] = None,
    out_md: Annotated[
        Path | None,
        typer.Option("--out-md", help="Optional Markdown leaderboard output path."),
    ] = None,
    out_json: Annotated[
        Path | None,
        typer.Option("--out-json", help="Optional JSON ComparisonReport output path."),
    ] = None,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Bootstrap random seed."),
    ] = 42,
) -> None:
    """Compare one or more candidate evaluation runs against a baseline with fairness & track-parity guards."""
    root = default_repo_root()
    try:
        parsed_target_ids = _parse_target_list_option(target_ids)
        parsed_exclude_targets = _parse_target_list_option(exclude_targets)
        resolved_baseline = _resolve_input_path(baseline, root)
        resolved_candidates = [_resolve_input_path(c, root) for c in candidates]
        report = compare_runs(
            baseline_path=resolved_baseline,
            candidate_paths=resolved_candidates,
            target_ids=parsed_target_ids,
            exclude_targets=parsed_exclude_targets,
            taxonomy_group=taxonomy_group,
            holm_family_size=holm_family_size,
            global_holm_family_size=global_holm_family_size,
            out_md=out_md,
            out_json=out_json,
            base_dir=root,
            seed=seed,
        )
    except (ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
        console.print(f"[red]Comparison failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(render_comparison_rich_table(report))
    if out_md is not None:
        console.print(f"Markdown leaderboard written to: {_resolve_output_path(out_md, root)}")
    if out_json is not None:
        console.print(f"JSON comparison report written to: {_resolve_output_path(out_json, root)}")


@app.command("init-solver")
def init_solver_cmd(
    name: Annotated[str, typer.Argument(help="Slug name for the new solver (e.g. 'my_method').")],
    track: Annotated[
        Literal["A", "B", "C"],
        typer.Option(
            "--track",
            help="Benchmark track: 'A' (Fixed-Graph), 'B' (Custom Representation / ML), or 'C' (Coarse-Graining / Finite-Shot / Hardware-Realism).",
        ),
    ] = "A",
    paradigm: Annotated[
        str | None,
        typer.Option(
            "--paradigm",
            help="Solver paradigm (classical_physics|ml_dl|quantum|hybrid_prior|sanity_control). Inferred from --taxonomy-group when omitted.",
        ),
    ] = None,
    taxonomy_group: Annotated[
        TaxonomyGroup | None,
        typer.Option(
            "--taxonomy-group",
            help="Optional explicit MECE taxonomy group override.",
        ),
    ] = None,
    hybrid_subtype: Annotated[
        HybridSubtype | None,
        typer.Option(
            "--hybrid-subtype",
            help="12-value hybrid subtype when taxonomy_group='hybrid' (H-CC|H-CM|H-CD|H-MD|H-CQ|H-MQ|H-DQ|H-CMD|H-CMQ|H-CDQ|H-MDQ|H-CMDQ).",
        ),
    ] = None,
    unseeded: Annotated[
        bool,
        typer.Option(
            "--unseeded",
            help="Scaffold an unseeded blind solver (uses_orthosteric_seed=False).",
        ),
    ] = False,
    custom_graph: Annotated[
        bool | None,
        typer.Option(
            "--custom-graph/--canonical-graph",
            help="Override uses_custom_graph (defaults to True for Track B, False for Track A/C).",
        ),
    ] = None,
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Parent directory for scaffolded submission."),
    ] = Path("submissions"),
) -> None:
    """Scaffold a ruff-clean starter solver and unit test under submissions/<name>/."""
    root = default_repo_root()
    try:
        solver_path, test_path = scaffold_solver(
            name,
            track=track,
            paradigm=paradigm,
            taxonomy_group=taxonomy_group,
            hybrid_subtype=hybrid_subtype,
            uses_orthosteric_seed=not unseeded,
            uses_custom_graph=custom_graph,
            output_dir=output_dir,
            base_dir=root,
        )
    except ValueError as exc:
        console.print(f"[red]Scaffolding failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(f"[green]Scaffolded Track {track} solver:[/green]")
    console.print(f"  Solver: {solver_path}")
    console.print(f"  Test:   {test_path}")


@app.command("export-inputs")
def export_inputs_cmd(
    tier: Annotated[
        BenchmarkTier,
        typer.Option("--tier", "-t", help="Locked benchmark tier to export."),
    ] = "tier1_dev",
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Directory for exported ground-truth-free JSON bundles."),
    ] = Path("outputs/exported_inputs"),
    beta: Annotated[
        float,
        typer.Option("--beta", help="Inverse temperature beta for canonical GraphBundle."),
    ] = 0.5,
    unseeded: Annotated[
        bool,
        typer.Option(
            "--unseeded",
            help="Strip orthosteric_keys to [] for blind unseeded external solvers.",
        ),
    ] = False,
    no_heavy_atoms: Annotated[
        bool,
        typer.Option(
            "--no-heavy-atoms",
            help="Omit per-residue heavy_atoms arrays for compact graph/PLM/quantum bundles.",
        ),
    ] = False,
    with_invariance_probes: Annotated[
        bool,
        typer.Option(
            "--with-invariance-probes",
            help="Export deterministic SE(3)+permuted probe bundles for independent offline invariance verification.",
        ),
    ] = False,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Deterministic seed for invariance probe generation (default 42)."),
    ] = 42,
    confirm_one_shot_holdout: Annotated[
        bool,
        typer.Option("--confirm-one-shot-holdout", help="Explicitly confirm one-shot export on tier2_holdout."),
    ] = False,
    unlock_tier3: Annotated[
        bool,
        typer.Option("--unlock-tier3", help="Explicitly unlock tier3_challenge."),
    ] = False,
) -> None:
    """Export ground-truth-free JSON inputs for external/GPU/QPU/non-Python solvers."""
    root = default_repo_root()
    try:
        tier_dir = export_tier_inputs(
            tier=tier,
            output_dir=output_dir,
            beta=beta,
            include_orthosteric_keys=not unseeded,
            include_heavy_atoms=not no_heavy_atoms,
            with_invariance_probes=with_invariance_probes,
            seed=seed,
            confirm_one_shot_holdout=confirm_one_shot_holdout,
            unlock_tier3=unlock_tier3,
            base_dir=root,
        )
    except (PermissionError, ValueError, FileNotFoundError, RuntimeError) as exc:
        console.print(f"[red]Export blocked/failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(f"[green]Exported ground-truth-free inputs for {tier}:[/green] {tier_dir}")


@app.command("evaluate-predictions")
def evaluate_predictions_cmd(
    predictions_path: Annotated[
        Path,
        typer.Argument(help="Path to standardized predictions JSON file."),
    ],
    tier: Annotated[
        BenchmarkTier,
        typer.Option("--tier", "-t", help="Locked benchmark tier to evaluate against."),
    ] = "tier1_dev",
    mode: Annotated[
        Literal["fast", "full"],
        typer.Option("--mode", "-m", help="Evaluation mode: 'fast' or 'full'."),
    ] = "fast",
    beta: Annotated[
        float,
        typer.Option("--beta", help="Inverse temperature beta for canonical GraphBundle."),
    ] = 0.5,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Deterministic random seed."),
    ] = 42,
    require_invariance: Annotated[
        bool,
        typer.Option(
            "--require-invariance",
            help="Require harness-verified SE(3)+permutation invariance via 'invariance_predictions'.",
        ),
    ] = False,
    save_connectivity_dir: Annotated[
        Path | None,
        typer.Option(
            "--save-connectivity-dir",
            help="Optional directory to save per-target connectivity .npz files for Axis 5 compare-connectivity.",
        ),
    ] = None,
    confirm_one_shot_holdout: Annotated[
        bool,
        typer.Option("--confirm-one-shot-holdout", help="Explicitly confirm one-shot evaluation on tier2_holdout."),
    ] = False,
    unlock_tier3: Annotated[
        bool,
        typer.Option("--unlock-tier3", help="Explicitly unlock tier3_challenge."),
    ] = False,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional JSON path to save EvaluationRunReport."),
    ] = None,
) -> None:
    """Evaluate a standardized predictions JSON file with exact parity to `evalpipe evaluate`."""
    root = default_repo_root()
    try:
        resolved_pred = _resolve_input_path(predictions_path, root)
        report = evaluate_predictions_file(
            resolved_pred,
            tier=tier,
            mode=mode,
            beta=beta,
            seed=seed,
            require_invariance=require_invariance,
            save_connectivity_dir=save_connectivity_dir,
            confirm_one_shot_holdout=confirm_one_shot_holdout,
            unlock_tier3=unlock_tier3,
            base_dir=root,
            output_path=output,
        )
    except (PermissionError, ValueError, FileNotFoundError, RuntimeError) as exc:
        console.print(f"[red]Prediction evaluation failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(_render_eval_summary_table(report, title_prefix="Prediction Evaluation Summary"))
    if output is not None:
        console.print(f"Report written to: {_resolve_output_path(output, root)}")


def _render_specificity_table(report: SpecificityReport, title_prefix: str = "Specificity Summary") -> Table:
    """Build a Rich summary table for ``specificity`` and ``specificity-predictions``."""
    table = Table(
        title=(
            f"{title_prefix}: {report.solver_metadata.solver_name} "
            f"(status={report.status}, pos={report.positive_tier}, neg={report.negative_tier})"
        )
    )
    table.add_column("Metric", style="bold")
    table.add_column("Value")
    table.add_row("Status", report.status)
    table.add_row(
        "Positives (failed / no-pocket / total)",
        f"{report.n_positive_failed} / {report.n_positive_no_pocket} / {report.n_positive_total}",
    )
    table.add_row(
        "Negatives (failed / no-pocket / total)",
        f"{report.n_negative_failed} / {report.n_negative_no_pocket} / {report.n_negative_total}",
    )
    table.add_row(
        "H*_max Annular SepAUROC (Size-Resid)",
        f"{report.h_star_annular_sep_auroc:.4f} ({report.h_star_annular_size_residualized_sep_auroc:.4f})"
        if (
            report.h_star_annular_sep_auroc is not None
            and report.h_star_annular_size_residualized_sep_auroc is not None
        )
        else "N/A",
    )
    table.add_row(
        "Z_spatial SepAUROC (Size-Resid)",
        f"{report.z_spatial_sep_auroc:.4f} ({report.size_residualized_sep_auroc:.4f})"
        if (report.z_spatial_sep_auroc is not None and report.size_residualized_sep_auroc is not None)
        else "N/A",
    )
    table.add_row(
        "Adaptive FAR (Annular / Z_spatial)",
        f"{report.adaptive_far_annular:.2%} / {report.adaptive_far:.2%}"
        if (report.adaptive_far_annular is not None and report.adaptive_far is not None)
        else "N/A",
    )
    if report.pseudo_seed_diagnostic is not None:
        pd = report.pseudo_seed_diagnostic
        p_z = pd.get("z_spatial_sep_auroc")
        p_far = pd.get("adaptive_far")
        table.add_row(
            "Pseudo-Seed Diagnostic (Z_spatial SepAUROC / FAR)",
            f"{p_z:.4f} / {p_far:.2%}" if (p_z is not None and p_far is not None) else "N/A",
        )
    return table


@app.command("specificity")
def specificity_cmd(
    solver: Annotated[
        str,
        typer.Option(
            "--solver",
            "-s",
            help="Solver spec: 'path/to/file.py:ClassName' or 'pkg.module:ClassName'.",
        ),
    ],
    positive_tier: Annotated[
        BenchmarkTier,
        typer.Option("--positive-tier", help="Positive allosteric benchmark tier (default tier1_dev)."),
    ] = "tier1_dev",
    negative_tier: Annotated[
        BenchmarkTier,
        typer.Option("--negative-tier", help="Rigid negative calibration tier (default aux_rigid_negatives)."),
    ] = "aux_rigid_negatives",
    beta: Annotated[
        float,
        typer.Option("--beta", help="Inverse temperature beta for canonical GraphBundle."),
    ] = 0.5,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Deterministic random seed."),
    ] = 42,
    timeout_sec: Annotated[
        float,
        typer.Option(
            "--timeout-sec",
            help="Hard per-target compute ceiling in seconds (default 7200.0).",
        ),
    ] = 7200.0,
    stall_timeout_sec: Annotated[
        float,
        typer.Option(
            "--stall-timeout-sec",
            help="CPU/GPU-progress liveness stall timeout in seconds (default 300.0).",
        ),
    ] = 300.0,
    n_spatial_permutations: Annotated[
        int,
        typer.Option(
            "--n-spatial-permutations", help="Spatial permutation replicates per protein for Z_spatial (default 50)."
        ),
    ] = 50,
    pseudo_patch_size: Annotated[
        int,
        typer.Option(
            "--pseudo-patch-size",
            help="Canonical BFS pseudo-orthosteric patch size for seeded diagnostic (default 12).",
        ),
    ] = 12,
    confirm_one_shot_holdout: Annotated[
        bool,
        typer.Option("--confirm-one-shot-holdout", help="Explicitly confirm one-shot evaluation on tier2_holdout."),
    ] = False,
    unlock_tier3: Annotated[
        bool,
        typer.Option("--unlock-tier3", help="Explicitly unlock tier3_challenge."),
    ] = False,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional JSON path to save SpecificityReport."),
    ] = None,
) -> None:
    """Evaluate size-invariant, seed-honest specificity on positive and rigid-negative cohorts."""
    root = default_repo_root()
    try:
        solver_obj, solver_sha = load_solver(solver, base_dir=root)
        report = evaluate_specificity(
            solver_obj,
            positive_tier=positive_tier,
            negative_tier=negative_tier,
            beta=beta,
            seed=seed,
            timeout_sec=timeout_sec,
            stall_timeout_sec=stall_timeout_sec,
            n_spatial_permutations=n_spatial_permutations,
            pseudo_patch_size=pseudo_patch_size,
            confirm_one_shot_holdout=confirm_one_shot_holdout,
            unlock_tier3=unlock_tier3,
            base_dir=root,
            solver_spec=solver,
            solver_sha256=solver_sha,
            output_path=output,
        )
    except (
        ImportError,
        AttributeError,
        PermissionError,
        ValueError,
        TypeError,
        FileNotFoundError,
        RuntimeError,
    ) as exc:
        console.print(f"[red]Specificity evaluation blocked/failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(_render_specificity_table(report))
    if output is not None:
        console.print(f"Specificity report written to: {_resolve_output_path(output, root)}")


@app.command("specificity-predictions")
def specificity_predictions_cmd(
    pos_predictions: Annotated[
        Path,
        typer.Option("--pos-predictions", help="Predictions JSON for positive allosteric tier."),
    ],
    neg_predictions: Annotated[
        Path,
        typer.Option("--neg-predictions", help="Predictions JSON for rigid negative tier."),
    ],
    positive_tier: Annotated[
        BenchmarkTier,
        typer.Option("--positive-tier", help="Positive allosteric benchmark tier (default tier1_dev)."),
    ] = "tier1_dev",
    negative_tier: Annotated[
        BenchmarkTier,
        typer.Option("--negative-tier", help="Rigid negative calibration tier (default aux_rigid_negatives)."),
    ] = "aux_rigid_negatives",
    beta: Annotated[
        float,
        typer.Option("--beta", help="Inverse temperature beta."),
    ] = 0.5,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Deterministic random seed."),
    ] = 42,
    n_spatial_permutations: Annotated[
        int,
        typer.Option("--n-spatial-permutations", help="Spatial permutation replicates per protein (default 50)."),
    ] = 50,
    pseudo_patch_size: Annotated[
        int,
        typer.Option(
            "--pseudo-patch-size",
            help="Canonical BFS pseudo-orthosteric patch size for seeded diagnostic (default 12).",
        ),
    ] = 12,
    confirm_one_shot_holdout: Annotated[
        bool,
        typer.Option("--confirm-one-shot-holdout", help="Explicitly confirm one-shot evaluation on tier2_holdout."),
    ] = False,
    unlock_tier3: Annotated[
        bool,
        typer.Option("--unlock-tier3", help="Explicitly unlock tier3_challenge."),
    ] = False,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional JSON path to save SpecificityReport."),
    ] = None,
) -> None:
    """Evaluate offline specificity from standardized positive + rigid-negative prediction JSON files."""
    root = default_repo_root()
    try:
        report = evaluate_specificity_predictions(
            _resolve_input_path(pos_predictions, root),
            _resolve_input_path(neg_predictions, root),
            positive_tier=positive_tier,
            negative_tier=negative_tier,
            beta=beta,
            seed=seed,
            n_spatial_permutations=n_spatial_permutations,
            pseudo_patch_size=pseudo_patch_size,
            confirm_one_shot_holdout=confirm_one_shot_holdout,
            unlock_tier3=unlock_tier3,
            base_dir=root,
            output_path=output,
        )
    except (PermissionError, ValueError, FileNotFoundError, RuntimeError) as exc:
        console.print(f"[red]Offline specificity evaluation failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(_render_specificity_table(report, title_prefix="Offline Specificity Summary"))
    if output is not None:
        console.print(f"Specificity report written to: {_resolve_output_path(output, root)}")


@app.command("compare-connectivity")
def compare_connectivity_cmd(
    ideal_dir: Annotated[
        Path,
        typer.Option("--ideal-dir", help="Directory containing ideal/exact reference .npz connectivity matrices."),
    ],
    approx_dir: Annotated[
        Path,
        typer.Option("--approx-dir", help="Directory containing approximate/coarse/noisy .npz connectivity matrices."),
    ],
    out_json: Annotated[
        Path | None,
        typer.Option("--out-json", "-o", help="Optional JSON path to save Axis 5 fidelity report."),
    ] = None,
) -> None:
    """Run Axis 5 connectivity fidelity comparison across paired ``.npz`` matrix directories."""
    root = default_repo_root()
    d_ideal = _resolve_input_path(ideal_dir, root)
    d_approx = _resolve_input_path(approx_dir, root)
    try:
        summary = compare_connectivity_directories(d_ideal, d_approx)
    except (FileNotFoundError, ValueError, OSError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from None

    n_targets = int(summary["n_targets"])
    coarse_rate = float(summary["coarsening_fidelity_pass_rate"])
    noise_rate = float(summary["noise_fidelity_pass_rate"])

    table = Table(title=f"Axis 5 Connectivity Fidelity Summary (n={n_targets})")
    table.add_column("Metric", style="bold")
    table.add_column("Value")
    table.add_row("Targets Matched", str(n_targets))
    table.add_row(
        "Median Scale-Invariant Rel Frob Error",
        f"{float(summary['median_offdiag_rel_frobenius_error_norm']):.4f}",
    )
    table.add_row("Median Mantel Spearman", f"{float(summary['median_mantel_spearman']):.4f}")
    table.add_row("Coarsening Fidelity Pass Rate (G4)", f"{coarse_rate:.2%}")
    table.add_row("Noise Fidelity Pass Rate (G5)", f"{noise_rate:.2%}")
    console.print(table)

    if out_json is not None:
        out_p = _resolve_output_path(out_json, root)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        console.print(f"Connectivity comparison written to: {out_p}")


if __name__ == "__main__":
    app()
