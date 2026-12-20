"""Unit tests for scripts/repo_hygiene_check.py (10-Factor Policy-as-Code Gatekeeper)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import repo_hygiene_check as rhc

ROOT = Path(__file__).resolve().parents[2]


def test_ast_import_isolation_catches_forbidden_edges(tmp_path: Path) -> None:
    (tmp_path / "src" / "evalpipe").mkdir(parents=True)
    (tmp_path / "src" / "allostery").mkdir(parents=True)
    (tmp_path / "src" / "evalpipe" / "bad.py").write_text("import allostery\n", encoding="utf-8")
    (tmp_path / "src" / "allostery" / "bad2.py").write_text("from scripts import run_benchmarks\n", encoding="utf-8")

    viols = rhc.check_ast_import_isolation(tmp_path)
    assert len(viols) == 2
    assert any("src/evalpipe/bad.py" in v and "allostery" in v for v in viols)
    assert any("src/allostery/bad2.py" in v and "scripts" in v for v in viols)


def test_private_api_ast_isolation_blocks_private_imports_and_allows_public_apis(tmp_path: Path) -> None:
    (tmp_path / "scripts").mkdir(parents=True)
    (tmp_path / "submissions" / "demo").mkdir(parents=True)

    (tmp_path / "scripts" / "good.py").write_text(
        "from allostery import __version__ as allostery_ver\n"
        "from allostery.registry import get_tier1_leakage_clean_targets\n"
        "from evalpipe import HARNESS_VERSION, __version__\n"
        "from evalpipe.runner import evaluate_solver\n",
        encoding="utf-8",
    )
    (tmp_path / "submissions" / "demo" / "good_solver.py").write_text(
        "from evalpipe.testing import assert_solver_contract\n",
        encoding="utf-8",
    )
    assert rhc.check_private_api_isolation(tmp_path) == []

    (tmp_path / "scripts" / "bad_script.py").write_text(
        "import evalpipe._version\n"
        "from evalpipe.runner import _align_solver_output\n"
        "import allostery._ml_runtime\n"
        "from allostery.classical._physics_math import pava\n"
        "from allostery.registry import _BUILTIN_SPECS\n",
        encoding="utf-8",
    )
    (tmp_path / "submissions" / "demo" / "bad_sub.py").write_text(
        "from evalpipe.specificity import _score_specificity_aligned_vector\n",
        encoding="utf-8",
    )

    viols = rhc.check_private_api_isolation(tmp_path)
    assert len(viols) == 6
    assert all("[PRIVATE-API]" in v for v in viols)
    joined = "\n".join(viols)
    assert "evalpipe._version" in joined
    assert "_align_solver_output" in joined
    assert "allostery._ml_runtime" in joined
    assert "allostery.classical._physics_math" in joined
    assert "_BUILTIN_SPECS" in joined
    assert "_score_specificity_aligned_vector" in joined


def test_test_mirroring_enforces_underscore_modules_all_packages_and_submissions(tmp_path: Path) -> None:
    for rel in (
        "src/evalpipe/__init__.py",
        "src/evalpipe/_version.py",
        "src/evalpipe/_validation.py",
        "src/evalpipe/alpha.py",
        "src/allostery/_ml_runtime.py",
        "src/allostery/classical/_physics_math.py",
        "src/allostery/quantum/__init__.py",
        "src/allostery/quantum/quantum_walks.py",
        "scripts/gamma.py",
        "submissions/_template/solver.py",
    ):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("", encoding="utf-8")

    viols = rhc.check_test_mirroring(tmp_path)
    assert len(viols) == 8
    joined = "\n".join(viols)
    for expected in (
        "test_version.py",
        "test_validation.py",
        "test_alpha.py",
        "test_ml_runtime.py",
        "test_classical_physics_math.py",
        "test_quantum_quantum_walks.py",
        "test_gamma.py",
        "submissions/_template/test_solver.py",
    ):
        assert expected in joined

    for t_rel in (
        "tests/evalpipe/test_version.py",
        "tests/evalpipe/test_validation.py",
        "tests/evalpipe/test_alpha.py",
        "tests/allostery/test_ml_runtime.py",
        "tests/allostery/test_classical_physics_math.py",
        "tests/allostery/test_quantum_quantum_walks.py",
        "tests/scripts/test_gamma.py",
        "submissions/_template/test_solver.py",
    ):
        tp = tmp_path / t_rel
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_text("", encoding="utf-8")

    assert rhc.check_test_mirroring(tmp_path) == []


def test_bibtex_strict_integrity_checks_including_trailing_comma_orphans_and_catalog_dois(tmp_path: Path) -> None:
    bib = tmp_path / "docs" / "references.bib"
    bib.parent.mkdir(parents=True, exist_ok=True)
    catalog = tmp_path / "docs" / "background" / "benchmark_target_catalog.md"
    catalog.parent.mkdir(parents=True, exist_ok=True)

    catalog.write_text(
        "| 1 | `1NB4` | O'Farrell (`10.1016/S0022-2836(02)01439-0`) & Smith (`10.1038/s41586-024-00001-0`) |\n",
        encoding="utf-8",
    )

    # Clean BibTeX with 100% catalog DOI coverage passes with 0 violations.
    bib.write_text(
        "@article{ofarrell2003,\n"
        "  author = {O'Farrell, D.},\n"
        "  title = {NS5B Structure},\n"
        "  journal = {J. Mol. Biol.},\n"
        "  year = {2003},\n"
        "  doi = {10.1016/S0022-2836(02)01439-0},\n"
        "}\n"
        "@article{smith2024allo,\n"
        "  author = {Smith, Alice},\n"
        "  title = {Allosteric Sites and Dynamics},\n"
        "  journal = {Journal of Science \\& Engineering},\n"
        "  year = {2024},\n"
        "  doi = {https://doi.org/10.1038/s41586-024-00001-0},\n"
        "}\n",
        encoding="utf-8",
    )
    assert rhc.check_canonical_bibliography(tmp_path) == []

    # Trigger every strict BibTeX gate: non-ASCII, retracted, booktitle, unescaped &, dup key,
    # dup title, trailing title comma, pruned legacy orphan key, and missing catalog DOI.
    bib.write_text(
        "@article{Škrhák2024,\n"
        "  title = {RETRACTED: Bad Paper},\n"
        "  booktitle = {Invalid Booktitle},\n"
        "  journal = {Science & Nature},\n"
        "}\n"
        "@article{dupkey,\n"
        "  title = {{Same Title Here,}},\n"
        "}\n"
        "@article{dupkey,\n"
        "  title = {Same Title Here!},\n"
        "}\n"
        "@article{ni1999_1b4a,\n"
        "  title = {Pruned Legacy Target},\n"
        "  doi = {10.1016/S0022-2836(02)01439-0},\n"
        "}\n",
        encoding="utf-8",
    )
    viols = rhc.check_canonical_bibliography(tmp_path)
    joined = "\n".join(viols)
    assert "non-ASCII" in joined
    assert "retracted" in joined
    assert "booktitle" in joined
    assert "unescaped '&'" in joined
    assert "duplicate BibTeX key" in joined
    assert "duplicate normalized title" in joined
    assert "stray trailing comma inside title field" in joined
    assert "pruned legacy benchmark orphan key 'ni1999_1b4a'" in joined
    assert "missing DOI '10.1038/s41586-024-00001-0'" in joined


def test_stale_reference_patterns_catch_expanded_rules_and_allow_v4_champions(tmp_path: Path) -> None:
    sample = tmp_path / "docs" / "sample.md"
    sample.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        '"protocol_' + 'version": "3.3"',
        "r_bio3d_" + "rscript_path",
        "lab-" + "pro6000",
        "lab-" + "pro6000-official",
        "hmi-" + "pro6000",
        "Pro6000-" + "HMI",
        "outputs/adversarial_" + "audit/test.cif",
        "uniprot-" + "database skill",
        "Anti" + "gravity",
        "Policy " + "D2",
        "Wave " + "3",
        "A-" + "D2",
        "A-" + "D3",
        "cross_paradigm_" + "tier1_summary.json",
    ]
    sample.write_text("\n".join(lines) + "\n", encoding="utf-8")

    viols = rhc.check_stale_references(["docs/sample.md"], tmp_path)
    assert len(viols) == len(lines)
    assert any("5-Paradigm Taxonomy" in v for v in viols)

    # Canonical v4.0.0 cross_paradigm_tier1_champions.json MUST NOT trigger stale reference error.
    clean_doc = tmp_path / "docs" / "clean_v4.md"
    clean_doc.write_text("See experiments/results/cross_paradigm_tier1_champions.json.\n", encoding="utf-8")
    assert rhc.check_stale_references(["docs/clean_v4.md"], tmp_path) == []


def test_private_hostnames_banned_even_in_changelog_and_negative_results(tmp_path: Path) -> None:
    for rel, token in (
        ("CHANGELOG.md", "lab-" + "pro6000-official"),
        ("experiments/negative_results.md", "Pro6000-" + "HMI"),
        ("docs/notes.md", "lab-" + "pro6000"),
    ):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"host = {token}\n", encoding="utf-8")

    viols = rhc.check_stale_references(
        ["CHANGELOG.md", "experiments/negative_results.md", "docs/notes.md"],
        tmp_path,
    )
    assert len(viols) == 3
    assert all("[HOST]" in v for v in viols)


def test_retired_solver_guard_enforces_registry_and_active_reports(tmp_path: Path) -> None:
    files = {
        "src/allostery/registry.py": 'SolverSpec("proflex_rigidity", ...)\n',
        "experiments/benchmarks/classical_physics.md": "# v1.3 Report\n| stt_kirchhoff_compliance |\n",
        "experiments/results/classical_tier1_summary.json": (
            '{"dataset_version": "1.3", "solvers": {"proflex_rigidity": {}}}\n'
        ),
        "experiments/negative_results.md": "Retired proflex_rigidity and stt_kirchhoff_compliance.\n",
        "CHANGELOG.md": "Removed proflex_rigidity and stt_kirchhoff_compliance.\n",
        "tests/scripts/test_repo_hygiene_check.py": "proflex_rigidity stt_kirchhoff_compliance\n",
        "tests/allostery/test_registry.py": 'assert "proflex_rigidity" not in active\n',
    }
    for rel, content in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    viols = rhc.check_stale_references(sorted(files), tmp_path)
    assert len(viols) == 3
    assert any("src/allostery/registry.py" in v and "[RETIRED]" in v for v in viols)
    assert any("experiments/benchmarks/classical_physics.md" in v and "[RETIRED]" in v for v in viols)
    assert any("experiments/results/classical_tier1_summary.json" in v and "[RETIRED]" in v for v in viols)


def test_process_ticket_scars_gate_blocks_evergreen_scars_and_respects_exemptions(tmp_path: Path) -> None:
    files = {
        "src/evalpipe/sample.py": "# Fixed " + "HT-17" + " and " + "RT11-H-03\n",
        "scripts/sample_tool.py": "# Closed " + "BM-BUG-1" + " and " + "DEF-07\n",
        "tests/scripts/test_sample.py": "def " + "test_rt4_regression():\n    # " + "DLH-04 " + "SOL-02\n    pass\n",
        "docs/theory/sample.md": "Clean H-CC and H-CMDQ taxonomy without scars.\n",
        "experiments/negative_results.md": "NR-008: permanent falsification ledger (" + "RT2-S-01" + " exempted).\n",
        "scripts/repo_hygiene_check.py": "# Exempt gatekeeper " + "RT1-A-01\n",
        "tests/scripts/test_repo_hygiene_check.py": "# Exempt gatekeeper tests " + "HT-99\n",
        "CHANGELOG.md": (
            "# Changelog\n\n"
            "## [0.8.0] - 2026-12-20\n"
            "- Clean release note without internal ticket IDs.\n\n"
            "## [0.7.0] - 2026-12-10\n"
            "- Historical section citing " + "BM-BUG-1" + " and " + "HT-01" + " is preserved.\n"
        ),
    }
    for rel, content in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    viols = rhc.check_process_ticket_scars(sorted(files), tmp_path)
    joined = "\n".join(viols)
    assert all("[TICKET]" in v for v in viols)
    assert "src/evalpipe/sample.py" in joined
    assert "scripts/sample_tool.py" in joined
    assert "tests/scripts/test_sample.py" in joined
    assert "docs/theory/sample.md" not in joined
    assert "experiments/negative_results.md" not in joined
    assert "scripts/repo_hygiene_check.py" not in joined
    assert "tests/scripts/test_repo_hygiene_check.py" not in joined
    assert "CHANGELOG.md" not in joined
    assert len(viols) == 7

    # Ticket ID inside >= 0.8.0 section of CHANGELOG.md MUST be caught.
    (tmp_path / "CHANGELOG.md").write_text(
        "# Changelog\n\n## [0.8.0] - 2026-12-20\n- Leaked " + "HT-26" + " in 0.8.0.\n",
        encoding="utf-8",
    )
    cl_viols = rhc.check_process_ticket_scars(["CHANGELOG.md"], tmp_path)
    assert len(cl_viols) == 1
    assert "[TICKET]" in cl_viols[0] and "HT-26" in cl_viols[0]


def test_version_consistency_gate_enforces_cross_file_and_results_alignment(tmp_path: Path) -> None:
    (tmp_path / "src" / "allostery").mkdir(parents=True)
    (tmp_path / "src" / "evalpipe").mkdir(parents=True)
    (tmp_path / "experiments" / "results").mkdir(parents=True)

    (tmp_path / "pyproject.toml").write_text('[project]\nname = "demo"\nversion = "0.8.0"\n', encoding="utf-8")
    (tmp_path / "src" / "allostery" / "__init__.py").write_text('__version__ = "0.8.0"\n', encoding="utf-8")
    (tmp_path / "CITATION.cff").write_text('cff-version: 1.2.0\nversion: "0.8.0"\n', encoding="utf-8")
    (tmp_path / "src" / "evalpipe" / "_version.py").write_text(
        'HARNESS_VERSION: str = "0.6.0"\n'
        'PROTOCOL_VERSION: str = "3.5"\n'
        'DATASET_VERSION: str = "1.3"\n'
        'DISTILLED_SCHEMA_VERSION: str = "4.0.0"\n',
        encoding="utf-8",
    )
    (tmp_path / "experiments" / "results" / "quantum_tier1_summary.json").write_text(
        json.dumps(
            {
                "schema_version": "4.0.0",
                "harness_version": "0.6.0",
                "protocol_version": "3.5",
                "dataset_version": "1.3",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert rhc.check_version_consistency(tmp_path) == []

    # Introduce mismatches across CITATION.cff, allostery.__version__, and results JSON.
    (tmp_path / "CITATION.cff").write_text('cff-version: 1.2.0\nversion: "0.7.0"\n', encoding="utf-8")
    (tmp_path / "src" / "allostery" / "__init__.py").write_text('__version__ = "0.7.9"\n', encoding="utf-8")
    (tmp_path / "experiments" / "results" / "quantum_tier1_summary.json").write_text(
        json.dumps(
            {
                "schema_version": "3.0.0",
                "harness_version": "0.6.0",
                "protocol_version": "3.5",
                "dataset_version": "1.3",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    viols = rhc.check_version_consistency(tmp_path)
    joined = "\n".join(viols)
    assert len(viols) == 3
    assert "CITATION.cff" in joined
    assert "allostery.__version__" in joined
    assert "schema_version" in joined


def test_result_json_provenance_and_schema_gate(tmp_path: Path) -> None:
    (tmp_path / "src" / "evalpipe").mkdir(parents=True)
    (tmp_path / "data" / "benchmarks").mkdir(parents=True)
    res_dir = tmp_path / "experiments" / "results"
    res_dir.mkdir(parents=True)

    (tmp_path / "src" / "evalpipe" / "_version.py").write_text(
        'DISTILLED_SCHEMA_VERSION = "4.0.0"\n',
        encoding="utf-8",
    )
    t1_sha = "a" * 64
    rn_sha = "b" * 64
    kin_sha = "c" * 64
    (tmp_path / "data" / "benchmarks" / "manifest_hashes.json").write_text(
        json.dumps(
            {
                "data/benchmarks/tier1_dev.json": t1_sha,
                "data/benchmarks/aux_rigid_negatives.json": rn_sha,
                "data/benchmarks/aux_kinase_allostery.json": kin_sha,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    valid_files = {
        "quantum_tier1_summary.json": {
            "schema_version": "4.0.0",
            "dataset_tier": "tier1_dev",
            "manifest_sha256": t1_sha,
            "git_commit_sha": "abc1234",
        },
        "quantum_aux_rigid_specificity.json": {
            "schema_version": "4.0.0",
            "dataset_tier": "aux_rigid_negatives",
            "manifest_sha256": rn_sha,
            "positive_manifest_sha256": t1_sha,
            "git_commit_sha": "abc1234",
        },
        "quantum_aux_kinase_summary.json": {
            "schema_version": "4.0.0",
            "dataset_tier": "aux_kinase_allostery",
            "manifest_sha256": kin_sha,
            "git_commit_sha": "abc1234",
        },
        "cross_paradigm_tier1_champions.json": {
            "schema_version": "4.0.0",
            "dataset_tier": "tier1_dev",
            "manifest_sha256": t1_sha,
            "n_targets": 27,
            "git_commit_sha": "abc1234",
        },
    }
    for fname, payload in valid_files.items():
        (res_dir / fname).write_text(json.dumps(payload) + "\n", encoding="utf-8")

    assert rhc.check_result_json_provenance_and_schema(tmp_path) == []

    # Dirty commit SHA is rejected by default, permitted only with allow_dirty_results=True.
    (res_dir / "quantum_tier1_summary.json").write_text(
        json.dumps({**valid_files["quantum_tier1_summary.json"], "git_commit_sha": "abc1234-dirty"}) + "\n",
        encoding="utf-8",
    )
    dirty_viols = rhc.check_result_json_provenance_and_schema(tmp_path)
    assert len(dirty_viols) == 1
    assert "-dirty" in dirty_viols[0]
    assert rhc.check_result_json_provenance_and_schema(tmp_path, allow_dirty_results=True) == []

    # Legacy filename, NaN constant, wrong schema_version, and mismatched manifest_sha256 are caught.
    (res_dir / "cross_paradigm_champions.json").write_text(
        json.dumps(
            {
                "schema_version": "3.0.0",
                "dataset_tier": "tier1_dev",
                "manifest_sha256": "0" * 64,
                "git_commit_sha": "abc1234",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (res_dir / "hybrid_tier1_ablations.json").write_text('{"x": NaN}\n', encoding="utf-8")
    viols = rhc.check_result_json_provenance_and_schema(tmp_path, allow_dirty_results=True)
    joined = "\n".join(viols)
    assert "naming grammar" in joined
    assert "schema_version='3.0.0'" in joined
    assert "manifest_sha256=" in joined
    assert "non-RFC-8259" in joined


def test_md_json_numeric_ssot_gate_catches_drift_and_ignores_aux_kinase_tables(tmp_path: Path) -> None:
    res_dir = tmp_path / "experiments" / "results"
    bench_dir = tmp_path / "experiments" / "benchmarks"
    res_dir.mkdir(parents=True)
    bench_dir.mkdir(parents=True)

    (res_dir / "quantum_tier1_summary.json").write_text(
        json.dumps(
            {
                "solvers": {
                    "ctqw_rin_mohtashim": {
                        "overall": {
                            "mean_pr_auc": 0.060594,
                            "mean_auroc": 0.516506,
                            "mean_max_ji_top5": 0.061545,
                            "top5_hit_rate": 0.0,
                            "symmetry_collapsed_top5_hit_rate": 0.0,
                        }
                    }
                }
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # Matching primary tier1_dev table + distinct aux_kinase_allostery table passes cleanly.
    (tmp_path / "experiments" / "README.md").write_text(
        "## Executive\n"
        "| Champion / Key Solver | Full `PR-AUC` | Full `AUROC` | `max-JI@5` | `Top-5` |\n"
        "| :--- | :-: | :-: | :-: | :-: |\n"
        "| `ctqw_rin_mohtashim` | `0.0606` | `0.5165` | `0.0615` | `0.0%` |\n",
        encoding="utf-8",
    )
    q_md = bench_dir / "quantum.md"
    q_md.write_text(
        "## 2. Locked tier1_dev Leaderboard\n\n"
        "| Rank | Solver | `ok/27` | `PR-AUC` | `AUROC` | `max-JI@5` | `Top-5` (`Sym-T5`) |\n"
        "| :-: | :--- | :-: | :-: | :-: | :-: | :-: |\n"
        "| 1 | `ctqw_rin_mohtashim` | 27/27 | 0.0606 | 0.5165 | 0.0615 | 0.0% (0.0%) |\n\n"
        "## 5. Auxiliary Kinome Generalizability Panel (`aux_kinase_allostery`, `n = 18`)\n\n"
        "| Rank | Solver | `ok/18` | `PR-AUC` | `AUROC` | `max-JI@5` | `Top-5` |\n"
        "| :-: | :--- | :-: | :-: | :-: | :-: | :-: |\n"
        "| 1 | `ctqw_rin_mohtashim` | 18/18 | 0.1245 | 0.5993 | 0.1414 | 22.2% |\n",
        encoding="utf-8",
    )
    assert rhc.check_md_json_numeric_ssot(tmp_path) == []

    # Introduce a 0.0002 PR-AUC typo and 0.1% Top-5 typo -> both caught with [SSOT].
    q_md.write_text(
        "## 2. Locked tier1_dev Leaderboard\n\n"
        "| Rank | Solver | `ok/27` | `PR-AUC` | `AUROC` | `max-JI@5` | `Top-5` (`Sym-T5`) |\n"
        "| :-: | :--- | :-: | :-: | :-: | :-: | :-: |\n"
        "| 1 | `ctqw_rin_mohtashim` | 27/27 | 0.0608 | 0.5165 | 0.0615 | 0.1% (0.0%) |\n",
        encoding="utf-8",
    )
    viols = rhc.check_md_json_numeric_ssot(tmp_path)
    assert len(viols) == 2
    assert all("[SSOT]" in v for v in viols)
    assert any("PR-AUC" in v for v in viols)
    assert any("Top-5" in v for v in viols)


def test_living_paradigm_reports_and_allowed_research_adr_dirs(tmp_path: Path) -> None:
    bench_dir = tmp_path / "experiments" / "benchmarks"
    bench_dir.mkdir(parents=True)
    assert "quantum.md" in rhc.REQUIRED_PARADIGM_REPORTS

    # Missing quantum.md: FAIL
    for fname in rhc.REQUIRED_PARADIGM_REPORTS:
        if fname != "quantum.md":
            (bench_dir / fname).write_text("# Report\n", encoding="utf-8")
    missing_viols = rhc.check_living_paradigm_reports(tmp_path)
    assert len(missing_viols) == 1
    assert "[REPORT]" in missing_viols[0]
    assert "quantum.md" in missing_viols[0]

    # All 5 required reports + experiments/research/ + docs/adr/: PASS
    (bench_dir / "quantum.md").write_text("# Quantum Report\n", encoding="utf-8")
    (tmp_path / "experiments" / "research").mkdir(parents=True)
    (tmp_path / "experiments" / "research" / "enaqt_exploratory.md").write_text("# Study\n", encoding="utf-8")
    (tmp_path / "docs" / "adr").mkdir(parents=True)
    (tmp_path / "docs" / "adr" / "0001-five-paradigm-taxonomy.md").write_text("# ADR\n", encoding="utf-8")
    assert rhc.check_living_paradigm_reports(tmp_path) == []
    assert (
        rhc.check_forbidden_filenames(
            [
                "experiments/research/enaqt_exploratory.md",
                "docs/adr/0001-five-paradigm-taxonomy.md",
            ]
        )
        == []
    )

    # Unexpected extra report under experiments/benchmarks/: FAIL
    (bench_dir / "classical_physics_copy.md").write_text("# Extra\n", encoding="utf-8")
    viols = rhc.check_living_paradigm_reports(tmp_path)
    assert len(viols) == 1
    assert "[REPORT]" in viols[0]


def test_git_tracking_boundary_blocks_licenses_venv_and_alphafold_models_but_allows_gitkeep(tmp_path: Path) -> None:
    assert rhc.MAX_EXPERIMENTS_FILE_BYTES == 256_000
    assert ".licenses/" in rhc.FORBIDDEN_TRACKED_PREFIXES
    assert ".venv/" in rhc.FORBIDDEN_TRACKED_PREFIXES
    assert "data/structures/alphafold/" in rhc.FORBIDDEN_TRACKED_PREFIXES

    exp_file = tmp_path / "experiments" / "too_large.json"
    exp_file.parent.mkdir(parents=True)
    exp_file.write_bytes(b"x" * (rhc.MAX_EXPERIMENTS_FILE_BYTES + 1))

    tracked = [
        ".licenses/key.lic",
        ".venv/bin/python",
        "data/structures/alphafold/.gitkeep",
        "data/structures/alphafold/AF-P01116-F1-model_v6.cif",
        "outputs/.gitkeep",
        "outputs/runs/raw.json",
    ]
    viols = rhc.check_git_tracking_and_size_boundary(tracked, ["experiments/too_large.json"], tmp_path)
    joined = "\n".join(viols)
    assert ".licenses/key.lic" in joined
    assert ".venv/bin/python" in joined
    assert "AF-P01116-F1-model_v6.cif" in joined
    assert "data/structures/alphafold/.gitkeep" not in joined
    assert "outputs/.gitkeep" not in joined
    assert "outputs/runs/raw.json" in joined
    assert "[SIZE]" in joined
    assert len(viols) == 5


def test_repo_ast_private_api_mirroring_and_md_ssot_are_clean() -> None:
    assert rhc.check_ast_import_isolation(ROOT) == []
    assert rhc.check_private_api_isolation(ROOT) == []
    assert rhc.check_test_mirroring(ROOT) == []
    assert rhc.check_md_json_numeric_ssot(ROOT) == []
    assert rhc.check_living_paradigm_reports(ROOT) == []
    assert rhc.check_research_note_frontmatter(ROOT) == []


def test_retired_solver_stale_v051_local_paths_and_ref_links(tmp_path: Path) -> None:
    bypass_md = tmp_path / "experiments" / "benchmarks" / "classical_physics.md"
    bypass_md.parent.mkdir(parents=True, exist_ok=True)
    bypass_md.write_text(
        "# V1.2_LOCKED\n| proflex_rigidity | stt_kirchhoff_compliance |\n",
        encoding="utf-8",
    )
    bypass_json = tmp_path / "experiments" / "results" / "classical_tier1_summary.json"
    bypass_json.parent.mkdir(parents=True, exist_ok=True)
    bypass_json.write_text(
        '{"dataset_version": "1.2", "solvers": {"proflex_rigidity": {}}}\n',
        encoding="utf-8",
    )
    viols_bypass = rhc.check_stale_references(
        ["experiments/benchmarks/classical_physics.md", "experiments/results/classical_tier1_summary.json"],
        tmp_path,
    )
    assert sum("[RETIRED]" in v for v in viols_bypass) == 3

    stale_doc = tmp_path / "docs" / "stale_v051.md"
    stale_doc.parent.mkdir(parents=True, exist_ok=True)
    stale_lines = [
        "evalpipe " + "0.5.1",
        "Protocol " + "v3.4",
        '"protocol_' + 'version": "3.4"',
        "/Users/" + "alice/project",
        "/home/" + "bob/work",
    ]
    stale_doc.write_text("\n".join(stale_lines) + "\n", encoding="utf-8")
    viols_stale = rhc.check_stale_references(["docs/stale_v051.md"], tmp_path)
    assert len(viols_stale) == 5
    assert sum("[STALE]" in v for v in viols_stale) == 3
    assert sum("[HOST]" in v for v in viols_stale) == 2

    ref_md = tmp_path / "docs" / "ref_links.md"
    ref_md.write_text(
        "See [missing][ref1] and [local][ref2] and [web][ref3].\n\n"
        "[ref1]: ../does_not_exist.md\n"
        "[ref2]: file:///tmp/non_portable.md\n"
        "[ref3]: https://example.org/ok\n",
        encoding="utf-8",
    )
    viols_links = rhc.check_markdown_links(["docs/ref_links.md"], tmp_path)
    assert len(viols_links) == 2
    assert any("does_not_exist.md" in v and "[LINK]" in v for v in viols_links)
    assert any("file://" in v and "[LINK]" in v for v in viols_links)


def test_markdown_links_check_nested_badge_outer_and_inner_targets(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "VALID.md").write_text("# Valid\n", encoding="utf-8")
    (tmp_path / "docs" / "ok.png").write_bytes(b"PNG")

    md = tmp_path / "docs" / "badges.md"
    md.write_text(
        "[![Good Badge](https://img.shields.io/badge/dataset-v1.3%20(89%20targets)-teal.svg)](../VALID.md)\n"
        "[![Broken Outer](ok.png)](../missing_outer.md)\n"
        "[![Broken Inner](missing_inner.png)](../VALID.md)\n"
        "[![Parens Badge Broken Outer](https://img.shields.io/badge/foo-(bar)-blue.svg)](../missing_parens.md)\n"
        "[![File URI Outer](https://img.shields.io/badge/a-b.svg)](file:///tmp/bad_outer.md)\n",
        encoding="utf-8",
    )

    viols = rhc.check_markdown_links(["docs/badges.md"], tmp_path)
    assert len(viols) == 4
    joined = "\n".join(viols)
    assert "../missing_outer.md" in joined
    assert "missing_inner.png" in joined
    assert "../missing_parens.md" in joined
    assert "file:///tmp/bad_outer.md" in joined

    readme_lines = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()[:10]
    extracted = [t for ln in readme_lines for t in rhc._extract_md_link_targets(ln)]
    for expected in ("CHANGELOG.md", "docs/protocol/evaluation_protocol.md", "data/DATA_MANIFEST.md", "LICENSE"):
        assert expected in extracted
    assert rhc.check_markdown_links(["README.md"], ROOT) == []


def test_stale_patterns_catch_v051_variants_and_harness_version(tmp_path: Path) -> None:
    doc = tmp_path / "docs" / "stale_variants.md"
    doc.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "evalpipe " + "0.5.1",
        "evalpipe " + "v0.5.1",
        "evalpipe==" + "0.5.1",
        '"harness_' + 'version": "0.5.1"',
    ]
    doc.write_text("\n".join(lines) + "\n", encoding="utf-8")

    viols = rhc.check_stale_references(["docs/stale_variants.md"], tmp_path)
    assert len(viols) == 4
    assert all("[STALE]" in v for v in viols)


def test_single_line_bibtex_entries_enforced_by_all_checks(tmp_path: Path) -> None:
    bib = tmp_path / "docs" / "references.bib"
    bib.parent.mkdir(parents=True, exist_ok=True)
    catalog = tmp_path / "docs" / "background" / "benchmark_target_catalog.md"
    catalog.parent.mkdir(parents=True, exist_ok=True)
    catalog.write_text("# Target Catalog\n", encoding="utf-8")

    bib.write_text(
        "@article{clean2026, author={Doe, Jane}, title={Allosteric Coupling}, "
        "journal={J. Sci. \\& Tech.}, year={2026}}\n",
        encoding="utf-8",
    )
    assert rhc.check_canonical_bibliography(tmp_path) == []

    bib.write_text(
        "@article{bad1, title={RETRACTED: Bad & Ugly}, booktitle={Illegal}}\n"
        "@article{dup1, title={Identical Single Line Title}} "
        "@article{dup2, title={Identical Single Line Title!}}\n",
        encoding="utf-8",
    )
    viols = rhc.check_canonical_bibliography(tmp_path)
    joined = "\n".join(viols)
    assert "retracted" in joined
    assert "unescaped '&'" in joined
    assert "booktitle" in joined
    assert "duplicate normalized title" in joined


def test_reference_links_support_angle_bracketed_spaces(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "file with space.md").write_text("# Valid file with spaces\n", encoding="utf-8")

    md = docs_dir / "ref_spaces.md"
    md.write_text(
        "See [ok1][ok_space], [ok2][ok_space_title], [bad][bad_space], [uri][file_space], [web][web_space].\n\n"
        "[ok_space]: <file with space.md>\n"
        '[ok_space_title]: <file with space.md> "Optional Title"\n'
        "[bad_space]: <missing with space.md>\n"
        "[file_space]: <file:///tmp/local with space.md>\n"
        "[web_space]: <https://example.org/path with space>\n",
        encoding="utf-8",
    )

    viols = rhc.check_markdown_links(["docs/ref_spaces.md"], tmp_path)
    assert len(viols) == 2
    assert any("<missing with space.md>" in v and "[LINK]" in v for v in viols)
    assert any("file://" in v and "<file:///tmp/local with space.md>" in v for v in viols)


def test_inline_links_with_parens_in_title_are_extracted_and_checked(tmp_path: Path) -> None:
    (tmp_path / "VALID.md").write_text("# Valid\n", encoding="utf-8")
    (tmp_path / "ok.png").write_bytes(b"PNG")
    md = tmp_path / "titles.md"
    md.write_text(
        '[broken_quoted](<missing1.md> "Title (v1)")\n'
        "[broken_paren_title](<missing2.md> (Parenthesized Title))\n"
        "[broken_single](<missing3.md> 'Title (v1) ) unbalanced')\n"
        '[broken_space](<missing with space.md> "Title (v2)")\n'
        '[broken_bare_quoted](missing4.md "Title ) unbalanced")\n'
        "[broken_bare_paren](missing5.md (Parenthesized Title))\n"
        '[valid_quoted](<VALID.md> "Valid (v1)")\n'
        "[valid_paren](<VALID.md> (Valid Title))\n"
        '[bad_file_uri](<file:///tmp/bad.md> "Local (v1)")\n'
        '[![Badge](ok.png)](<missing_outer.md> "Outer (v1)")\n',
        encoding="utf-8",
    )

    assert rhc._extract_md_link_targets('[broken_quoted](<missing1.md> "Title (v1)")') == ["<missing1.md>"]
    assert rhc._extract_md_link_targets("[broken_paren_title](<missing2.md> (Parenthesized Title))") == [
        "<missing2.md>"
    ]
    assert rhc._extract_md_link_targets('[broken_bare_quoted](missing4.md "Title ) unbalanced")') == ["missing4.md"]
    assert rhc._extract_md_link_targets("[broken_bare_paren](missing5.md (Parenthesized Title))") == ["missing5.md"]

    viols = rhc.check_markdown_links(["titles.md"], root=tmp_path)
    assert len(viols) == 8
    joined = "\n".join(viols)
    for expected in (
        "<missing1.md>",
        "<missing2.md>",
        "<missing3.md>",
        "<missing with space.md>",
        "missing4.md",
        "missing5.md",
        "file:///tmp/bad.md",
        "<missing_outer.md>",
    ):
        assert expected in joined
    assert "VALID.md" not in joined
    assert "ok.png" not in joined


def test_commonmark_fenced_code_blocks_and_inline_triple_backticks(tmp_path: Path) -> None:
    (tmp_path / "nested.md").write_text(
        "````markdown\n```bash\necho [inside_code](not_a_real_file.md)\n```\n````\n[after_4bt](missing_after_4bt.md)\n",
        encoding="utf-8",
    )
    viols_nested = rhc.check_markdown_links(["nested.md"], root=tmp_path)
    assert len(viols_nested) == 1
    assert "missing_after_4bt.md" in viols_nested[0]

    (tmp_path / "mixed.md").write_text(
        "```markdown\n"
        "~~~\n"
        "``` trailing_text_does_not_close\n"
        "[still_in_fence](ignore_me.md)\n"
        "```\n"
        "[REAL_BROKEN](does_not_exist.md)\n"
        "[BAD_URI](file:///tmp/local.md)\n",
        encoding="utf-8",
    )
    viols_mixed = rhc.check_markdown_links(["mixed.md"], root=tmp_path)
    assert len(viols_mixed) == 2
    assert any("does_not_exist.md" in v for v in viols_mixed)
    assert any("file:///tmp/local.md" in v for v in viols_mixed)

    (tmp_path / "tilde.md").write_text(
        "~~~markdown\n```python\n[inside_tilde](ignore_tilde.md)\n```\n~~~~\n[after_tilde](missing_after_tilde.md)\n",
        encoding="utf-8",
    )
    viols_tilde = rhc.check_markdown_links(["tilde.md"], root=tmp_path)
    assert len(viols_tilde) == 1
    assert "missing_after_tilde.md" in viols_tilde[0]

    (tmp_path / "inline.md").write_text(
        "```code``` at start of line.\n"
        "```[in_inline](ignore_inline.md)``` [SAME_LINE](missing_same_line.md)\n"
        "[REAL_BROKEN](does_not_exist2.md)\n",
        encoding="utf-8",
    )
    viols_inline = rhc.check_markdown_links(["inline.md"], root=tmp_path)
    assert len(viols_inline) == 2
    assert any("missing_same_line.md" in v for v in viols_inline)
    assert any("does_not_exist2.md" in v for v in viols_inline)


def test_markdown_path_traversal_and_bibtex_paren_entries(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    (repo_root / "docs").mkdir(parents=True)
    (repo_root / "VALID.md").write_text("# Valid\n", encoding="utf-8")
    outside = tmp_path / "outside_secret.md"
    outside.write_text("SECRET\n", encoding="utf-8")

    md = repo_root / "docs" / "escape.md"
    md.write_text(
        "[ok](../VALID.md)\n"
        "[escape](../../outside_secret.md)\n"
        "[etc](/../../etc/hosts)\n"
        "[ref_escape][r1]\n\n"
        "[r1]: ../../outside_secret.md\n",
        encoding="utf-8",
    )
    viols = rhc.check_markdown_links(["docs/escape.md"], root=repo_root)
    assert len(viols) == 3
    assert all("escapes repository root" in v and "[LINK]" in v for v in viols)
    assert any("../../outside_secret.md" in v for v in viols)
    assert any("/../../etc/hosts" in v for v in viols)

    bib = repo_root / "docs" / "references.bib"
    catalog = repo_root / "docs" / "background" / "benchmark_target_catalog.md"
    catalog.parent.mkdir(parents=True, exist_ok=True)
    catalog.write_text("# Target Catalog\n", encoding="utf-8")
    bib.write_text(
        "@article(clean2026, author={Doe, Jane}, title={Allosteric (Site) Dynamics}, "
        'journal="J. (Sci.) \\& Tech.", year={2026})\n',
        encoding="utf-8",
    )
    assert rhc.check_canonical_bibliography(repo_root) == []

    bib.write_text(
        "@article{good2026, title={Valid Paper}}\n"
        "@article(retracted2026, title={RETRACTED: Bad & Paper}, booktitle={Illegal})\n"
        "@article(Škrhák2026, title={Valid Paper!})\n",
        encoding="utf-8",
    )
    bviols = rhc.check_canonical_bibliography(repo_root)
    joined = "\n".join(bviols)
    assert "retracted entry 'retracted2026'" in joined
    assert "invalid 'booktitle' field on @article entry 'retracted2026'" in joined
    assert "unescaped '&' in field 'title' of entry 'retracted2026'" in joined
    assert "non-ASCII" in joined
    assert "duplicate normalized title" in joined

    bib.write_text("@article(unclosed2026, title={Missing Paren}\n", encoding="utf-8")
    unbal = rhc.check_canonical_bibliography(repo_root)
    assert any("unbalanced parentheses" in v for v in unbal)


def test_markdown_inline_code_ref_link_and_case_insensitive_schemes(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    (repo_root / "docs").mkdir(parents=True)
    (repo_root / "VALID.md").write_text("# Valid\n", encoding="utf-8")
    outside = tmp_path / "outside.md"
    outside.write_text("SECRET\n", encoding="utf-8")

    md = repo_root / "docs" / "schemes.md"
    md.write_text(
        "[ok](../VALID.md)\n"
        "[upper_https](HTTPS://example.org/ok)\n"
        "[upper_http](HTTP://example.org/ok)\n"
        "[upper_mail](MAILTO:test@example.org)\n"
        "[upper_ftp](FTP://example.org/pub)\n"
        "`[inline_span_not_ref]: missing_inline.md`\n"
        "[upper_file](FILE:///etc/passwd)\n"
        "Bare uppercase FILE:///etc/passwd in prose\n"
        "[`escape`]: ../../outside.md\n"
        "[`missing`]: does_not_exist.md\n"
        "[`file_ref`]: FILE:///tmp/bad.txt\n",
        encoding="utf-8",
    )
    viols = rhc.check_markdown_links(["docs/schemes.md"], root=repo_root)
    joined = "\n".join(viols)
    assert "HTTPS://" not in joined
    assert "HTTP://" not in joined
    assert "MAILTO:" not in joined
    assert "FTP://" not in joined
    assert "missing_inline.md" not in joined
    assert len(viols) == 5
    assert any("schemes.md:7:" in v and "file:// URI" in v for v in viols)
    assert any("schemes.md:8:" in v and "file:// URI" in v for v in viols)
    assert any("schemes.md:9:" in v and "escapes repository root" in v for v in viols)
    assert any("schemes.md:10:" in v and "broken link target" in v for v in viols)
    assert any("schemes.md:11:" in v and "file:// URI" in v for v in viols)


def test_bibtex_duplicate_fields_braced_retracted_and_double_backslash_amp(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    (repo_root / "docs").mkdir(parents=True)
    catalog = repo_root / "docs" / "background" / "benchmark_target_catalog.md"
    catalog.parent.mkdir(parents=True, exist_ok=True)
    catalog.write_text("# Target Catalog\n", encoding="utf-8")
    bib = repo_root / "docs" / "references.bib"

    bib.write_text(
        "@article{dup1,\n"
        "  title = {RETRACTED: Bad & Paper},\n"
        "  title = {Clean Title},\n"
        "}\n"
        "@article{dup2,\n"
        "  title = {Other Clean Title},\n"
        "  title = {RETRACTED: Second & Bad},\n"
        "}\n",
        encoding="utf-8",
    )
    viols_dup = rhc.check_canonical_bibliography(repo_root)
    joined_dup = "\n".join(viols_dup)
    assert "duplicate field 'title' in entry 'dup1'" in joined_dup
    assert "duplicate field 'title' in entry 'dup2'" in joined_dup
    assert "retracted entry 'dup1'" in joined_dup
    assert "retracted entry 'dup2'" in joined_dup
    assert "unescaped '&' in field 'title' of entry 'dup1'" in joined_dup
    assert "unescaped '&' in field 'title' of entry 'dup2'" in joined_dup

    bib.write_text("@article(braced2026, title = {{R}etracted: Bad Paper}, year = 2026)\n", encoding="utf-8")
    viols_braced = rhc.check_canonical_bibliography(repo_root)
    assert any("retracted entry 'braced2026'" in v for v in viols_braced)

    bib.write_text("@article(dblbs2026, title = {Foo \\\\& Bar}, year = 2026)\n", encoding="utf-8")
    viols_amp = rhc.check_canonical_bibliography(repo_root)
    assert any("unescaped '&' in field 'title' of entry 'dblbs2026'" in v for v in viols_amp)

    bib.write_text("@article(trplbs2026, title = {Foo \\\\\\& Bar}, year = 2026)\n", encoding="utf-8")
    assert rhc.check_canonical_bibliography(repo_root) == []


def test_bibtex_normalize_unwraps_latex_macros_before_braces(tmp_path: Path) -> None:
    assert rhc._normalize_bib_title(r"\textbf{{R}etracted}") == "retracted"
    assert rhc._normalize_bib_title(r"\emph{Allosteric} sites") == "allosteric sites"
    assert rhc._normalize_bib_title(r"Allosteric inhibition of \textit{KRAS}") == rhc._normalize_bib_title(
        "Allosteric inhibition of KRAS"
    )
    assert rhc._normalize_bib_title(r"\mathrm{Ca}^{2+} \textbf{Signaling}") == "ca 2 signaling"

    repo_root = tmp_path / "repo"
    (repo_root / "docs").mkdir(parents=True)
    catalog = repo_root / "docs" / "background" / "benchmark_target_catalog.md"
    catalog.parent.mkdir(parents=True, exist_ok=True)
    catalog.write_text("# Target Catalog\n", encoding="utf-8")
    bib = repo_root / "docs" / "references.bib"

    bib.write_text(
        "@article{evade_retract,\n"
        "  author = {Evil, Bot},\n"
        "  title = {\\textbf{{R}etracted}: Bad Paper},\n"
        "  year = {2026},\n"
        "}\n",
        encoding="utf-8",
    )
    viols_ret = rhc.check_canonical_bibliography(repo_root)
    assert any("retracted entry 'evade_retract'" in v for v in viols_ret)

    bib.write_text(
        "@article{p1, title = {\\emph{Allosteric} sites in kinases}, year = {2025}}\n"
        "@article{p2, title = {\\emph{Orthosteric} sites in kinases}, year = {2026}}\n",
        encoding="utf-8",
    )
    assert rhc.check_canonical_bibliography(repo_root) == []

    bib.write_text(
        "@article{p1, title = {Allosteric inhibition of \\textit{KRAS}}, year = {2025}}\n"
        "@article{p2, title = {Allosteric inhibition of KRAS}, year = {2026}}\n",
        encoding="utf-8",
    )
    viols_dup = rhc.check_canonical_bibliography(repo_root)
    assert any("duplicate normalized title" in v for v in viols_dup)


def test_commonmark_inline_code_scanner_handles_escaped_backticks_and_fences(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    (repo_root / "docs").mkdir(parents=True)
    md = repo_root / "docs" / "escaped_bt.md"
    md.write_text(
        "\\` [swallowed1](missing_swallowed1.md) \\`\n"
        "\\`a\\` [swallowed2](missing_swallowed2.md) \\`b\\`\n"
        "\\\\\\` [swallowed3](missing_swallowed3.md) \\\\\\`\n"
        "\\\\`[real_inline_code](ignored_in_code.md)`\n"
        "`foo\\` [after_bs_code](missing_after_bs_code.md) `bar`\n",
        encoding="utf-8",
    )
    viols = rhc.check_markdown_links(["docs/escaped_bt.md"], root=repo_root)
    joined = "\n".join(viols)
    assert "missing_swallowed1.md" in joined
    assert "missing_swallowed2.md" in joined
    assert "missing_swallowed3.md" in joined
    assert "missing_after_bs_code.md" in joined
    assert "ignored_in_code.md" not in joined
    assert len(viols) == 4

    md2 = repo_root / "docs" / "cm61.md"
    line_evade = r"\``code` [SWALLOWED](does_not_exist.md) [LEAK](file:///etc/passwd) `more`"
    md2.write_text(line_evade + "\n", encoding="utf-8")
    viols_evade = rhc.check_markdown_links(["docs/cm61.md"], root=repo_root)
    assert len(viols_evade) == 2
    assert any("does_not_exist.md" in v for v in viols_evade)
    assert any("file:///etc/passwd" in v for v in viols_evade)

    line_fp = r"\``[not_a_link](fake_target.md)`"
    md2.write_text(line_fp + "\n", encoding="utf-8")
    assert rhc.check_markdown_links(["docs/cm61.md"], root=repo_root) == []

    md2.write_text(
        "``inner `bt` [ignored](fake1.md)`` and `[ignored2](fake2.md)`\n"
        "``unclosed `code` [live_broken](missing_after_unclosed.md)\n"
        "[`code_label`](missing_code_label_target.md)\n"
        "[not_a_link]`sep`(ignored_separated.md)\n",
        encoding="utf-8",
    )
    viols_misc = rhc.check_markdown_links(["docs/cm61.md"], root=repo_root)
    joined_misc = "\n".join(viols_misc)
    assert "missing_after_unclosed.md" in joined_misc
    assert "missing_code_label_target.md" in joined_misc
    assert "fake1.md" not in joined_misc
    assert "fake2.md" not in joined_misc
    assert "ignored_separated.md" not in joined_misc
    assert len(viols_misc) == 2


def test_bib_title_normalization_tex_symbols_greek_and_latin_macros(tmp_path: Path) -> None:
    assert rhc._normalize_bib_title(r"{Re\-tracted: Bad Allostery Paper}") == "retracted bad allostery paper"
    assert rhc._normalize_bib_title(r"{Re\/tracted: Bad Paper}") == "retracted bad paper"
    assert rhc._normalize_bib_title(r"{Schr\"{o}dinger Equation for Proteins}") == rhc._normalize_bib_title(
        "{Schrodinger Equation for Proteins}"
    )
    assert rhc._normalize_bib_title(r"{Caf\'{e} r\^{o}le se\~{n}or \={a} \`{e} \.{z}}") == "cafe role senor a e z"
    assert rhc._normalize_bib_title(r"{An \alpha-helix switch}") == "an alpha helix switch"
    assert rhc._normalize_bib_title(r"{An \beta-helix switch}") == "an beta helix switch"
    assert rhc._normalize_bib_title(r"{An \alpha-helix switch}") != rhc._normalize_bib_title(r"{An \beta-helix switch}")
    assert rhc._normalize_bib_title(r"{An \alpha-helix switch}") == rhc._normalize_bib_title("{An alpha-helix switch}")
    for sym in (r"\!", r"\@", r"\,", r"\;", r"\:"):
        assert rhc._normalize_bib_title(f"Re{sym}tracted Study") == "retracted study"

    assert rhc._normalize_bib_title(r"Study of {\AA}ngstr\"{o}m scale") == "study of angstrom scale"
    assert rhc._normalize_bib_title(r"{\aa}ngstrom") == "angstrom"
    assert rhc._normalize_bib_title(r"{\AE}ther and {\ae}on") == "aether and aeon"
    assert rhc._normalize_bib_title(r"{\OE}dema and {\oe}strus") == "oedema and oestrus"
    assert rhc._normalize_bib_title(r"{\O}rsted and b{\o}hr") == "orsted and bohr"
    assert rhc._normalize_bib_title(r"{\L}ukasiewicz and a{\l}gorithm") == "lukasiewicz and algorithm"
    assert rhc._normalize_bib_title(r"Ma{\ss} spectroscopy") == "mass spectroscopy"

    repo_root = tmp_path / "repo"
    (repo_root / "docs").mkdir(parents=True)
    bib = repo_root / "docs" / "references.bib"
    bib.write_text(
        "@article{bad2020,\n"
        "  author = {Doe, Jane},\n"
        "  title = {Re\\-tracted: Bad Allostery Paper},\n"
        "  journal = {Test},\n"
        "  year = {2020},\n"
        "  doi = {10.1000/bad2020}\n"
        "}\n"
        "@article{a2021,\n"
        "  author = {Doe, Jane},\n"
        "  title = {An \\alpha-helix switch},\n"
        "  journal = {Test},\n"
        "  year = {2021},\n"
        "  doi = {10.1000/a2021}\n"
        "}\n"
        "@article{b2022,\n"
        "  author = {Smith, John},\n"
        "  title = {An \\beta-helix switch},\n"
        "  journal = {Test},\n"
        "  year = {2022},\n"
        "  doi = {10.1000/b2022}\n"
        "}\n"
        "@article{acc1,\n"
        "  author = {Doe, Jane},\n"
        '  title = {Schr\\"{o}dinger Equation for Proteins},\n'
        "  journal = {Test},\n"
        "  year = {2023},\n"
        "  doi = {10.1000/acc1}\n"
        "}\n"
        "@article{acc2,\n"
        "  author = {Doe, Jane},\n"
        "  title = {Schrodinger Equation for Proteins},\n"
        "  journal = {Test},\n"
        "  year = {2024},\n"
        "  doi = {10.1000/acc2}\n"
        "}\n"
        "@article{evade_bang,\n"
        "  author = {Doe, Jane},\n"
        "  title = {Re\\!tracted: Subtle Paper},\n"
        "  year = {2025},\n"
        "  doi = {10.1000/evade1}\n"
        "}\n"
        "@article{ang1,\n"
        "  author = {Doe, Jane},\n"
        '  title = {{\\AA}ngstr\\"{o}m resolution},\n'
        "  year = {2025},\n"
        "  doi = {10.1000/ang1}\n"
        "}\n"
        "@article{ang2,\n"
        "  author = {Doe, Jane},\n"
        "  title = {Angstrom resolution},\n"
        "  year = {2025},\n"
        "  doi = {10.1000/ang2}\n"
        "}\n",
        encoding="utf-8",
    )
    viols = rhc.check_canonical_bibliography(root=repo_root)
    assert any("retracted entry 'bad2020'" in v.lower() for v in viols)
    assert any("retracted entry 'evade_bang'" in v.lower() for v in viols)
    assert not any("a2021" in v and "b2022" in v for v in viols)
    assert any("duplicate normalized title" in v.lower() and "acc1" in v and "acc2" in v for v in viols)
    assert any("duplicate normalized title" in v.lower() and "ang1" in v and "ang2" in v for v in viols)


def test_commonmark_fence_indentation_limit(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    (repo_root / "docs").mkdir(parents=True)

    md_bad = repo_root / "docs" / "indented_ticks.md"
    md_bad.write_text(
        "Intro\n\n"
        "    ```python\n"
        "[broken_after_4sp](missing_after_4sp.md)\n"
        "\t```bash\n"
        "[leak_after_tab](file:///etc/passwd)\n"
        "  \t```sh\n"
        "[broken_after_sp_tab](missing_after_sp_tab.md)\n",
        encoding="utf-8",
    )
    viols = rhc.check_markdown_links(["docs/indented_ticks.md"], root=repo_root)
    joined = "\n".join(viols)
    assert "missing_after_4sp.md" in joined
    assert "file:///etc/passwd" in joined
    assert "missing_after_sp_tab.md" in joined
    assert len(viols) == 3

    md_ok = repo_root / "docs" / "valid_3sp_fence.md"
    md_ok.write_text(
        "   ```python\n"
        "    ```\n"
        "[still_inside_fence](ignored_inside_fence.md)\n"
        "   ```\n"
        "[live_after_close](missing_after_close.md)\n",
        encoding="utf-8",
    )
    viols_ok = rhc.check_markdown_links(["docs/valid_3sp_fence.md"], root=repo_root)
    assert len(viols_ok) == 1
    assert "missing_after_close.md" in viols_ok[0]
    assert "ignored_inside_fence.md" not in viols_ok[0]


def test_cli_allow_dirty_results_flag_parses_cleanly() -> None:
    parser = rhc.build_parser()
    args_default = parser.parse_args([])
    assert args_default.allow_dirty_results is False
    args_allow = parser.parse_args(["--allow-dirty-results"])
    assert args_allow.allow_dirty_results is True


def test_ast_and_private_api_isolation_block_dynamic_imports_attr_access_and_submissions(tmp_path: Path) -> None:
    (tmp_path / "src" / "evalpipe").mkdir(parents=True)
    (tmp_path / "src" / "allostery").mkdir(parents=True)
    (tmp_path / "scripts").mkdir(parents=True)
    (tmp_path / "submissions" / "demo").mkdir(parents=True)

    (tmp_path / "src" / "allostery" / "bad_sub_import.py").write_text(
        "import submissions\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "evalpipe" / "bad_dynamic.py").write_text(
        "import importlib\n"
        "from importlib import import_module as im\n"
        "a = importlib.import_module('allostery')\n"
        "b = im('submissions.demo')\n"
        "c = __import__('allostery.registry')\n",
        encoding="utf-8",
    )
    ast_viols = rhc.check_ast_import_isolation(tmp_path)
    joined_ast = "\n".join(ast_viols)
    assert len(ast_viols) == 4
    assert "src/allostery/bad_sub_import.py" in joined_ast and "submissions" in joined_ast
    assert "importlib.import_module('allostery')" in joined_ast
    assert "importlib.import_module('submissions.demo')" in joined_ast
    assert "__import__('allostery.registry')" in joined_ast

    # Legitimate dunder introspection and public APIs pass cleanly
    (tmp_path / "scripts" / "clean_public.py").write_text(
        "import evalpipe\nfrom evalpipe import runner\nv = evalpipe.__version__\nfn = runner.evaluate_solver\n",
        encoding="utf-8",
    )
    assert rhc.check_private_api_isolation(tmp_path) == []

    # Private attribute access, getattr, and dynamic private imports are blocked
    (tmp_path / "scripts" / "bad_private_access.py").write_text(
        "import importlib\n"
        "import evalpipe\n"
        "import allostery as allo\n"
        "from evalpipe import runner as rn\n"
        "x = evalpipe._version.HARNESS_VERSION\n"
        "y = rn._enforce_holdout_guard()\n"
        "z = allo._ml_runtime\n"
        "w = getattr(evalpipe, '_validation')\n"
        "m1 = importlib.import_module('evalpipe._validation')\n"
        "m2 = importlib.import_module('._ml_runtime', package='allostery')\n"
        "m3 = __import__('allostery._shared')\n",
        encoding="utf-8",
    )
    priv_viols = rhc.check_private_api_isolation(tmp_path)
    joined_priv = "\n".join(priv_viols)
    assert len(priv_viols) == 7
    assert "evalpipe._version" in joined_priv
    assert "evalpipe.runner._enforce_holdout_guard" in joined_priv
    assert "allostery._ml_runtime" in joined_priv
    assert "evalpipe._validation" in joined_priv
    assert "allostery._shared" in joined_priv


def test_result_json_provenance_enforces_recursive_scan_manifest_hashes_and_strict_hex_sha(tmp_path: Path) -> None:
    (tmp_path / "src" / "evalpipe").mkdir(parents=True)
    (tmp_path / "src" / "allostery").mkdir(parents=True)
    res_dir = tmp_path / "experiments" / "results"
    res_dir.mkdir(parents=True)

    (tmp_path / "pyproject.toml").write_text('[project]\nname = "demo"\nversion = "0.8.0"\n', encoding="utf-8")
    (tmp_path / "src" / "allostery" / "__init__.py").write_text('__version__ = "0.8.0"\n', encoding="utf-8")
    (tmp_path / "CITATION.cff").write_text('cff-version: 1.2.0\nversion: "0.8.0"\n', encoding="utf-8")
    (tmp_path / "src" / "evalpipe" / "_version.py").write_text(
        'HARNESS_VERSION = "0.6.0"\n'
        'PROTOCOL_VERSION = "3.5"\n'
        'DATASET_VERSION = "1.3"\n'
        'DISTILLED_SCHEMA_VERSION = "4.0.0"\n',
        encoding="utf-8",
    )

    t1_sha = "a" * 64
    base_payload = {
        "schema_version": "4.0.0",
        "harness_version": "0.6.0",
        "protocol_version": "3.5",
        "dataset_version": "1.3",
        "dataset_tier": "tier1_dev",
        "manifest_sha256": t1_sha,
        "git_commit_sha": "abc1234",
    }
    (res_dir / "quantum_tier1_summary.json").write_text(json.dumps(base_payload) + "\n", encoding="utf-8")

    # 1. Missing manifest_hashes.json MUST fail closed
    missing_hash_viols = rhc.check_result_json_provenance_and_schema(tmp_path)
    assert any("missing locked manifest_hashes.json" in v for v in missing_hash_viols)

    # Restore valid manifest_hashes.json -> clean pass
    (tmp_path / "data" / "benchmarks").mkdir(parents=True)
    (tmp_path / "data" / "benchmarks" / "manifest_hashes.json").write_text(
        json.dumps({"data/benchmarks/tier1_dev.json": t1_sha}) + "\n",
        encoding="utf-8",
    )
    assert rhc.check_result_json_provenance_and_schema(tmp_path) == []
    assert rhc.check_version_consistency(tmp_path) == []

    # 2. Nested subdirectory JSON is caught by BOTH version and provenance gates
    sub = res_dir / "sub"
    sub.mkdir()
    (sub / "rogue_v2.json").write_text(
        json.dumps({**base_payload, "schema_version": "3.0.0", "git_commit_sha": "unknown"}) + "\n",
        encoding="utf-8",
    )
    ver_viols = rhc.check_version_consistency(tmp_path)
    assert any("experiments/results/sub/rogue_v2.json" in v and "schema_version" in v for v in ver_viols)
    res_viols = rhc.check_result_json_provenance_and_schema(tmp_path, allow_dirty_results=True)
    joined_res = "\n".join(res_viols)
    assert "nested subdirectory" in joined_res
    assert "experiments/results/sub/rogue_v2.json" in joined_res
    assert "invalid git_commit_sha='unknown'" in joined_res
    (sub / "rogue_v2.json").unlink()
    sub.rmdir()

    # 3. Non-hex SHAs ("unknown", "dirty", too short, uppercase) fail EVEN WITH allow_dirty_results=True
    for bad_sha in ("unknown", "dirty", "abc12", "ABCDEF1", "abc1234-dirty-extra"):
        (res_dir / "quantum_tier1_summary.json").write_text(
            json.dumps({**base_payload, "git_commit_sha": bad_sha}) + "\n",
            encoding="utf-8",
        )
        for allow_dirty in (False, True):
            viols = rhc.check_result_json_provenance_and_schema(tmp_path, allow_dirty_results=allow_dirty)
            assert any("invalid git_commit_sha" in v for v in viols), f"Failed to reject {bad_sha!r} ({allow_dirty})"


def test_citation_version_regex_anchors_to_column_zero(tmp_path: Path) -> None:
    (tmp_path / "src" / "allostery").mkdir(parents=True)
    (tmp_path / "src" / "evalpipe").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "demo"\nversion = "0.8.0"\n', encoding="utf-8")
    (tmp_path / "src" / "allostery" / "__init__.py").write_text('__version__ = "0.8.0"\n', encoding="utf-8")
    (tmp_path / "src" / "evalpipe" / "_version.py").write_text(
        'HARNESS_VERSION = "0.6.0"\n'
        'PROTOCOL_VERSION = "3.5"\n'
        'DATASET_VERSION = "1.3"\n'
        'DISTILLED_SCHEMA_VERSION = "4.0.0"\n',
        encoding="utf-8",
    )
    # Indented nested version: "0.8.0" appears BEFORE stale top-level version: "0.7.0"
    (tmp_path / "CITATION.cff").write_text(
        'cff-version: 1.2.0\npreferred-citation:\n  version: "0.8.0"\nversion: "0.7.0"\n',
        encoding="utf-8",
    )
    viols = rhc.check_version_consistency(tmp_path)
    assert len(viols) == 1
    assert "CITATION.cff version ('0.7.0')" in viols[0]


def test_process_ticket_scars_expanded_patterns_and_config_surfaces(tmp_path: Path) -> None:
    files = {
        ".github/PULL_REQUEST_TEMPLATE.md": "Checklist item " + "RT-5" + " and " + "RT12" + "\n",
        "Makefile": "# target fixed for " + "HT_3" + " and " + "dlh-7" + "\n",
        "pyproject.toml": "# clean up " + "DEF_5" + " and " + "SOL_6" + "\n",
        "experiments/results/quantum_tier1_summary.json": '{"note": "' + "ht-2" + '"}\n',
        "tests/scripts/test_demo.py": (
            "class " + "TestRT9Regression" + ":\n"
            "    def " + "test_rt5" + "(self):\n"
            "        pass\n"
            "    def " + "test_RT6_guard" + "(self):\n"
            "        pass\n"
        ),
        "docs/theory/clean_physics.md": "Thermal energy RT = k_B T and Med RT 0.33s, see NR-008.\n",
    }
    for rel, content in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    viols = rhc.check_process_ticket_scars(sorted(files), tmp_path)
    joined = "\n".join(viols)
    assert "clean_physics.md" not in joined
    for expected in (
        ".github/PULL_REQUEST_TEMPLATE.md",
        "Makefile",
        "pyproject.toml",
        "experiments/results/quantum_tier1_summary.json",
        "TestRT9Regression",
        "test_rt5",
        "test_RT6_guard",
    ):
        assert expected in joined
    assert len(viols) == 10


def test_test_mirroring_recursive_orphan_and_src_conftest_enforcement(tmp_path: Path) -> None:
    # Nested untested modules, top-level submissions file, conftest in src/scripts, and orphan tests
    for rel in (
        "src/evalpipe/sub/untested.py",
        "src/evalpipe/conftest.py",
        "src/allostery/conftest.py",
        "scripts/sub/untested.py",
        "scripts/conftest.py",
        "submissions/top_level_bad.py",
        "submissions/my_sol/sub/untested.py",
        "tests/evalpipe/test_orphan_ghost.py",
        "tests/allostery/test_orphan_model.py",
        "tests/scripts/test_stale.py",
        "submissions/my_sol/test_orphan_sub.py",
    ):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("", encoding="utf-8")

    # Legitimate tests/*/conftest.py MUST NOT be flagged
    for ok_rel in ("tests/evalpipe/conftest.py", "tests/allostery/conftest.py", "tests/scripts/conftest.py"):
        p = tmp_path / ok_rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("", encoding="utf-8")

    viols = rhc.check_test_mirroring(tmp_path)
    joined = "\n".join(viols)
    assert "tests/evalpipe/test_sub_untested.py" in joined
    assert "src/evalpipe/conftest.py" in joined and "forbidden" in joined
    assert "src/allostery/conftest.py" in joined and "forbidden" in joined
    assert "tests/scripts/test_sub_untested.py" in joined
    assert "scripts/conftest.py" in joined and "forbidden" in joined
    assert "submissions/top_level_bad.py" in joined
    assert "submissions/my_sol/test_sub_untested.py" in joined
    assert "tests/evalpipe/test_orphan_ghost.py" in joined and "orphan" in joined
    assert "tests/allostery/test_orphan_model.py" in joined and "orphan" in joined
    assert "tests/scripts/test_stale.py" in joined and "orphan" in joined
    assert "submissions/my_sol/test_orphan_sub.py" in joined and "orphan" in joined
    assert "tests/evalpipe/conftest.py" not in joined
    assert "tests/allostery/conftest.py" not in joined
    assert "tests/scripts/conftest.py" not in joined


def test_bibtex_flags_missing_comma_and_missing_target_catalog(tmp_path: Path) -> None:
    bib = tmp_path / "docs" / "references.bib"
    bib.parent.mkdir(parents=True, exist_ok=True)
    bib.write_text(
        "@article{ok2026,\n"
        "  author = {Doe, Jane},\n"
        "  title = {Clean Study},\n"
        "  month = jan # {--} # feb,\n"
        "  year = {2026},\n"
        "}\n",
        encoding="utf-8",
    )

    # 1. Missing benchmark_target_catalog.md MUST fail closed
    viols_missing_cat = rhc.check_canonical_bibliography(tmp_path)
    assert len(viols_missing_cat) == 1
    assert "missing benchmark target catalog" in viols_missing_cat[0]

    # Add empty catalog -> valid BibTeX with # concatenation passes cleanly
    catalog = tmp_path / "docs" / "background" / "benchmark_target_catalog.md"
    catalog.parent.mkdir(parents=True, exist_ok=True)
    catalog.write_text("# Catalog\n", encoding="utf-8")
    assert rhc.check_canonical_bibliography(tmp_path) == []

    # 2. Missing trailing comma between doi and author MUST be flagged instead of silently swallowed
    bib.write_text(
        "@article{nocomma2026,\n"
        "  title = {Missing Comma Study},\n"
        "  doi = {10.1000/test}\n"
        "  author = {Smith & Jones},\n"
        "  year = {2026},\n"
        "}\n",
        encoding="utf-8",
    )
    viols_nc = rhc.check_canonical_bibliography(tmp_path)
    assert any("missing trailing comma" in v and "nocomma2026" in v for v in viols_nc)


def test_living_paradigm_reports_rejects_subdirs_and_non_md_and_research_status_gate(tmp_path: Path) -> None:
    bench_dir = tmp_path / "experiments" / "benchmarks"
    bench_dir.mkdir(parents=True)
    for fname in rhc.REQUIRED_PARADIGM_REPORTS:
        (bench_dir / fname).write_text("# Report\n", encoding="utf-8")
    assert rhc.check_living_paradigm_reports(tmp_path) == []

    # Unexpected subdirectory and non-markdown junk under experiments/benchmarks/
    (bench_dir / "extra").mkdir()
    (bench_dir / "extra" / "rogue.md").write_text("# Rogue\n", encoding="utf-8")
    (bench_dir / "notes.txt").write_text("junk\n", encoding="utf-8")
    rep_viols = rhc.check_living_paradigm_reports(tmp_path)
    joined_rep = "\n".join(rep_viols)
    assert "experiments/benchmarks/extra/" in joined_rep
    assert "experiments/benchmarks/extra/rogue.md" in joined_rep
    assert "experiments/benchmarks/notes.txt" in joined_rep

    # Research note Status frontmatter gate (README.md exempted; valid tokens pass; missing/invalid fail)
    res_dir = tmp_path / "experiments" / "research"
    res_dir.mkdir(parents=True)
    (res_dir / "README.md").write_text("# Hub without status line\n", encoding="utf-8")
    for idx, tok in enumerate(("ACTIVE_PROPOSAL", "WIP", "GRADUATED", "FALSIFIED")):
        (res_dir / f"valid_{idx}.md").write_text(f"# Study {idx}\n\n> **Status:** `{tok}`  \n", encoding="utf-8")
    assert rhc.check_research_note_frontmatter(tmp_path) == []

    (res_dir / "missing_status.md").write_text(
        "# No Status\n\n```markdown\n> **Status:** `WIP`\n```\n",
        encoding="utf-8",
    )
    (res_dir / "bad_status.md").write_text("# Bad\n\n> **Status:** `ACTIVE_PROPOSAL / STAGE_2`\n", encoding="utf-8")
    res_viols = rhc.check_research_note_frontmatter(tmp_path)
    joined_res = "\n".join(res_viols)
    assert len(res_viols) == 2
    assert "missing_status.md" in joined_res and "missing required 'Status:'" in joined_res
    assert "bad_status.md" in joined_res and "invalid research note Status" in joined_res


def test_md_json_numeric_ssot_closes_bypasses_and_verifies_all_panels(tmp_path: Path) -> None:
    res_dir = tmp_path / "experiments" / "results"
    bench_dir = tmp_path / "experiments" / "benchmarks"
    res_dir.mkdir(parents=True)
    bench_dir.mkdir(parents=True)

    # Seed all 5 schema v4.0.0 JSON panels for quantum + cross_paradigm_tier1_champions
    (res_dir / "quantum_tier1_summary.json").write_text(
        json.dumps(
            {
                "solvers": {
                    "ctqw_rin_mohtashim": {
                        "overall": {
                            "mean_pr_auc": 0.0606,
                            "mean_auroc": 0.5165,
                            "mean_max_ji_top5": 0.0615,
                            "top5_hit_rate": 0.0,
                        }
                    },
                    "second_q_solver": {
                        "overall": {
                            "mean_pr_auc": None,
                            "mean_auroc": 0.5500,
                            "mean_max_ji_top5": 0.0700,
                            "top5_hit_rate": 0.1,
                        }
                    },
                }
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (res_dir / "quantum_aux_kinase_summary.json").write_text(
        json.dumps(
            {
                "solvers": {
                    "ctqw_rin_mohtashim": {
                        "overall": {
                            "mean_pr_auc": 0.1245,
                            "mean_auroc": 0.5993,
                            "mean_max_ji_top5": 0.1414,
                            "top5_hit_rate": 0.2222,
                        }
                    }
                }
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (res_dir / "quantum_tier1_ablations.json").write_text(
        json.dumps(
            {
                "r1_to_r2_ablation": [
                    {
                        "solver_name": "ctqw_rin_mohtashim",
                        "n_targets_total": 27,
                        "r2_n_ok": 27,
                        "r2_mean_pr_auc": 0.0606,
                        "delta_pr_auc": 0.0,
                    }
                ],
                "r1_to_r3_ablation": [
                    {
                        "solver_name": "ctqw_rin_mohtashim",
                        "n_targets_total": 27,
                        "r3_n_ok": 27,
                        "r3_mean_pr_auc": 0.0606,
                        "delta_pr_auc": 0.0,
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (res_dir / "quantum_aux_rigid_specificity.json").write_text(
        json.dumps(
            {
                "solvers": [
                    {
                        "solver_name": "ctqw_rin_mohtashim",
                        "n_negative_total": 11,
                        "z_spatial_sep_auroc": 0.4343,
                        "size_residualized_sep_auroc": 0.4680,
                        "h_star_annular_sep_auroc": 0.4714,
                        "h_star_annular_size_residualized_sep_auroc": 0.5960,
                        "adaptive_far": 9 / 11,
                        "n_false_alarms": 9,
                        "adaptive_far_annular": 5 / 11,
                        "n_false_alarms_annular": 5,
                        "pseudo_seed_diagnostic": None,
                    }
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (res_dir / "cross_paradigm_tier1_champions.json").write_text(
        json.dumps(
            {
                "pairs": [
                    {
                        "pair_id": "quantum_vs_classical",
                        "baseline_paradigm": "classical",
                        "baseline_solver": "pykvfinder",
                        "candidate_paradigm": "quantum",
                        "candidate_solver": "ctqw_rin_mohtashim",
                        "comparison": {
                            "delta_pr_auc": -0.0866,
                            "delta_auroc": -0.1874,
                            "verdict": "NOT_SUPERIOR",
                            "pr_auc_gate": {
                                "p_one_sided_greater": 1.0,
                                "p_holm": 1.0,
                                "p_holm_global": 1.0,
                                "r_rb": -0.7619,
                                "ipw_mean_diff": -0.0939,
                            },
                            "bayesian_signed_rank": {
                                "p_candidate_greater": 0.0,
                                "p_rope": 0.1227,
                            },
                        },
                    }
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )

    clean_q_md = (
        "## 2. Tier-1 Leaderboard (Excluding Rigid Negatives)\n\n"
        "| Rank | Solver | `ok/27` | `PR-AUC` | `AUROC` | `max-JI@5` | `Top-5` |\n"
        "| :-: | :--- | :-: | :-: | :-: | :-: | :-: |\n"
        "| 1 | `ctqw_rin_mohtashim` | 27/27 | 0.0606 | 0.5165 | 0.0615 | 0.0% |\n"
        "| 2 | `second_q_solver` | 27/27 | N/A | 0.5500 | 0.0700 | 10.0% |\n\n"
        "## 4. Ablations and Specificity\n\n"
        "| Solver | `R1->R2` (`ok/27`: PR / `ΔPR`) | `R1->R3` (`ok/27`: PR / `ΔPR`) | `Z_spatial` | **Size-Resid `Z`** | `H*_ann` | **Size-Resid `H*_ann`** | Adaptive FAR (`n/11`) | Annular FAR (`n/11`) | Seeded Pseudo-Seed |\n"
        "| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |\n"
        "| `ctqw_rin_mohtashim` | 27/27: 0.0606 (+0.0000) | 27/27: 0.0606 (+0.0000) | 0.4343 | **0.4680** | 0.4714 | **0.5960** | 81.8% (9/11) | 45.5% (5/11) | — |\n\n"
        "## 5. Auxiliary Kinome Panel (`aux_kinase_allostery`)\n\n"
        "| Rank | Solver | `ok/18` | `PR-AUC` | `AUROC` | `max-JI@5` | `Top-5` |\n"
        "| :-: | :--- | :-: | :-: | :-: | :-: | :-: |\n"
        "| 1 | `ctqw_rin_mohtashim` | 18/18 | 0.1245 | 0.5993 | 0.1414 | 22.2% |\n"
    )
    clean_readme = (
        "## Executive Leaderboard\n\n"
        "| Champion / Key Solver | Full `PR-AUC` | Full `AUROC` | `max-JI@5` | `Top-5` |\n"
        "| :--- | :-: | :-: | :-: | :-: |\n"
        "| `ctqw_rin_mohtashim` | `0.0606` | `0.5165` | `0.0615` | `0.0%` |\n\n"
        "## Champions Head-to-Head\n\n"
        "| Pair (`Full n = 27`) | Candidate vs. Baseline | `ΔPR-AUC` | `p_1sided` | `p_Holm (m=10)` | `p_Holm_global (M=42)` | `r_rb` | `ΔAUROC` | `IPW ΔPR` | Bay `P(C>B)` / `P(ROPE)` | Verdict |\n"
        "| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |\n"
        "| `quantum_vs_classical` | `ctqw_rin_mohtashim` vs `pykvfinder` | -0.0866 | 1.0000 | 1.0000 | 1.0000 | -0.7619 | -0.1874 | -0.0939 | 0.0000 / 0.1227 | `NOT_SUPERIOR` |\n"
    )
    q_md = bench_dir / "quantum.md"
    readme_md = tmp_path / "experiments" / "README.md"
    q_md.write_text(clean_q_md, encoding="utf-8")
    readme_md.write_text(clean_readme, encoding="utf-8")
    assert rhc.check_md_json_numeric_ssot(tmp_path) == []

    # Bypass 1: renamed header triggers missing expected leaderboard table
    q_md.write_text(clean_q_md.replace("`PR-AUC`", "`Mean PR-AUC`", 1), encoding="utf-8")
    assert any(
        "missing expected primary tier1_dev leaderboard table" in v for v in rhc.check_md_json_numeric_ssot(tmp_path)
    )

    # Bypass 2: Tier-1 heading containing 'Rigid' is NOT bypassed (catches drift)
    q_md.write_text(clean_q_md.replace("| 0.0606 |", "| 0.9999 |", 1), encoding="utf-8")
    assert any("numeric drift for 'ctqw_rin_mohtashim' PR-AUC" in v for v in rhc.check_md_json_numeric_ssot(tmp_path))

    # Bypass 3: deleted solver row caught by completeness check
    q_md.write_text(
        "\n".join(ln for ln in clean_q_md.splitlines() if "second_q_solver" not in ln) + "\n",
        encoding="utf-8",
    )
    assert any("solver 'second_q_solver'" in v and "missing" in v for v in rhc.check_md_json_numeric_ssot(tmp_path))

    # Bypass 4: fabricated Markdown number when JSON value is null
    q_md.write_text(clean_q_md.replace("| N/A |", "| 0.9999 |", 1), encoding="utf-8")
    assert any("fabricated PR-AUC" in v and "second_q_solver" in v for v in rhc.check_md_json_numeric_ssot(tmp_path))

    # Bypass 5: truncated row inside matched leaderboard table
    q_md.write_text(
        clean_q_md.replace(
            "| 2 | `second_q_solver` | 27/27 | N/A | 0.5500 | 0.0700 | 10.0% |",
            "| 2 | `second_q_solver` |",
        ),
        encoding="utf-8",
    )
    assert any("truncated leaderboard table row" in v for v in rhc.check_md_json_numeric_ssot(tmp_path))

    # Expanded panels: drift in aux_kinase, R1->R2, specificity, and cross-paradigm champions
    q_md.write_text(
        clean_q_md.replace("0.1245", "0.2245")
        .replace("27/27: 0.0606 (+0.0000)", "26/27: 0.0700 (+0.0100)", 1)
        .replace("0.4343", "0.9343"),
        encoding="utf-8",
    )
    readme_md.write_text(
        clean_readme.replace("-0.0866", "+0.5000").replace("NOT_SUPERIOR", "SUPERIOR"),
        encoding="utf-8",
    )
    panel_viols = rhc.check_md_json_numeric_ssot(tmp_path)
    joined_panel = "\n".join(panel_viols)
    assert "0.2245" in joined_panel
    assert "R1->R2" in joined_panel
    assert "Z_spatial" in joined_panel
    assert "delta_pr_auc" in joined_panel
    assert "verdict drift" in joined_panel


def test_ssot_annular_specificity_pseudo_seed_completeness_and_extra_leaderboard_columns(tmp_path: Path) -> None:
    """Verify H*_ann, Size-Resid H*_ann, pseudo-seed H*/H*SR/completeness, ok/N, Nat-Pkt, and C2A SSOT checks."""
    # _strip_md_formatting preserves literal '*' in identifiers while stripping Markdown formatting
    assert rhc._strip_md_formatting("`H*_ann`") == "H*_ann"
    assert rhc._strip_md_formatting("**Size-Resid `H*_ann`**") == "Size-Resid H*_ann"
    assert rhc._strip_md_formatting("**Size-Resid `Z`**") == "Size-Resid Z"
    assert (
        rhc._strip_md_formatting("Z=0.5926, SR=0.5993, H*=0.4545, H*SR=0.4512, FAR=27.3%")
        == "Z=0.5926, SR=0.5993, H*=0.4545, H*SR=0.4512, FAR=27.3%"
    )
    assert rhc._strip_md_formatting("**0.5118**") == "0.5118"
    assert rhc._strip_md_formatting("*0.5118*") == "0.5118"

    res_dir = tmp_path / "experiments" / "results"
    bench_dir = tmp_path / "experiments" / "benchmarks"
    res_dir.mkdir(parents=True)
    bench_dir.mkdir(parents=True)

    (res_dir / "classical_tier1_summary.json").write_text(
        json.dumps(
            {
                "solvers": {
                    "pykvfinder": {
                        "overall": {
                            "n": 27,
                            "n_ok": 27,
                            "mean_pr_auc": 0.1472,
                            "mean_auroc": 0.7039,
                            "mean_max_ji_top5": 0.1585,
                            "top5_hit_rate": 8 / 27,
                            "mean_native_pocket_max_ji_top5": 0.1990,
                            "native_pocket_top5_hit_rate": 1 / 3,
                        },
                        "control2a": {
                            "n_evaluated": 27,
                            "n_p_lt_005": 11,
                            "mean_patch_z_score": 1.4073,
                            "mean_residue_z_score": 3.5398,
                        },
                    },
                    "sbsmma": {
                        "overall": {
                            "n": 27,
                            "n_ok": 26,
                            "mean_pr_auc": 0.0761,
                            "mean_auroc": 0.6285,
                            "mean_max_ji_top5": 0.0738,
                            "top5_hit_rate": 3 / 27,
                        },
                        "control2a": {
                            "n_evaluated": 26,
                            "n_p_lt_005": 0,
                            "mean_patch_z_score": 0.1711,
                            "mean_residue_z_score": 1.9417,
                        },
                    },
                }
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (res_dir / "classical_aux_rigid_specificity.json").write_text(
        json.dumps(
            {
                "solvers": [
                    {
                        "solver_name": "pykvfinder",
                        "n_negative_total": 11,
                        "z_spatial_sep_auroc": 0.4242,
                        "size_residualized_sep_auroc": 0.4478,
                        "h_star_annular_sep_auroc": 0.4714,
                        "h_star_annular_size_residualized_sep_auroc": 0.5118,
                        "adaptive_far": 5 / 11,
                        "n_false_alarms": 5,
                        "adaptive_far_annular": 3 / 11,
                        "n_false_alarms_annular": 3,
                        "pseudo_seed_diagnostic": None,
                    },
                    {
                        "solver_name": "sbsmma",
                        "n_negative_total": 11,
                        "z_spatial_sep_auroc": None,
                        "size_residualized_sep_auroc": None,
                        "h_star_annular_sep_auroc": None,
                        "h_star_annular_size_residualized_sep_auroc": None,
                        "adaptive_far": None,
                        "n_false_alarms": None,
                        "adaptive_far_annular": None,
                        "n_false_alarms_annular": None,
                        "pseudo_seed_diagnostic": {
                            "z_spatial_sep_auroc": 0.5926,
                            "size_residualized_sep_auroc": 0.5993,
                            "h_star_annular_sep_auroc": 0.4545,
                            "h_star_annular_size_residualized_sep_auroc": 0.4512,
                            "adaptive_far": 3 / 11,
                        },
                    },
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )

    clean_md = (
        "## 2. Tier-1 Leaderboard\n\n"
        "| Rank | Solver | `ok/27` | `PR-AUC` | `AUROC` | `max-JI@5` | `Top-5` | `Nat-Pkt JI@5` (`Nat-T5`) | `C2A Patch z` (`p<0.05`) / `Res z` |\n"
        "| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |\n"
        "| 1 | `pykvfinder` | 27/27 | 0.1472 | 0.7039 | 0.1585 | 29.6% | 0.1990 (33.3%) | +1.4073 (11/27) / +3.5398 |\n"
        "| 2 | `sbsmma` | 26/27 | 0.0761 | 0.6285 | 0.0738 | 11.1% | N/A | +0.1711 (0/26) / +1.9417 |\n\n"
        "## 4. Specificity\n\n"
        "| Solver | `Z_spatial` | **Size-Resid `Z`** | `H*_ann` | **Size-Resid `H*_ann`** | Adaptive FAR (`n/11`) | Annular FAR (`n/11`) | Seeded Pseudo-Seed |\n"
        "| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :--- |\n"
        "| `pykvfinder` | 0.4242 | **0.4478** | 0.4714 | **0.5118** | 45.5% (5/11) | 27.3% (3/11) | — |\n"
        "| `sbsmma` | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | Z=0.5926, SR=0.5993, H*=0.4545, H*SR=0.4512, FAR=27.3% |\n"
    )
    c_md = bench_dir / "classical_physics.md"
    c_md.write_text(clean_md, encoding="utf-8")
    (tmp_path / "experiments" / "README.md").write_text(
        "## Executive\n"
        "| Champion / Key Solver | Full `PR-AUC` | Full `AUROC` | `max-JI@5` | `Top-5` |\n"
        "| :--- | :-: | :-: | :-: | :-: |\n"
        "| `pykvfinder` | `0.1472` | `0.7039` | `0.1585` | `29.6%` |\n",
        encoding="utf-8",
    )
    assert rhc.check_md_json_numeric_ssot(tmp_path) == []

    # 1. Mutating H*_ann is caught
    c_md.write_text(clean_md.replace("0.4714", "0.9999"), encoding="utf-8")
    assert any("H*_ann" in v and "0.9999" in v for v in rhc.check_md_json_numeric_ssot(tmp_path))

    # 2. Mutating Size-Resid H*_ann is caught
    c_md.write_text(clean_md.replace("**0.5118**", "**0.9999**"), encoding="utf-8")
    assert any("Size-Resid H*_ann" in v and "0.9999" in v for v in rhc.check_md_json_numeric_ssot(tmp_path))

    # 3. Mutating pseudo-seed H* and H*SR are each caught
    c_md.write_text(clean_md.replace("H*=0.4545", "H*=0.9999"), encoding="utf-8")
    assert any("pseudo-seed H*" in v and "0.9999" in v for v in rhc.check_md_json_numeric_ssot(tmp_path))
    c_md.write_text(clean_md.replace("H*SR=0.4512", "H*SR=0.9999"), encoding="utf-8")
    assert any("pseudo-seed H*SR" in v and "0.9999" in v for v in rhc.check_md_json_numeric_ssot(tmp_path))

    # 4. Deleting one non-null pseudo-seed token (SR) is caught (cannot bypass by keeping Z alone)
    c_md.write_text(clean_md.replace(", SR=0.5993", ""), encoding="utf-8")
    assert any("missing required pseudo-seed field 'SR'" in v for v in rhc.check_md_json_numeric_ssot(tmp_path))

    # 5. Size-Resid H_ann (without '*') is NEVER misbound as Size-Resid Z
    no_z_sr_md = (
        clean_md.replace("| **Size-Resid `Z`** ", "")
        .replace("| **0.4478** ", "")
        .replace("| N/A (seed) | N/A (seed) |", "| N/A (seed) |", 1)
        .replace("`H*_ann`", "`H_ann`")
    )
    c_md.write_text(no_z_sr_md, encoding="utf-8")
    assert not any("Size-Resid Z" in v for v in rhc.check_md_json_numeric_ssot(tmp_path))

    # 6. Leaderboard extra columns: ok/27, Nat-Pkt JI@5 / Nat-T5, fabricated Nat-Pkt, and C2A Patch z / p<0.05 / Res z
    c_md.write_text(
        clean_md.replace("| 26/27 |", "| 27/27 |")
        .replace("0.1990 (33.3%)", "0.2990 (43.3%)")
        .replace("| N/A | +0.1711", "| 0.1234 | +0.1711")
        .replace("+1.4073 (11/27) / +3.5398", "+2.4073 (12/27) / +4.5398"),
        encoding="utf-8",
    )
    extra_viols = "\n".join(rhc.check_md_json_numeric_ssot(tmp_path))
    assert "ok count" in extra_viols
    assert "Nat-Pkt JI@5" in extra_viols
    assert "Nat-T5" in extra_viols
    assert "fabricated Nat-Pkt JI@5" in extra_viols
    assert "C2A Patch z" in extra_viols
    assert "C2A p<0.05 count" in extra_viols
    assert "C2A Res z" in extra_viols


def test_ssot_champions_plain_candidate_baseline_and_empty_executive_leaderboard(tmp_path: Path) -> None:
    """Champions table checks plain 'cand vs base' & fails on unparseable cells; README rejects 0-row leaderboard."""
    res_dir = tmp_path / "experiments" / "results"
    res_dir.mkdir(parents=True)
    (res_dir / "quantum_tier1_summary.json").write_text(
        json.dumps(
            {
                "solvers": {
                    "ctqw_rin_mohtashim": {
                        "overall": {
                            "mean_pr_auc": 0.0606,
                            "mean_auroc": 0.5165,
                            "mean_max_ji_top5": 0.0615,
                            "top5_hit_rate": 0.0,
                        }
                    }
                }
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (res_dir / "cross_paradigm_tier1_champions.json").write_text(
        json.dumps(
            {
                "pairs": [
                    {
                        "pair_id": "quantum_vs_classical",
                        "baseline_paradigm": "classical",
                        "baseline_solver": "pykvfinder",
                        "candidate_paradigm": "quantum",
                        "candidate_solver": "ctqw_rin_mohtashim",
                        "comparison": {
                            "delta_pr_auc": -0.0866,
                            "verdict": "NOT_SUPERIOR",
                        },
                    }
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )

    bench_dir = tmp_path / "experiments" / "benchmarks"
    bench_dir.mkdir(parents=True)
    (bench_dir / "quantum.md").write_text(
        "## 2. Leaderboard\n"
        "| Rank | Solver | `ok/27` | `PR-AUC` | `AUROC` | `max-JI@5` | `Top-5` |\n"
        "| :-: | :--- | :-: | :-: | :-: | :-: | :-: |\n"
        "| 1 | `ctqw_rin_mohtashim` | 27/27 | 0.0606 | 0.5165 | 0.0615 | 0.0% |\n",
        encoding="utf-8",
    )
    readme = tmp_path / "experiments" / "README.md"
    # 1. Plain (unbackticked) matching candidate vs baseline passes cleanly
    readme.write_text(
        "## Executive\n"
        "| Champion / Key Solver | Full `PR-AUC` | Full `AUROC` | `max-JI@5` | `Top-5` |\n"
        "| :--- | :-: | :-: | :-: | :-: |\n"
        "| `ctqw_rin_mohtashim` | `0.0606` | `0.5165` | `0.0615` | `0.0%` |\n\n"
        "## Champions\n"
        "| Pair (`Full n = 27`) | Candidate vs. Baseline | `ΔPR-AUC` | Verdict |\n"
        "| :--- | :--- | :-: | :-: |\n"
        "| `quantum_vs_classical` | ctqw_rin_mohtashim vs pykvfinder | -0.0866 | `NOT_SUPERIOR` |\n",
        encoding="utf-8",
    )
    assert rhc.check_md_json_numeric_ssot(tmp_path) == []

    # 2. Plain (unbackticked) wrong baseline is caught
    readme.write_text(
        readme.read_text(encoding="utf-8").replace("vs pykvfinder", "vs wrong_solver"),
        encoding="utf-8",
    )
    assert any("solver mismatch" in v for v in rhc.check_md_json_numeric_ssot(tmp_path))

    # 3. Unparseable Candidate vs. Baseline cell is caught (never silently skipped)
    readme.write_text(
        readme.read_text(encoding="utf-8").replace("ctqw_rin_mohtashim vs wrong_solver", "unparseable_cell"),
        encoding="utf-8",
    )
    assert any("could not parse Candidate vs. Baseline" in v for v in rhc.check_md_json_numeric_ssot(tmp_path))

    # 4. Executive leaderboard with 0 data rows is caught
    readme.write_text(
        "## Executive\n"
        "| Champion / Key Solver | Full `PR-AUC` | Full `AUROC` | `max-JI@5` | `Top-5` |\n"
        "| :--- | :-: | :-: | :-: | :-: |\n\n"
        "## Champions\n"
        "| Pair (`Full n = 27`) | Candidate vs. Baseline | `ΔPR-AUC` | Verdict |\n"
        "| :--- | :--- | :-: | :-: |\n"
        "| `quantum_vs_classical` | `ctqw_rin_mohtashim` vs `pykvfinder` | -0.0866 | `NOT_SUPERIOR` |\n",
        encoding="utf-8",
    )
    assert any("has no valid solver data rows" in v for v in rhc.check_md_json_numeric_ssot(tmp_path))


def test_ast_and_private_api_isolation_block_importlib_submodule_getattr_and_aliases(tmp_path: Path) -> None:
    """Catch importlib.<submod>, from builtins import getattr as ga, dynamic binding & local variable aliases."""
    (tmp_path / "src" / "evalpipe").mkdir(parents=True)
    (tmp_path / "scripts").mkdir(parents=True)

    # 1. import importlib.util + importlib.import_module("allostery.registry") caught by AST isolation
    (tmp_path / "src" / "evalpipe" / "sneaky_dyn.py").write_text(
        "import importlib.util\nmod = importlib.import_module('allostery.registry')\n",
        encoding="utf-8",
    )
    ast_viols = rhc.check_ast_import_isolation(tmp_path)
    assert len(ast_viols) == 1
    assert "allostery.registry" in ast_viols[0]

    # 2. All 4 private-API bypass vectors caught in scripts/
    (tmp_path / "scripts" / "sneaky_priv.py").write_text(
        "import importlib.util\n"
        "from builtins import getattr as ga\n"
        "import evalpipe\n"
        "from evalpipe import runner\n"
        "v1 = importlib.import_module('evalpipe._version')\n"
        "v2 = ga(evalpipe, '_version')\n"
        "m = importlib.import_module('evalpipe.runner')\n"
        "m._enforce_holdout_guard('tier2_holdout')\n"
        "m_dunder = __import__('evalpipe')\n"
        "x = m_dunder._version\n"
        "alias = runner\n"
        "alias._enforce_holdout_guard('tier2_holdout')\n",
        encoding="utf-8",
    )
    priv_viols = rhc.check_private_api_isolation(tmp_path)
    joined = "\n".join(priv_viols)
    assert len(priv_viols) == 5
    assert "importlib.import_module('evalpipe._version')" in joined
    assert "getattr ('evalpipe._version'" in joined
    assert "evalpipe.runner._enforce_holdout_guard" in joined
    assert "evalpipe._version" in joined


def test_bibtex_flags_missing_comma_after_citation_key_and_allows_directives(tmp_path: Path) -> None:
    """Entries missing a comma after their citation key are flagged instead of silently skipped."""
    bib = tmp_path / "docs" / "references.bib"
    bib.parent.mkdir(parents=True)
    catalog = tmp_path / "docs" / "background" / "benchmark_target_catalog.md"
    catalog.parent.mkdir(parents=True)
    catalog.write_text("# Catalog\n", encoding="utf-8")

    # Valid BibTeX directives (@string, @preamble, @comment) pass cleanly alongside a valid entry
    bib.write_text(
        '@string{jmb = "J. Mol. Biol."}\n'
        '@preamble{"\\newcommand{\\noop}[1]{}"}\n'
        "@comment{Note without key comma}\n"
        "@article{ok2026,\n"
        "  author = {Doe, Jane},\n"
        "  title = {Valid Study},\n"
        "  year = {2026},\n"
        "}\n",
        encoding="utf-8",
    )
    assert rhc.check_canonical_bibliography(tmp_path) == []

    # Entry missing comma after key MUST emit a syntax violation (not silently skipped!)
    bib.write_text(
        "@article{missingcomma2026\n  title = {RETRACTED Study},\n  author = {Smith & Jones},\n  year = {2026},\n}\n",
        encoding="utf-8",
    )
    viols = rhc.check_canonical_bibliography(tmp_path)
    assert any("malformed BibTeX entry header" in v and "missing comma after citation key" in v for v in viols)


def test_git_boundary_sync_with_gitignore_and_exact_gitkeep_allowlist(tmp_path: Path) -> None:
    """Enforce .env.*, .sqlite3, .cif.tmp/.cif.gz/.pdb.gz, data/benchmarks/structures/, exact .gitkeeps, and AGENTS.md."""
    allowed_tracked = [
        ".env.example",
        "data/benchmarks/structures/.gitkeep",
        "data/structures/alphafold/.gitkeep",
        "outputs/.gitkeep",
        "README.md",
    ]
    assert rhc.check_git_tracking_and_size_boundary(allowed_tracked, [], tmp_path) == []

    forbidden_tracked = [
        ".env",
        ".env.local",
        ".env.production",
        "subdir/.env.example",
        "cache.sqlite3",
        "model.cif.tmp",
        "1abc.cif.gz",
        "1abc.pdb.gz",
        "data/benchmarks/structures/1abc.cif",
        "data/benchmarks/structures/sub/.gitkeep",
        "data/structures/alphafold/sub/.gitkeep",
        "outputs/runs/.gitkeep",
        "AGENTS.md",
        "src/evalpipe/AGENTS.md",
        "docs/AGENTS.md",
        "src/allostery/classical/AGENTS.md",
    ]
    viols = rhc.check_git_tracking_and_size_boundary(forbidden_tracked, [], tmp_path)
    joined = "\n".join(viols)
    for bad_path in forbidden_tracked:
        assert f"[GIT] {bad_path}:1:" in joined, f"Expected violation for {bad_path}"
    assert len(viols) == len(forbidden_tracked)


def test_test_mirroring_flags_orphan_files_in_tests_root_and_unexpected_subdirs(tmp_path: Path) -> None:
    """Flag orphan .py files directly in tests/ or under unexpected tests/<other>/ subdirs."""
    for ok_rel in ("tests/__init__.py", "tests/conftest.py"):
        p = tmp_path / ok_rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("", encoding="utf-8")
    assert rhc.check_test_mirroring(tmp_path) == []

    for bad_rel in (
        "tests/test_root_orphan.py",
        "tests/stray_helper.py",
        "tests/misc/test_unexpected_dir.py",
        "tests/empty_unexpected/.placeholder",
    ):
        p = tmp_path / bad_rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("", encoding="utf-8")

    viols = rhc.check_test_mirroring(tmp_path)
    joined = "\n".join(viols)
    assert "tests/test_root_orphan.py" in joined
    assert "tests/stray_helper.py" in joined
    assert "tests/misc/test_unexpected_dir.py" in joined
    assert "tests/empty_unexpected/" in joined
    assert "tests/__init__.py" not in joined
    assert "tests/conftest.py" not in joined


def test_ssot_comparisons_leakage_header_renames_nulls_far_counts_and_duplicates(tmp_path: Path) -> None:
    """Verify full/leakage comparisons, detrending stats, null omissions, N/A tightening, header renames, FAR counts & dup rows."""
    assert rhc._is_explicit_md_na("N/A")
    assert rhc._is_explicit_md_na("N/A (seed)")
    assert rhc._is_explicit_md_na("—")
    assert rhc._is_explicit_md_na("-")
    assert not rhc._is_explicit_md_na("N/A (0.9999)")
    assert not rhc._is_explicit_md_na("N/A 0.9999")
    assert not rhc._is_explicit_md_na("n/a (123)")

    res_dir = tmp_path / "experiments" / "results"
    bench_dir = tmp_path / "experiments" / "benchmarks"
    res_dir.mkdir(parents=True)
    bench_dir.mkdir(parents=True)

    # Seed classical (with detrending ablation) + traditional_ml (with zero-leakage) + champions
    (res_dir / "classical_tier1_summary.json").write_text(
        json.dumps(
            {
                "solvers": {
                    "pykvfinder": {
                        "invariance_max_drift": 0.0,
                        "overall": {
                            "n": 27,
                            "n_ok": 27,
                            "mean_pr_auc": 0.1472,
                            "mean_auroc": 0.7039,
                            "mean_max_ji_top5": 0.1585,
                            "top5_hit_rate": 8 / 27,
                            "symmetry_collapsed_top5_hit_rate": 8 / 27,
                            "mean_native_pocket_max_ji_top5": 0.1990,
                            "native_pocket_top5_hit_rate": 1 / 3,
                            "dca_hit_4a_rate": 7 / 27,
                            "dcc_hit_10a_rate": 10 / 27,
                            "median_runtime_sec": 1.45,
                            "mean_runtime_sec": 1.77,
                        },
                        "preformed": {"mean_pr_auc": 0.1176},
                        "cryptic": {"mean_pr_auc": 0.1975},
                        "control2a": {
                            "n_evaluated": 27,
                            "n_p_lt_005": 11,
                            "mean_patch_z_score": 1.4073,
                            "mean_residue_z_score": 3.5398,
                        },
                    },
                    "sbsmma": {
                        "invariance_max_drift": 1e-10,
                        "overall": {
                            "n": 27,
                            "n_ok": 27,
                            "mean_pr_auc": 0.0761,
                            "mean_auroc": 0.6285,
                            "mean_max_ji_top5": 0.0738,
                            "top5_hit_rate": 3 / 27,
                            "symmetry_collapsed_top5_hit_rate": 4 / 27,
                            "dca_hit_4a_rate": 5 / 27,
                            "dcc_hit_10a_rate": 8 / 27,
                            "median_runtime_sec": 1.05,
                            "mean_runtime_sec": 5.68,
                        },
                        "preformed": {"mean_pr_auc": 0.0570},
                        "cryptic": {"mean_pr_auc": 0.1086},
                        "control2a": {
                            "n_evaluated": 27,
                            "n_p_lt_005": 0,
                            "mean_patch_z_score": 0.1711,
                            "mean_residue_z_score": 1.9417,
                        },
                    },
                },
                "ablation_solvers": {
                    "stt_kirchhoff_detrended": {
                        "overall": {
                            "n": 27,
                            "n_ok": 27,
                            "mean_pr_auc": 0.0741,
                            "mean_auroc": 0.5680,
                            "mean_max_ji_top5": 0.0824,
                            "top5_hit_rate": 0.0,
                        },
                        "preformed": {"mean_pr_auc": 0.0633},
                        "cryptic": {"mean_pr_auc": 0.0924},
                        "control2a": {
                            "n_evaluated": 27,
                            "n_p_lt_005": 1,
                            "mean_patch_z_score": 0.4112,
                            "mean_residue_z_score": 1.8393,
                        },
                    }
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (res_dir / "classical_tier1_comparisons.json").write_text(
        json.dumps(
            {
                "families": {
                    "track_b_vs_classical_leader": {
                        "baseline_solver": "pykvfinder",
                        "comparisons": [
                            {
                                "baseline_name": "pykvfinder",
                                "candidate_name": "sbsmma",
                                "delta_pr_auc": -0.0710,
                                "delta_auroc": -0.0755,
                                "prevalence_neutral_pass": False,
                                "verdict": "SEED_REGIME_UNCOMPARABLE",
                                "pr_auc_gate": {
                                    "p_one_sided_greater": 1.0,
                                    "p_holm": 1.0,
                                    "p_holm_global": None,
                                    "r_rb": -0.4868,
                                    "bca_ci": [-0.1580, -0.0263],
                                    "ipw_mean_diff": -0.0747,
                                },
                            }
                        ],
                    }
                },
                "detrending_ablation_pairs": [
                    {
                        "baseline_name": "stt_kirchhoff",
                        "candidate_name": "stt_kirchhoff_detrended",
                        "delta_pr_auc": 0.0281,
                        "delta_auroc": 0.1020,
                        "pr_auc_gate": {
                            "p_one_sided_greater": 0.0,
                            "p_holm": 0.0,
                            "r_rb": 0.8571,
                        },
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (res_dir / "classical_aux_rigid_specificity.json").write_text(
        json.dumps(
            {
                "solvers": [
                    {
                        "solver_name": "pykvfinder",
                        "n_negative_total": 11,
                        "z_spatial_sep_auroc": 0.4242,
                        "size_residualized_sep_auroc": 0.4478,
                        "h_star_annular_sep_auroc": 0.4714,
                        "h_star_annular_size_residualized_sep_auroc": 0.5118,
                        "adaptive_far": 5 / 11,
                        "n_false_alarms": 5,
                        "adaptive_far_annular": 3 / 11,
                        "n_false_alarms_annular": 3,
                        "pseudo_seed_diagnostic": None,
                    },
                    {
                        "solver_name": "sbsmma",
                        "n_negative_total": 11,
                        "z_spatial_sep_auroc": None,
                        "size_residualized_sep_auroc": None,
                        "h_star_annular_sep_auroc": None,
                        "h_star_annular_size_residualized_sep_auroc": None,
                        "adaptive_far": None,
                        "n_false_alarms": None,
                        "adaptive_far_annular": None,
                        "n_false_alarms_annular": None,
                        "pseudo_seed_diagnostic": {
                            "z_spatial_sep_auroc": 0.5926,
                            "size_residualized_sep_auroc": 0.5993,
                            "h_star_annular_sep_auroc": 0.4545,
                            "h_star_annular_size_residualized_sep_auroc": 0.4512,
                            "adaptive_far": 3 / 11,
                        },
                    },
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (res_dir / "traditional_ml_tier1_summary.json").write_text(
        json.dumps(
            {
                "solvers": {
                    "p2rank": {
                        "invariance_max_drift": 0.0,
                        "overall": {
                            "n": 27,
                            "n_ok": 27,
                            "mean_pr_auc": 0.1271,
                            "mean_auroc": 0.6806,
                            "mean_max_ji_top5": 0.1571,
                            "top5_hit_rate": 9 / 27,
                            "symmetry_collapsed_top5_hit_rate": 9 / 27,
                            "dca_hit_4a_rate": 6 / 27,
                            "dcc_hit_10a_rate": 13 / 27,
                            "median_runtime_sec": 2.18,
                            "mean_runtime_sec": 2.24,
                        },
                        "preformed": {"mean_pr_auc": 0.1073},
                        "cryptic": {"mean_pr_auc": 0.1607},
                        "control2a": {
                            "n_evaluated": 27,
                            "n_p_lt_005": 13,
                            "mean_patch_z_score": 1.6086,
                            "mean_residue_z_score": 3.4300,
                        },
                    }
                }
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (res_dir / "traditional_ml_tier1_comparisons.json").write_text(
        json.dumps(
            {
                "families": {
                    "vs_classical_leader_full": {
                        "baseline_solver": "pykvfinder",
                        "comparisons": [
                            {
                                "baseline_name": "pykvfinder",
                                "candidate_name": "p2rank",
                                "delta_pr_auc": -0.0201,
                                "delta_auroc": -0.0233,
                                "prevalence_neutral_pass": False,
                                "verdict": "NOT_SUPERIOR",
                                "pr_auc_gate": {
                                    "p_one_sided_greater": 1.0,
                                    "p_holm": 1.0,
                                    "p_holm_global": 1.0,
                                    "r_rb": -0.0265,
                                    "bca_ci": [-0.0814, 0.0200],
                                    "ipw_mean_diff": -0.0236,
                                },
                            }
                        ],
                    }
                }
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (res_dir / "traditional_ml_tier1_leakage_comparisons.json").write_text(
        json.dumps(
            {
                "n_targets": 27,
                "zero_leakage_l2_l3": [
                    {
                        "solver_name": "p2rank",
                        "n_clean": 25,
                        "vs_classical_leader": {
                            "mean_pr_auc_baseline": 0.1539,
                            "mean_pr_auc_candidate": 0.1252,
                            "delta_pr_auc": -0.0286,
                            "holm_mathematically_infeasible": False,
                            "global_holm_mathematically_infeasible": False,
                            "verdict": "NOT_SUPERIOR",
                            "pr_auc_gate": {"p_one_sided_greater": 1.0, "p_holm": 1.0},
                        },
                    }
                ],
                "zero_leakage_strict_l0": [
                    {
                        "solver_name": "p2rank",
                        "n_clean": 18,
                        "vs_classical_leader": {
                            "mean_pr_auc_candidate": 0.1084,
                            "delta_pr_auc": -0.0197,
                            "holm_mathematically_infeasible": False,
                            "global_holm_mathematically_infeasible": False,
                            "verdict": "NOT_SUPERIOR",
                            "pr_auc_gate": {"p_one_sided_greater": 1.0},
                        },
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    clean_readme = (
        "## Executive\n"
        "| Champion / Key Solver | Full `PR-AUC` | Full `AUROC` | `max-JI@5` | `Top-5` (`Sym-T5`) |\n"
        "| :--- | :-: | :-: | :-: | :-: |\n"
        "| `pykvfinder` | `0.1472` | `0.7039` | `0.1585` | `29.6%` (`29.6%`) |\n"
    )
    clean_classical = (
        "## 2. Leaderboard\n\n"
        "| Rank | Solver | `ok/27` | `PR-AUC` | `AUROC` | `max-JI@5` | `Top-5` (`Sym-T5`) | `Nat-Pkt JI@5` (`Nat-T5`) | `DCA<=4A` | `DCC<=10A` | Pre (`n=17`) | Cry (`n=10`) | `C2A Patch z` (`p<0.05`) / `Res z` | Inv. Drift | Med / Mean RT |\n"
        "| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |\n"
        "| 1 | `pykvfinder` | 27/27 | 0.1472 | 0.7039 | 0.1585 | 29.6% (29.6%) | 0.1990 (33.3%) | 25.9% | 37.0% | 0.1176 | 0.1975 | +1.4073 (11/27) / +3.5398 | `0.00e+00` | 1.45s / 1.77s |\n"
        "| 2 | `sbsmma` | 27/27 | 0.0761 | 0.6285 | 0.0738 | 11.1% (14.8%) | N/A | 18.5% | 29.6% | 0.0570 | 0.1086 | +0.1711 (0/27) / +1.9417 | `1.00e-10` | 1.05s / 5.68s |\n\n"
        "## 3. Paired Comparisons\n\n"
        "| Candidate | vs `pykvfinder` `ΔPR-AUC` | `p_1sided` | `p_Holm` | `p_Holm_global (M=42)` | `r_rb` | `BCa 95% CI` | `ΔAUROC` | `IPW ΔPR` | `Prev-NP` | Verdict (`vs pykvfinder`) |\n"
        "| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |\n"
        "| `sbsmma` | -0.0710 | 1.0000 | 1.0000 | N/A | -0.4868 | `[-0.1580, -0.0263]` | -0.0755 | -0.0747 | False | `SEED_REGIME_UNCOMPARABLE` |\n\n"
        "## 4. Specificity\n\n"
        "| Solver | `Z_spatial` | **Size-Resid `Z`** | `H*_ann` | **Size-Resid `H*_ann`** | Adaptive FAR (`n/11`) | Annular FAR (`n/11`) | Seeded Pseudo-Seed |\n"
        "| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :--- |\n"
        "| `pykvfinder` | 0.4242 | **0.4478** | 0.4714 | **0.5118** | 45.5% (5/11) | 27.3% (3/11) | — |\n"
        "| `sbsmma` | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | N/A (seed) | Z=0.5926, SR=0.5993, H*=0.4545, H*SR=0.4512, FAR=27.3% |\n\n"
        "## 5. Detrended Ablations\n\n"
        "| Ablation Solver | Track | Raw Baseline | `ok/27` | Detrended `PR-AUC` | `ΔPR-AUC` vs Raw | Detrended `AUROC` | `ΔAUROC` vs Raw | `max-JI@5` | `Top-5` | `p_1sided` | `p_Holm (m=6)` | `r_rb` | Pre (`n=17`) | Cry (`n=10`) | `C2A Patch z` (`p<0.05`) / `Res z` |\n"
        "| :--- | :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |\n"
        "| `stt_kirchhoff_detrended` | A | `stt_kirchhoff` | 27/27 | 0.0741 | +0.0281 | 0.5680 | +0.1020 | 0.0824 | 0.0% | 0.0000 | 0.0000 | +0.8571 | 0.0633 | 0.0924 | +0.4112 (1/27) / +1.8393 |\n"
    )
    clean_tml = (
        "## 2. Leaderboard\n\n"
        "| Rank | Solver | `ok/27` | Full `PR-AUC` | Full `AUROC` | `max-JI@5` | `Top-5` (`Sym-T5`) | `DCA<=4A` | `DCC<=10A` | Pre (`n=17`) | Cry (`n=10`) | `C2A Patch z` (`p<0.05`) / `Res z` | `L2/L3` Clean (`N`: PR / Infl.) | `Strict-L0` (`N`: PR) | Inv. Drift | Med / Mean RT |\n"
        "| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |\n"
        "| 1 | `p2rank` | 27/27 | 0.1271 | 0.6806 | 0.1571 | 33.3% (33.3%) | 22.2% | 48.1% | 0.1073 | 0.1607 | +1.6086 (13/27) / +3.4300 | 25/27: 0.1252 (+0.0256) | 18/27: 0.1084 | `0.00e+00` | 2.18s / 2.24s |\n\n"
        "## 3.1 Full Comparisons\n\n"
        "| Solver | vs `pykvfinder` `ΔPR-AUC` | `p_1sided` | `p_Holm (m=3)` | `p_Holm_global (M=42)` | `r_rb` | `BCa 95% CI` | `ΔAUROC` | `IPW ΔPR` | `Prev-NP` | Verdict (`vs pykv`) |\n"
        "| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |\n"
        "| `p2rank` | -0.0201 | 1.0000 | 1.0000 | 1.0000 | -0.0265 | `[-0.0814, +0.0200]` | -0.0233 | -0.0236 | False | `NOT_SUPERIOR` |\n\n"
        "## 3.2 Zero-Leakage Comparisons\n\n"
        "| Solver | `L2/L3` `N_clean` | `L2/L3` Base PR | `L2/L3` Cand PR | `L2/L3` `ΔPR` | `L2/L3` `p_1sided` | `L2/L3` `p_Holm` | `L2/L3` Inf? | `L2/L3` Verdict | `Strict-L0` `N_clean` | `Strict-L0` Cand PR | `Strict-L0` `ΔPR` | `Strict-L0` `p_1sided` | `Strict-L0` Inf? | `Strict-L0` Verdict |\n"
        "| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |\n"
        "| `p2rank` | 25/27 | 0.1539 | 0.1252 | -0.0286 | 1.0000 | 1.0000 | False/False | `NOT_SUPERIOR` | 18/27 | 0.1084 | -0.0197 | 1.0000 | False/False | `NOT_SUPERIOR` |\n"
    )
    readme_p = tmp_path / "experiments" / "README.md"
    cl_p = bench_dir / "classical_physics.md"
    tml_p = bench_dir / "traditional_ml.md"
    readme_p.write_text(clean_readme, encoding="utf-8")
    cl_p.write_text(clean_classical, encoding="utf-8")
    tml_p.write_text(clean_tml, encoding="utf-8")
    assert rhc.check_md_json_numeric_ssot(tmp_path) == []

    # 1. Section-3 paired comparison mutations (ΔPR-AUC, Verdict, p_Holm) + detrending ablation mutations
    cl_p.write_text(
        clean_classical.replace("-0.0710", "+0.9999")
        .replace("`SEED_REGIME_UNCOMPARABLE`", "`SUPERIOR`")
        .replace("+0.0281", "+0.9999")
        .replace("| 0.0000 | 0.0000 | +0.8571", "| 0.0000 | 0.9999 | +0.8571"),
        encoding="utf-8",
    )
    v1 = "\n".join(rhc.check_md_json_numeric_ssot(tmp_path))
    assert "delta_pr_auc" in v1
    assert "verdict drift" in v1
    assert "detrending delta_pr_auc" in v1
    assert "detrending p_Holm" in v1
    cl_p.write_text(clean_classical, encoding="utf-8")

    # 2. Zero-leakage comparison table & leaderboard L2/L3 / Strict-L0 / Inv. Drift / RT mutations
    tml_p.write_text(
        clean_tml.replace("25/27: 0.1252 (+0.0256)", "25/27: 0.9999 (+0.0256)")
        .replace("18/27: 0.1084", "18/27: 0.9999")
        .replace("`0.00e+00`", "`9.99e-01`")
        .replace("2.18s / 2.24s", "99.99s / 2.24s")
        .replace("| -0.0286 |", "| +0.9999 |")
        .replace("| `NOT_SUPERIOR` | 18/27", "| `SUPERIOR` | 18/27"),
        encoding="utf-8",
    )
    v2 = "\n".join(rhc.check_md_json_numeric_ssot(tmp_path))
    assert "L2/L3 Clean PR-AUC" in v2
    assert "Strict-L0 PR-AUC" in v2
    assert "Inv. Drift" in v2
    assert "Med RT" in v2
    assert "L2/L3 delta_pr_auc" in v2
    assert "L2/L3 Verdict" in v2
    tml_p.write_text(clean_tml, encoding="utf-8")

    # 3. Single header renames, deleted FAR (k/11) count, N/A (0.9999) fabrication, and duplicate solver rows
    for old_hdr, new_hdr in (
        ("`H*_ann`", "`H_ann`"),
        ("`Z_spatial`", "`Z_foo`"),
        ("`Nat-Pkt JI@5` (`Nat-T5`)", "`Native JI@5`"),
        ("`C2A Patch z` (`p<0.05`) / `Res z`", "`Control 2A z`"),
        ("`ok/27`", "`ok_27`"),
        ("Seeded Pseudo-Seed", "Diagnostic"),
    ):
        cl_p.write_text(clean_classical.replace(old_hdr, new_hdr, 1), encoding="utf-8")
        assert rhc.check_md_json_numeric_ssot(tmp_path), f"Renaming {old_hdr} -> {new_hdr} was not caught"

    # Deleting (5/11) inside Adaptive FAR must fail
    cl_p.write_text(clean_classical.replace("45.5% (5/11)", "45.5%"), encoding="utf-8")
    assert any("missing Adaptive FAR '(k/N)' count" in v for v in rhc.check_md_json_numeric_ssot(tmp_path))

    # Writing N/A (0.9999) on a null cell must fail
    cl_p.write_text(clean_classical.replace("| N/A | 18.5%", "| N/A (0.9999) | 18.5%"), encoding="utf-8")
    assert any("fabricated Nat-Pkt JI@5" in v for v in rhc.check_md_json_numeric_ssot(tmp_path))

    # Duplicate solver row in leaderboard or specificity table must fail
    dup_line = "| 1 | `pykvfinder` | 27/27 | 0.1472 | 0.7039 | 0.1585 | 29.6% (29.6%) | 0.1990 (33.3%) | 25.9% | 37.0% | 0.1176 | 0.1975 | +1.4073 (11/27) / +3.5398 | `0.00e+00` | 1.45s / 1.77s |"
    cl_p.write_text(clean_classical.replace(dup_line, dup_line + "\n" + dup_line, 1), encoding="utf-8")
    assert any("duplicate solver row 'pykvfinder'" in v for v in rhc.check_md_json_numeric_ssot(tmp_path))
    cl_p.write_text(clean_classical, encoding="utf-8")

    # 4. Compact-JSON omitted control2a / Sym-T5 / DCA / DCC nulls must still catch fabricated values
    cl_sum_path = res_dir / "classical_tier1_summary.json"
    cl_sum_data = json.loads(cl_sum_path.read_text(encoding="utf-8"))
    del cl_sum_data["solvers"]["pykvfinder"]["control2a"]
    del cl_sum_data["solvers"]["pykvfinder"]["overall"]["symmetry_collapsed_top5_hit_rate"]
    del cl_sum_data["solvers"]["pykvfinder"]["overall"]["dca_hit_4a_rate"]
    del cl_sum_data["solvers"]["pykvfinder"]["overall"]["dcc_hit_10a_rate"]
    cl_sum_path.write_text(json.dumps(cl_sum_data) + "\n", encoding="utf-8")
    v_nulls = "\n".join(rhc.check_md_json_numeric_ssot(tmp_path))
    assert "fabricated C2A value" in v_nulls
    assert "fabricated Sym-T5 value" in v_nulls
    assert "fabricated DCA<=4A value" in v_nulls
    assert "fabricated DCC<=10A value" in v_nulls

    # 5. Deleting experiments/README.md fails closed
    readme_p.unlink()
    assert any("experiments/README.md:1: missing report file" in v for v in rhc.check_md_json_numeric_ssot(tmp_path))


def test_ast_and_private_api_isolation_catch_tuple_unpack_indirect_getattr_spec_and_fromlist(tmp_path: Path) -> None:
    """Catch tuple unpacking, getattr(importlib, 'import_module'), spec_from_file_location, chained getattr & __import__ fromlist."""
    (tmp_path / "src" / "evalpipe").mkdir(parents=True)
    (tmp_path / "scripts").mkdir(parents=True)

    (tmp_path / "src" / "evalpipe" / "sneaky_r3.py").write_text(
        "import importlib\n"
        "import importlib.util\n"
        "im, = (importlib.import_module,)\n"
        "im('allostery')\n"
        "getattr(importlib, 'import_module')('allostery.registry')\n"
        "importlib.util.spec_from_file_location('x', 'src/allostery/registry.py')\n",
        encoding="utf-8",
    )
    ast_viols = rhc.check_ast_import_isolation(tmp_path)
    assert len(ast_viols) == 3

    (tmp_path / "scripts" / "sneaky_priv_r3.py").write_text(
        "import importlib\n"
        "import importlib.util\n"
        "import evalpipe\n"
        "from evalpipe import runner as r\n"
        "alias, _ = r, None\n"
        "alias._enforce_holdout_guard('tier2_holdout')\n"
        "getattr(importlib, 'import_module')('evalpipe._version')\n"
        "importlib.util.spec_from_file_location('x', 'src/evalpipe/_version.py')\n"
        "getattr(evalpipe, 'runner')._enforce_holdout_guard('tier2_holdout')\n"
        "getattr(getattr(evalpipe, 'runner'), '_enforce_holdout_guard')\n"
        "__import__('evalpipe', fromlist=['_version'])\n",
        encoding="utf-8",
    )
    priv_viols = rhc.check_private_api_isolation(tmp_path)
    joined = "\n".join(priv_viols)
    assert len(priv_viols) == 6, joined
    assert "evalpipe.runner._enforce_holdout_guard" in joined
    assert "importlib.import_module('evalpipe._version')" in joined
    assert "spec_from_file_location('evalpipe._version')" in joined
    assert "__import__('evalpipe._version')" in joined


def test_bibtex_unclosed_quote_and_hidden_test_dir_mirroring(tmp_path: Path) -> None:
    """Flag unclosed double quotes in BibTeX entries and hidden dot-dirs containing .py files under tests/."""
    bib = tmp_path / "docs" / "references.bib"
    bib.parent.mkdir(parents=True)
    catalog = tmp_path / "docs" / "background" / "benchmark_target_catalog.md"
    catalog.parent.mkdir(parents=True)
    catalog.write_text("# Catalog\n", encoding="utf-8")

    bib.write_text(
        '@article{unclosedq2024, author = {Doe}, title = "Unclosed Quote, year = {2024},}\n',
        encoding="utf-8",
    )
    bib_viols = rhc.check_canonical_bibliography(tmp_path)
    assert any("unclosed double quote" in v for v in bib_viols), bib_viols

    # Dot-prefixed hidden test dir with .py is caught; .pytest_cache and __pycache__ remain ignored
    (tmp_path / "tests" / ".hidden").mkdir(parents=True)
    (tmp_path / "tests" / ".hidden" / "test_secret.py").write_text("def test_x(): pass\n", encoding="utf-8")
    (tmp_path / "tests" / ".pytest_cache").mkdir(parents=True)
    (tmp_path / "tests" / ".pytest_cache" / "cached.py").write_text("", encoding="utf-8")
    (tmp_path / "tests" / "__pycache__").mkdir(parents=True)
    (tmp_path / "tests" / "__pycache__" / "mod.pyc").write_bytes(b"")

    mirror_viols = rhc.check_test_mirroring(tmp_path)
    joined = "\n".join(mirror_viols)
    assert "tests/.hidden/test_secret.py" in joined
    assert ".pytest_cache" not in joined
    assert "__pycache__" not in joined


def test_git_boundary_catches_tracked_ignored_cache_artifacts_and_mixed_case(tmp_path: Path) -> None:
    """Flag tracked gitignored files, cache/OS artifacts (.DS_Store/*.pyc/.pytest_cache/.ruff_cache), and mixed-case paths."""
    forbidden_tracked = [
        ".DS_Store",
        "docs/.DS_Store",
        "src/evalpipe/cli.pyc",
        "src/evalpipe/__pycache__/cli.cpython-313.pyc",
        ".pytest_cache/README.md",
        ".ruff_cache/CACHEDIR.TAG",
        "allosteric_sites.egg-info/PKG-INFO",
        "dist/allosteric_sites-0.8.0.tar.gz",
        "build/lib/foo.py",
        ".coverage",
        "htmlcov/index.html",
        "OUTPUTS/leaked.json",
        ".Local/tool.py",
        "Data/Corpus_2026/a.txt",
        "docs/.ENV.local",
        "model.CIF",
    ]
    viols = rhc.check_git_tracking_and_size_boundary(forbidden_tracked, [], tmp_path)
    joined = "\n".join(viols)
    for bad in forbidden_tracked:
        assert f"[GIT] {bad}:1:" in joined, f"Expected violation for {bad}"
    assert len(viols) == len(forbidden_tracked)

    # Real git repo: tracked file matching .gitignore is flagged via git ls-files -i -c --exclude-standard
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text("*.secretlog\n", encoding="utf-8")
    (tmp_path / "notes.secretlog").write_text("oops\n", encoding="utf-8")
    subprocess.run(["git", "add", ".gitignore"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "-f", "notes.secretlog"], cwd=tmp_path, check=True)
    git_viols = rhc.check_git_tracking_and_size_boundary([".gitignore", "notes.secretlog"], [], tmp_path)
    assert any("notes.secretlog" in v and "matches .gitignore" in v for v in git_viols), git_viols
