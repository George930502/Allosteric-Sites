"""Unit tests for scripts/repo_hygiene_check.py."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import repo_hygiene_check as rhc


def test_ast_import_isolation_catches_forbidden_edges(tmp_path: Path) -> None:
    (tmp_path / "src" / "evalpipe").mkdir(parents=True)
    (tmp_path / "src" / "allostery").mkdir(parents=True)
    (tmp_path / "src" / "evalpipe" / "bad.py").write_text("import allostery\n", encoding="utf-8")
    (tmp_path / "src" / "allostery" / "bad2.py").write_text("from scripts import run_benchmarks\n", encoding="utf-8")

    viols = rhc.check_ast_import_isolation(tmp_path)
    assert len(viols) == 2
    assert any("src/evalpipe/bad.py" in v and "allostery" in v for v in viols)
    assert any("src/allostery/bad2.py" in v and "scripts" in v for v in viols)


def test_test_mirroring_enforces_evalpipe_allostery_and_scripts(tmp_path: Path) -> None:
    for rel in (
        "src/evalpipe/__init__.py",
        "src/evalpipe/alpha.py",
        "src/allostery/_core.py",
        "src/allostery/classical/beta.py",
        "scripts/gamma.py",
    ):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("", encoding="utf-8")

    viols = rhc.check_test_mirroring(tmp_path)
    assert len(viols) == 4

    for t_rel in (
        "tests/evalpipe/test_alpha.py",
        "tests/allostery/test_core.py",
        "tests/allostery/test_classical_beta.py",
        "tests/scripts/test_gamma.py",
    ):
        tp = tmp_path / t_rel
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_text("", encoding="utf-8")

    assert rhc.check_test_mirroring(tmp_path) == []


def test_bibtex_strict_integrity_checks(tmp_path: Path) -> None:
    bib = tmp_path / "docs" / "references.bib"
    bib.parent.mkdir(parents=True, exist_ok=True)

    # Clean BibTeX passes with 0 violations
    bib.write_text(
        "@article{smith2024allo,\n"
        "  author = {Smith, Alice},\n"
        "  title = {Allosteric Sites and Dynamics},\n"
        "  journal = {Journal of Science \\& Engineering},\n"
        "  year = {2024},\n"
        "}\n",
        encoding="utf-8",
    )
    assert rhc.check_canonical_bibliography(tmp_path) == []

    # Trigger every strict BibTeX gate
    bib.write_text(
        "@article{Škrhák2024,\n"
        "  title = {RETRACTED: Bad Paper},\n"
        "  booktitle = {Invalid Booktitle},\n"
        "  journal = {Science & Nature},\n"
        "}\n"
        "@article{dupkey,\n"
        "  title = {Same Title Here},\n"
        "}\n"
        "@article{dupkey,\n"
        "  title = {Same Title Here!},\n"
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


def test_stale_reference_patterns_catch_expanded_rules(tmp_path: Path) -> None:
    sample = tmp_path / "docs" / "sample.md"
    sample.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        '"protocol_' + 'version": "3.3"',
        "r_bio3d_" + "rscript_path",
        "lab-" + "pro6000",
        "hmi-" + "pro6000",
        "outputs/adversarial_" + "audit/test.cif",
        "uniprot-" + "database skill",
        "Anti" + "gravity",
        "Policy " + "D2",
        "Wave " + "3",
        "A-" + "D2",
        "A-" + "D3",
    ]
    sample.write_text("\n".join(lines) + "\n", encoding="utf-8")

    viols = rhc.check_stale_references(["docs/sample.md"], tmp_path)
    assert len(viols) == len(lines)


def test_git_size_cap_constant_is_256kb(tmp_path: Path) -> None:
    assert rhc.MAX_EXPERIMENTS_FILE_BYTES == 256_000
    exp_file = tmp_path / "experiments" / "too_large.json"
    exp_file.parent.mkdir(parents=True)
    exp_file.write_bytes(b"x" * (rhc.MAX_EXPERIMENTS_FILE_BYTES + 1))

    viols = rhc.check_git_tracking_and_size_boundary([], ["experiments/too_large.json"], tmp_path)
    assert len(viols) == 1
    assert "[SIZE]" in viols[0]


def test_repo_ast_and_test_mirroring_are_clean() -> None:
    assert rhc.check_ast_import_isolation(ROOT) == []
    assert rhc.check_test_mirroring(ROOT) == []
