"""Automated Repository Hygiene Gatekeeper (evalpipe 0.5.0 / Protocol v3.4 / v1.2).

Enforces six non-negotiable repository invariants in CI:
  (a) AST one-way import isolation:
      - src/evalpipe NEVER imports allostery or submissions
      - src/* NEVER imports scripts or tests
  (b) Git tracking & size boundary:
      - git ls-files contains ZERO tracked files under .local/, .tools/, .agents/,
        .internal/, docs_zh/, data/corpus*/, src/litpipe/, tests/litpipe/, configs/,
        curation_outputs/, root AGENTS.md, src/*/AGENTS.md, or non-.gitkeep files
        under outputs/, data/cache/, data/downloads/
      - git ls-files contains ZERO *.cif, *.pdb, *.sqlite, *.db, *.pdf, or .env files
      - NO tracked or untracked non-ignored file under experiments/ exceeds 250 KB
        (256,000 bytes)
  (c) Forbidden temporal / process filenames:
      - All tracked and untracked non-ignored files under src/, tests/, scripts/,
        experiments/, docs/ (excluding locked data/benchmarks/) must NOT contain
        versioned, temporal, or process labels in their filename stems
  (d) Markdown link integrity & portability:
      - Zero file:// URIs in tracked/untracked non-ignored .md files
      - Every local relative markdown link resolves to an existing path on disk
  (e) Zero stale references:
      - Flags relocated/removed identifiers (litpipe, curation_outputs, trackb_expansion,
        stage1_v31, v31_hardening, run_stage1_baselines, experiments/runs/stage1_,
        experiments/notes/stage1_, legacy phase2b/prestage1/gate0/docs/0X_*, deleted
        stage0 & internal filenames, plus retired pre-v0.5.0 identifiers:
        tier2a_checkpoint, tier2b_holdout, ml_dl.md, run_ml_baselines, pocket_ml,
        geometric_dl, discovery_workflow.md, cross_paradigm_reference.md,
        cross_paradigm_tier1_, allostery.hybrid.cross_paradigm, conformational_modes,
        binding_leverage_stress, CoVibAllAtomZigZagFPocketSolver,
        COVIBPaperFaithfulSolver, covib_allatom_zigzag_fpocket,
        QUARANTINED_CROSS_PARADIGM, evalpipe 0.3.0, Protocol v3.2, and retired
        pre-v0.6.0 identifiers: bio3d_nma_cna, Bio3DNMACNASolver, encom_nrgten,
        EnCoMNRGTENSolver, evalpipe 0.4.0, Protocol v3.3) outside the
        explicit historical whitelist
  (f) Canonical bibliography sanity:
      - docs/references.bib exists, is non-empty, contains at least one BibTeX @entry,
        and has balanced curly braces

Exits 0 on a clean repository, 1 with exact `file:line` diagnostics on any violation.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_IMPORTS: dict[str, set[str]] = {
    "src/evalpipe": {"allostery", "submissions"},
    "src": {"scripts", "tests"},
}

MAX_EXPERIMENTS_FILE_BYTES: int = 256_000

FORBIDDEN_TRACKED_PREFIXES: tuple[str, ...] = (
    ".local/",
    ".tools/",
    ".agents/",
    ".internal/",
    "docs_zh/",
    "src/litpipe/",
    "tests/litpipe/",
    "configs/",
    "curation_outputs/",
)

FORBIDDEN_TRACKED_EPHEMERAL_DIRS: tuple[str, ...] = (
    "outputs/",
    "data/cache/",
    "data/downloads/",
)

FORBIDDEN_TRACKED_EXTENSIONS: tuple[str, ...] = (
    ".cif",
    ".pdb",
    ".sqlite",
    ".db",
    ".pdf",
)

FILENAME_SCAN_ROOTS: tuple[str, ...] = (
    "src/",
    "tests/",
    "scripts/",
    "experiments/",
    "docs/",
)

FORBIDDEN_FILENAME_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "versioned filename stem (use Git history & CHANGELOG.md instead)",
        re.compile(r"(?:^|[_-])v\d+(?:[_.]\d+)?(?:[_.-]|$)", re.IGNORECASE),
    ),
    (
        "temporal/process filename stem (expansion/hardening/audit/draft/final/backup/tmp)",
        re.compile(
            r"(?:^|[_-])(?:expansion|hardening|audit|draft|final|backup|tmp)(?:[_.-]|$)",
            re.IGNORECASE,
        ),
    ),
    (
        "stage-prefixed filename stem (use permanent semantic domain naming)",
        re.compile(r"^stage\d+_", re.IGNORECASE),
    ),
)

STALE_REFERENCE_WHITELIST: set[str] = {
    "scripts/repo_hygiene_check.py",
    "CHANGELOG.md",
    "experiments/negative_results.md",
}

STALE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("relocated 'litpipe' reference (moved to gitignored .local/litpipe/)", re.compile(r"litpipe", re.IGNORECASE)),
    (
        "relocated 'curation_outputs' reference (moved to gitignored .local/litpipe/)",
        re.compile(r"curation_outputs", re.IGNORECASE),
    ),
    (
        "refactored 'trackb_expansion' reference (use semantic classical modules)",
        re.compile(r"trackb_expansion", re.IGNORECASE),
    ),
    (
        "obsolete 'stage1_v31' reference (use experiments/benchmarks/classical_physics.md)",
        re.compile(r"stage1_v31", re.IGNORECASE),
    ),
    (
        "obsolete 'v31_hardening' reference (merged into semantic test modules)",
        re.compile(r"v31_hardening", re.IGNORECASE),
    ),
    (
        "renamed 'run_stage1_baselines' reference (use scripts/run_classical_baselines.py)",
        re.compile(r"run_stage1_baselines", re.IGNORECASE),
    ),
    (
        "removed 'experiments/runs/stage1_' path reference",
        re.compile(r"experiments/runs/stage1_", re.IGNORECASE),
    ),
    (
        "removed 'experiments/notes/stage1_' path reference",
        re.compile(r"experiments/notes/stage1_", re.IGNORECASE),
    ),
    ("legacy 'phase2b' / 'Phase 2B/2C/2D' reference", re.compile(r"\bphase\s*2[bcd]\b", re.IGNORECASE)),
    ("legacy 'prestage1' reference", re.compile(r"prestage1", re.IGNORECASE)),
    (
        "removed 'evalpipe gate0' / 'evalpipe check-gate0' command",
        re.compile(r"\bevalpipe\s+(?:check-)?gate0\b"),
    ),
    (
        "legacy numbered docs directory path (use docs/{background,theory,protocol}/)",
        re.compile(r"docs/0[1-5]_(?:background|domain_theory|governance|stage_gates|reference)"),
    ),
    (
        "renamed or removed stage0 script/report reference",
        re.compile(
            r"\b(?:"
            r"stage0_fetch_structures\.py|"
            r"stage0_build_manifests\.py|"
            r"stage0_profile_tier1_allostery\.py|"
            r"stage0_gate0_report\.json|"
            r"stage0_gate0_certification\.md|"
            r"stage0_blind_audit_evidence\.md|"
            r"stage0_audit_l[123]_[a-z]+\.py"
            r")\b"
        ),
    ),
    (
        "deleted or moved internal filename reference",
        re.compile(
            r"\b(?:"
            r"biophysics_curated_dataset\.json|"
            r"methodology_curated_dataset\.json|"
            r"discovery_curated_dataset\.json|"
            r"assurance_curated_dataset\.json|"
            r"assurance_framework(?:_v2)?\.md|"
            r"evaluation_neutrality_audit\.md|"
            r"frontier_science_ops(?:_v2_addendum|_evidence)\.md"
            r")\b"
        ),
    ),
    (
        "obsolete 'tier2a_checkpoint' split reference (replaced by v1.1 tier2_holdout)",
        re.compile(r"tier2a_checkpoint", re.IGNORECASE),
    ),
    (
        "obsolete 'tier2b_holdout' split reference (replaced by v1.1 tier2_holdout)",
        re.compile(r"tier2b_holdout", re.IGNORECASE),
    ),
    (
        "replaced 'ml_dl.md' report reference (use traditional_ml.md, deep_learning.md, hybrid_methods.md)",
        re.compile(r"\bml_dl\.md\b", re.IGNORECASE),
    ),
    (
        "renamed 'run_ml_baselines' script reference (use scripts/run_learned_baselines.py)",
        re.compile(r"run_ml_baselines", re.IGNORECASE),
    ),
    (
        "refactored 'pocket_ml' module reference (use allostery.ml.pocket_descriptors)",
        re.compile(r"(?:allostery\.ml\.|src/allostery/ml/|test_ml_)pocket_ml|\bpocket_ml\.py\b", re.IGNORECASE),
    ),
    (
        "refactored 'geometric_dl' module reference (use allostery.dl.geometric_gnn)",
        re.compile(r"\bgeometric_dl\b", re.IGNORECASE),
    ),
    (
        "relocated 'discovery_workflow.md' reference (moved to gitignored .local/discovery_workflow.md)",
        re.compile(r"discovery_workflow\.md", re.IGNORECASE),
    ),
    (
        "renamed 'cross_paradigm_reference.md' report reference (use experiments/benchmarks/hybrid_methods.md)",
        re.compile(r"cross_paradigm_reference\.md", re.IGNORECASE),
    ),
    (
        "renamed 'cross_paradigm_tier1_' result reference (use experiments/results/hybrid_tier1_*.json)",
        re.compile(r"cross_paradigm_tier1_", re.IGNORECASE),
    ),
    (
        "renamed 'allostery.hybrid.cross_paradigm' module reference (use allostery.hybrid.learned_hybrid)",
        re.compile(r"allostery\.hybrid\.cross_paradigm", re.IGNORECASE),
    ),
    (
        "removed 'conformational_modes' module reference (disqualified STRESS logged in NR-006)",
        re.compile(r"conformational_modes", re.IGNORECASE),
    ),
    (
        "removed 'binding_leverage_stress' solver reference (disqualified STRESS logged in NR-006)",
        re.compile(r"binding_leverage_stress", re.IGNORECASE),
    ),
    (
        "removed 'CoVibAllAtomZigZagFPocketSolver' / COVIB solver reference (logged in NR-004/NR-005)",
        re.compile(
            r"CoVibAllAtomZigZagFPocketSolver|COVIBPaperFaithfulSolver|covib_allatom_zigzag_fpocket",
            re.IGNORECASE,
        ),
    ),
    (
        "removed 'QUARANTINED_CROSS_PARADIGM' verdict reference (hybrid is promoted symmetrically in Protocol v3.4)",
        re.compile(r"QUARANTINED_CROSS_PARADIGM"),
    ),
    (
        "stale 'evalpipe 0.3.0' reference (current harness is evalpipe 0.5.0)",
        re.compile(r"evalpipe\s+0\.3\.0", re.IGNORECASE),
    ),
    (
        "stale 'Protocol v3.2' reference (current protocol is Protocol v3.4)",
        re.compile(r"Protocol\s+v3\.2", re.IGNORECASE),
    ),
    (
        "retired 'bio3d_nma_cna' / 'Bio3DNMACNASolver' reference (Option C retirement logged in NR-007)",
        re.compile(r"bio3d_nma_cna|Bio3DNMACNASolver", re.IGNORECASE),
    ),
    (
        "retired 'encom_nrgten' / 'EnCoMNRGTENSolver' reference (Option C retirement logged in NR-007)",
        re.compile(r"encom_nrgten|EnCoMNRGTENSolver", re.IGNORECASE),
    ),
    (
        "stale 'evalpipe 0.4.0' reference (current harness is evalpipe 0.5.0)",
        re.compile(r"evalpipe\s+0\.4\.0", re.IGNORECASE),
    ),
    (
        "stale 'Protocol v3.3' reference (current protocol is Protocol v3.4)",
        re.compile(r"Protocol\s+v3\.3", re.IGNORECASE),
    ),
]

BINARY_EXTENSIONS: set[str] = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".pdf",
    ".pyc",
    ".sqlite",
    ".db",
    ".zip",
    ".gz",
    ".cif",
    ".pdb",
    ".woff",
    ".woff2",
}

MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
INLINE_CODE_RE = re.compile(r"`[^`]*`")
FILE_URI_PREFIX = "file://"
BIBTEX_ENTRY_RE = re.compile(r"^\s*@[a-zA-Z]+\s*\{\s*[^,\s]+\s*,", re.MULTILINE)


def _git_ls_files(root: Path = ROOT) -> list[str]:
    """Return tracked file paths (POSIX-style relative to repo root)."""
    proc = subprocess.run(
        ["git", "ls-files"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def _git_untracked_files(root: Path = ROOT) -> list[str]:
    """Return untracked non-gitignored working-tree file paths."""
    proc = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def check_ast_import_isolation(root: Path = ROOT) -> list[str]:
    """(a) Verify one-way import isolation via Python AST inspection."""
    violations: list[str] = []
    for pkg_rel, forbidden in FORBIDDEN_IMPORTS.items():
        pkg_dir = root / pkg_rel
        if not pkg_dir.is_dir():
            continue
        for py_file in sorted(pkg_dir.rglob("*.py")):
            rel = py_file.relative_to(root).as_posix()
            try:
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)
            except SyntaxError as exc:
                violations.append(f"[AST] {rel}:{exc.lineno or 1}: SyntaxError: {exc.msg}")
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".", 1)[0]
                        if top in forbidden:
                            violations.append(
                                f"[AST] {rel}:{node.lineno}: forbidden import '{alias.name}' "
                                f"(package {pkg_rel} must not import {top})"
                            )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".", 1)[0]
                    if top in forbidden:
                        violations.append(
                            f"[AST] {rel}:{node.lineno}: forbidden 'from {node.module} import ...' "
                            f"(package {pkg_rel} must not import {top})"
                        )
    return violations


def check_git_tracking_and_size_boundary(
    tracked: list[str],
    all_working_files: list[str],
    root: Path = ROOT,
) -> list[str]:
    """(b) Verify forbidden directories/artifacts are untracked and experiments/ files stay <= 250 KB."""
    violations: list[str] = []
    for path in tracked:
        lower = path.lower()
        name = Path(path).name
        matched_prefix = next(
            (prefix for prefix in FORBIDDEN_TRACKED_PREFIXES if path.startswith(prefix) or path == prefix.rstrip("/")),
            None,
        )
        if matched_prefix is not None:
            violations.append(f"[GIT] {path}:1: {matched_prefix} must be gitignored and untracked")
        elif path == "AGENTS.md" or re.match(r"^src/[^/]+/AGENTS\.md$", path):
            violations.append(
                f"[GIT] {path}:1: AGENTS.md and src/*/AGENTS.md must be gitignored and untracked (personal AI workflow config)"
            )
        elif re.match(r"^data/corpus[^/]*/", path):
            violations.append(f"[GIT] {path}:1: data/corpus*/ must be gitignored and untracked")
        elif any(path.startswith(prefix) for prefix in FORBIDDEN_TRACKED_EPHEMERAL_DIRS) and name != ".gitkeep":
            violations.append(f"[GIT] {path}:1: ephemeral cache/download/output file must not be tracked")
        elif any(lower.endswith(ext) for ext in FORBIDDEN_TRACKED_EXTENSIONS):
            violations.append(f"[GIT] {path}:1: binary/artifact extension must be gitignored and untracked")
        elif name == ".env":
            violations.append(f"[GIT] {path}:1: .env must be gitignored and untracked")

    for rel in all_working_files:
        if not rel.startswith("experiments/"):
            continue
        file_path = root / rel
        if not file_path.is_file():
            continue
        size = file_path.stat().st_size
        if size > MAX_EXPERIMENTS_FILE_BYTES:
            violations.append(
                f"[SIZE] {rel}:1: file size {size:,} bytes exceeds 250 KB ({MAX_EXPERIMENTS_FILE_BYTES:,} bytes) "
                "cap for experiments/ (move bulky raw runs to gitignored outputs/)"
            )

    return violations


def check_forbidden_filenames(all_working_files: list[str]) -> list[str]:
    """(c) Ban temporal, process, and versioned filename stems under governed directories."""
    violations: list[str] = []
    for rel in all_working_files:
        if not rel.startswith(FILENAME_SCAN_ROOTS):
            continue
        stem = Path(rel).stem
        for label, pattern in FORBIDDEN_FILENAME_PATTERNS:
            if pattern.search(stem):
                violations.append(f"[NAME] {rel}:1: {label}")
    return violations


def _resolve_md_target(raw_target: str, md_path: Path, root: Path) -> Path | None:
    """Resolve a markdown link target to a local filesystem Path, or None if external/anchor."""
    target = raw_target.strip()
    if target.startswith("<") and target.endswith(">"):
        target = target[1:-1].strip()
    if not target or target.startswith(("#", "http://", "https://", "mailto:", "ftp:")):
        return None

    target_no_frag = target.split("#", 1)[0]
    if not target_no_frag:
        return None
    target_no_frag = unquote(target_no_frag)

    if target_no_frag.startswith(FILE_URI_PREFIX):
        abs_str = target_no_frag[len(FILE_URI_PREFIX) :]
        return Path(abs_str)

    if target_no_frag.startswith("/"):
        return root / target_no_frag.lstrip("/")
    return (md_path.parent / target_no_frag).resolve()


def check_markdown_links(candidate_files: list[str], root: Path = ROOT) -> list[str]:
    """(d) Verify all local links in tracked/untracked .md files are portable and exist."""
    violations: list[str] = []
    for rel in candidate_files:
        if not rel.endswith(".md"):
            continue
        md_path = root / rel
        if not md_path.is_file():
            continue
        in_fence = False
        for lineno, line in enumerate(
            md_path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1
        ):
            stripped = line.lstrip()
            if stripped.startswith(("```", "~~~")):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            cleaned_line = INLINE_CODE_RE.sub("", line)
            flagged_file_uri = False
            for match in MD_LINK_RE.finditer(cleaned_line):
                raw_target = match.group(1)
                stripped_target = raw_target.strip().strip("<>")
                if stripped_target.startswith(FILE_URI_PREFIX):
                    violations.append(
                        f"[LINK] {rel}:{lineno}: non-portable file:// URI '{raw_target}' "
                        "(use repo-relative markdown link)"
                    )
                    flagged_file_uri = True
                    continue
                resolved = _resolve_md_target(raw_target, md_path, root)
                if resolved is None:
                    continue
                if not resolved.exists():
                    violations.append(
                        f"[LINK] {rel}:{lineno}: broken link target '{raw_target}' "
                        f"(resolved to '{resolved}')"
                    )
            if not flagged_file_uri and FILE_URI_PREFIX in cleaned_line:
                violations.append(
                    f"[LINK] {rel}:{lineno}: non-portable file:// URI (use repo-relative markdown link)"
                )
    return violations


def check_stale_references(candidate_files: list[str], root: Path = ROOT) -> list[str]:
    """(e) Flag relocated, renamed, or legacy identifiers across the working tree."""
    violations: list[str] = []
    for rel in candidate_files:
        if rel in STALE_REFERENCE_WHITELIST:
            continue
        file_path = root / rel
        if not file_path.is_file() or file_path.suffix.lower() in BINARY_EXTENSIONS:
            continue
        try:
            text = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            is_negative_test_assertion = rel.startswith("tests/") and bool(
                re.search(r"^\s*assert\s+.*\bnot\s+in\b", line)
            )
            for label, pattern in STALE_PATTERNS:
                if is_negative_test_assertion and label.startswith("retired '"):
                    continue
                if pattern.search(line):
                    violations.append(f"[STALE] {rel}:{lineno}: {label}")
    return violations


def check_canonical_bibliography(root: Path = ROOT) -> list[str]:
    """(f) Verify docs/references.bib exists, is non-empty, and is valid BibTeX."""
    rel = "docs/references.bib"
    path = root / rel
    if not path.is_file():
        return [f"[BIB] {rel}:1: canonical bibliography file missing"]

    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        return [f"[BIB] {rel}:1: canonical bibliography file is empty"]

    violations: list[str] = []
    if not BIBTEX_ENTRY_RE.search(text):
        violations.append(f"[BIB] {rel}:1: no valid BibTeX '@type{{key,' entry found")

    depth = 0
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.lstrip()
        if stripped.startswith("%"):
            continue
        for ch in line:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth < 0:
                    violations.append(f"[BIB] {rel}:{lineno}: unmatched closing brace '}}' in BibTeX")
                    return violations
    if depth != 0:
        violations.append(f"[BIB] {rel}:1: unbalanced braces in BibTeX (unclosed '{{' count: {depth})")

    return violations


def run_all_checks(root: Path = ROOT) -> list[str]:
    """Run all six automated repository hygiene checks and return list of violations."""
    tracked = _git_ls_files(root)
    untracked = _git_untracked_files(root)
    all_working_files = sorted(set(tracked) | set(untracked))

    violations: list[str] = []
    violations.extend(check_ast_import_isolation(root))
    violations.extend(check_git_tracking_and_size_boundary(tracked, all_working_files, root))
    violations.extend(check_forbidden_filenames(all_working_files))
    violations.extend(check_markdown_links(all_working_files, root))
    violations.extend(check_stale_references(all_working_files, root))
    violations.extend(check_canonical_bibliography(root))
    return violations


def main() -> int:
    violations = run_all_checks(ROOT)
    if violations:
        print(f"Repository Hygiene Check FAILED ({len(violations)} violation(s)):", file=sys.stderr)
        for v in violations:
            print(f"  {v}", file=sys.stderr)
        return 1
    print("Repository Hygiene Check PASSED (0 violations).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
