"""Automated Repository Hygiene Gatekeeper (evalpipe 0.5.1 / Protocol v3.4 / v1.2).

Enforces seven non-negotiable repository invariants in CI:
  (a) AST one-way import isolation:
      - ``src/evalpipe`` NEVER imports ``allostery`` or ``submissions``
      - ``src/*`` NEVER imports ``scripts`` or ``tests``
  (b) Git tracking & size boundary:
      - ``git ls-files`` contains ZERO tracked files under ``.local/``, ``.tools/``,
        ``.agents/``, ``.internal/``, ``docs_zh/``, ``data/corpus*/``, ``data/cache/``,
        ``data/downloads/``, ``src/litpipe/``, ``tests/litpipe/``, ``configs/``,
        ``curation_outputs/``, root ``AGENTS.md``, ``src/*/AGENTS.md``, or non-``.gitkeep``
        files under ``outputs/``
      - ``git ls-files`` contains ZERO ``*.cif``, ``*.pdb``, ``*.sqlite``, ``*.db``,
        ``*.pdf``, or ``.env`` files
      - NO tracked or untracked non-ignored file under ``experiments/`` exceeds 250 KiB
        (256,000 bytes)
  (c) Forbidden temporal / process filenames:
      - All tracked and untracked non-ignored files under ``src/``, ``tests/``,
        ``scripts/``, ``experiments/``, ``docs/`` (excluding locked ``data/benchmarks/``)
        must NOT contain versioned, temporal, or process labels in their filename stems
  (d) Markdown link integrity & portability:
      - Zero ``file://`` URIs in tracked/untracked non-ignored ``.md`` files
      - Every local relative markdown link resolves to an existing path on disk
  (e) Zero stale or internal-process references:
      - Flags retired/removed identifiers, stale protocol/harness stamps, private hostnames,
        and opaque internal sprint labels outside the explicit historical whitelist
  (f) Strict canonical bibliography integrity:
      - ``docs/references.bib`` exists, is non-empty, has balanced braces, 0 duplicate keys,
        0 non-ASCII keys, 0 unescaped ``&``, 0 retracted entries, 0 ``@article`` entries with
        ``booktitle``, and 0 duplicate normalized titles
  (g) 1-to-1 test mirroring:
      - Every Python module under ``src/evalpipe/*.py``, ``src/allostery/**/*.py``, and
        ``scripts/*.py`` (excluding ``__init__.py`` and ``conftest.py``) has a mirrored
        test module under ``tests/{evalpipe,allostery,scripts}/``

Exits 0 on a clean repository, 1 with exact ``file:line`` diagnostics on any violation.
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
    "data/cache/",
    "data/downloads/",
    "src/litpipe/",
    "tests/litpipe/",
    "configs/",
    "curation_outputs/",
)

FORBIDDEN_TRACKED_EPHEMERAL_DIRS: tuple[str, ...] = ("outputs/",)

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
        "renamed 'run_stage1_baselines' reference (use scripts/run_benchmarks.py)",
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
        "obsolete 'tier2a_checkpoint' split reference (replaced by tier2_holdout)",
        re.compile(r"tier2a_checkpoint", re.IGNORECASE),
    ),
    (
        "obsolete 'tier2b_holdout' split reference (replaced by tier2_holdout)",
        re.compile(r"tier2b_holdout", re.IGNORECASE),
    ),
    (
        "replaced 'ml_dl.md' report reference (use traditional_ml.md, deep_learning.md, hybrid_methods.md)",
        re.compile(r"\bml_dl\.md\b", re.IGNORECASE),
    ),
    (
        "renamed 'run_ml_baselines' script reference (use scripts/run_benchmarks.py)",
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
        "stale 'evalpipe 0.3.0' reference (current harness is evalpipe 0.5.1)",
        re.compile(r"evalpipe\s+0\.3\.0", re.IGNORECASE),
    ),
    (
        "stale 'Protocol v3.2' reference (current protocol is Protocol v3.4)",
        re.compile(r"Protocol\s+v3\.2", re.IGNORECASE),
    ),
    (
        "retired 'bio3d_nma_cna' / 'Bio3DNMACNASolver' reference (logged in NR-007)",
        re.compile(r"bio3d_nma_cna|Bio3DNMACNASolver", re.IGNORECASE),
    ),
    (
        "retired 'r_bio3d_rscript_path' helper reference (logged in NR-007)",
        re.compile(r"\br_bio3d_rscript_path\b"),
    ),
    (
        "retired 'encom_nrgten' / 'EnCoMNRGTENSolver' reference (logged in NR-007)",
        re.compile(r"encom_nrgten|EnCoMNRGTENSolver", re.IGNORECASE),
    ),
    (
        "stale 'evalpipe 0.4.0' reference (current harness is evalpipe 0.5.1)",
        re.compile(r"evalpipe\s+0\.4\.0", re.IGNORECASE),
    ),
    (
        "stale 'Protocol v3.3' reference (current protocol is Protocol v3.4)",
        re.compile(r"Protocol\s+v3\.3", re.IGNORECASE),
    ),
    (
        "stale JSON '\"protocol_version\": \"3.3\"' stamp (current protocol is 3.4)",
        re.compile(r'"protocol_version"\s*:\s*"3\.3"'),
    ),
    (
        "private workstation hostname 'lab-pro6000' leaked into public repository",
        re.compile(r"lab-pro6000", re.IGNORECASE),
    ),
    (
        "private workstation hostname 'hmi-pro6000' leaked into public repository",
        re.compile(r"hmi-pro6000", re.IGNORECASE),
    ),
    (
        "stale gitignored path 'outputs/adversarial_audit/' referenced in public file",
        re.compile(r"outputs/adversarial_audit/", re.IGNORECASE),
    ),
    (
        "internal agent skill name 'uniprot-database skill' leaked into public file",
        re.compile(r"uniprot-database\s+skill", re.IGNORECASE),
    ),
    (
        "personal tool name 'Antigravity' leaked into public file",
        re.compile(r"\bAntigravity\b"),
    ),
    (
        "internal decision-register jargon 'Policy D2' (use 4-Paradigm Taxonomy)",
        re.compile(r"\bPolicy\s+D2\b", re.IGNORECASE),
    ),
    (
        "internal sprint jargon 'Wave 3' leaked into public file",
        re.compile(r"\bWave\s+3\b", re.IGNORECASE),
    ),
    (
        "internal audit decision code 'A-D2' leaked into public file",
        re.compile(r"\bA-D2\b"),
    ),
    (
        "internal audit decision code 'A-D3' leaked into public file",
        re.compile(r"\bA-D3\b"),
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
BIBTEX_ENTRY_HEADER_RE = re.compile(r"@([a-zA-Z]+)\s*\{\s*([^,\s]+)\s*,")
BIBTEX_ASCII_KEY_RE = re.compile(r"^[A-Za-z0-9_.:-]+$")
BIBTEX_FIELD_RE = re.compile(r"^\s*([a-zA-Z_][a-zA-Z0-9_-]*)\s*=\s*(.+?)\s*,?\s*$")
UNESCAPED_AMP_RE = re.compile(r"(?<!\\)&")


def _git_ls_files(root: Path = ROOT) -> list[str]:
    """Return existing tracked file paths (POSIX-style relative to repo root)."""
    proc = subprocess.run(
        ["git", "ls-files"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip() and (root / line.strip()).exists()]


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
    """(b) Verify forbidden directories/artifacts are untracked and experiments/ files stay <= 250 KiB."""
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
                f"[GIT] {path}:1: AGENTS.md and src/*/AGENTS.md must be gitignored and untracked"
            )
        elif re.match(r"^data/corpus[^/]*/", path):
            violations.append(f"[GIT] {path}:1: data/corpus*/ must be gitignored and untracked")
        elif any(path.startswith(prefix) for prefix in FORBIDDEN_TRACKED_EPHEMERAL_DIRS) and name != ".gitkeep":
            violations.append(f"[GIT] {path}:1: ephemeral output file must not be tracked")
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
                f"[SIZE] {rel}:1: file size {size:,} bytes exceeds 250 KiB ({MAX_EXPERIMENTS_FILE_BYTES:,} bytes) "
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
    """(e) Flag relocated, renamed, leaked, or legacy identifiers across the working tree."""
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
            if is_negative_test_assertion:
                continue
            for label, pattern in STALE_PATTERNS:
                if pattern.search(line):
                    violations.append(f"[STALE] {rel}:{lineno}: {label}")
    return violations


def _normalize_bib_title(raw_title: str) -> str:
    """Normalize a BibTeX title value for duplicate detection."""
    cleaned = re.sub(r"[{}]", "", raw_title)
    cleaned = re.sub(r"\\[a-zA-Z]+", "", cleaned)
    cleaned = re.sub(r"[^a-z0-9]+", " ", cleaned.lower()).strip()
    return cleaned


def _parse_bibtex_entries(text: str) -> tuple[list[dict[str, object]], list[str]]:
    """Parse top-level BibTeX entries with line numbers and brace balance checks."""
    violations: list[str] = []
    entries: list[dict[str, object]] = []
    lines = text.splitlines()

    depth = 0
    current: dict[str, object] | None = None
    field_buf: list[tuple[int, str]] = []

    for lineno, line in enumerate(lines, start=1):
        stripped = line.lstrip()
        if stripped.startswith("%"):
            continue

        if depth == 0:
            m = BIBTEX_ENTRY_HEADER_RE.search(line)
            if m:
                current = {
                    "type": m.group(1).lower(),
                    "key": m.group(2),
                    "line": lineno,
                    "fields": {},
                }
                field_buf = []

        if current is not None and depth >= 1:
            field_buf.append((lineno, line))

        for ch in line:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth < 0:
                    violations.append(f"[BIB] docs/references.bib:{lineno}: unmatched closing brace '}}' in BibTeX")
                    return entries, violations
                if depth == 0 and current is not None:
                    current["fields"] = _parse_bibtex_fields(
                        field_buf, default_line=int(current["line"])  # type: ignore[arg-type]
                    )
                    entries.append(current)
                    current = None
                    field_buf = []

    if depth != 0:
        violations.append(
            f"[BIB] docs/references.bib:1: unbalanced braces in BibTeX (unclosed '{{' count: {depth})"
        )
    return entries, violations


def _parse_bibtex_fields(
    field_buf: list[tuple[int, str]],
    *,
    default_line: int,
) -> dict[str, tuple[int, str]]:
    """Parse ``field = {value}`` pairs inside a single BibTeX entry body."""
    fields: dict[str, tuple[int, str]] = {}
    active_field: str | None = None
    active_line: int = default_line
    active_parts: list[str] = []

    def _flush() -> None:
        nonlocal active_field, active_parts
        if active_field is not None:
            fields[active_field] = (active_line, " ".join(active_parts).strip())
        active_field = None
        active_parts = []

    for flino, fline in field_buf:
        fstrip = fline.strip()
        if not fstrip or fstrip == "}":
            continue
        fm = BIBTEX_FIELD_RE.match(fline)
        if fm:
            _flush()
            active_field = fm.group(1).lower()
            active_line = flino
            val = fm.group(2).rstrip(",").strip()
            active_parts = [val]
            if val.count("{") <= val.count("}") and not (val.startswith('"') and not val.endswith('"')):
                _flush()
        elif active_field is not None:
            active_parts.append(fstrip.rstrip(","))
            joined = " ".join(active_parts)
            if joined.count("{") <= joined.count("}"):
                _flush()
    _flush()
    return fields


def check_canonical_bibliography(root: Path = ROOT) -> list[str]:
    """(f) Enforce strict BibTeX compilation & integrity checks on ``docs/references.bib``."""
    rel = "docs/references.bib"
    path = root / rel
    if not path.is_file():
        return [f"[BIB] {rel}:1: canonical bibliography file missing"]

    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        return [f"[BIB] {rel}:1: canonical bibliography file is empty"]

    entries, violations = _parse_bibtex_entries(text)
    if not entries and not violations:
        violations.append(f"[BIB] {rel}:1: no valid BibTeX '@type{{key,' entry found")
        return violations

    seen_keys: dict[str, int] = {}
    seen_titles: dict[str, tuple[str, int]] = {}

    for entry in entries:
        etype = str(entry["type"])
        key = str(entry["key"])
        lineno = int(entry["line"])  # type: ignore[arg-type]
        fields: dict[str, tuple[int, str]] = entry["fields"]  # type: ignore[assignment]

        # 1. ASCII-only BibTeX keys
        if not key.isascii() or not BIBTEX_ASCII_KEY_RE.match(key):
            violations.append(f"[BIB] {rel}:{lineno}: non-ASCII or invalid BibTeX key '{key}'")

        # 2. Zero duplicate keys (case-insensitive)
        key_low = key.lower()
        if key_low in seen_keys:
            violations.append(
                f"[BIB] {rel}:{lineno}: duplicate BibTeX key '{key}' (first defined at line {seen_keys[key_low]})"
            )
        else:
            seen_keys[key_low] = lineno

        # 3. Zero retracted entries
        title_line, raw_title = fields.get("title", (lineno, ""))
        if "retracted" in key_low or "retracted" in raw_title.lower():
            violations.append(f"[BIB] {rel}:{title_line}: retracted entry '{key}' must not remain in bibliography")

        # 4. Zero invalid @article with booktitle
        if etype == "article" and "booktitle" in fields:
            bt_line, _ = fields["booktitle"]
            violations.append(
                f"[BIB] {rel}:{bt_line}: invalid 'booktitle' field on @article entry '{key}'"
            )

        # 5. Zero unescaped '&' in non-URL/DOI fields
        for fname, (flino, fval) in fields.items():
            if fname in ("url", "doi", "eprint", "howpublished"):
                continue
            if UNESCAPED_AMP_RE.search(fval):
                violations.append(
                    f"[BIB] {rel}:{flino}: unescaped '&' in field '{fname}' of entry '{key}' (use '\\&')"
                )

        # 6. Zero duplicate normalized titles
        norm_title = _normalize_bib_title(raw_title)
        if norm_title:
            if norm_title in seen_titles:
                prev_key, prev_line = seen_titles[norm_title]
                violations.append(
                    f"[BIB] {rel}:{title_line}: duplicate normalized title in '{key}' "
                    f"(matches '{prev_key}' at line {prev_line})"
                )
            else:
                seen_titles[norm_title] = (key, title_line)

    return violations


def check_test_mirroring(root: Path = ROOT) -> list[str]:
    """(g) Enforce 1-to-1 test mirroring for ``src/evalpipe``, ``src/allostery``, and ``scripts``."""
    violations: list[str] = []
    skip_names = {"__init__.py", "conftest.py"}

    # 1. src/evalpipe/*.py -> tests/evalpipe/test_<mod>.py
    evalpipe_dir = root / "src" / "evalpipe"
    if evalpipe_dir.is_dir():
        for py_file in sorted(evalpipe_dir.glob("*.py")):
            if py_file.name in skip_names:
                continue
            expected = root / "tests" / "evalpipe" / f"test_{py_file.stem.lstrip('_')}.py"
            if not expected.is_file():
                rel_src = py_file.relative_to(root).as_posix()
                rel_exp = expected.relative_to(root).as_posix()
                violations.append(f"[MIRROR] {rel_src}:1: missing mirrored test '{rel_exp}'")

    # 2. src/allostery/**/*.py -> tests/allostery/test_[<domain>_]<mod>.py
    allostery_dir = root / "src" / "allostery"
    if allostery_dir.is_dir():
        for py_file in sorted(allostery_dir.rglob("*.py")):
            if py_file.name in skip_names:
                continue
            rel_parts = py_file.relative_to(allostery_dir).parts
            mod_stem = py_file.stem.lstrip("_")
            if len(rel_parts) == 1:
                expected_name = f"test_{mod_stem}.py"
            else:
                prefix = "_".join(p.lstrip("_") for p in rel_parts[:-1])
                expected_name = f"test_{prefix}_{mod_stem}.py"
            expected = root / "tests" / "allostery" / expected_name
            if not expected.is_file():
                rel_src = py_file.relative_to(root).as_posix()
                rel_exp = expected.relative_to(root).as_posix()
                violations.append(f"[MIRROR] {rel_src}:1: missing mirrored test '{rel_exp}'")

    # 3. scripts/*.py -> tests/scripts/test_<script>.py
    scripts_dir = root / "scripts"
    if scripts_dir.is_dir():
        for py_file in sorted(scripts_dir.glob("*.py")):
            if py_file.name in skip_names:
                continue
            expected = root / "tests" / "scripts" / f"test_{py_file.stem.lstrip('_')}.py"
            if not expected.is_file():
                rel_src = py_file.relative_to(root).as_posix()
                rel_exp = expected.relative_to(root).as_posix()
                violations.append(f"[MIRROR] {rel_src}:1: missing mirrored test '{rel_exp}'")

    return violations


def run_all_checks(root: Path = ROOT) -> list[str]:
    """Run all seven automated repository hygiene checks and return list of violations."""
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
    violations.extend(check_test_mirroring(root))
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
