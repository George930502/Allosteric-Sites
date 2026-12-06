"""Automated Repository Hygiene Checks.

Enforces five non-negotiable repository invariants:
  (a) AST one-way import isolation:
      - src/evalpipe NEVER imports allostery, litpipe, or submissions
      - src/litpipe NEVER imports evalpipe or allostery
      - src/* NEVER imports scripts or tests
  (b) Git tracking boundary:
      - git ls-files contains ZERO docs_zh/, .internal/, data/corpus*/, *.cif, *.pdb,
        *.sqlite, *.db, *.pdf, .env, non-.gitkeep files under data/cache/, data/downloads/,
        outputs/, or redundant curation_outputs/*.json shards
  (c) Markdown link integrity & portability:
      - Every local markdown link across all tracked and untracked non-gitignored
        .md files uses portable repo-relative paths (NO personal file:///Users/...
        or file:///home/... URIs) and resolves to an existing path on disk
  (d) Zero stale jargon / deleted legacy filenames / broken commands:
      - Flags legacy phase/prestage identifiers, removed Gate-0 CLI commands,
        old numbered docs/0X_* paths, and moved internal QA filenames
  (e) Canonical curation JSON integrity:
      - curation_outputs/curated_literature_dataset.json has 0 duplicate paper_ids,
        0 duplicate normalized DOIs, and non-empty titles & pillars

Exits 0 on a clean repository, 1 with exact `file:line` diagnostics on any violation.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_IMPORTS: dict[str, set[str]] = {
    "src/evalpipe": {"allostery", "litpipe", "submissions"},
    "src/litpipe": {"evalpipe", "allostery"},
    "src": {"scripts", "tests"},
}

STALE_JARGON_WHITELIST: set[str] = {
    "scripts/repo_hygiene_check.py",
    "experiments/negative_results.md",
}

STALE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("legacy 'phase2b' / 'Phase 2B/2C/2D' reference", re.compile(r"\bphase\s*2[bcd]\b", re.IGNORECASE)),
    ("legacy 'prestage1' reference", re.compile(r"prestage1", re.IGNORECASE)),
    (
        "removed 'evalpipe gate0' / 'evalpipe check-gate0' command",
        re.compile(r"\bevalpipe\s+(?:check-)?gate0\b"),
    ),
    (
        "legacy numbered docs directory path (use docs/{background,theory,protocol,reference}/)",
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

FORBIDDEN_TRACKED_EXTENSIONS: tuple[str, ...] = (".cif", ".pdb", ".sqlite", ".db", ".pdf")
FORBIDDEN_TRACKED_DIRS: tuple[str, ...] = ("data/cache/", "data/downloads/", "outputs/")

MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
INLINE_CODE_RE = re.compile(r"`[^`]*`")
FILE_URI_PREFIX = "file://"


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


def _normalize_doi(val: object) -> str:
    if not isinstance(val, str) or not val.strip():
        return ""
    s = val.strip().lower()
    s = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", s)
    s = re.sub(r"^doi:", "", s)
    return s.strip()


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


def check_git_tracking_boundary(tracked: list[str]) -> list[str]:
    """(b) Verify forbidden directories/artifacts are never tracked in Git."""
    violations: list[str] = []
    for path in tracked:
        lower = path.lower()
        name = Path(path).name
        if path.startswith("docs_zh/") or path == "docs_zh":
            violations.append(f"[GIT] {path}:1: docs_zh/ must be gitignored and untracked")
        elif path.startswith(".internal/") or path == ".internal":
            violations.append(f"[GIT] {path}:1: .internal/ must be gitignored and untracked")
        elif re.match(r"^data/corpus[^/]*/", path):
            violations.append(f"[GIT] {path}:1: data/corpus*/ must be gitignored and untracked")
        elif any(lower.endswith(ext) for ext in FORBIDDEN_TRACKED_EXTENSIONS):
            violations.append(
                f"[GIT] {path}:1: binary/artifact extension must be gitignored and untracked"
            )
        elif name == ".env":
            violations.append(f"[GIT] {path}:1: .env must be gitignored and untracked")
        elif any(path.startswith(prefix) for prefix in FORBIDDEN_TRACKED_DIRS) and name != ".gitkeep":
            violations.append(
                f"[GIT] {path}:1: ephemeral cache/download/output file must not be tracked"
            )
        elif (
            path.startswith("curation_outputs/")
            and path.endswith(".json")
            and path != "curation_outputs/curated_literature_dataset.json"
        ):
            violations.append(
                f"[GIT] {path}:1: redundant curation_outputs JSON shard must not be tracked"
            )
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
    """(c) Verify all local links in tracked/untracked .md files are portable and exist."""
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
            for match in MD_LINK_RE.finditer(cleaned_line):
                raw_target = match.group(1)
                stripped_target = raw_target.strip().strip("<>")
                if stripped_target.startswith(FILE_URI_PREFIX):
                    violations.append(
                        f"[LINK] {rel}:{lineno}: non-portable file:// URI '{raw_target}' "
                        "(use repo-relative markdown link)"
                    )
                    continue
                resolved = _resolve_md_target(raw_target, md_path, root)
                if resolved is None:
                    continue
                if not resolved.exists():
                    violations.append(
                        f"[LINK] {rel}:{lineno}: broken link target '{raw_target}' "
                        f"(resolved to '{resolved}')"
                    )
    return violations


def check_stale_jargon(candidate_files: list[str], root: Path = ROOT) -> list[str]:
    """(d) Flag legacy phase/prestage identifiers, deleted filenames, and broken commands."""
    violations: list[str] = []
    for rel in candidate_files:
        if rel in STALE_JARGON_WHITELIST:
            continue
        file_path = root / rel
        if not file_path.is_file() or file_path.suffix.lower() in BINARY_EXTENSIONS:
            continue
        try:
            text = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            for label, pattern in STALE_PATTERNS:
                if pattern.search(line):
                    violations.append(f"[JARGON] {rel}:{lineno}: {label}")
    return violations


def check_canonical_curation_json(root: Path = ROOT) -> list[str]:
    """(e) Validate canonical curation_outputs/curated_literature_dataset.json integrity."""
    violations: list[str] = []
    rel = "curation_outputs/curated_literature_dataset.json"
    path = root / rel
    if not path.is_file():
        return [f"[CURATION] {rel}:1: canonical curation JSON file missing"]

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"[CURATION] {rel}:{exc.lineno}: invalid JSON ({exc.msg})"]

    if not isinstance(data, list) or not data:
        return [f"[CURATION] {rel}:1: canonical dataset must be a non-empty JSON list"]

    seen_ids: set[str] = set()
    seen_dois: set[str] = set()
    for idx, rec in enumerate(data):
        if not isinstance(rec, dict):
            violations.append(f"[CURATION] {rel}:1: record[{idx}] is not a JSON object")
            continue
        pid = str(rec.get("paper_id") or "").strip()
        doi = _normalize_doi(rec.get("doi") or (pid if pid.lower().startswith("doi:") else ""))
        title = str(rec.get("title") or "").strip()
        pillar = str(rec.get("pillar") or "").strip()

        if not pid:
            violations.append(f"[CURATION] {rel}:1: record[{idx}] missing paper_id")
        else:
            pid_key = pid.lower()
            if pid_key in seen_ids:
                violations.append(f"[CURATION] {rel}:1: duplicate paper_id '{pid}'")
            seen_ids.add(pid_key)

        if doi:
            if doi in seen_dois:
                violations.append(f"[CURATION] {rel}:1: duplicate DOI '{doi}'")
            seen_dois.add(doi)

        if not title:
            violations.append(f"[CURATION] {rel}:1: record '{pid or idx}' has empty title")
        if not pillar:
            violations.append(f"[CURATION] {rel}:1: record '{pid or idx}' has empty pillar")

    return violations


def run_all_checks(root: Path = ROOT) -> list[str]:
    """Run all Gate-TD hygiene checks and return list of violations."""
    tracked = _git_ls_files(root)
    untracked = _git_untracked_files(root)
    all_working_files = sorted(set(tracked) | set(untracked))

    violations: list[str] = []
    violations.extend(check_ast_import_isolation(root))
    violations.extend(check_git_tracking_boundary(tracked))
    violations.extend(check_markdown_links(all_working_files, root))
    violations.extend(check_stale_jargon(all_working_files, root))
    violations.extend(check_canonical_curation_json(root))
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
