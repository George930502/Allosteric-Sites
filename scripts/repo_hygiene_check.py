"""Automated 10-Factor Repository Policy-as-Code Gatekeeper (evalpipe 0.6.0 / Protocol v3.5 / v1.3).

Enforces all non-negotiable repository invariants in CI:
  (a) AST one-way import isolation (static + dynamic ``importlib.import_module`` / ``__import__``):
      - ``src/evalpipe`` NEVER imports ``allostery`` or ``submissions``
      - ``src/*`` NEVER imports ``scripts``, ``tests``, or ``submissions``
  (b) Private-API AST isolation:
      - ``scripts/`` and ``submissions/`` NEVER import or access private ``evalpipe._*`` or
        ``allostery._*`` modules, single-underscore private symbols/attributes, or dynamic imports
  (c) Git tracking & size boundary:
      - ``git ls-files`` contains ZERO tracked files under ``.local/``, ``.tools/``,
        ``.agents/``, ``.internal/``, ``.licenses/``, ``.venv/``, ``docs_zh/``,
        ``data/corpus*/``, ``data/cache/``, ``data/downloads/``,
        ``data/benchmarks/structures/`` (except exact ``data/benchmarks/structures/.gitkeep``),
        ``data/structures/alphafold/`` (except exact ``data/structures/alphafold/.gitkeep``),
        ``src/litpipe/``, ``tests/litpipe/``, ``configs/``, ``curation_outputs/``,
        ``AGENTS.md`` at any depth, or files under ``outputs/`` (except exact ``outputs/.gitkeep``)
      - ``git ls-files`` contains ZERO ``*.cif``, ``*.cif.gz``, ``*.cif.tmp``, ``*.pdb``,
        ``*.pdb.gz``, ``*.sqlite``, ``*.sqlite3``, ``*.db``, ``*.pdf``, ``.env``, or
        ``.env.*`` files (except exact top-level ``.env.example``)
      - NO tracked or untracked non-ignored file under ``experiments/`` exceeds 250 KiB
        (256,000 bytes)
  (d) Forbidden temporal / process filenames:
      - All tracked and untracked non-ignored files under ``src/``, ``tests/``,
        ``scripts/``, ``experiments/``, ``docs/`` (allowing ``experiments/research/``
        and ``docs/adr/`` with semantic names) must NOT contain versioned, temporal,
        or process labels in their filename stems
  (e) Markdown link integrity & portability:
      - Zero ``file://`` URIs in tracked/untracked non-ignored ``.md`` files
      - Every local relative markdown link resolves to an existing path inside repo root
  (f) Zero stale, retired-solver, or private-hostname references:
      - Bans private hostnames and local home paths across ALL tracked/working files
      - Bans retired solver IDs from active code, registry, and active paradigm reports
      - Flags relocated/stale identifiers and opaque internal sprint jargon
  (g) Zero process-ticket scars:
      - Rejects internal process ticket tokens and red-team test names across evergreen
        tracked code, docs, living benchmark reports, ``.github/``, ``Makefile``,
        ``pyproject.toml``, ``experiments/results/*.json``, and ``CHANGELOG.md`` ``>= 0.8.0``
        (exempting this gatekeeper, its unit tests, historical ``< 0.8.0`` changelog
        sections, and ``experiments/negative_results.md`` ``NR-XXX`` entries)
  (h) Cross-file version consistency:
      - Asserts ``pyproject.toml`` ``version`` == ``allostery.__version__`` ==
        top-level ``CITATION.cff`` ``version``
      - Asserts ``src/evalpipe/_version.py`` constants (``HARNESS_VERSION``,
        ``PROTOCOL_VERSION``, ``DATASET_VERSION``, ``DISTILLED_SCHEMA_VERSION``)
        match every JSON under ``experiments/results/`` (recursively)
  (i) Result JSON provenance & schema v4.0.0 gate:
      - Recursively checks ``experiments/results/`` (forbidding nested subdirectories);
        every JSON MUST be strict RFC-8259 (no NaN/Infinity, no duplicate keys),
        ``<= 256,000`` bytes, match locked ``manifest_sha256`` (failing closed if
        ``manifest_hashes.json`` is missing), carry ``schema_version == "4.0.0"``, follow
        the ``<paradigm>_<panel>_<artifact>.json`` / ``cross_paradigm_tier1_champions.json``
        naming grammar, and carry a strict lowercase hex ``git_commit_sha`` (rejecting
        ``unknown``/``dirty`` always, and ``-dirty`` unless ``--allow-dirty-results`` is set)
  (j) Automated MD-vs-JSON numeric SSOT drift gate:
      - Enforces table presence, row completeness, non-truncated rows, non-fabricated nulls,
        and ``0`` numeric drift across ``experiments/benchmarks/*.md`` and ``experiments/README.md``
        against ``*_tier1_summary.json``, ``*_aux_kinase_summary.json``, ``*_tier1_ablations.json``,
        ``*_aux_rigid_specificity.json``, and ``cross_paradigm_tier1_champions.json``
  (k) Strict canonical bibliography & DOI traceability:
      - ``docs/references.bib`` has balanced braces/parens, zero missing commas between fields,
        zero duplicate keys/fields/titles, zero non-ASCII keys, zero unescaped ``&``, zero
        retracted entries, zero ``@article`` with ``booktitle``, zero trailing title commas,
        zero pruned legacy orphan PDB keys, and 100% DOI coverage of
        ``docs/background/benchmark_target_catalog.md`` (failing closed if catalog is missing)
  (l) Bidirectional 1-to-1 test mirroring:
      - Recursively mirrors ``src/evalpipe/**/*.py``, ``src/allostery/**/*.py``,
        ``scripts/**/*.py``, and ``submissions/<name>/**/*.py``, forbids ``conftest.py``
        inside ``src/`` and ``scripts/``, and rejects orphan ``test_*.py`` files
  (m) Living paradigm report layout:
      - Enforces the exact 5 MECE living paradigm reports under ``experiments/benchmarks/``
        (rejecting subdirectories and unexpected files) while allowing
        ``experiments/research/`` and ``docs/adr/``
  (n) Research note ``Status:`` frontmatter:
      - Requires every Markdown note under ``experiments/research/`` (excluding ``README.md``)
        to declare a valid ``Status:`` line (``ACTIVE_PROPOSAL``, ``WIP``, ``GRADUATED``, or ``FALSIFIED``)

Exits 0 on a clean repository, 1 with exact ``file:line`` diagnostics on any violation.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_IMPORTS: dict[str, set[str]] = {
    "src/evalpipe": {"allostery", "submissions"},
    "src": {"scripts", "tests", "submissions"},
}

PRIVATE_API_SCAN_ROOTS: tuple[str, ...] = ("scripts", "submissions")
PRIVATE_API_PACKAGES: frozenset[str] = frozenset({"evalpipe", "allostery"})
ALLOWED_DUNDER_IMPORTS: frozenset[str] = frozenset({"__version__"})

MAX_EXPERIMENTS_FILE_BYTES: int = 256_000

FORBIDDEN_TRACKED_PREFIXES: tuple[str, ...] = (
    ".local/",
    ".tools/",
    ".agents/",
    ".internal/",
    ".licenses/",
    ".venv/",
    "docs_zh/",
    "data/cache/",
    "data/downloads/",
    "data/benchmarks/structures/",
    "data/structures/alphafold/",
    "src/litpipe/",
    "tests/litpipe/",
    "configs/",
    "curation_outputs/",
    "dist/",
    "build/",
    "htmlcov/",
)

ALLOWED_TRACKED_GITKEEPS: frozenset[str] = frozenset(
    {
        "data/benchmarks/structures/.gitkeep",
        "data/structures/alphafold/.gitkeep",
        "outputs/.gitkeep",
    }
)

FORBIDDEN_TRACKED_EPHEMERAL_DIRS: tuple[str, ...] = ("outputs/",)

FORBIDDEN_TRACKED_DIR_SEGMENTS: frozenset[str] = frozenset({"__pycache__", ".pytest_cache", ".ruff_cache"})

FORBIDDEN_TRACKED_EXACT_NAMES: frozenset[str] = frozenset({".ds_store", ".coverage"})

FORBIDDEN_TRACKED_EXTENSIONS: tuple[str, ...] = (
    ".cif",
    ".cif.gz",
    ".cif.tmp",
    ".pdb",
    ".pdb.gz",
    ".sqlite",
    ".sqlite3",
    ".db",
    ".pdf",
    ".pyc",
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

RETIRED_SOLVER_WHITELIST: set[str] = {
    "scripts/repo_hygiene_check.py",
    "tests/scripts/test_repo_hygiene_check.py",
    "CHANGELOG.md",
    "experiments/negative_results.md",
}

PROCESS_TICKET_WHITELIST: set[str] = {
    "scripts/repo_hygiene_check.py",
    "tests/scripts/test_repo_hygiene_check.py",
    "experiments/negative_results.md",
}

PROCESS_TICKET_EXACT_DOCS: frozenset[str] = frozenset(
    {
        "README.md",
        "ARCHITECTURE.md",
        "CONTRIBUTING.md",
        "data/DATA_MANIFEST.md",
        "experiments/README.md",
        "CHANGELOG.md",
        "Makefile",
        "pyproject.toml",
    }
)

PROCESS_TICKET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("red-team round ticket ID", re.compile(r"\bRT-?\d+(?:[-_]|\b)")),
    ("harness audit ticket ID", re.compile(r"\bHT[-_]\d+\b", re.IGNORECASE)),
    ("benchmark bug ticket ID", re.compile(r"\bBM[-_]BUG", re.IGNORECASE)),
    ("deep-learning hardening ticket ID", re.compile(r"\bDLH[-_]\d+\b", re.IGNORECASE)),
    ("defect ticket ID", re.compile(r"\bDEF[-_]\d+\b", re.IGNORECASE)),
    ("solver audit ticket ID", re.compile(r"\bSOL[-_]\d+\b", re.IGNORECASE)),
    (
        "red-team round test function name (use semantic behavioral test name)",
        re.compile(r"\btest_rt\d+[A-Za-z0-9_]*\b", re.IGNORECASE),
    ),
    (
        "red-team round test class name (use semantic behavioral test class name)",
        re.compile(r"\bTestRT\d+[A-Za-z0-9_]*\b"),
    ),
]

CHANGELOG_VERSION_HEADING_RE = re.compile(r"^##\s+\[(\d+)\.(\d+)(?:\.\d+)?[^\]]*\]")

PRIVATE_HOSTNAME_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "private workstation hostname 'lab-pro6000' leaked into public repository",
        re.compile(r"lab-pro6000(?:-official)?", re.IGNORECASE),
    ),
    (
        "private workstation hostname 'hmi-pro6000' leaked into public repository",
        re.compile(r"hmi-pro6000", re.IGNORECASE),
    ),
    (
        "private workstation hostname 'Pro6000-HMI' leaked into public repository",
        re.compile(r"pro6000-hmi", re.IGNORECASE),
    ),
    (
        "local macOS home path '/Users/...' leaked into public repository",
        re.compile(r"(?<![A-Za-z0-9_.-])/Users/[A-Za-z0-9_.-]+"),
    ),
    (
        "local Linux home path '/home/...' leaked into public repository",
        re.compile(r"(?<![A-Za-z0-9_.-])/home/[A-Za-z0-9_.-]+"),
    ),
]

RETIRED_SOLVER_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "retired 'proflex_rigidity' / 'ProFlexRigiditySolver' reference "
        "(banned from active registry & active paradigm reports; see experiments/negative_results.md)",
        re.compile(r"\b(?:proflex_rigidity|ProFlexRigiditySolver)\b", re.IGNORECASE),
    ),
    (
        "retired 'stt_kirchhoff_compliance' / 'STTKirchhoffComplianceSolver' reference "
        "(banned from active registry & active paradigm reports; see experiments/negative_results.md)",
        re.compile(r"\b(?:stt_kirchhoff_compliance|STTKirchhoffComplianceSolver)\b", re.IGNORECASE),
    ),
]

REQUIRED_PARADIGM_REPORTS: tuple[str, ...] = (
    "classical_physics.md",
    "traditional_ml.md",
    "deep_learning.md",
    "hybrid_methods.md",
    "quantum.md",
)

ALLOWED_AUXILIARY_DOC_DIRS: tuple[str, ...] = (
    "experiments/research/",
    "docs/adr/",
)

PARADIGM_REPORT_TO_KEY: dict[str, str | None] = {
    "experiments/README.md": None,
    "experiments/benchmarks/classical_physics.md": "classical",
    "experiments/benchmarks/traditional_ml.md": "traditional_ml",
    "experiments/benchmarks/deep_learning.md": "deep_learning",
    "experiments/benchmarks/hybrid_methods.md": "hybrid",
    "experiments/benchmarks/quantum.md": "quantum",
}

RESULT_JSON_NAME_RE = re.compile(
    r"^(?:"
    r"(?:classical|traditional_ml|deep_learning|hybrid|quantum)_(?:"
    r"tier1_(?:summary|comparisons|leakage_comparisons|ablations)|"
    r"aux_rigid_specificity|"
    r"aux_kinase_summary"
    r")|"
    r"cross_paradigm_tier1_champions"
    r")\.json$"
)

TIER_TO_MANIFEST_REL: dict[str, str] = {
    "tier1_dev": "data/benchmarks/tier1_dev.json",
    "tier2_holdout": "data/benchmarks/tier2_holdout.json",
    "tier3_challenge": "data/benchmarks/tier3_challenge.json",
    "aux_rigid_negatives": "data/benchmarks/aux_rigid_negatives.json",
    "aux_kinase_allostery": "data/benchmarks/aux_kinase_allostery.json",
}

PRUNED_BIBTEX_KEYS: frozenset[str] = frozenset(
    {
        "ni1999_1b4a",
        "yang2020_7de1",
        "mercaldi2022_7uxz",
        "hofer2021_7a19",
        "nakai2000_1erz",
        "dicostanzo2007_2zav",
        "williamson2023_8bez",
        "tandrup2025_9fhy",
        "chang2014_4m23",
        "blaise2011_3p8t",
        "shlyapnikov2000_1ql0",
        "fisher2007_2ili",
        "durek2007_2nwd",
    }
)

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
        "relocated 'discovery_workflow.md' reference (moved to gitignored .local/)",
        re.compile(r"discovery_workflow\.md", re.IGNORECASE),
    ),
    (
        "renamed 'cross_paradigm_reference.md' report reference (use experiments/benchmarks/hybrid_methods.md)",
        re.compile(r"cross_paradigm_reference\.md", re.IGNORECASE),
    ),
    (
        "renamed 'cross_paradigm_tier1_{summary,comparisons,ablations}' reference "
        "(use experiments/results/hybrid_tier1_*.json)",
        re.compile(r"cross_paradigm_tier1_(?:summary|comparisons|ablations)", re.IGNORECASE),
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
        "removed 'QUARANTINED_CROSS_PARADIGM' verdict reference (hybrid is promoted symmetrically in Protocol v3.5)",
        re.compile(r"QUARANTINED_CROSS_PARADIGM"),
    ),
    (
        "stale 'evalpipe 0.3.0' reference (current harness is evalpipe 0.6.0)",
        re.compile(r"evalpipe\s+0\.3\.0", re.IGNORECASE),
    ),
    (
        "stale 'Protocol v3.2' reference (current protocol is Protocol v3.5)",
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
        "stale 'evalpipe 0.4.0' reference (current harness is evalpipe 0.6.0)",
        re.compile(r"evalpipe\s+0\.4\.0", re.IGNORECASE),
    ),
    (
        "stale 'Protocol v3.3' reference (current protocol is Protocol v3.5)",
        re.compile(r"Protocol\s+v3\.3", re.IGNORECASE),
    ),
    (
        'stale JSON \'"protocol_version": "3.3"\' stamp (current protocol is 3.5)',
        re.compile(r'"protocol_version"\s*:\s*"3\.3"'),
    ),
    (
        "stale 'evalpipe 0.5.1' reference (current harness is evalpipe 0.6.0)",
        re.compile(r"evalpipe(?:\s+v?|==)0\.5\.1\b", re.IGNORECASE),
    ),
    (
        'stale JSON \'"harness_version": "0.5.1"\' stamp (current harness is 0.6.0)',
        re.compile(r'"harness_version"\s*:\s*"0\.5\.1"'),
    ),
    (
        "stale 'Protocol v3.4' reference (current protocol is Protocol v3.5)",
        re.compile(r"Protocol\s+v3\.4", re.IGNORECASE),
    ),
    (
        'stale JSON \'"protocol_version": "3.4"\' stamp (current protocol is 3.5)',
        re.compile(r'"protocol_version"\s*:\s*"3\.4"'),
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
        "internal decision-register jargon 'Policy D2' (use 5-Paradigm Taxonomy)",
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

MD_REF_LINK_RE = re.compile(r"^\s*\[[^\]]+\]:\s*(<[^>\n]+>|\S+)")
CM_ASCII_PUNCT = frozenset("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")
TEX_GREEK_MACROS = frozenset(
    {
        "alpha",
        "beta",
        "gamma",
        "delta",
        "epsilon",
        "varepsilon",
        "zeta",
        "eta",
        "theta",
        "vartheta",
        "iota",
        "kappa",
        "varkappa",
        "lambda",
        "mu",
        "nu",
        "xi",
        "omicron",
        "pi",
        "varpi",
        "rho",
        "varrho",
        "sigma",
        "varsigma",
        "tau",
        "upsilon",
        "phi",
        "varphi",
        "chi",
        "psi",
        "omega",
    }
)
TEX_LATIN_LETTER_MACROS: dict[str, str] = {
    "AA": "a",
    "aa": "a",
    "AE": "ae",
    "ae": "ae",
    "OE": "oe",
    "oe": "oe",
    "O": "o",
    "o": "o",
    "L": "l",
    "l": "l",
    "ss": "ss",
}
MD_FENCE_OPEN_RE = re.compile(r"^(`{3,}|~{3,})(.*)$")
MD_TABLE_SEP_RE = re.compile(r"^\|[\s:|-]+\|$")
FILE_URI_PREFIX = "file://"
BIBTEX_ENTRY_START_RE = re.compile(r"@([a-zA-Z]+)\s*([{(])")
BIBTEX_ENTRY_HEADER_RE = re.compile(r"@([a-zA-Z]+)\s*([{(])\s*([^,\s]+)\s*,")
BIBTEX_DIRECTIVE_TYPES: frozenset[str] = frozenset({"comment", "preamble", "string"})
BIBTEX_ASCII_KEY_RE = re.compile(r"^[A-Za-z0-9_.:-]+$")
BIBTEX_FIELD_RE = re.compile(r"^\s*([a-zA-Z_][a-zA-Z0-9_-]*)\s*=\s*(.+?)\s*,?\s*$")
UNESCAPED_AMP_RE = re.compile(r"(?<!\\)(?:\\\\)*&")
DOI_RE = re.compile(r"(?<![A-Za-z0-9])10\.\d{4,9}/[^\s`\"'<>]+")
DOI_PREFIX_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)
CITATION_VERSION_RE = re.compile(r"""^version:\s*["']?([^"'\s#]+)["']?\s*(?:#.*)?$""", re.MULTILINE)
CLEAN_GIT_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")
ALLOW_DIRTY_GIT_SHA_RE = re.compile(r"^[0-9a-f]{7,40}(?:-dirty)?$")
VALID_RESEARCH_STATUSES: frozenset[str] = frozenset({"ACTIVE_PROPOSAL", "WIP", "GRADUATED", "FALSIFIED"})
RESEARCH_STATUS_LINE_RE = re.compile(r"^(?:>\s*)?(?:\*\*)?Status:(?:\*\*)?\s*(.+?)\s*$", re.IGNORECASE)
AUX_KINASE_HEADING_RE = re.compile(r"\b(?:aux_kinase_allostery|auxiliary\s+kinome|auxiliary\s+kinase)\b", re.IGNORECASE)
TIER1_HEADING_RE = re.compile(r"\b(?:tier1_dev|tier[\s-]*1)\b", re.IGNORECASE)
ABLATION_CELL_RE = re.compile(r"(\d+)\s*/\s*(\d+)\s*:\s*([+-]?\d+\.\d+)\s*\(\s*([+-]?\d+\.\d+)\s*\)")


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


def _git_tracked_ignored_files(root: Path = ROOT) -> list[str]:
    """Return tracked files matching ``.gitignore`` rules via ``git ls-files -i -c --exclude-standard``."""
    if not (root / ".git").exists():
        return []
    proc = subprocess.run(
        ["git", "ls-files", "-z", "-i", "-c", "--exclude-standard"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return []
    return [p for p in proc.stdout.split("\0") if p]


def _is_private_identifier(name: str) -> bool:
    """Return True for single-underscore private Python identifiers (allowing ``__version__``)."""
    if name in ALLOWED_DUNDER_IMPORTS:
        return False
    return name.startswith("_")


def _is_private_attr_name(name: str) -> bool:
    """Return True for single-underscore private attributes (excluding standard ``__dunder__`` introspection)."""
    return name.startswith("_") and not (len(name) >= 4 and name.startswith("__") and name.endswith("__"))


def _resolve_attr_chain(node: ast.AST) -> tuple[str, list[str]] | None:
    """Resolve an ``ast.Name`` / ``ast.Attribute`` chain to ``(root_name, [attr, ...])``."""
    attrs: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        attrs.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        attrs.reverse()
        return cur.id, attrs
    return None


def _unpack_assignment_target(
    target: ast.AST,
    value: ast.AST,
    pairs: list[tuple[list[str], ast.AST]],
) -> None:
    """Recursively unpack simple ``Name`` and paired ``Tuple``/``List`` assignment targets."""
    if isinstance(target, ast.Name):
        pairs.append(([target.id], value))
    elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)):
        if not any(isinstance(elt, ast.Starred) for elt in target.elts) and len(target.elts) == len(value.elts):
            for t_elt, v_elt in zip(target.elts, value.elts):
                _unpack_assignment_target(t_elt, v_elt, pairs)


def _iter_simple_assignments(tree: ast.AST) -> list[tuple[list[str], ast.AST]]:
    """Return ``(target_names, value_node)`` pairs for variable assignments, tuple/list unpacking, annotations & walrus."""
    pairs: list[tuple[list[str], ast.AST]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            simple_names: list[str] = []
            for t in node.targets:
                if isinstance(t, ast.Name):
                    simple_names.append(t.id)
                else:
                    _unpack_assignment_target(t, node.value, pairs)
            if simple_names:
                pairs.append((simple_names, node.value))
        elif (isinstance(node, ast.AnnAssign) and node.value is not None) or isinstance(node, ast.NamedExpr):
            _unpack_assignment_target(node.target, node.value, pairs)
    return pairs


def _is_getattr_call(
    call: ast.Call,
    *,
    getattr_aliases: set[str] | frozenset[str],
    builtins_aliases: set[str] | frozenset[str],
) -> bool:
    """Return True if ``call`` invokes ``getattr`` directly or through an aliased ``builtins`` module."""
    return (isinstance(call.func, ast.Name) and call.func.id in getattr_aliases) or (
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "getattr"
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id in builtins_aliases
    )


def _module_from_file_location_str(location: str) -> str | None:
    """Best-effort convert a filesystem path argument to ``spec_from_file_location`` into a dotted module name."""
    norm = location.strip().replace("\\", "/")
    if not norm:
        return None
    while norm.startswith("./"):
        norm = norm[2:]
    if "/src/" in norm:
        norm = norm.split("/src/", 1)[1]
    elif norm.startswith("src/"):
        norm = norm[len("src/") :]
    else:
        for anchor in ("evalpipe/", "allostery/", "scripts/", "submissions/", "tests/"):
            idx = norm.find(f"/{anchor}")
            if idx != -1:
                norm = norm[idx + 1 :]
                break
    if norm.endswith("/__init__.py"):
        norm = norm[: -len("/__init__.py")]
    elif norm.endswith(".py"):
        norm = norm[: -len(".py")]
    parts = [p for p in norm.split("/") if p and p not in {".", ".."}]
    return ".".join(parts) if parts else None


def _resolve_tracked_expr(
    expr: ast.AST,
    *,
    tracked_bindings: dict[str, str],
    importlib_aliases: set[str],
    import_module_aliases: set[str],
    builtins_aliases: set[str],
    dunder_import_aliases: set[str],
    getattr_aliases: set[str] | frozenset[str] = frozenset({"getattr"}),
    importlib_util_aliases: set[str] | frozenset[str] = frozenset(),
    spec_from_file_aliases: set[str] | frozenset[str] = frozenset(),
) -> str | None:
    """Resolve an expression rooted at a tracked binding, chained ``getattr``, or dynamic import."""
    attrs: list[str] = []
    cur = expr
    while True:
        if isinstance(cur, ast.Attribute):
            attrs.append(cur.attr)
            cur = cur.value
        elif (
            isinstance(cur, ast.Call)
            and _is_getattr_call(cur, getattr_aliases=getattr_aliases, builtins_aliases=builtins_aliases)
            and len(cur.args) >= 2
            and isinstance(cur.args[1], ast.Constant)
            and isinstance(cur.args[1].value, str)
        ):
            attrs.append(cur.args[1].value)
            cur = cur.args[0]
        else:
            break
    attrs.reverse()
    if isinstance(cur, ast.Name) and cur.id in tracked_bindings:
        return ".".join([tracked_bindings[cur.id], *attrs])
    dyn_hit = _resolve_dynamic_import_call(
        cur,
        importlib_aliases=importlib_aliases,
        import_module_aliases=import_module_aliases,
        builtins_aliases=builtins_aliases,
        dunder_import_aliases=dunder_import_aliases,
        getattr_aliases=getattr_aliases,
        importlib_util_aliases=importlib_util_aliases,
        spec_from_file_aliases=spec_from_file_aliases,
    )
    if dyn_hit is not None and dyn_hit[1].split(".", 1)[0] in PRIVATE_API_PACKAGES:
        return ".".join([dyn_hit[1], *attrs])
    return None


def _collect_dynamic_import_aliases(
    tree: ast.AST,
) -> tuple[set[str], set[str], set[str], set[str], set[str], set[str], set[str]]:
    """Collect local aliases for ``importlib``, ``import_module``, ``builtins``, ``__import__``, ``getattr``, ``importlib.util``, and ``spec_from_file_location``."""
    importlib_aliases: set[str] = set()
    import_module_aliases: set[str] = set()
    builtins_aliases: set[str] = set()
    dunder_import_aliases: set[str] = {"__import__"}
    getattr_aliases: set[str] = {"getattr"}
    importlib_util_aliases: set[str] = set()
    spec_from_file_aliases: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".", 1)[0]
                if alias.name == "importlib.util" and alias.asname:
                    importlib_util_aliases.add(alias.asname)
                elif alias.name == "importlib" or alias.name.startswith("importlib."):
                    importlib_aliases.add(bound)
                elif alias.name == "builtins" or alias.name.startswith("builtins."):
                    builtins_aliases.add(bound)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "importlib":
                for alias in node.names:
                    if alias.name == "import_module":
                        import_module_aliases.add(alias.asname or alias.name)
                    elif alias.name == "util":
                        importlib_util_aliases.add(alias.asname or alias.name)
            elif node.module == "importlib.util":
                for alias in node.names:
                    if alias.name == "spec_from_file_location":
                        spec_from_file_aliases.add(alias.asname or alias.name)
            elif node.module == "builtins":
                for alias in node.names:
                    if alias.name == "__import__":
                        dunder_import_aliases.add(alias.asname or alias.name)
                    elif alias.name == "getattr":
                        getattr_aliases.add(alias.asname or alias.name)

    def _is_importlib_expr(expr: ast.AST) -> bool:
        return isinstance(expr, ast.Name) and expr.id in importlib_aliases

    def _is_builtins_expr(expr: ast.AST) -> bool:
        return isinstance(expr, ast.Name) and expr.id in builtins_aliases

    def _is_importlib_util_expr(expr: ast.AST) -> bool:
        if isinstance(expr, ast.Name) and expr.id in importlib_util_aliases:
            return True
        if isinstance(expr, ast.Attribute) and expr.attr == "util" and _is_importlib_expr(expr.value):
            return True
        return (
            isinstance(expr, ast.Call)
            and _is_getattr_call(expr, getattr_aliases=getattr_aliases, builtins_aliases=builtins_aliases)
            and len(expr.args) >= 2
            and _is_importlib_expr(expr.args[0])
            and isinstance(expr.args[1], ast.Constant)
            and expr.args[1].value == "util"
        )

    assignments = _iter_simple_assignments(tree)
    changed = True
    while changed:
        changed = False
        for target_names, value_node in assignments:
            if isinstance(value_node, ast.Name):
                for alias_set in (
                    importlib_aliases,
                    import_module_aliases,
                    builtins_aliases,
                    dunder_import_aliases,
                    getattr_aliases,
                    importlib_util_aliases,
                    spec_from_file_aliases,
                ):
                    if value_node.id in alias_set:
                        for name in target_names:
                            if name not in alias_set:
                                alias_set.add(name)
                                changed = True
            elif isinstance(value_node, ast.Attribute):
                if value_node.attr == "import_module" and _is_importlib_expr(value_node.value):
                    for name in target_names:
                        if name not in import_module_aliases:
                            import_module_aliases.add(name)
                            changed = True
                elif value_node.attr == "util" and _is_importlib_expr(value_node.value):
                    for name in target_names:
                        if name not in importlib_util_aliases:
                            importlib_util_aliases.add(name)
                            changed = True
                elif value_node.attr == "spec_from_file_location" and _is_importlib_util_expr(value_node.value):
                    for name in target_names:
                        if name not in spec_from_file_aliases:
                            spec_from_file_aliases.add(name)
                            changed = True
                elif value_node.attr == "__import__" and _is_builtins_expr(value_node.value):
                    for name in target_names:
                        if name not in dunder_import_aliases:
                            dunder_import_aliases.add(name)
                            changed = True
                elif value_node.attr == "getattr" and _is_builtins_expr(value_node.value):
                    for name in target_names:
                        if name not in getattr_aliases:
                            getattr_aliases.add(name)
                            changed = True
            elif (
                isinstance(value_node, ast.Call)
                and _is_getattr_call(value_node, getattr_aliases=getattr_aliases, builtins_aliases=builtins_aliases)
                and len(value_node.args) >= 2
                and isinstance(value_node.args[1], ast.Constant)
                and isinstance(value_node.args[1].value, str)
            ):
                attr_s = value_node.args[1].value
                obj_node = value_node.args[0]
                if attr_s == "import_module" and _is_importlib_expr(obj_node):
                    for name in target_names:
                        if name not in import_module_aliases:
                            import_module_aliases.add(name)
                            changed = True
                elif attr_s == "util" and _is_importlib_expr(obj_node):
                    for name in target_names:
                        if name not in importlib_util_aliases:
                            importlib_util_aliases.add(name)
                            changed = True
                elif attr_s == "spec_from_file_location" and _is_importlib_util_expr(obj_node):
                    for name in target_names:
                        if name not in spec_from_file_aliases:
                            spec_from_file_aliases.add(name)
                            changed = True
                elif attr_s == "__import__" and _is_builtins_expr(obj_node):
                    for name in target_names:
                        if name not in dunder_import_aliases:
                            dunder_import_aliases.add(name)
                            changed = True
                elif attr_s == "getattr" and _is_builtins_expr(obj_node):
                    for name in target_names:
                        if name not in getattr_aliases:
                            getattr_aliases.add(name)
                            changed = True

    return (
        importlib_aliases,
        import_module_aliases,
        builtins_aliases,
        dunder_import_aliases,
        getattr_aliases,
        importlib_util_aliases,
        spec_from_file_aliases,
    )


def _resolve_dynamic_import_calls(
    node: ast.AST,
    *,
    importlib_aliases: set[str],
    import_module_aliases: set[str],
    builtins_aliases: set[str],
    dunder_import_aliases: set[str],
    getattr_aliases: set[str] | frozenset[str] = frozenset({"getattr"}),
    importlib_util_aliases: set[str] | frozenset[str] = frozenset(),
    spec_from_file_aliases: set[str] | frozenset[str] = frozenset(),
) -> list[tuple[str, str]]:
    """Resolve a dynamic import ``ast.Call`` to zero or more ``(call_desc, module_name)`` targets."""
    if not isinstance(node, ast.Call):
        return []
    func = node.func

    def _is_importlib_util_obj(expr: ast.AST) -> bool:
        if isinstance(expr, ast.Name) and expr.id in importlib_util_aliases:
            return True
        if (
            isinstance(expr, ast.Attribute)
            and expr.attr == "util"
            and isinstance(expr.value, ast.Name)
            and expr.value.id in importlib_aliases
        ):
            return True
        return (
            isinstance(expr, ast.Call)
            and _is_getattr_call(expr, getattr_aliases=getattr_aliases, builtins_aliases=builtins_aliases)
            and len(expr.args) >= 2
            and isinstance(expr.args[0], ast.Name)
            and expr.args[0].id in importlib_aliases
            and isinstance(expr.args[1], ast.Constant)
            and expr.args[1].value == "util"
        )

    is_getattr_func = (
        isinstance(func, ast.Call)
        and _is_getattr_call(func, getattr_aliases=getattr_aliases, builtins_aliases=builtins_aliases)
        and len(func.args) >= 2
        and isinstance(func.args[1], ast.Constant)
        and isinstance(func.args[1].value, str)
    )

    is_dunder_import = (
        (isinstance(func, ast.Name) and func.id in dunder_import_aliases)
        or (
            isinstance(func, ast.Attribute)
            and func.attr == "__import__"
            and isinstance(func.value, ast.Name)
            and func.value.id in builtins_aliases
        )
        or (
            is_getattr_func
            and isinstance(func, ast.Call)
            and func.args[1].value == "__import__"  # type: ignore[union-attr]
            and isinstance(func.args[0], ast.Name)
            and func.args[0].id in builtins_aliases
        )
    )
    is_import_module = (
        (isinstance(func, ast.Name) and func.id in import_module_aliases)
        or (
            isinstance(func, ast.Attribute)
            and func.attr == "import_module"
            and isinstance(func.value, ast.Name)
            and func.value.id in importlib_aliases
        )
        or (
            is_getattr_func
            and isinstance(func, ast.Call)
            and func.args[1].value == "import_module"  # type: ignore[union-attr]
            and isinstance(func.args[0], ast.Name)
            and func.args[0].id in importlib_aliases
        )
    )
    is_spec_from_file = (
        (isinstance(func, ast.Name) and func.id in spec_from_file_aliases)
        or (
            isinstance(func, ast.Attribute)
            and func.attr == "spec_from_file_location"
            and _is_importlib_util_obj(func.value)
        )
        or (
            is_getattr_func
            and isinstance(func, ast.Call)
            and func.args[1].value == "spec_from_file_location"  # type: ignore[union-attr]
            and _is_importlib_util_obj(func.args[0])
        )
    )
    if not is_dunder_import and not is_import_module and not is_spec_from_file:
        return []

    def _arg_node(call: ast.Call, pos: int, kw: str) -> ast.AST | None:
        if len(call.args) > pos:
            return call.args[pos]
        for k in call.keywords:
            if k.arg == kw:
                return k.value
        return None

    def _str_arg(call: ast.Call, pos: int, kw: str) -> str | None:
        val_node = _arg_node(call, pos, kw)
        if isinstance(val_node, ast.Constant) and isinstance(val_node.value, str):
            return val_node.value
        return None

    if is_spec_from_file:
        targets: list[tuple[str, str]] = []
        mod_arg = _str_arg(node, 0, "name")
        if mod_arg and mod_arg.strip():
            targets.append(("importlib.util.spec_from_file_location", mod_arg.strip()))
        loc_arg = _str_arg(node, 1, "location")
        if loc_arg:
            loc_mod = _module_from_file_location_str(loc_arg)
            if loc_mod and all(t[1] != loc_mod for t in targets):
                targets.append(("importlib.util.spec_from_file_location", loc_mod))
        return targets

    raw_name = _str_arg(node, 0, "name")
    if not raw_name:
        return []
    resolved = raw_name.strip()
    if is_import_module and resolved.startswith("."):
        pkg = _str_arg(node, 1, "package")
        if pkg:
            resolved = f"{pkg.strip()}.{resolved.lstrip('.')}"
    call_desc = "__import__" if is_dunder_import else "importlib.import_module"
    results: list[tuple[str, str]] = [(call_desc, resolved)]

    if is_dunder_import:
        fromlist_node = _arg_node(node, 3, "fromlist")
        if isinstance(fromlist_node, (ast.List, ast.Tuple, ast.Set)):
            for elt in fromlist_node.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str) and elt.value.strip():
                    sub = elt.value.strip()
                    if sub != "*":
                        results.append((call_desc, f"{resolved}.{sub}"))
    return results


def _resolve_dynamic_import_call(
    node: ast.AST,
    *,
    importlib_aliases: set[str],
    import_module_aliases: set[str],
    builtins_aliases: set[str],
    dunder_import_aliases: set[str],
    getattr_aliases: set[str] | frozenset[str] = frozenset({"getattr"}),
    importlib_util_aliases: set[str] | frozenset[str] = frozenset(),
    spec_from_file_aliases: set[str] | frozenset[str] = frozenset(),
) -> tuple[str, str] | None:
    """Resolve a dynamic import ``ast.Call`` to its primary ``(call_desc, module_name)`` target."""
    hits = _resolve_dynamic_import_calls(
        node,
        importlib_aliases=importlib_aliases,
        import_module_aliases=import_module_aliases,
        builtins_aliases=builtins_aliases,
        dunder_import_aliases=dunder_import_aliases,
        getattr_aliases=getattr_aliases,
        importlib_util_aliases=importlib_util_aliases,
        spec_from_file_aliases=spec_from_file_aliases,
    )
    return hits[0] if hits else None


def _extract_dynamic_import_targets(tree: ast.AST) -> list[tuple[int, str, str]]:
    """Extract string-literal dynamic import targets from ``__import__``, ``import_module``, and ``spec_from_file_location``."""
    (
        importlib_aliases,
        import_module_aliases,
        builtins_aliases,
        dunder_import_aliases,
        getattr_aliases,
        importlib_util_aliases,
        spec_from_file_aliases,
    ) = _collect_dynamic_import_aliases(tree)
    hits: list[tuple[int, str, str]] = []
    for node in ast.walk(tree):
        for call_desc, mod_name in _resolve_dynamic_import_calls(
            node,
            importlib_aliases=importlib_aliases,
            import_module_aliases=import_module_aliases,
            builtins_aliases=builtins_aliases,
            dunder_import_aliases=dunder_import_aliases,
            getattr_aliases=getattr_aliases,
            importlib_util_aliases=importlib_util_aliases,
            spec_from_file_aliases=spec_from_file_aliases,
        ):
            hits.append((node.lineno, call_desc, mod_name))
    return hits


def _update_md_fence_state(line: str, fence_char: str | None, fence_len: int) -> tuple[str | None, int, bool]:
    """Advance CommonMark fenced code block state; returns ``(fence_char, fence_len, is_fenced_line)``."""
    leading_spaces = len(line) - len(line.lstrip(" "))
    valid_fence_indent = leading_spaces <= 3 and not line[leading_spaces:].startswith("\t")
    stripped = line[leading_spaces:]
    if fence_char is None:
        if valid_fence_indent:
            m_open = MD_FENCE_OPEN_RE.match(stripped)
            if m_open:
                marker, info = m_open.group(1), m_open.group(2)
                if marker[0] == "~" or "`" not in info:
                    return marker[0], len(marker), True
        return None, 0, False
    if valid_fence_indent and stripped.startswith(fence_char):
        run_len = len(stripped) - len(stripped.lstrip(fence_char))
        if run_len >= fence_len and not stripped[run_len:].strip():
            return None, 0, True
    return fence_char, fence_len, True


def _extract_top_level_string_constants(py_path: Path) -> dict[str, str]:
    """Extract top-level string literal assignments from a Python file via AST."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    constants: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        constants[target.id] = node.value.value
            elif isinstance(node.value, ast.Name) and node.value.id in constants:
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        constants[target.id] = constants[node.value.id]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                constants[node.target.id] = node.value.value
            elif isinstance(node.value, ast.Name) and node.value.id in constants:
                constants[node.target.id] = constants[node.value.id]
    return constants


def _loads_strict_rfc8259(text: str) -> Any:
    """Parse strict RFC-8259 JSON rejecting NaN/Infinity constants and duplicate object keys."""

    def _reject_constant(token: str) -> Any:
        raise ValueError(f"non-RFC-8259 JSON constant {token!r}")

    def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for key, val in pairs:
            if key in obj:
                raise ValueError(f"duplicate JSON object key {key!r}")
            obj[key] = val
        return obj

    return json.loads(text, parse_constant=_reject_constant, object_pairs_hook=_reject_duplicate_keys)


def _normalize_doi(raw: str) -> str:
    """Normalize a raw DOI string by stripping wrappers, URL prefixes, and unbalanced trailing punctuation."""
    s = raw.strip()
    while len(s) >= 2 and ((s[0] == "{" and s[-1] == "}") or (s[0] == '"' and s[-1] == '"')):
        s = s[1:-1].strip()
    s = DOI_PREFIX_RE.sub("", s).strip()
    while s:
        if s[-1] in ".,;:]>`'\"":
            s = s[:-1]
            continue
        if s[-1] == ")" and s.count(")") > s.count("("):
            s = s[:-1]
            continue
        break
    return s.lower()


def _extract_catalog_dois(catalog_path: Path) -> set[str]:
    """Extract normalized unique DOIs from ``docs/background/benchmark_target_catalog.md``."""
    text = catalog_path.read_text(encoding="utf-8", errors="replace")
    return {_normalize_doi(m.group(0)) for m in DOI_RE.finditer(text)}


def check_ast_import_isolation(root: Path = ROOT) -> list[str]:
    """(a) Verify one-way import isolation via Python AST inspection (static and dynamic imports)."""
    violations: list[str] = []
    seen: set[tuple[str, int, str]] = set()
    for pkg_rel, forbidden in FORBIDDEN_IMPORTS.items():
        pkg_dir = root / pkg_rel
        if not pkg_dir.is_dir():
            continue
        for py_file in sorted(pkg_dir.rglob("*.py")):
            rel = py_file.relative_to(root).as_posix()
            try:
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)
            except SyntaxError as exc:
                key = (rel, exc.lineno or 1, "__syntax__")
                if key not in seen:
                    seen.add(key)
                    violations.append(f"[AST] {rel}:{exc.lineno or 1}: SyntaxError: {exc.msg}")
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".", 1)[0]
                        if top in forbidden:
                            key = (rel, node.lineno, top)
                            if key not in seen:
                                seen.add(key)
                                violations.append(
                                    f"[AST] {rel}:{node.lineno}: forbidden import '{alias.name}' "
                                    f"(package {pkg_rel} must not import {top})"
                                )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".", 1)[0]
                    if top in forbidden:
                        key = (rel, node.lineno, top)
                        if key not in seen:
                            seen.add(key)
                            violations.append(
                                f"[AST] {rel}:{node.lineno}: forbidden 'from {node.module} import ...' "
                                f"(package {pkg_rel} must not import {top})"
                            )
            for lineno, call_desc, mod_name in _extract_dynamic_import_targets(tree):
                top = mod_name.split(".", 1)[0]
                if top in forbidden:
                    key = (rel, lineno, top)
                    if key not in seen:
                        seen.add(key)
                        violations.append(
                            f"[AST] {rel}:{lineno}: forbidden dynamic import {call_desc}('{mod_name}') "
                            f"(package {pkg_rel} must not import {top})"
                        )
    return violations


def check_private_api_isolation(root: Path = ROOT) -> list[str]:
    """(b) Ensure ``scripts/`` and ``submissions/`` NEVER access private ``evalpipe._*`` or ``allostery._*`` APIs."""
    violations: list[str] = []
    for scan_rel in PRIVATE_API_SCAN_ROOTS:
        scan_dir = root / scan_rel
        if not scan_dir.is_dir():
            continue
        for py_file in sorted(scan_dir.rglob("*.py")):
            rel = py_file.relative_to(root).as_posix()
            try:
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)
            except SyntaxError as exc:
                violations.append(f"[PRIVATE-API] {rel}:{exc.lineno or 1}: SyntaxError: {exc.msg}")
                continue
            tracked_bindings: dict[str, str] = {}
            (
                importlib_aliases,
                import_module_aliases,
                builtins_aliases,
                dunder_import_aliases,
                getattr_aliases,
                importlib_util_aliases,
                spec_from_file_aliases,
            ) = _collect_dynamic_import_aliases(tree)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        parts = alias.name.split(".")
                        if alias.name == "builtins" or alias.name.startswith("builtins."):
                            builtins_aliases.add(alias.asname or "builtins")
                        if parts[0] in PRIVATE_API_PACKAGES:
                            bound = alias.asname or parts[0]
                            tracked_bindings[bound] = alias.name if alias.asname else parts[0]
                            if any(_is_private_identifier(seg) for seg in parts[1:]):
                                violations.append(
                                    f"[PRIVATE-API] {rel}:{node.lineno}: forbidden private module import "
                                    f"'{alias.name}' (import public {parts[0]} APIs only)"
                                )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.module == "builtins":
                        for alias in node.names:
                            if alias.name == "getattr":
                                getattr_aliases.add(alias.asname or "getattr")
                        continue
                    parts = node.module.split(".")
                    if parts[0] not in PRIVATE_API_PACKAGES:
                        continue
                    if any(_is_private_identifier(seg) for seg in parts[1:]):
                        violations.append(
                            f"[PRIVATE-API] {rel}:{node.lineno}: forbidden private module import "
                            f"'from {node.module} import ...' (import public {parts[0]} APIs only)"
                        )
                        continue
                    for alias in node.names:
                        if alias.name != "*":
                            tracked_bindings[alias.asname or alias.name] = f"{node.module}.{alias.name}"
                        if _is_private_identifier(alias.name):
                            violations.append(
                                f"[PRIVATE-API] {rel}:{node.lineno}: forbidden private symbol import "
                                f"'from {node.module} import {alias.name}' (import public {parts[0]} APIs only)"
                            )

            # Propagate tracked bindings through dynamic imports, getattr aliases, and local variable aliases
            assignments = _iter_simple_assignments(tree)
            changed = True
            while changed:
                changed = False
                for target_names, value_node in assignments:
                    if isinstance(value_node, ast.Name):
                        if value_node.id in getattr_aliases:
                            for tname in target_names:
                                if tname not in getattr_aliases:
                                    getattr_aliases.add(tname)
                                    changed = True
                        if value_node.id in builtins_aliases:
                            for tname in target_names:
                                if tname not in builtins_aliases:
                                    builtins_aliases.add(tname)
                                    changed = True
                    elif (
                        isinstance(value_node, ast.Attribute)
                        and value_node.attr == "getattr"
                        and isinstance(value_node.value, ast.Name)
                        and value_node.value.id in builtins_aliases
                    ):
                        for tname in target_names:
                            if tname not in getattr_aliases:
                                getattr_aliases.add(tname)
                                changed = True

                    resolved_rhs = _resolve_tracked_expr(
                        value_node,
                        tracked_bindings=tracked_bindings,
                        importlib_aliases=importlib_aliases,
                        import_module_aliases=import_module_aliases,
                        builtins_aliases=builtins_aliases,
                        dunder_import_aliases=dunder_import_aliases,
                        getattr_aliases=getattr_aliases,
                        importlib_util_aliases=importlib_util_aliases,
                        spec_from_file_aliases=spec_from_file_aliases,
                    )

                    if resolved_rhs is not None:
                        for tname in target_names:
                            if tname not in tracked_bindings:
                                tracked_bindings[tname] = resolved_rhs
                                changed = True

            for lineno, call_desc, mod_name in _extract_dynamic_import_targets(tree):
                parts = mod_name.split(".")
                if parts[0] in PRIVATE_API_PACKAGES and any(_is_private_identifier(seg) for seg in parts[1:]):
                    violations.append(
                        f"[PRIVATE-API] {rel}:{lineno}: forbidden dynamic private module import "
                        f"{call_desc}('{mod_name}') (import public {parts[0]} APIs only)"
                    )

            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and _is_private_attr_name(node.attr):
                    base_qual = _resolve_tracked_expr(
                        node.value,
                        tracked_bindings=tracked_bindings,
                        importlib_aliases=importlib_aliases,
                        import_module_aliases=import_module_aliases,
                        builtins_aliases=builtins_aliases,
                        dunder_import_aliases=dunder_import_aliases,
                        getattr_aliases=getattr_aliases,
                        importlib_util_aliases=importlib_util_aliases,
                        spec_from_file_aliases=spec_from_file_aliases,
                    )
                    if base_qual is not None:
                        pkg_root = base_qual.split(".", 1)[0]
                        full_path = f"{base_qual}.{node.attr}"
                        violations.append(
                            f"[PRIVATE-API] {rel}:{node.lineno}: forbidden private attribute access '{full_path}' "
                            f"(use public {pkg_root} APIs only)"
                        )
                elif isinstance(node, ast.Call):
                    if (
                        _is_getattr_call(
                            node,
                            getattr_aliases=getattr_aliases,
                            builtins_aliases=builtins_aliases,
                        )
                        and len(node.args) >= 2
                        and isinstance(node.args[1], ast.Constant)
                        and isinstance(node.args[1].value, str)
                        and _is_private_attr_name(node.args[1].value)
                    ):
                        base_qual = _resolve_tracked_expr(
                            node.args[0],
                            tracked_bindings=tracked_bindings,
                            importlib_aliases=importlib_aliases,
                            import_module_aliases=import_module_aliases,
                            builtins_aliases=builtins_aliases,
                            dunder_import_aliases=dunder_import_aliases,
                            getattr_aliases=getattr_aliases,
                            importlib_util_aliases=importlib_util_aliases,
                            spec_from_file_aliases=spec_from_file_aliases,
                        )
                        if base_qual is not None:
                            pkg_root = base_qual.split(".", 1)[0]
                            full_path = f"{base_qual}.{node.args[1].value}"
                            violations.append(
                                f"[PRIVATE-API] {rel}:{node.lineno}: forbidden private attribute access via "
                                f"getattr ('{full_path}'; use public {pkg_root} APIs only)"
                            )
    return violations


def check_git_tracking_and_size_boundary(
    tracked: list[str],
    all_working_files: list[str],
    root: Path = ROOT,
) -> list[str]:
    """(c) Verify forbidden directories/artifacts & gitignored files are untracked and experiments/ stay <= 250 KiB."""
    violations: list[str] = []
    flagged_paths: set[str] = set()
    for path in tracked:
        if path in ALLOWED_TRACKED_GITKEEPS:
            continue
        lower = path.lower()
        parts_lower = [p.lower() for p in Path(path).parts]
        name_lower = Path(path).name.lower()
        matched_prefix = next(
            (
                prefix
                for prefix in FORBIDDEN_TRACKED_PREFIXES
                if lower.startswith(prefix.lower()) or lower == prefix.rstrip("/").lower()
            ),
            None,
        )
        msg: str | None = None
        if matched_prefix is not None:
            msg = f"[GIT] {path}:1: {matched_prefix} must be gitignored and untracked"
        elif any(
            lower.startswith(prefix.lower()) or lower == prefix.rstrip("/").lower()
            for prefix in FORBIDDEN_TRACKED_EPHEMERAL_DIRS
        ):
            msg = f"[GIT] {path}:1: ephemeral output file must not be tracked"
        elif name_lower == "agents.md":
            msg = f"[GIT] {path}:1: AGENTS.md must be gitignored and untracked (at any depth)"
        elif re.match(r"^data/corpus[^/]*/", lower):
            msg = f"[GIT] {path}:1: data/corpus*/ must be gitignored and untracked"
        elif any(seg in FORBIDDEN_TRACKED_DIR_SEGMENTS or seg.endswith(".egg-info") for seg in parts_lower):
            msg = f"[GIT] {path}:1: cache/build artifact directory must be gitignored and untracked"
        elif name_lower in FORBIDDEN_TRACKED_EXACT_NAMES:
            msg = f"[GIT] {path}:1: OS/coverage artifact '{Path(path).name}' must be gitignored and untracked"
        elif any(lower.endswith(ext.lower()) for ext in FORBIDDEN_TRACKED_EXTENSIONS):
            msg = f"[GIT] {path}:1: binary/artifact extension must be gitignored and untracked"
        elif (name_lower == ".env" or name_lower.startswith(".env.")) and path != ".env.example":
            msg = f"[GIT] {path}:1: .env and .env.* files (except top-level .env.example) must be gitignored and untracked"
        if msg is not None:
            violations.append(msg)
            flagged_paths.add(path)

    for ignored_path in _git_tracked_ignored_files(root):
        if ignored_path in ALLOWED_TRACKED_GITKEEPS or ignored_path in flagged_paths:
            continue
        violations.append(
            f"[GIT] {ignored_path}:1: tracked file matches .gitignore (must be untracked via 'git rm --cached')"
        )
        flagged_paths.add(ignored_path)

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
    """(d) Ban temporal, process, and versioned filename stems under governed directories."""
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
    if not target or target.lower().startswith(("#", "http://", "https://", "mailto:", "ftp:")):
        return None

    target_no_frag = target.split("#", 1)[0]
    if not target_no_frag:
        return None
    target_no_frag = unquote(target_no_frag)

    if target_no_frag.lower().startswith(FILE_URI_PREFIX):
        abs_str = target_no_frag[len(FILE_URI_PREFIX) :]
        return Path(abs_str)

    if target_no_frag.startswith("/"):
        return (root / target_no_frag.lstrip("/")).resolve()
    return (md_path.parent / target_no_frag).resolve()


def _parse_md_link_destination(line: str, open_paren_idx: int) -> str | None:
    """Parse a CommonMark inline link ``(dest [title])`` starting at ``open_paren_idx``."""
    n = len(line)
    k = open_paren_idx + 1
    while k < n and line[k].isspace():
        k += 1
    if k >= n:
        return None

    if line[k] == "<":
        p = k + 1
        close_angle = -1
        while p < n:
            ch = line[p]
            if ch == "\\":
                p += 2
                continue
            if ch == "<":
                return None
            if ch == ">":
                close_angle = p
                break
            p += 1
        if close_angle == -1:
            return None
        target = line[k : close_angle + 1]
        pos = close_angle + 1
    else:
        start = k
        p = k
        inner_pdepth = 0
        while p < n:
            ch = line[p]
            if ch == "\\":
                p += 2
                continue
            if ch.isspace():
                if inner_pdepth == 0:
                    break
                return None
            if ch == "(":
                inner_pdepth += 1
            elif ch == ")":
                if inner_pdepth == 0:
                    break
                inner_pdepth -= 1
            p += 1
        if inner_pdepth != 0 or p == start:
            return None
        target = line[start:p]
        pos = p

    ws_start = pos
    while pos < n and line[pos].isspace():
        pos += 1
    if pos >= n:
        return None
    if line[pos] == ")":
        return target

    # CommonMark §6.3: optional title MUST be separated from destination by whitespace
    # and may be delimited by "...", '...', or (...).
    if pos == ws_start:
        return None
    delim = line[pos]
    if delim in {'"', "'"}:
        pos += 1
        closed = False
        while pos < n:
            ch = line[pos]
            if ch == "\\":
                pos += 2
                continue
            if ch == delim:
                pos += 1
                closed = True
                break
            pos += 1
        if not closed:
            return None
    elif delim == "(":
        pos += 1
        tdepth = 1
        while pos < n and tdepth > 0:
            ch = line[pos]
            if ch == "\\":
                pos += 2
                continue
            if ch == "(":
                tdepth += 1
            elif ch == ")":
                tdepth -= 1
            pos += 1
        if tdepth != 0:
            return None
    else:
        return None

    while pos < n and line[pos].isspace():
        pos += 1
    if pos < n and line[pos] == ")":
        return target
    return None


def _extract_md_link_targets(line: str) -> list[str]:
    """Extract all inline markdown link and image targets, including nested ``[![alt](img)](target)``."""
    targets: list[str] = []
    n = len(line)
    i = 0
    while i < n:
        if line[i] == "\\":
            i += 2
            continue
        if line[i] != "[":
            i += 1
            continue
        depth = 1
        j = i + 1
        while j < n and depth > 0:
            if line[j] == "\\":
                j += 2
                continue
            if line[j] == "[":
                depth += 1
            elif line[j] == "]":
                depth -= 1
            j += 1
        if depth != 0 or j >= n or line[j] != "(":
            i += 1
            continue
        target = _parse_md_link_destination(line, j)
        if target is not None:
            targets.append(target)
        i += 1
    return targets


def _strip_inline_code(line: str) -> str:
    """Strip CommonMark §6.1 backtick code spans while respecting §2.4 backslash escapes."""
    out: list[str] = []
    n = len(line)
    i = 0
    while i < n:
        ch = line[i]
        if ch == "\\" and i + 1 < n and line[i + 1] in CM_ASCII_PUNCT:
            out.append(line[i : i + 2])
            i += 2
            continue
        if ch == "`":
            run_end = i + 1
            while run_end < n and line[run_end] == "`":
                run_end += 1
            fence_len = run_end - i
            j = run_end
            close_end = -1
            while j < n:
                if line[j] == "`":
                    k = j + 1
                    while k < n and line[k] == "`":
                        k += 1
                    if k - j == fence_len:
                        close_end = k
                        break
                    j = k
                else:
                    j += 1
            if close_end != -1:
                out.append(" ")
                i = close_end
                continue
            out.append(line[i:run_end])
            i = run_end
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def check_markdown_links(candidate_files: list[str], root: Path = ROOT) -> list[str]:
    """(e) Verify all local links in tracked/untracked .md files are portable and exist."""
    violations: list[str] = []
    for rel in candidate_files:
        if not rel.endswith(".md"):
            continue
        md_path = root / rel
        if not md_path.is_file():
            continue
        fence_char: str | None = None
        fence_len = 0
        for lineno, line in enumerate(md_path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            leading_spaces = len(line) - len(line.lstrip(" "))
            valid_fence_indent = leading_spaces <= 3 and not line[leading_spaces:].startswith("\t")
            stripped = line[leading_spaces:]
            if fence_char is None:
                if valid_fence_indent:
                    m_open = MD_FENCE_OPEN_RE.match(stripped)
                    if m_open:
                        marker, info = m_open.group(1), m_open.group(2)
                        if marker[0] == "~" or "`" not in info:
                            fence_char = marker[0]
                            fence_len = len(marker)
                            continue
            else:
                if valid_fence_indent and stripped.startswith(fence_char):
                    run_len = len(stripped) - len(stripped.lstrip(fence_char))
                    if run_len >= fence_len and not stripped[run_len:].strip():
                        fence_char = None
                        fence_len = 0
                continue
            cleaned_line = _strip_inline_code(line)
            flagged_file_uri = False
            raw_targets = _extract_md_link_targets(cleaned_line)
            ref_match = MD_REF_LINK_RE.match(line)
            if ref_match:
                raw_targets.append(ref_match.group(1))
            for raw_target in raw_targets:
                stripped_target = raw_target.strip().strip("<>").strip()
                if stripped_target.lower().startswith(FILE_URI_PREFIX):
                    violations.append(
                        f"[LINK] {rel}:{lineno}: non-portable file:// URI '{raw_target}' "
                        "(use repo-relative markdown link)"
                    )
                    flagged_file_uri = True
                    continue
                resolved = _resolve_md_target(raw_target, md_path, root)
                if resolved is None:
                    continue
                resolved_abs = resolved.resolve()
                if not resolved_abs.is_relative_to(root.resolve()):
                    violations.append(
                        f"[LINK] {rel}:{lineno}: link target '{raw_target}' escapes repository root "
                        f"(resolved to '{resolved_abs}')"
                    )
                    continue
                if not resolved_abs.exists():
                    violations.append(
                        f"[LINK] {rel}:{lineno}: broken link target '{raw_target}' (resolved to '{resolved_abs}')"
                    )
            if not flagged_file_uri and FILE_URI_PREFIX in cleaned_line.lower():
                violations.append(f"[LINK] {rel}:{lineno}: non-portable file:// URI (use repo-relative markdown link)")
    return violations


def check_stale_references(candidate_files: list[str], root: Path = ROOT) -> list[str]:
    """(f) Flag private hostnames, local home paths, retired solver IDs, and stale/legacy identifiers."""
    violations: list[str] = []
    for rel in candidate_files:
        file_path = root / rel
        if not file_path.is_file() or file_path.suffix.lower() in BINARY_EXTENSIONS:
            continue
        try:
            text = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        lines = text.splitlines()

        if rel != "scripts/repo_hygiene_check.py":
            for lineno, line in enumerate(lines, start=1):
                for label, pattern in PRIVATE_HOSTNAME_PATTERNS:
                    if pattern.search(line):
                        violations.append(f"[HOST] {rel}:{lineno}: {label}")

        if rel not in RETIRED_SOLVER_WHITELIST:
            for lineno, line in enumerate(lines, start=1):
                is_negative_test_assertion = rel.startswith("tests/") and bool(
                    re.search(r"^\s*assert\s+.*\bnot\s+in\b", line)
                )
                if is_negative_test_assertion:
                    continue
                for label, pattern in RETIRED_SOLVER_PATTERNS:
                    if pattern.search(line):
                        violations.append(f"[RETIRED] {rel}:{lineno}: {label}")

        if rel in STALE_REFERENCE_WHITELIST:
            continue
        for lineno, line in enumerate(lines, start=1):
            is_negative_test_assertion = rel.startswith("tests/") and bool(
                re.search(r"^\s*assert\s+.*\bnot\s+in\b", line)
            )
            if is_negative_test_assertion:
                continue
            for label, pattern in STALE_PATTERNS:
                if pattern.search(line):
                    violations.append(f"[STALE] {rel}:{lineno}: {label}")
    return violations


def _is_process_ticket_scanned_file(rel: str) -> bool:
    """Return True if ``rel`` falls under the evergreen code/docs/reports/CI zero-ticket-scar scope."""
    if rel in PROCESS_TICKET_WHITELIST:
        return False
    if rel.startswith(("src/", "scripts/", "submissions/", "tests/", ".github/")):
        return True
    if rel in PROCESS_TICKET_EXACT_DOCS:
        return True
    if rel.startswith("docs/") and rel.endswith(".md"):
        return True
    if rel.startswith("experiments/results/") and rel.endswith(".json"):
        return True
    return rel.startswith(("experiments/benchmarks/", "experiments/research/")) and rel.endswith(".md")


def check_process_ticket_scars(candidate_files: list[str], root: Path = ROOT) -> list[str]:
    """(g) Reject opaque process ticket IDs and red-team test names across evergreen repo surfaces.

    Exempts ``scripts/repo_hygiene_check.py``, ``tests/scripts/test_repo_hygiene_check.py``,
    historical ``< 0.8.0`` sections of ``CHANGELOG.md``, and ``experiments/negative_results.md``
    (where ``NR-XXX`` falsification IDs are permanently maintained).
    """
    violations: list[str] = []
    for rel in candidate_files:
        if not _is_process_ticket_scanned_file(rel):
            continue
        file_path = root / rel
        if not file_path.is_file() or file_path.suffix.lower() in BINARY_EXTENSIONS:
            continue
        try:
            text = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        for lineno, line in enumerate(text.splitlines(), start=1):
            if rel == "CHANGELOG.md":
                m_ver = CHANGELOG_VERSION_HEADING_RE.match(line.strip())
                if m_ver:
                    major, minor = int(m_ver.group(1)), int(m_ver.group(2))
                    if (major, minor) < (0, 8):
                        break
            for label, pattern in PROCESS_TICKET_PATTERNS:
                for match in pattern.finditer(line):
                    violations.append(
                        f"[TICKET] {rel}:{lineno}: banned process scar '{match.group(0)}' ({label}; "
                        "describe the underlying scientific or engineering invariant instead)"
                    )
    return violations


def check_version_consistency(root: Path = ROOT) -> list[str]:
    """(h) Verify version alignment across ``pyproject.toml``, ``allostery``, ``CITATION.cff``, ``evalpipe``, and results."""
    violations: list[str] = []

    pyproject_ver: str | None = None
    pyproject_path = root / "pyproject.toml"
    if not pyproject_path.is_file():
        violations.append("[VERSION] pyproject.toml:1: missing pyproject.toml")
    else:
        try:
            data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
            raw_ver = data.get("project", {}).get("version")
            if isinstance(raw_ver, str) and raw_ver.strip():
                pyproject_ver = raw_ver.strip()
            else:
                violations.append("[VERSION] pyproject.toml:1: missing or non-string [project].version")
        except (OSError, tomllib.TOMLDecodeError) as exc:
            violations.append(f"[VERSION] pyproject.toml:1: failed to parse pyproject.toml ({exc})")

    allostery_ver: str | None = None
    allostery_init = root / "src" / "allostery" / "__init__.py"
    if not allostery_init.is_file():
        violations.append("[VERSION] src/allostery/__init__.py:1: missing package __init__.py")
    else:
        try:
            consts = _extract_top_level_string_constants(allostery_init)
            allostery_ver = consts.get("__version__")
            if not allostery_ver:
                violations.append("[VERSION] src/allostery/__init__.py:1: missing __version__ string constant")
        except SyntaxError as exc:
            violations.append(f"[VERSION] src/allostery/__init__.py:{exc.lineno or 1}: SyntaxError: {exc.msg}")

    citation_ver: str | None = None
    citation_path = root / "CITATION.cff"
    if not citation_path.is_file():
        violations.append("[VERSION] CITATION.cff:1: missing CITATION.cff")
    else:
        m_cit = CITATION_VERSION_RE.search(citation_path.read_text(encoding="utf-8"))
        if m_cit:
            citation_ver = m_cit.group(1).strip()
        else:
            violations.append("[VERSION] CITATION.cff:1: missing 'version:' field")

    if pyproject_ver and allostery_ver and pyproject_ver != allostery_ver:
        violations.append(
            f"[VERSION] src/allostery/__init__.py:1: allostery.__version__ ({allostery_ver!r}) "
            f"!= pyproject.toml version ({pyproject_ver!r})"
        )
    if pyproject_ver and citation_ver and pyproject_ver != citation_ver:
        violations.append(
            f"[VERSION] CITATION.cff:1: CITATION.cff version ({citation_ver!r}) "
            f"!= pyproject.toml version ({pyproject_ver!r})"
        )
    if allostery_ver and citation_ver and not pyproject_ver and allostery_ver != citation_ver:
        violations.append(
            f"[VERSION] CITATION.cff:1: CITATION.cff version ({citation_ver!r}) "
            f"!= allostery.__version__ ({allostery_ver!r})"
        )

    evalpipe_version_path = root / "src" / "evalpipe" / "_version.py"
    expected_result_fields: dict[str, tuple[str, str]] = {}
    if not evalpipe_version_path.is_file():
        violations.append("[VERSION] src/evalpipe/_version.py:1: missing canonical evalpipe version module")
    else:
        try:
            ep_consts = _extract_top_level_string_constants(evalpipe_version_path)
        except SyntaxError as exc:
            violations.append(f"[VERSION] src/evalpipe/_version.py:{exc.lineno or 1}: SyntaxError: {exc.msg}")
            ep_consts = {}
        mapping = (
            ("schema_version", "DISTILLED_SCHEMA_VERSION"),
            ("harness_version", "HARNESS_VERSION"),
            ("protocol_version", "PROTOCOL_VERSION"),
            ("dataset_version", "DATASET_VERSION"),
        )
        for json_key, const_name in mapping:
            val = ep_consts.get(const_name)
            if not val:
                violations.append(f"[VERSION] src/evalpipe/_version.py:1: missing constant {const_name}")
            else:
                expected_result_fields[json_key] = (const_name, val)

    results_dir = root / "experiments" / "results"
    if results_dir.is_dir() and expected_result_fields:
        for json_path in sorted(results_dir.rglob("*.json")):
            rel = json_path.relative_to(root).as_posix()
            try:
                payload = _loads_strict_rfc8259(json_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                # Strict JSON syntax/RFC-8259 failures are reported by check_result_json_provenance_and_schema.
                continue
            if not isinstance(payload, dict):
                continue
            for json_key, (const_name, expected_val) in expected_result_fields.items():
                actual = payload.get(json_key)
                if actual != expected_val:
                    violations.append(
                        f"[VERSION] {rel}:1: '{json_key}'={actual!r} does not match "
                        f"evalpipe._version.{const_name}={expected_val!r}"
                    )

    return violations


def check_result_json_provenance_and_schema(
    root: Path = ROOT,
    *,
    allow_dirty_results: bool = False,
) -> list[str]:
    """(i) Enforce strict RFC-8259, <= 256 KB, schema v4.0.0, locked manifest SHA, naming, and clean SHA on results."""
    violations: list[str] = []
    results_dir = root / "experiments" / "results"
    if not results_dir.is_dir():
        return violations

    expected_schema_version = "4.0.0"
    evalpipe_version_path = root / "src" / "evalpipe" / "_version.py"
    if evalpipe_version_path.is_file():
        try:
            ep_consts = _extract_top_level_string_constants(evalpipe_version_path)
            if ep_consts.get("DISTILLED_SCHEMA_VERSION"):
                expected_schema_version = ep_consts["DISTILLED_SCHEMA_VERSION"]
        except SyntaxError:
            pass

    locked_hashes: dict[str, str] = {}
    hashes_path = root / "data" / "benchmarks" / "manifest_hashes.json"
    if not hashes_path.is_file():
        violations.append(
            "[RESULT] data/benchmarks/manifest_hashes.json:1: missing locked manifest_hashes.json "
            "(cannot verify manifest_sha256 provenance)"
        )
    else:
        try:
            raw_hashes = _loads_strict_rfc8259(hashes_path.read_text(encoding="utf-8"))
            mapping = (
                raw_hashes["files"]
                if isinstance(raw_hashes, dict) and isinstance(raw_hashes.get("files"), dict)
                else raw_hashes
            )
            if isinstance(mapping, dict):
                locked_hashes = {str(k): str(v) for k, v in mapping.items() if isinstance(v, str) and v.strip()}
            if not locked_hashes:
                violations.append(
                    "[RESULT] data/benchmarks/manifest_hashes.json:1: empty or malformed manifest_hashes.json"
                )
        except (OSError, ValueError) as exc:
            violations.append(f"[RESULT] data/benchmarks/manifest_hashes.json:1: failed to parse hashes ({exc})")

    for sub_dir in sorted(p for p in results_dir.rglob("*") if p.is_dir()):
        rel_sub = sub_dir.relative_to(root).as_posix()
        violations.append(
            f"[RESULT] {rel_sub}/:1: nested subdirectory under experiments/results/ is forbidden "
            "(place all schema v4.0.0 ledgers directly in experiments/results/)"
        )

    for json_path in sorted(results_dir.rglob("*.json")):
        rel = json_path.relative_to(root).as_posix()
        fname = json_path.name

        if json_path.parent != results_dir:
            violations.append(
                f"[RESULT] {rel}:1: nested result JSON under experiments/results/ is forbidden "
                "(place all schema v4.0.0 ledgers directly in experiments/results/)"
            )

        if not RESULT_JSON_NAME_RE.match(fname):
            violations.append(
                f"[RESULT] {rel}:1: filename '{fname}' violates v4.0.0 naming grammar "
                "('<paradigm>_<panel>_<artifact>.json' or 'cross_paradigm_tier1_champions.json')"
            )

        size = json_path.stat().st_size
        if size > MAX_EXPERIMENTS_FILE_BYTES:
            violations.append(
                f"[RESULT] {rel}:1: size {size:,} bytes exceeds 250 KiB ({MAX_EXPERIMENTS_FILE_BYTES:,} bytes) cap"
            )

        try:
            payload = _loads_strict_rfc8259(json_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            violations.append(f"[RESULT] {rel}:1: invalid or non-RFC-8259 JSON ({exc})")
            continue

        if not isinstance(payload, dict):
            violations.append(f"[RESULT] {rel}:1: top-level JSON payload must be an object")
            continue

        schema_ver = payload.get("schema_version")
        if schema_ver != expected_schema_version:
            violations.append(
                f"[RESULT] {rel}:1: schema_version={schema_ver!r} != required {expected_schema_version!r}"
            )

        # Infer expected dataset_tier from filename when filename matches the grammar.
        expected_tier: str | None = None
        if fname.endswith("_aux_rigid_specificity.json"):
            expected_tier = "aux_rigid_negatives"
        elif fname.endswith("_aux_kinase_summary.json"):
            expected_tier = "aux_kinase_allostery"
        elif "_tier1_" in fname:
            expected_tier = "tier1_dev"

        actual_tier = payload.get("dataset_tier")
        if expected_tier is not None and actual_tier != expected_tier:
            violations.append(
                f"[RESULT] {rel}:1: dataset_tier={actual_tier!r} does not match filename panel '{expected_tier}'"
            )

        tier_for_hash = actual_tier if isinstance(actual_tier, str) else expected_tier
        if locked_hashes and tier_for_hash in TIER_TO_MANIFEST_REL:
            manifest_rel = TIER_TO_MANIFEST_REL[tier_for_hash]
            expected_sha = locked_hashes.get(manifest_rel)
            actual_sha = payload.get("manifest_sha256")
            if not expected_sha:
                violations.append(f"[RESULT] {rel}:1: missing locked digest for {manifest_rel} in manifest_hashes.json")
            elif actual_sha != expected_sha:
                violations.append(
                    f"[RESULT] {rel}:1: manifest_sha256={actual_sha!r} != locked {manifest_rel} digest {expected_sha!r}"
                )

        if fname.endswith("_aux_rigid_specificity.json") and locked_hashes:
            pos_sha = payload.get("positive_manifest_sha256")
            expected_t1_sha = locked_hashes.get(TIER_TO_MANIFEST_REL["tier1_dev"])
            if not expected_t1_sha:
                violations.append(
                    f"[RESULT] {rel}:1: missing locked tier1_dev digest in manifest_hashes.json "
                    "(cannot verify positive_manifest_sha256)"
                )
            elif pos_sha != expected_t1_sha:
                violations.append(
                    f"[RESULT] {rel}:1: positive_manifest_sha256={pos_sha!r} != locked tier1_dev digest "
                    f"{expected_t1_sha!r}"
                )

        if fname == "cross_paradigm_tier1_champions.json":
            n_targets = payload.get("n_targets")
            if isinstance(n_targets, bool) or not isinstance(n_targets, int) or n_targets < 1:
                violations.append(
                    f"[RESULT] {rel}:1: cross_paradigm_tier1_champions.json requires positive integer "
                    f"'n_targets' (got {n_targets!r})"
                )

        git_sha = payload.get("git_commit_sha")
        if not isinstance(git_sha, str) or not git_sha.strip():
            violations.append(f"[RESULT] {rel}:1: missing or empty 'git_commit_sha'")
        else:
            sha_clean = git_sha.strip()
            if allow_dirty_results:
                if not ALLOW_DIRTY_GIT_SHA_RE.match(sha_clean):
                    violations.append(
                        f"[RESULT] {rel}:1: invalid git_commit_sha={git_sha!r} "
                        "(expected lowercase hex SHA matching '^[0-9a-f]{7,40}(-dirty)?$')"
                    )
            else:
                if ALLOW_DIRTY_GIT_SHA_RE.match(sha_clean) and sha_clean.endswith("-dirty"):
                    violations.append(
                        f"[RESULT] {rel}:1: dirty git_commit_sha={git_sha!r} in committed result JSON "
                        "(re-distill from a clean working tree or pass --allow-dirty-results for local dev)"
                    )
                elif not CLEAN_GIT_SHA_RE.match(sha_clean):
                    violations.append(
                        f"[RESULT] {rel}:1: invalid git_commit_sha={git_sha!r} "
                        "(expected clean lowercase hex SHA matching '^[0-9a-f]{7,40}$')"
                    )

    return violations


def _strip_md_formatting(cell: str) -> str:
    """Strip inline Markdown code/emphasis markers while preserving literal '*' and '_' inside identifiers."""
    s = cell.replace("`", "")
    # Unwrap paired bold-italic (***...***), bold (**...**, __...__), and italic (*...*, _..._)
    # without deleting literal '*' inside identifiers such as H*_ann, H*, or H*SR.
    for _ in range(3):
        prev = s
        s = re.sub(r"(?<!\*)\*\*\*(?!\*)(.+?)\*\*\*(?!\*)", r"\1", s)
        s = re.sub(r"(?<!\*)\*\*(?!\*)(.+?)\*\*(?!\*)", r"\1", s)
        s = re.sub(r"(?<![A-Za-z0-9_])__(?!_)(.+?)__(?!_)(?![A-Za-z0-9_])", r"\1", s)
        s = re.sub(r"(?<![A-Za-z0-9_*])\*(?!\s)(.+?)(?<!\s)\*(?![A-Za-z0-9_=*])", r"\1", s)
        s = re.sub(r"(?<![A-Za-z0-9_])_(?!\s)(.+?)(?<!\s)_(?![A-Za-z0-9_])", r"\1", s)
        if s == prev:
            break
    return s.strip()


def _extract_table_solver_name(cell: str) -> str:
    """Extract canonical solver identifier from a Markdown leaderboard table cell."""
    m = re.search(r"`([A-Za-z0-9_.-]+)`", cell)
    if m:
        return m.group(1).strip()
    return _strip_md_formatting(cell)


def _is_explicit_md_na(cleaned: str) -> bool:
    """Return True if a stripped Markdown cell explicitly represents a missing/null metric."""
    low = cleaned.strip().lower()
    if low in {"", "-", "—", "--", "n/a", "none", "null"}:
        return True
    # Permit clean text annotations like 'N/A (seed)' while rejecting numeric fabrications like 'N/A (0.9999)'.
    return bool(re.fullmatch(r"n/a\s*\([^0-9)]+\)", low))


def _check_ssot_sci_cell(
    violations: list[str],
    *,
    rel: str,
    lineno: int,
    entity: str,
    metric_label: str,
    raw_cell: str,
    json_val: Any,
    occurrence: int = 0,
) -> None:
    """Verify a scientific-notation Markdown cell (e.g. ``0.00e+00`` or ``2.98e-08``) against JSON SSOT."""
    cleaned = _strip_md_formatting(raw_cell)
    if json_val is None:
        if not _is_explicit_md_na(cleaned):
            violations.append(
                f"[SSOT] {rel}:{lineno}: fabricated {metric_label} value {raw_cell!r} for '{entity}' "
                "(JSON value is null; expected 'N/A' or '—')"
            )
        return
    matches = re.findall(r"[+-]?\d+(?:\.\d+)?e[+-]?\d+", cleaned, flags=re.IGNORECASE)
    if len(matches) <= occurrence:
        matches = re.findall(r"[+-]?\d+\.\d+", cleaned)
    if len(matches) <= occurrence:
        violations.append(
            f"[SSOT] {rel}:{lineno}: could not parse {metric_label} value from cell {raw_cell!r} for '{entity}'"
        )
        return
    md_val = float(matches[occurrence])
    expected_val = float(json_val)
    tol = max(1e-12, 0.0055 * abs(expected_val))
    if abs(md_val - expected_val) > tol:
        violations.append(
            f"[SSOT] {rel}:{lineno}: numeric drift for '{entity}' {metric_label}: "
            f"markdown={md_val:.2e} vs json={expected_val:.2e}"
        )


def _check_ssot_runtime_cell(
    violations: list[str],
    *,
    rel: str,
    lineno: int,
    entity: str,
    raw_cell: str,
    json_med: Any,
    json_mean: Any,
    expect_mean: bool,
) -> None:
    """Verify a ``Med RT`` or ``Med / Mean RT`` cell (e.g. ``1.45s / 1.77s``) against JSON SSOT."""
    cleaned = _strip_md_formatting(raw_cell)
    matches = re.findall(r"([+-]?\d+(?:\.\d+)?)s\b", cleaned)
    if json_med is None:
        if not _is_explicit_md_na(cleaned):
            violations.append(
                f"[SSOT] {rel}:{lineno}: fabricated Med RT value {raw_cell!r} for '{entity}' (JSON value is null)"
            )
        return
    if not matches:
        violations.append(f"[SSOT] {rel}:{lineno}: could not parse Med RT value from cell {raw_cell!r} for '{entity}'")
        return
    md_med = float(matches[0])
    if abs(md_med - float(json_med)) > 0.0055:
        violations.append(
            f"[SSOT] {rel}:{lineno}: numeric drift for '{entity}' Med RT: "
            f"markdown={md_med:.2f}s vs json={float(json_med):.2f}s"
        )
    if expect_mean:
        if json_mean is None:
            if len(matches) >= 2:
                violations.append(
                    f"[SSOT] {rel}:{lineno}: fabricated Mean RT value {raw_cell!r} for '{entity}' (JSON value is null)"
                )
        elif len(matches) < 2:
            violations.append(
                f"[SSOT] {rel}:{lineno}: could not parse Mean RT value from cell {raw_cell!r} for '{entity}'"
            )
        else:
            md_mean = float(matches[1])
            if abs(md_mean - float(json_mean)) > 0.0055:
                violations.append(
                    f"[SSOT] {rel}:{lineno}: numeric drift for '{entity}' Mean RT: "
                    f"markdown={md_mean:.2f}s vs json={float(json_mean):.2f}s"
                )
    elif len(matches) >= 2:
        violations.append(
            f"[SSOT] {rel}:{lineno}: unexpected extra runtime token in {raw_cell!r} for '{entity}' "
            "(header omits Mean RT)"
        )


def _check_ssot_bca_ci_cell(
    violations: list[str],
    *,
    rel: str,
    lineno: int,
    entity: str,
    raw_cell: str,
    json_ci: Any,
) -> None:
    """Verify a ``BCa 95% CI`` cell (``[lo, hi]``) against JSON ``bca_ci``."""
    cleaned = _strip_md_formatting(raw_cell)
    if not isinstance(json_ci, list) or len(json_ci) != 2:
        if not _is_explicit_md_na(cleaned):
            violations.append(
                f"[SSOT] {rel}:{lineno}: fabricated BCa 95% CI {raw_cell!r} for '{entity}' (JSON bca_ci is null)"
            )
        return
    _check_ssot_scalar_cell(
        violations,
        rel=rel,
        lineno=lineno,
        entity=entity,
        metric_label="BCa CI low",
        raw_cell=raw_cell,
        json_val=json_ci[0],
        occurrence=0,
    )
    _check_ssot_scalar_cell(
        violations,
        rel=rel,
        lineno=lineno,
        entity=entity,
        metric_label="BCa CI high",
        raw_cell=raw_cell,
        json_val=json_ci[1],
        occurrence=1,
    )


def _check_ssot_bool_cell(
    violations: list[str],
    *,
    rel: str,
    lineno: int,
    entity: str,
    metric_label: str,
    raw_cell: str,
    json_val: Any,
) -> None:
    """Verify a boolean Markdown cell (``True`` / ``False``) against JSON SSOT."""
    cleaned = _strip_md_formatting(raw_cell)
    if json_val is None:
        if not _is_explicit_md_na(cleaned):
            violations.append(
                f"[SSOT] {rel}:{lineno}: fabricated {metric_label} value {raw_cell!r} for '{entity}' (JSON is null)"
            )
        return
    low = cleaned.strip().lower()
    if low not in {"true", "false"}:
        violations.append(
            f"[SSOT] {rel}:{lineno}: could not parse {metric_label} boolean from cell {raw_cell!r} for '{entity}'"
        )
        return
    md_bool = low == "true"
    if md_bool != bool(json_val):
        violations.append(
            f"[SSOT] {rel}:{lineno}: boolean drift for '{entity}' {metric_label}: "
            f"markdown={md_bool} vs json={bool(json_val)}"
        )


def _check_ssot_verdict_cell(
    violations: list[str],
    *,
    rel: str,
    lineno: int,
    entity: str,
    metric_label: str,
    raw_cell: str,
    json_verdict: Any,
) -> None:
    """Verify a comparison Verdict cell against JSON SSOT."""
    cleaned = _strip_md_formatting(raw_cell)
    if json_verdict is None:
        if not _is_explicit_md_na(cleaned):
            violations.append(
                f"[SSOT] {rel}:{lineno}: fabricated {metric_label} {raw_cell!r} for '{entity}' (JSON verdict is null)"
            )
        return
    md_verdict = _extract_table_solver_name(raw_cell)
    if md_verdict != str(json_verdict):
        violations.append(
            f"[SSOT] {rel}:{lineno}: verdict drift for '{entity}' {metric_label}: "
            f"markdown={md_verdict!r} vs json={json_verdict!r}"
        )


def _check_ssot_inf_pair_cell(
    violations: list[str],
    *,
    rel: str,
    lineno: int,
    entity: str,
    metric_label: str,
    raw_cell: str,
    exp_holm_inf: bool,
    exp_global_inf: bool,
) -> None:
    """Verify a ``True/False`` infeasibility pair cell against JSON SSOT."""
    cleaned = _strip_md_formatting(raw_cell)
    m = re.fullmatch(r"(true|false)\s*/\s*(true|false)", cleaned, flags=re.IGNORECASE)
    if m is None:
        violations.append(
            f"[SSOT] {rel}:{lineno}: could not parse {metric_label} from cell {raw_cell!r} for '{entity}' "
            "(expected 'True/False')"
        )
        return
    md_h = m.group(1).lower() == "true"
    md_g = m.group(2).lower() == "true"
    if (md_h, md_g) != (exp_holm_inf, exp_global_inf):
        violations.append(
            f"[SSOT] {rel}:{lineno}: infeasibility flag drift for '{entity}' {metric_label}: "
            f"markdown={md_h}/{md_g} vs json={exp_holm_inf}/{exp_global_inf}"
        )


def _check_ssot_secondary_cmp_cell(
    violations: list[str],
    *,
    rel: str,
    lineno: int,
    entity: str,
    base_label: str,
    raw_cell: str,
    comp: dict[str, Any] | None,
) -> None:
    """Verify compact secondary comparison cell ``<delta> (<p_holm>, <VERDICT>)``."""
    cleaned = _strip_md_formatting(raw_cell)
    if comp is None:
        if not _is_explicit_md_na(cleaned):
            violations.append(
                f"[SSOT] {rel}:{lineno}: fabricated secondary comparison {raw_cell!r} for '{entity}' "
                f"vs '{base_label}' (expected '—' or 'N/A')"
            )
        return
    m = re.fullmatch(r"([+-]?\d+\.\d+)\s*\(\s*([+-]?\d+\.\d+)\s*,\s*([A-Za-z0-9_]+)\s*\)", cleaned)
    if m is None:
        violations.append(
            f"[SSOT] {rel}:{lineno}: could not parse secondary comparison cell {raw_cell!r} for '{entity}' "
            f"vs '{base_label}' (expected '<delta> (<p_Holm>, <VERDICT>)')"
        )
        return
    md_dpr, md_ph, md_verdict = float(m.group(1)), float(m.group(2)), m.group(3)
    pr_gate = comp.get("pr_auc_gate") or {}
    j_dpr = comp.get("delta_pr_auc")
    j_ph = pr_gate.get("p_holm")
    j_verdict = comp.get("verdict")
    if j_dpr is not None and abs(md_dpr - float(j_dpr)) > 0.000055:
        violations.append(
            f"[SSOT] {rel}:{lineno}: numeric drift for '{entity}' vs '{base_label}' delta_pr_auc: "
            f"markdown={md_dpr:+.4f} vs json={float(j_dpr):+.4f} (raw={float(j_dpr):.6f})"
        )
    if j_ph is not None and abs(md_ph - float(j_ph)) > 0.000055:
        violations.append(
            f"[SSOT] {rel}:{lineno}: numeric drift for '{entity}' vs '{base_label}' p_Holm: "
            f"markdown={md_ph:.4f} vs json={float(j_ph):.4f} (raw={float(j_ph):.6f})"
        )
    if j_verdict is not None and md_verdict != str(j_verdict):
        violations.append(
            f"[SSOT] {rel}:{lineno}: verdict drift for '{entity}' vs '{base_label}': "
            f"markdown={md_verdict!r} vs json={j_verdict!r}"
        )


def _check_ssot_scalar_cell(
    violations: list[str],
    *,
    rel: str,
    lineno: int,
    entity: str,
    metric_label: str,
    raw_cell: str,
    json_val: Any,
    scale: float = 1.0,
    tol: float = 0.000055,
    is_pct: bool = False,
    occurrence: int = 0,
) -> None:
    """Verify one Markdown numeric cell against its JSON SSOT value (rejecting fabricated null values)."""
    cleaned = _strip_md_formatting(raw_cell)
    if json_val is None:
        if not _is_explicit_md_na(cleaned):
            violations.append(
                f"[SSOT] {rel}:{lineno}: fabricated {metric_label} value {raw_cell!r} for '{entity}' "
                "(JSON value is null; expected 'N/A' or '—')"
            )
        return
    matches = re.findall(r"([+-]?\d+(?:\.\d+)?)%", cleaned) if is_pct else re.findall(r"[+-]?\d+\.\d+", cleaned)
    if len(matches) <= occurrence:
        violations.append(
            f"[SSOT] {rel}:{lineno}: could not parse {metric_label} value from cell {raw_cell!r} for '{entity}'"
        )
        return
    md_val = float(matches[occurrence])
    expected_val = float(json_val) * scale
    if abs(md_val - expected_val) > tol:
        unit = "%" if is_pct else ""
        fmt = ".1f" if is_pct else ".4f"
        violations.append(
            f"[SSOT] {rel}:{lineno}: numeric drift for '{entity}' {metric_label}: "
            f"markdown={md_val:{fmt}}{unit} vs json={expected_val:{fmt}}{unit} "
            f"(raw={float(json_val):.6f})"
        )


def _check_ssot_far_cell(
    violations: list[str],
    *,
    rel: str,
    lineno: int,
    sname: str,
    metric_label: str,
    raw_cell: str,
    json_far: Any,
    json_count: Any,
    json_neg_total: Any,
) -> None:
    """Verify a specificity FAR cell (e.g., ``45.5% (5/11)`` or ``N/A (seed)``) against JSON SSOT."""
    _check_ssot_scalar_cell(
        violations,
        rel=rel,
        lineno=lineno,
        entity=sname,
        metric_label=metric_label,
        raw_cell=raw_cell,
        json_val=json_far,
        scale=100.0,
        tol=0.055,
        is_pct=True,
    )
    if json_far is None or json_count is None:
        return
    cleaned = _strip_md_formatting(raw_cell)
    frac_m = re.search(r"\((\d+)\s*/\s*(\d+)\)", cleaned)
    if frac_m is None:
        exp_tot = str(int(json_neg_total)) if json_neg_total is not None else "N"
        violations.append(
            f"[SSOT] {rel}:{lineno}: missing {metric_label} '(k/N)' count in cell {raw_cell!r} for '{sname}' "
            f"(expected ({int(json_count)}/{exp_tot}))"
        )
        return
    md_cnt, md_tot = int(frac_m.group(1)), int(frac_m.group(2))
    if md_cnt != int(json_count):
        violations.append(
            f"[SSOT] {rel}:{lineno}: numeric drift for '{sname}' {metric_label} count: "
            f"markdown={md_cnt} vs json={int(json_count)}"
        )
    if json_neg_total is not None and md_tot != int(json_neg_total):
        violations.append(
            f"[SSOT] {rel}:{lineno}: numeric drift for '{sname}' {metric_label} denominator: "
            f"markdown={md_tot} vs json={int(json_neg_total)}"
        )


def _check_ssot_ablation_cell(
    violations: list[str],
    *,
    rel: str,
    lineno: int,
    sname: str,
    prefix: str,
    raw_cell: str,
    abl_row: dict[str, Any],
) -> None:
    """Verify an ``R1->R2`` or ``R1->R3`` cell (``ok/total: PR (delta)``) against ``*_tier1_ablations.json``."""
    label = f"R1->{prefix.upper()}"
    cleaned = _strip_md_formatting(raw_cell)
    json_pr = abl_row.get(f"{prefix}_mean_pr_auc")
    json_delta = abl_row.get("delta_pr_auc")
    json_ok = abl_row.get(f"{prefix}_n_ok")
    json_tot = abl_row.get("n_targets_total")
    if json_pr is None and json_delta is None:
        if not _is_explicit_md_na(cleaned):
            violations.append(
                f"[SSOT] {rel}:{lineno}: fabricated {label} value {raw_cell!r} for '{sname}' "
                "(JSON value is null; expected 'N/A' or '—')"
            )
        return
    m = ABLATION_CELL_RE.search(cleaned)
    if m is None:
        violations.append(
            f"[SSOT] {rel}:{lineno}: could not parse {label} cell {raw_cell!r} for '{sname}' "
            "(expected '<ok>/<total>: <PR-AUC> (<delta>)')"
        )
        return
    md_ok, md_tot, md_pr, md_delta = int(m.group(1)), int(m.group(2)), float(m.group(3)), float(m.group(4))
    if json_ok is not None and md_ok != int(json_ok):
        violations.append(
            f"[SSOT] {rel}:{lineno}: numeric drift for '{sname}' {label} n_ok: markdown={md_ok} vs json={int(json_ok)}"
        )
    if json_tot is not None and md_tot != int(json_tot):
        violations.append(
            f"[SSOT] {rel}:{lineno}: numeric drift for '{sname}' {label} n_total: "
            f"markdown={md_tot} vs json={int(json_tot)}"
        )
    if json_pr is None:
        violations.append(
            f"[SSOT] {rel}:{lineno}: fabricated {label} PR-AUC {md_pr:.4f} for '{sname}' (JSON value is null)"
        )
    elif abs(md_pr - float(json_pr)) > 0.000055:
        violations.append(
            f"[SSOT] {rel}:{lineno}: numeric drift for '{sname}' {label} PR-AUC: "
            f"markdown={md_pr:.4f} vs json={float(json_pr):.4f} (raw={float(json_pr):.6f})"
        )
    if json_delta is None:
        violations.append(
            f"[SSOT] {rel}:{lineno}: fabricated {label} delta_pr_auc {md_delta:+.4f} for '{sname}' (JSON value is null)"
        )
    elif abs(md_delta - float(json_delta)) > 0.000055:
        violations.append(
            f"[SSOT] {rel}:{lineno}: numeric drift for '{sname}' {label} delta_pr_auc: "
            f"markdown={md_delta:+.4f} vs json={float(json_delta):+.4f} (raw={float(json_delta):.6f})"
        )


def _check_ssot_pseudo_seed_cell(
    violations: list[str],
    *,
    rel: str,
    lineno: int,
    sname: str,
    raw_cell: str,
    psd: Any,
) -> None:
    """Verify the seeded pseudo-seed diagnostic cell against ``pseudo_seed_diagnostic`` in specificity JSON."""
    cleaned = _strip_md_formatting(raw_cell)
    if not isinstance(psd, dict):
        if not _is_explicit_md_na(cleaned):
            violations.append(
                f"[SSOT] {rel}:{lineno}: fabricated pseudo-seed diagnostic {raw_cell!r} for '{sname}' "
                "(JSON pseudo_seed_diagnostic is null; expected '—' or 'N/A')"
            )
        return
    field_specs = (
        ("Z", "z_spatial_sep_auroc", 1.0, 0.000055, False),
        ("SR", "size_residualized_sep_auroc", 1.0, 0.000055, False),
        ("H*", "h_star_annular_sep_auroc", 1.0, 0.000055, False),
        ("H*SR", "h_star_annular_size_residualized_sep_auroc", 1.0, 0.000055, False),
        ("FAR", "adaptive_far", 100.0, 0.055, True),
    )
    matched_any = False
    has_expected = False
    for token, jkey, scale, tol, is_pct in field_specs:
        pat = (
            rf"(?<![A-Za-z0-9_*]){re.escape(token)}\s*=\s*([+-]?\d+(?:\.\d+)?)%"
            if is_pct
            else rf"(?<![A-Za-z0-9_*]){re.escape(token)}\s*=\s*([+-]?\d+\.\d+)"
        )
        m = re.search(pat, cleaned)
        jval = psd.get(jkey)
        if jval is not None:
            has_expected = True
        if m is None:
            if jval is not None:
                violations.append(
                    f"[SSOT] {rel}:{lineno}: missing required pseudo-seed field '{token}' in cell "
                    f"{raw_cell!r} for '{sname}' (JSON pseudo_seed_diagnostic.{jkey}={float(jval):.6f})"
                )
            continue
        matched_any = True
        if jval is None:
            violations.append(
                f"[SSOT] {rel}:{lineno}: fabricated pseudo-seed {token}={m.group(1)} for '{sname}' "
                f"(JSON pseudo_seed_diagnostic.{jkey} is null)"
            )
            continue
        md_val = float(m.group(1))
        exp_val = float(jval) * scale
        if abs(md_val - exp_val) > tol:
            unit = "%" if is_pct else ""
            fmt = ".1f" if is_pct else ".4f"
            violations.append(
                f"[SSOT] {rel}:{lineno}: numeric drift for '{sname}' pseudo-seed {token}: "
                f"markdown={md_val:{fmt}}{unit} vs json={exp_val:{fmt}}{unit} (raw={float(jval):.6f})"
            )
    if not matched_any and not has_expected and not _is_explicit_md_na(cleaned):
        violations.append(
            f"[SSOT] {rel}:{lineno}: fabricated pseudo-seed diagnostic {raw_cell!r} for '{sname}' "
            "(all JSON pseudo_seed_diagnostic metrics are null; expected '—' or 'N/A')"
        )


def check_md_json_numeric_ssot(root: Path = ROOT) -> list[str]:
    """(j) Verify 0 numerical drift and row completeness across all living reports vs schema v4.0.0 result JSONs.

    Covers:
    - Primary ``tier1_dev`` & quarantined ablation leaderboards (incl. ``L2/L3 Clean``, ``Strict-L0``,
      ``Inv. Drift``, ``Med / Mean RT``, and detrending paired stats) vs ``*_tier1_summary.json``
    - Section-3 full & zero-leakage paired comparison tables vs ``*_tier1_comparisons.json`` and
      ``*_tier1_leakage_comparisons.json``
    - Auxiliary kinome leaderboards vs ``*_aux_kinase_summary.json``
    - ``R1->R2`` & ``R1->R3`` degradation ablation tables vs ``*_tier1_ablations.json``
    - ``aux_rigid_negatives`` specificity & pseudo-seed tables vs ``*_aux_rigid_specificity.json``
    - Cross-paradigm champions head-to-head table in ``experiments/README.md`` vs ``cross_paradigm_tier1_champions.json``
    """
    violations: list[str] = []
    results_dir = root / "experiments" / "results"
    if not results_dir.is_dir():
        return violations

    paradigms = ("classical", "traditional_ml", "deep_learning", "hybrid", "quantum")
    active_by_paradigm: dict[str, dict[str, dict[str, Any]]] = {}
    ablation_by_paradigm: dict[str, dict[str, dict[str, Any]]] = {}
    all_solvers: dict[str, dict[str, Any]] = {}
    kinase_by_paradigm: dict[str, dict[str, dict[str, Any]]] = {}
    ablations_r2_by_paradigm: dict[str, dict[str, dict[str, Any]]] = {}
    ablations_r3_by_paradigm: dict[str, dict[str, dict[str, Any]]] = {}
    specificity_by_paradigm: dict[str, dict[str, dict[str, Any]]] = {}
    comparisons_by_paradigm: dict[str, dict[str, dict[str, Any]]] = {}
    detrending_by_paradigm: dict[str, dict[str, dict[str, Any]]] = {}
    leakage_l2_by_paradigm: dict[str, dict[str, dict[str, Any]]] = {}
    leakage_l0_by_paradigm: dict[str, dict[str, dict[str, Any]]] = {}
    leakage_n_targets_by_paradigm: dict[str, int] = {}

    for paradigm in paradigms:
        summary_path = results_dir / f"{paradigm}_tier1_summary.json"
        if summary_path.is_file():
            try:
                payload = _loads_strict_rfc8259(summary_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                payload = None
            if isinstance(payload, dict):
                act_sec = payload.get("solvers")
                if isinstance(act_sec, dict) and act_sec:
                    act_map = {str(k): v for k, v in act_sec.items() if isinstance(v, dict)}
                    if act_map:
                        active_by_paradigm[paradigm] = act_map
                        all_solvers.update(act_map)
                abl_sec = payload.get("ablation_solvers")
                if isinstance(abl_sec, dict) and abl_sec:
                    abl_map = {str(k): v for k, v in abl_sec.items() if isinstance(v, dict)}
                    if abl_map:
                        ablation_by_paradigm[paradigm] = abl_map
                        all_solvers.update(abl_map)

        kinase_path = results_dir / f"{paradigm}_aux_kinase_summary.json"
        if kinase_path.is_file():
            try:
                kpayload = _loads_strict_rfc8259(kinase_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                kpayload = None
            if isinstance(kpayload, dict) and isinstance(kpayload.get("solvers"), dict):
                kmap = {str(k): v for k, v in kpayload["solvers"].items() if isinstance(v, dict)}
                if kmap:
                    kinase_by_paradigm[paradigm] = kmap

        abl_path = results_dir / f"{paradigm}_tier1_ablations.json"
        if abl_path.is_file():
            try:
                apayload = _loads_strict_rfc8259(abl_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                apayload = None
            if isinstance(apayload, dict):
                r2_list = apayload.get("r1_to_r2_ablation")
                if isinstance(r2_list, list):
                    r2_map = {
                        str(r["solver_name"]): r
                        for r in r2_list
                        if isinstance(r, dict) and isinstance(r.get("solver_name"), str)
                    }
                    if r2_map:
                        ablations_r2_by_paradigm[paradigm] = r2_map
                r3_list = apayload.get("r1_to_r3_ablation")
                if isinstance(r3_list, list):
                    r3_map = {
                        str(r["solver_name"]): r
                        for r in r3_list
                        if isinstance(r, dict) and isinstance(r.get("solver_name"), str)
                    }
                    if r3_map:
                        ablations_r3_by_paradigm[paradigm] = r3_map

        sp_path = results_dir / f"{paradigm}_aux_rigid_specificity.json"
        if sp_path.is_file():
            try:
                sppayload = _loads_strict_rfc8259(sp_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                sppayload = None
            if isinstance(sppayload, dict) and isinstance(sppayload.get("solvers"), list):
                sp_map = {
                    str(r["solver_name"]): r
                    for r in sppayload["solvers"]
                    if isinstance(r, dict) and isinstance(r.get("solver_name"), str)
                }
                if sp_map:
                    specificity_by_paradigm[paradigm] = sp_map

        cmp_path = results_dir / f"{paradigm}_tier1_comparisons.json"
        if cmp_path.is_file():
            try:
                cmppayload = _loads_strict_rfc8259(cmp_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                cmppayload = None
            if isinstance(cmppayload, dict):
                fams = cmppayload.get("families")
                if isinstance(fams, dict):
                    by_base: dict[str, dict[str, Any]] = {}
                    for fam_key, fam_obj in fams.items():
                        if not isinstance(fam_obj, dict):
                            continue
                        base_name = fam_obj.get("baseline_solver")
                        cmp_list = fam_obj.get("comparisons")
                        if not isinstance(base_name, str) or not isinstance(cmp_list, list):
                            continue
                        c_map = {
                            str(c["candidate_name"]): c
                            for c in cmp_list
                            if isinstance(c, dict) and isinstance(c.get("candidate_name"), str)
                        }
                        if c_map:
                            by_base[base_name] = {
                                "family_key": str(fam_key),
                                "rank1_stability": fam_obj.get("rank1_stability")
                                if isinstance(fam_obj.get("rank1_stability"), dict)
                                else {},
                                "comparisons": c_map,
                            }
                    if by_base:
                        comparisons_by_paradigm[paradigm] = by_base
                det_list = cmppayload.get("detrending_ablation_pairs")
                if isinstance(det_list, list):
                    det_map = {
                        str(d["candidate_name"]): d
                        for d in det_list
                        if isinstance(d, dict) and isinstance(d.get("candidate_name"), str)
                    }
                    if det_map:
                        detrending_by_paradigm[paradigm] = det_map

        lk_path = results_dir / f"{paradigm}_tier1_leakage_comparisons.json"
        if lk_path.is_file():
            try:
                lkpayload = _loads_strict_rfc8259(lk_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                lkpayload = None
            if isinstance(lkpayload, dict):
                leakage_n_targets_by_paradigm[paradigm] = int(lkpayload.get("n_targets", 27))
                l2_list = lkpayload.get("zero_leakage_l2_l3")
                if isinstance(l2_list, list):
                    l2_map = {
                        str(r["solver_name"]): r
                        for r in l2_list
                        if isinstance(r, dict) and isinstance(r.get("solver_name"), str)
                    }
                    if l2_map:
                        leakage_l2_by_paradigm[paradigm] = l2_map
                l0_list = lkpayload.get("zero_leakage_strict_l0")
                if isinstance(l0_list, list):
                    l0_map = {
                        str(r["solver_name"]): r
                        for r in l0_list
                        if isinstance(r, dict) and isinstance(r.get("solver_name"), str)
                    }
                    if l0_map:
                        leakage_l0_by_paradigm[paradigm] = l0_map

    champions_pairs: dict[str, dict[str, Any]] = {}
    champs_path = results_dir / "cross_paradigm_tier1_champions.json"
    if champs_path.is_file():
        try:
            cpayload = _loads_strict_rfc8259(champs_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cpayload = None
        if isinstance(cpayload, dict) and isinstance(cpayload.get("pairs"), list):
            champions_pairs = {
                str(p["pair_id"]): p
                for p in cpayload["pairs"]
                if isinstance(p, dict) and isinstance(p.get("pair_id"), str)
            }

    if not any(
        (
            all_solvers,
            kinase_by_paradigm,
            ablations_r2_by_paradigm,
            ablations_r3_by_paradigm,
            specificity_by_paradigm,
            comparisons_by_paradigm,
            detrending_by_paradigm,
            leakage_l2_by_paradigm,
            leakage_l0_by_paradigm,
            champions_pairs,
        )
    ):
        return violations

    for rel, paradigm_key in PARADIGM_REPORT_TO_KEY.items():
        md_path = root / rel
        active_lookup = all_solvers if paradigm_key is None else active_by_paradigm.get(paradigm_key, {})
        ablation_lookup = {} if paradigm_key is None else ablation_by_paradigm.get(paradigm_key, {})
        kinase_lookup = {} if paradigm_key is None else kinase_by_paradigm.get(paradigm_key, {})
        r2_lookup = {} if paradigm_key is None else ablations_r2_by_paradigm.get(paradigm_key, {})
        r3_lookup = {} if paradigm_key is None else ablations_r3_by_paradigm.get(paradigm_key, {})
        sp_lookup = {} if paradigm_key is None else specificity_by_paradigm.get(paradigm_key, {})
        comp_families = {} if paradigm_key is None else comparisons_by_paradigm.get(paradigm_key, {})
        detrending_lookup = {} if paradigm_key is None else detrending_by_paradigm.get(paradigm_key, {})
        leakage_l2_lookup = {} if paradigm_key is None else leakage_l2_by_paradigm.get(paradigm_key, {})
        leakage_l0_lookup = {} if paradigm_key is None else leakage_l0_by_paradigm.get(paradigm_key, {})
        leakage_n_tot = 27 if paradigm_key is None else leakage_n_targets_by_paradigm.get(paradigm_key, 27)

        has_expected_data = (
            bool(champions_pairs)
            if paradigm_key is None
            else any(
                (
                    active_lookup,
                    ablation_lookup,
                    kinase_lookup,
                    r2_lookup,
                    r3_lookup,
                    sp_lookup,
                    comp_families,
                    detrending_lookup,
                    leakage_l2_lookup,
                    leakage_l0_lookup,
                )
            )
        )
        if not md_path.is_file():
            if has_expected_data or (paradigm_key is None and all_solvers):
                violations.append(f"[SSOT] {rel}:1: missing report file required to verify result JSON numeric SSOT")
            continue

        matched_tier1_tables = 0
        matched_ablation_leaderboards = 0
        matched_kinase_tables = 0
        matched_r2_tables = 0
        matched_r3_tables = 0
        matched_sp_tables = 0
        matched_champions_tables = 0
        matched_full_cmp_tables = 0
        matched_leakage_cmp_tables = 0

        seen_tier1_active: set[str] = set()
        seen_tier1_ablation: set[str] = set()
        seen_kinase: set[str] = set()
        seen_r2: set[str] = set()
        seen_r3: set[str] = set()
        seen_sp: set[str] = set()
        seen_champion_pairs: set[str] = set()
        seen_full_cmp_pairs: set[tuple[str, str]] = set()
        seen_leakage_cmp: set[str] = set()

        lines = md_path.read_text(encoding="utf-8", errors="replace").splitlines()
        current_heading = ""
        fence_char: str | None = None
        fence_len = 0
        i = 0
        while i < len(lines):
            raw_line = lines[i]
            fence_char, fence_len, is_fenced = _update_md_fence_state(raw_line, fence_char, fence_len)
            if is_fenced:
                i += 1
                continue
            stripped = raw_line.strip()
            if stripped.startswith("#"):
                current_heading = stripped.lower()
                i += 1
                continue
            if stripped.startswith("|") and i + 1 < len(lines) and MD_TABLE_SEP_RE.match(lines[i + 1].strip()):
                header_lineno = i + 1
                raw_headers = [c.strip() for c in stripped.strip("|").split("|")]
                headers = [_strip_md_formatting(c).lower() for c in raw_headers]
                i += 2

                # 1. Cross-paradigm champions head-to-head table in experiments/README.md
                pair_idx = next((idx for idx, h in enumerate(headers) if h.startswith("pair")), None)
                cand_base_idx = next(
                    (idx for idx, h in enumerate(headers) if "candidate" in h and "baseline" in h),
                    None,
                )
                dpr_idx = next(
                    (idx for idx, h in enumerate(headers) if "δpr-auc" in h or "delta_pr_auc" in h),
                    None,
                )
                verdict_idx = next((idx for idx, h in enumerate(headers) if h == "verdict"), None)
                if (
                    paradigm_key is None
                    and champions_pairs
                    and None not in (pair_idx, cand_base_idx, dpr_idx, verdict_idx)
                ):
                    assert pair_idx is not None
                    assert cand_base_idx is not None
                    assert dpr_idx is not None
                    assert verdict_idx is not None
                    matched_champions_tables += 1
                    p1_idx = next((idx for idx, h in enumerate(headers) if h == "p_1sided"), None)
                    ph_idx = next(
                        (idx for idx, h in enumerate(headers) if h.startswith("p_holm") and "global" not in h),
                        None,
                    )
                    phg_idx = next((idx for idx, h in enumerate(headers) if "p_holm_global" in h), None)
                    rrb_idx = next((idx for idx, h in enumerate(headers) if h == "r_rb"), None)
                    dau_idx = next((idx for idx, h in enumerate(headers) if "δauroc" in h), None)
                    ipw_idx = next((idx for idx, h in enumerate(headers) if "ipw" in h), None)
                    bay_idx = next((idx for idx, h in enumerate(headers) if "bay" in h and "p(c>b)" in h), None)
                    used_cols = [
                        c
                        for c in (
                            pair_idx,
                            cand_base_idx,
                            dpr_idx,
                            p1_idx,
                            ph_idx,
                            phg_idx,
                            rrb_idx,
                            dau_idx,
                            ipw_idx,
                            bay_idx,
                            verdict_idx,
                        )
                        if c is not None
                    ]
                    known_champ_cols = set(used_cols)
                    for idx_h, raw_h in enumerate(raw_headers):
                        if idx_h not in known_champ_cols:
                            violations.append(
                                f"[SSOT] {rel}:{header_lineno}: unrecognized column header {raw_h!r} "
                                "in champions table (possible renamed metric header)"
                            )
                    min_cols = max(used_cols) + 1
                    table_seen_pairs: set[str] = set()
                    while i < len(lines) and lines[i].strip().startswith("|"):
                        lineno = i + 1
                        cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                        if len(cells) < min_cols:
                            violations.append(
                                f"[SSOT] {rel}:{lineno}: truncated champions table row "
                                f"({len(cells)} column(s), expected >= {min_cols})"
                            )
                            i += 1
                            continue
                        pid = _extract_table_solver_name(cells[pair_idx])
                        if pid in table_seen_pairs:
                            violations.append(
                                f"[SSOT] {rel}:{lineno}: duplicate champion pair row '{pid}' in champions table"
                            )
                            i += 1
                            continue
                        table_seen_pairs.add(pid)
                        if pid not in champions_pairs:
                            violations.append(
                                f"[SSOT] {rel}:{lineno}: champion pair '{pid}' not found in "
                                "cross_paradigm_tier1_champions.json"
                            )
                        else:
                            seen_champion_pairs.add(pid)
                            prow = champions_pairs[pid]
                            comp = prow.get("comparison") or {}
                            pr_gate = comp.get("pr_auc_gate") or {}
                            bay = comp.get("bayesian_signed_rank")
                            cleaned_cb = _strip_md_formatting(cells[cand_base_idx])
                            cb_match = re.fullmatch(
                                r"([A-Za-z0-9_.-]+)\s+vs\.?\s+([A-Za-z0-9_.-]+)",
                                cleaned_cb,
                                flags=re.IGNORECASE,
                            )
                            if cb_match is None:
                                violations.append(
                                    f"[SSOT] {rel}:{lineno}: could not parse Candidate vs. Baseline cell "
                                    f"{cells[cand_base_idx]!r} for champion pair '{pid}' "
                                    "(expected '<candidate> vs <baseline>')"
                                )
                            else:
                                md_cand, md_base = cb_match.group(1), cb_match.group(2)
                                if md_cand != prow.get("candidate_solver") or md_base != prow.get("baseline_solver"):
                                    violations.append(
                                        f"[SSOT] {rel}:{lineno}: champion pair '{pid}' solver mismatch: "
                                        f"markdown={md_cand!r} vs {md_base!r}, "
                                        f"json={prow.get('candidate_solver')!r} vs {prow.get('baseline_solver')!r}"
                                    )
                            _check_ssot_scalar_cell(
                                violations,
                                rel=rel,
                                lineno=lineno,
                                entity=pid,
                                metric_label="delta_pr_auc",
                                raw_cell=cells[dpr_idx],
                                json_val=comp.get("delta_pr_auc"),
                            )
                            if p1_idx is not None:
                                _check_ssot_scalar_cell(
                                    violations,
                                    rel=rel,
                                    lineno=lineno,
                                    entity=pid,
                                    metric_label="p_1sided",
                                    raw_cell=cells[p1_idx],
                                    json_val=pr_gate.get("p_one_sided_greater"),
                                )
                            if ph_idx is not None:
                                _check_ssot_scalar_cell(
                                    violations,
                                    rel=rel,
                                    lineno=lineno,
                                    entity=pid,
                                    metric_label="p_Holm",
                                    raw_cell=cells[ph_idx],
                                    json_val=pr_gate.get("p_holm"),
                                )
                            if phg_idx is not None:
                                _check_ssot_scalar_cell(
                                    violations,
                                    rel=rel,
                                    lineno=lineno,
                                    entity=pid,
                                    metric_label="p_Holm_global",
                                    raw_cell=cells[phg_idx],
                                    json_val=pr_gate.get("p_holm_global"),
                                )
                            if rrb_idx is not None:
                                _check_ssot_scalar_cell(
                                    violations,
                                    rel=rel,
                                    lineno=lineno,
                                    entity=pid,
                                    metric_label="r_rb",
                                    raw_cell=cells[rrb_idx],
                                    json_val=pr_gate.get("r_rb"),
                                )
                            if dau_idx is not None:
                                _check_ssot_scalar_cell(
                                    violations,
                                    rel=rel,
                                    lineno=lineno,
                                    entity=pid,
                                    metric_label="delta_auroc",
                                    raw_cell=cells[dau_idx],
                                    json_val=comp.get("delta_auroc"),
                                )
                            if ipw_idx is not None:
                                _check_ssot_scalar_cell(
                                    violations,
                                    rel=rel,
                                    lineno=lineno,
                                    entity=pid,
                                    metric_label="ipw_mean_diff",
                                    raw_cell=cells[ipw_idx],
                                    json_val=pr_gate.get("ipw_mean_diff"),
                                )
                            if bay_idx is not None:
                                bay_dict = bay if isinstance(bay, dict) else {}
                                p_cg = bay_dict.get("p_candidate_greater")
                                _check_ssot_scalar_cell(
                                    violations,
                                    rel=rel,
                                    lineno=lineno,
                                    entity=pid,
                                    metric_label="Bay P(C>B)",
                                    raw_cell=cells[bay_idx],
                                    json_val=p_cg,
                                    occurrence=0,
                                )
                                if "p(rope)" in headers[bay_idx]:
                                    p_rp = bay_dict.get("p_rope")
                                    if p_rp is not None or p_cg is None:
                                        _check_ssot_scalar_cell(
                                            violations,
                                            rel=rel,
                                            lineno=lineno,
                                            entity=pid,
                                            metric_label="Bay P(ROPE)",
                                            raw_cell=cells[bay_idx],
                                            json_val=p_rp,
                                            occurrence=1,
                                        )
                                    elif len(re.findall(r"[+-]?\d+\.\d+", _strip_md_formatting(cells[bay_idx]))) >= 2:
                                        violations.append(
                                            f"[SSOT] {rel}:{lineno}: fabricated Bay P(ROPE) value {cells[bay_idx]!r} "
                                            f"for champion pair '{pid}' (JSON p_rope is null)"
                                        )
                                elif len(re.findall(r"[+-]?\d+\.\d+", _strip_md_formatting(cells[bay_idx]))) >= 2:
                                    violations.append(
                                        f"[SSOT] {rel}:{lineno}: unexpected extra Bayesian token in "
                                        f"{cells[bay_idx]!r} for champion pair '{pid}' (header omits P(ROPE))"
                                    )
                            _check_ssot_verdict_cell(
                                violations,
                                rel=rel,
                                lineno=lineno,
                                entity=pid,
                                metric_label="champion pair verdict",
                                raw_cell=cells[verdict_idx],
                                json_verdict=comp.get("verdict"),
                            )
                        i += 1
                    continue

                # 2. Primary tier1_dev leaderboard / ablation leaderboard / aux_kinase leaderboard
                solver_idx = next(
                    (
                        idx
                        for idx, h in enumerate(headers)
                        if h in ("solver", "ablation solver", "champion / key solver")
                    ),
                    None,
                )
                pr_idx = next(
                    (idx for idx, h in enumerate(headers) if h in ("pr-auc", "full pr-auc", "detrended pr-auc")),
                    None,
                )
                au_idx = next(
                    (idx for idx, h in enumerate(headers) if h in ("auroc", "full auroc", "detrended auroc")),
                    None,
                )
                ji_idx = next(
                    (idx for idx, h in enumerate(headers) if "max-ji@5" in h and "nat-pkt" not in h),
                    None,
                )
                t5_idx = next(
                    (idx for idx, h in enumerate(headers) if h.startswith("top-5")),
                    None,
                )
                if None not in (solver_idx, pr_idx, au_idx, ji_idx, t5_idx):
                    assert solver_idx is not None
                    assert pr_idx is not None
                    assert au_idx is not None
                    assert ji_idx is not None
                    assert t5_idx is not None
                    is_aux_kinase = any("ok/18" in h for h in headers) or (
                        not any("ok/27" in h for h in headers)
                        and bool(AUX_KINASE_HEADING_RE.search(current_heading))
                        and not bool(TIER1_HEADING_RE.search(current_heading))
                    )
                    is_ablation_table = (
                        headers[solver_idx] == "ablation solver" or headers[pr_idx] == "detrended pr-auc"
                    )
                    ok_idx = next((idx for idx, h in enumerate(headers) if re.fullmatch(r"ok/\d+", h)), None)
                    nat_idx = next((idx for idx, h in enumerate(headers) if "nat-pkt ji@5" in h), None)
                    has_nat_t5 = nat_idx is not None and "nat-t5" in headers[nat_idx]
                    c2a_idx = next((idx for idx, h in enumerate(headers) if "c2a patch z" in h), None)
                    has_c2a_p05 = c2a_idx is not None and "p<0.05" in headers[c2a_idx]
                    has_c2a_res_z = c2a_idx is not None and "res z" in headers[c2a_idx]
                    dca_idx = next((idx for idx, h in enumerate(headers) if "dca<=4a" in h), None)
                    dcc_idx = next((idx for idx, h in enumerate(headers) if "dcc<=10a" in h), None)
                    pre_idx = next((idx for idx, h in enumerate(headers) if h.startswith("pre (")), None)
                    cry_idx = next((idx for idx, h in enumerate(headers) if h.startswith("cry (")), None)
                    has_sym_t5 = "sym-t5" in headers[t5_idx]
                    l2_clean_idx = next(
                        (idx for idx, h in enumerate(headers) if "l2/l3" in h and "clean" in h),
                        None,
                    )
                    strict_l0_idx = next(
                        (idx for idx, h in enumerate(headers) if "strict-l0" in h and "notes" not in h),
                        None,
                    )
                    inv_idx = next(
                        (idx for idx, h in enumerate(headers) if "inv. drift" in h or h == "inv drift"), None
                    )
                    has_inv_cmat = inv_idx is not None and "cmat" in headers[inv_idx]
                    rt_idx = next((idx for idx, h in enumerate(headers) if "med" in h and "rt" in h), None)
                    has_mean_rt = rt_idx is not None and "mean" in headers[rt_idx]

                    # Optional Section-5 detrended ablation statistical columns
                    raw_base_idx = (
                        next((idx for idx, h in enumerate(headers) if h == "raw baseline"), None)
                        if is_ablation_table
                        else None
                    )
                    abl_dpr_idx = (
                        next(
                            (
                                idx
                                for idx, h in enumerate(headers)
                                if ("δpr-auc" in h or "delta_pr_auc" in h) and "raw" in h
                            ),
                            None,
                        )
                        if is_ablation_table
                        else None
                    )
                    abl_dau_idx = (
                        next(
                            (
                                idx
                                for idx, h in enumerate(headers)
                                if ("δauroc" in h or "delta_auroc" in h) and "raw" in h
                            ),
                            None,
                        )
                        if is_ablation_table
                        else None
                    )
                    abl_p1_idx = (
                        next((idx for idx, h in enumerate(headers) if h == "p_1sided"), None)
                        if is_ablation_table
                        else None
                    )
                    abl_ph_idx = (
                        next(
                            (idx for idx, h in enumerate(headers) if h.startswith("p_holm") and "global" not in h),
                            None,
                        )
                        if is_ablation_table
                        else None
                    )
                    abl_rrb_idx = (
                        next((idx for idx, h in enumerate(headers) if h == "r_rb"), None) if is_ablation_table else None
                    )

                    if is_aux_kinase:
                        if not kinase_lookup:
                            while i < len(lines) and lines[i].strip().startswith("|"):
                                i += 1
                            continue
                        matched_kinase_tables += 1
                        table_lookup = kinase_lookup
                        json_src_label = f"{paradigm_key}_aux_kinase_summary.json"
                    elif is_ablation_table:
                        if not ablation_lookup:
                            while i < len(lines) and lines[i].strip().startswith("|"):
                                i += 1
                            continue
                        matched_ablation_leaderboards += 1
                        table_lookup = ablation_lookup
                        json_src_label = f"{paradigm_key}_tier1_summary.json (ablation_solvers)"
                    else:
                        if not active_lookup:
                            while i < len(lines) and lines[i].strip().startswith("|"):
                                i += 1
                            continue
                        matched_tier1_tables += 1
                        table_lookup = active_lookup
                        json_src_label = (
                            "tier1 summary JSONs" if paradigm_key is None else f"{paradigm_key}_tier1_summary.json"
                        )

                    used_cols = [
                        c
                        for c in (
                            solver_idx,
                            ok_idx,
                            pr_idx,
                            au_idx,
                            ji_idx,
                            t5_idx,
                            nat_idx,
                            dca_idx,
                            dcc_idx,
                            pre_idx,
                            cry_idx,
                            c2a_idx,
                            l2_clean_idx,
                            strict_l0_idx,
                            inv_idx,
                            rt_idx,
                            raw_base_idx,
                            abl_dpr_idx,
                            abl_dau_idx,
                            abl_p1_idx,
                            abl_ph_idx,
                            abl_rrb_idx,
                        )
                        if c is not None
                    ]
                    known_lb_cols = set(used_cols)
                    lb_meta_headers = {"rank", "paradigm", "track", "seeded?", "subtype", "status"}
                    for idx_h, (raw_h, norm_h) in enumerate(zip(raw_headers, headers)):
                        if idx_h in known_lb_cols or norm_h in lb_meta_headers:
                            continue
                        if paradigm_key is None and "notes" in norm_h:
                            continue
                        violations.append(
                            f"[SSOT] {rel}:{header_lineno}: unrecognized column header {raw_h!r} "
                            "in leaderboard table (possible renamed metric header)"
                        )

                    min_cols = max(used_cols) + 1
                    table_seen_solvers: set[str] = set()
                    while i < len(lines) and lines[i].strip().startswith("|"):
                        lineno = i + 1
                        cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                        if len(cells) < min_cols:
                            violations.append(
                                f"[SSOT] {rel}:{lineno}: truncated leaderboard table row "
                                f"({len(cells)} column(s), expected >= {min_cols})"
                            )
                            i += 1
                            continue
                        sname = _extract_table_solver_name(cells[solver_idx])
                        if sname in table_seen_solvers:
                            violations.append(
                                f"[SSOT] {rel}:{lineno}: duplicate solver row '{sname}' in leaderboard table"
                            )
                            i += 1
                            continue
                        table_seen_solvers.add(sname)
                        if sname not in table_lookup:
                            violations.append(f"[SSOT] {rel}:{lineno}: solver '{sname}' not found in {json_src_label}")
                        else:
                            if is_aux_kinase:
                                seen_kinase.add(sname)
                            elif is_ablation_table:
                                seen_tier1_ablation.add(sname)
                            else:
                                seen_tier1_active.add(sname)
                            srow = table_lookup[sname]
                            overall = srow.get("overall") if isinstance(srow.get("overall"), dict) else {}
                            core_checks = (
                                ("PR-AUC", cells[pr_idx], overall.get("mean_pr_auc"), 1.0, 0.000055, False),
                                ("AUROC", cells[au_idx], overall.get("mean_auroc"), 1.0, 0.000055, False),
                                ("max-JI@5", cells[ji_idx], overall.get("mean_max_ji_top5"), 1.0, 0.000055, False),
                                ("Top-5", cells[t5_idx], overall.get("top5_hit_rate"), 100.0, 0.055, True),
                            )
                            for m_label, raw_c, j_val, scale, tol, is_pct in core_checks:
                                _check_ssot_scalar_cell(
                                    violations,
                                    rel=rel,
                                    lineno=lineno,
                                    entity=sname,
                                    metric_label=m_label,
                                    raw_cell=raw_c,
                                    json_val=j_val,
                                    scale=scale,
                                    tol=tol,
                                    is_pct=is_pct,
                                )
                            if has_sym_t5:
                                sym_val = overall.get("symmetry_collapsed_top5_hit_rate")
                                if sym_val is not None or overall.get("top5_hit_rate") is None:
                                    _check_ssot_scalar_cell(
                                        violations,
                                        rel=rel,
                                        lineno=lineno,
                                        entity=sname,
                                        metric_label="Sym-T5",
                                        raw_cell=cells[t5_idx],
                                        json_val=sym_val,
                                        scale=100.0,
                                        tol=0.055,
                                        is_pct=True,
                                        occurrence=1,
                                    )
                                elif len(re.findall(r"[+-]?\d+(?:\.\d+)?%", _strip_md_formatting(cells[t5_idx]))) >= 2:
                                    violations.append(
                                        f"[SSOT] {rel}:{lineno}: fabricated Sym-T5 value {cells[t5_idx]!r} "
                                        f"for '{sname}' (JSON symmetry_collapsed_top5_hit_rate is null)"
                                    )
                            elif len(re.findall(r"[+-]?\d+(?:\.\d+)?%", _strip_md_formatting(cells[t5_idx]))) >= 2:
                                violations.append(
                                    f"[SSOT] {rel}:{lineno}: unexpected extra percentage token in "
                                    f"{cells[t5_idx]!r} for '{sname}' (header omits Sym-T5)"
                                )
                            if dca_idx is not None:
                                _check_ssot_scalar_cell(
                                    violations,
                                    rel=rel,
                                    lineno=lineno,
                                    entity=sname,
                                    metric_label="DCA<=4A",
                                    raw_cell=cells[dca_idx],
                                    json_val=overall.get("dca_hit_4a_rate"),
                                    scale=100.0,
                                    tol=0.055,
                                    is_pct=True,
                                )
                            if dcc_idx is not None:
                                _check_ssot_scalar_cell(
                                    violations,
                                    rel=rel,
                                    lineno=lineno,
                                    entity=sname,
                                    metric_label="DCC<=10A",
                                    raw_cell=cells[dcc_idx],
                                    json_val=overall.get("dcc_hit_10a_rate"),
                                    scale=100.0,
                                    tol=0.055,
                                    is_pct=True,
                                )
                            if pre_idx is not None:
                                pre_dict = srow.get("preformed") if isinstance(srow.get("preformed"), dict) else {}
                                _check_ssot_scalar_cell(
                                    violations,
                                    rel=rel,
                                    lineno=lineno,
                                    entity=sname,
                                    metric_label="Pre PR-AUC",
                                    raw_cell=cells[pre_idx],
                                    json_val=pre_dict.get("mean_pr_auc"),
                                )
                            if ok_idx is not None and ("n_ok" in overall or "n" in overall):
                                cleaned_ok = _strip_md_formatting(cells[ok_idx])
                                m_ok = re.search(r"(\d+)\s*/\s*(\d+)", cleaned_ok)
                                if m_ok is None:
                                    violations.append(
                                        f"[SSOT] {rel}:{lineno}: could not parse ok/N value from cell "
                                        f"{cells[ok_idx]!r} for '{sname}'"
                                    )
                                else:
                                    md_ok_cnt, md_tot_cnt = int(m_ok.group(1)), int(m_ok.group(2))
                                    if overall.get("n_ok") is not None and md_ok_cnt != int(overall["n_ok"]):
                                        violations.append(
                                            f"[SSOT] {rel}:{lineno}: numeric drift for '{sname}' ok count: "
                                            f"markdown={md_ok_cnt} vs json={int(overall['n_ok'])}"
                                        )
                                    if overall.get("n") is not None and md_tot_cnt != int(overall["n"]):
                                        violations.append(
                                            f"[SSOT] {rel}:{lineno}: numeric drift for '{sname}' total count: "
                                            f"markdown={md_tot_cnt} vs json={int(overall['n'])}"
                                        )
                            if nat_idx is not None:
                                nat_ji_val = overall.get("mean_native_pocket_max_ji_top5")
                                _check_ssot_scalar_cell(
                                    violations,
                                    rel=rel,
                                    lineno=lineno,
                                    entity=sname,
                                    metric_label="Nat-Pkt JI@5",
                                    raw_cell=cells[nat_idx],
                                    json_val=nat_ji_val,
                                )
                                if has_nat_t5:
                                    nat_t5_val = overall.get("native_pocket_top5_hit_rate")
                                    if nat_t5_val is not None or nat_ji_val is None:
                                        _check_ssot_scalar_cell(
                                            violations,
                                            rel=rel,
                                            lineno=lineno,
                                            entity=sname,
                                            metric_label="Nat-T5",
                                            raw_cell=cells[nat_idx],
                                            json_val=nat_t5_val,
                                            scale=100.0,
                                            tol=0.055,
                                            is_pct=True,
                                        )
                                    elif re.search(r"[+-]?\d+(?:\.\d+)?%", _strip_md_formatting(cells[nat_idx])):
                                        violations.append(
                                            f"[SSOT] {rel}:{lineno}: fabricated Nat-T5 value {cells[nat_idx]!r} "
                                            f"for '{sname}' (JSON native_pocket_top5_hit_rate is null)"
                                        )
                                elif re.search(r"[+-]?\d+(?:\.\d+)?%", _strip_md_formatting(cells[nat_idx])):
                                    violations.append(
                                        f"[SSOT] {rel}:{lineno}: unexpected extra percentage token in "
                                        f"{cells[nat_idx]!r} for '{sname}' (header omits Nat-T5)"
                                    )
                            if cry_idx is not None:
                                cry_dict = srow.get("cryptic") if isinstance(srow.get("cryptic"), dict) else {}
                                _check_ssot_scalar_cell(
                                    violations,
                                    rel=rel,
                                    lineno=lineno,
                                    entity=sname,
                                    metric_label="Cry PR-AUC",
                                    raw_cell=cells[cry_idx],
                                    json_val=cry_dict.get("mean_pr_auc"),
                                )
                            if c2a_idx is not None:
                                c2a = srow.get("control2a")
                                cleaned_c2a = _strip_md_formatting(cells[c2a_idx])
                                if not isinstance(c2a, dict):
                                    if not _is_explicit_md_na(cleaned_c2a):
                                        violations.append(
                                            f"[SSOT] {rel}:{lineno}: fabricated C2A value {cells[c2a_idx]!r} "
                                            f"for '{sname}' (JSON control2a is null; expected 'N/A' or '—')"
                                        )
                                else:
                                    patch_z_val = c2a.get("mean_patch_z_score")
                                    _check_ssot_scalar_cell(
                                        violations,
                                        rel=rel,
                                        lineno=lineno,
                                        entity=sname,
                                        metric_label="C2A Patch z",
                                        raw_cell=cells[c2a_idx],
                                        json_val=patch_z_val,
                                        occurrence=0,
                                    )
                                    if has_c2a_p05:
                                        j_p05 = c2a.get("n_p_lt_005")
                                        frac_m = re.search(r"\((\d+)\s*/\s*(\d+)\)", cleaned_c2a)
                                        if j_p05 is None:
                                            if frac_m is not None:
                                                violations.append(
                                                    f"[SSOT] {rel}:{lineno}: fabricated C2A p<0.05 count "
                                                    f"{cells[c2a_idx]!r} for '{sname}' (JSON n_p_lt_005 is null)"
                                                )
                                        elif frac_m is None:
                                            violations.append(
                                                f"[SSOT] {rel}:{lineno}: could not parse C2A p<0.05 count from cell "
                                                f"{cells[c2a_idx]!r} for '{sname}'"
                                            )
                                        else:
                                            md_p05, md_eval = int(frac_m.group(1)), int(frac_m.group(2))
                                            if md_p05 != int(j_p05):
                                                violations.append(
                                                    f"[SSOT] {rel}:{lineno}: numeric drift for '{sname}' "
                                                    f"C2A p<0.05 count: markdown={md_p05} vs json={int(j_p05)}"
                                                )
                                            if c2a.get("n_evaluated") is not None and md_eval != int(
                                                c2a["n_evaluated"]
                                            ):
                                                violations.append(
                                                    f"[SSOT] {rel}:{lineno}: numeric drift for '{sname}' "
                                                    f"C2A n_evaluated: markdown={md_eval} vs json={int(c2a['n_evaluated'])}"
                                                )
                                    elif re.search(r"\(\d+\s*/\s*\d+\)", cleaned_c2a):
                                        violations.append(
                                            f"[SSOT] {rel}:{lineno}: unexpected C2A p<0.05 count in "
                                            f"{cells[c2a_idx]!r} for '{sname}' (header omits p<0.05)"
                                        )
                                    if has_c2a_res_z:
                                        res_z_val = c2a.get("mean_residue_z_score")
                                        if res_z_val is not None or patch_z_val is None:
                                            _check_ssot_scalar_cell(
                                                violations,
                                                rel=rel,
                                                lineno=lineno,
                                                entity=sname,
                                                metric_label="C2A Res z",
                                                raw_cell=cells[c2a_idx],
                                                json_val=res_z_val,
                                                occurrence=1,
                                            )
                                        elif len(re.findall(r"[+-]?\d+\.\d+", cleaned_c2a)) >= 2:
                                            violations.append(
                                                f"[SSOT] {rel}:{lineno}: fabricated C2A Res z value "
                                                f"{cells[c2a_idx]!r} for '{sname}' "
                                                "(JSON control2a.mean_residue_z_score is null)"
                                            )
                                    elif len(re.findall(r"[+-]?\d+\.\d+", cleaned_c2a)) >= 2:
                                        violations.append(
                                            f"[SSOT] {rel}:{lineno}: unexpected secondary C2A z-score in "
                                            f"{cells[c2a_idx]!r} for '{sname}' (header omits Res z)"
                                        )
                            if l2_clean_idx is not None and leakage_l2_lookup:
                                cleaned_l2 = _strip_md_formatting(cells[l2_clean_idx])
                                if sname not in leakage_l2_lookup:
                                    violations.append(
                                        f"[SSOT] {rel}:{lineno}: solver '{sname}' missing from "
                                        f"{paradigm_key}_tier1_leakage_comparisons.json (zero_leakage_l2_l3)"
                                    )
                                else:
                                    l2_row = leakage_l2_lookup[sname]
                                    j_nc = l2_row.get("n_clean")
                                    m_nc = re.search(r"(\d+)\s*/\s*(\d+)", cleaned_l2)
                                    if m_nc is None:
                                        violations.append(
                                            f"[SSOT] {rel}:{lineno}: could not parse L2/L3 N_clean from "
                                            f"{cells[l2_clean_idx]!r} for '{sname}'"
                                        )
                                    else:
                                        if j_nc is not None and int(m_nc.group(1)) != int(j_nc):
                                            violations.append(
                                                f"[SSOT] {rel}:{lineno}: numeric drift for '{sname}' L2/L3 N_clean: "
                                                f"markdown={int(m_nc.group(1))} vs json={int(j_nc)}"
                                            )
                                        if int(m_nc.group(2)) != leakage_n_tot:
                                            violations.append(
                                                f"[SSOT] {rel}:{lineno}: numeric drift for '{sname}' L2/L3 total: "
                                                f"markdown={int(m_nc.group(2))} vs json={leakage_n_tot}"
                                            )
                                    after_colon = cleaned_l2.split(":", 1)[1] if ":" in cleaned_l2 else cleaned_l2
                                    l2_cmp = l2_row.get("vs_classical_leader")
                                    clean_pr = l2_cmp.get("mean_pr_auc_candidate") if isinstance(l2_cmp, dict) else None
                                    _check_ssot_scalar_cell(
                                        violations,
                                        rel=rel,
                                        lineno=lineno,
                                        entity=sname,
                                        metric_label="L2/L3 Clean PR-AUC",
                                        raw_cell=after_colon,
                                        json_val=clean_pr,
                                        occurrence=0,
                                    )
                                    full_pr = overall.get("mean_pr_auc")
                                    if (
                                        j_nc is not None
                                        and clean_pr is not None
                                        and full_pr is not None
                                        and int(j_nc) < leakage_n_tot
                                    ):
                                        leaked_pr = (float(full_pr) * leakage_n_tot - float(clean_pr) * int(j_nc)) / (
                                            leakage_n_tot - int(j_nc)
                                        )
                                        exp_infl = leaked_pr - float(clean_pr)
                                        _check_ssot_scalar_cell(
                                            violations,
                                            rel=rel,
                                            lineno=lineno,
                                            entity=sname,
                                            metric_label="L2/L3 Inflation",
                                            raw_cell=after_colon,
                                            json_val=exp_infl,
                                            occurrence=1,
                                        )
                                    elif len(re.findall(r"[+-]?\d+\.\d+", after_colon)) >= 2:
                                        violations.append(
                                            f"[SSOT] {rel}:{lineno}: fabricated L2/L3 Inflation in "
                                            f"{cells[l2_clean_idx]!r} for '{sname}' "
                                            f"(n_clean == {j_nc}, expected no inflation)"
                                        )
                            if strict_l0_idx is not None and leakage_l0_lookup:
                                cleaned_l0 = _strip_md_formatting(cells[strict_l0_idx])
                                if sname not in leakage_l0_lookup:
                                    violations.append(
                                        f"[SSOT] {rel}:{lineno}: solver '{sname}' missing from "
                                        f"{paradigm_key}_tier1_leakage_comparisons.json (zero_leakage_strict_l0)"
                                    )
                                else:
                                    l0_row = leakage_l0_lookup[sname]
                                    j_nc0 = l0_row.get("n_clean")
                                    m_nc0 = re.search(r"(\d+)\s*/\s*(\d+)", cleaned_l0)
                                    if m_nc0 is None:
                                        violations.append(
                                            f"[SSOT] {rel}:{lineno}: could not parse Strict-L0 N_clean from "
                                            f"{cells[strict_l0_idx]!r} for '{sname}'"
                                        )
                                    else:
                                        if j_nc0 is not None and int(m_nc0.group(1)) != int(j_nc0):
                                            violations.append(
                                                f"[SSOT] {rel}:{lineno}: numeric drift for '{sname}' Strict-L0 N_clean: "
                                                f"markdown={int(m_nc0.group(1))} vs json={int(j_nc0)}"
                                            )
                                        if int(m_nc0.group(2)) != leakage_n_tot:
                                            violations.append(
                                                f"[SSOT] {rel}:{lineno}: numeric drift for '{sname}' Strict-L0 total: "
                                                f"markdown={int(m_nc0.group(2))} vs json={leakage_n_tot}"
                                            )
                                    after_c0 = cleaned_l0.split(":", 1)[1].strip() if ":" in cleaned_l0 else cleaned_l0
                                    l0_cmp = l0_row.get("vs_classical_leader")
                                    if isinstance(l0_cmp, dict):
                                        _check_ssot_scalar_cell(
                                            violations,
                                            rel=rel,
                                            lineno=lineno,
                                            entity=sname,
                                            metric_label="Strict-L0 PR-AUC",
                                            raw_cell=after_c0,
                                            json_val=l0_cmp.get("mean_pr_auc_candidate"),
                                            occurrence=0,
                                        )
                                    elif re.search(r"[+-]?\d+\.\d+", after_c0) or (
                                        not after_c0.lower().startswith("n<2") and not _is_explicit_md_na(after_c0)
                                    ):
                                        violations.append(
                                            f"[SSOT] {rel}:{lineno}: fabricated Strict-L0 PR-AUC "
                                            f"{cells[strict_l0_idx]!r} for '{sname}' (JSON strict_l0 comparison is null)"
                                        )
                            if inv_idx is not None:
                                _check_ssot_sci_cell(
                                    violations,
                                    rel=rel,
                                    lineno=lineno,
                                    entity=sname,
                                    metric_label="Inv. Drift",
                                    raw_cell=cells[inv_idx],
                                    json_val=srow.get("invariance_max_drift"),
                                    occurrence=0,
                                )
                                if has_inv_cmat:
                                    _check_ssot_sci_cell(
                                        violations,
                                        rel=rel,
                                        lineno=lineno,
                                        entity=sname,
                                        metric_label="Inv. Drift (Cmat)",
                                        raw_cell=cells[inv_idx],
                                        json_val=srow.get("invariance_max_cmat_drift"),
                                        occurrence=1,
                                    )
                                elif (
                                    len(
                                        re.findall(
                                            r"[+-]?\d+(?:\.\d+)?e[+-]?\d+",
                                            re.sub(
                                                r"\(\s*raw\s+[+-]?\d+(?:\.\d+)?e[+-]?\d+\s*\)",
                                                "",
                                                _strip_md_formatting(cells[inv_idx]),
                                                flags=re.IGNORECASE,
                                            ),
                                            re.IGNORECASE,
                                        )
                                    )
                                    >= 2
                                ):
                                    violations.append(
                                        f"[SSOT] {rel}:{lineno}: unexpected extra invariance drift token in "
                                        f"{cells[inv_idx]!r} for '{sname}' (header omits Cmat)"
                                    )
                            if rt_idx is not None:
                                _check_ssot_runtime_cell(
                                    violations,
                                    rel=rel,
                                    lineno=lineno,
                                    entity=sname,
                                    raw_cell=cells[rt_idx],
                                    json_med=overall.get("median_runtime_sec"),
                                    json_mean=overall.get("mean_runtime_sec"),
                                    expect_mean=has_mean_rt,
                                )
                            if is_ablation_table and detrending_lookup:
                                det_pair = detrending_lookup.get(sname)
                                if det_pair is None:
                                    violations.append(
                                        f"[SSOT] {rel}:{lineno}: ablation solver '{sname}' missing from "
                                        f"{paradigm_key}_tier1_comparisons.json (detrending_ablation_pairs)"
                                    )
                                else:
                                    det_gate = det_pair.get("pr_auc_gate") or {}
                                    if raw_base_idx is not None:
                                        md_raw_b = _extract_table_solver_name(cells[raw_base_idx])
                                        j_raw_b = det_pair.get("baseline_name")
                                        if j_raw_b is not None and md_raw_b != str(j_raw_b):
                                            violations.append(
                                                f"[SSOT] {rel}:{lineno}: ablation raw baseline mismatch for '{sname}': "
                                                f"markdown={md_raw_b!r} vs json={j_raw_b!r}"
                                            )
                                    if abl_dpr_idx is not None:
                                        _check_ssot_scalar_cell(
                                            violations,
                                            rel=rel,
                                            lineno=lineno,
                                            entity=sname,
                                            metric_label="detrending delta_pr_auc",
                                            raw_cell=cells[abl_dpr_idx],
                                            json_val=det_pair.get("delta_pr_auc"),
                                        )
                                    if abl_dau_idx is not None:
                                        _check_ssot_scalar_cell(
                                            violations,
                                            rel=rel,
                                            lineno=lineno,
                                            entity=sname,
                                            metric_label="detrending delta_auroc",
                                            raw_cell=cells[abl_dau_idx],
                                            json_val=det_pair.get("delta_auroc"),
                                        )
                                    if abl_p1_idx is not None:
                                        _check_ssot_scalar_cell(
                                            violations,
                                            rel=rel,
                                            lineno=lineno,
                                            entity=sname,
                                            metric_label="detrending p_1sided",
                                            raw_cell=cells[abl_p1_idx],
                                            json_val=det_gate.get("p_one_sided_greater"),
                                        )
                                    if abl_ph_idx is not None:
                                        _check_ssot_scalar_cell(
                                            violations,
                                            rel=rel,
                                            lineno=lineno,
                                            entity=sname,
                                            metric_label="detrending p_Holm",
                                            raw_cell=cells[abl_ph_idx],
                                            json_val=det_gate.get("p_holm"),
                                        )
                                    if abl_rrb_idx is not None:
                                        _check_ssot_scalar_cell(
                                            violations,
                                            rel=rel,
                                            lineno=lineno,
                                            entity=sname,
                                            metric_label="detrending r_rb",
                                            raw_cell=cells[abl_rrb_idx],
                                            json_val=det_gate.get("r_rb"),
                                        )
                        i += 1

                    # Enforce required leaderboard columns whenever backing JSON contains non-null data for seen rows
                    if paradigm_key is not None and table_seen_solvers:
                        seen_rows = [table_lookup[s] for s in table_seen_solvers if s in table_lookup]
                        if ok_idx is None and any(
                            isinstance(r.get("overall"), dict) and r["overall"].get("n_ok") is not None
                            for r in seen_rows
                        ):
                            violations.append(
                                f"[SSOT] {rel}:{header_lineno}: missing required 'ok/N' column in leaderboard table"
                            )
                        if c2a_idx is None and any(isinstance(r.get("control2a"), dict) for r in seen_rows):
                            violations.append(
                                f"[SSOT] {rel}:{header_lineno}: missing required 'C2A Patch z' column in leaderboard table"
                            )
                        if (
                            not is_aux_kinase
                            and not is_ablation_table
                            and nat_idx is None
                            and any(
                                isinstance(r.get("overall"), dict)
                                and r["overall"].get("mean_native_pocket_max_ji_top5") is not None
                                for r in seen_rows
                            )
                        ):
                            violations.append(
                                f"[SSOT] {rel}:{header_lineno}: missing required 'Nat-Pkt JI@5' column in leaderboard table"
                            )
                        if not is_ablation_table:
                            if dca_idx is None and any(
                                isinstance(r.get("overall"), dict) and r["overall"].get("dca_hit_4a_rate") is not None
                                for r in seen_rows
                            ):
                                violations.append(
                                    f"[SSOT] {rel}:{header_lineno}: missing required 'DCA<=4A' column in leaderboard table"
                                )
                            if dcc_idx is None and any(
                                isinstance(r.get("overall"), dict) and r["overall"].get("dcc_hit_10a_rate") is not None
                                for r in seen_rows
                            ):
                                violations.append(
                                    f"[SSOT] {rel}:{header_lineno}: missing required 'DCC<=10A' column in leaderboard table"
                                )
                            if inv_idx is None and any(r.get("invariance_max_drift") is not None for r in seen_rows):
                                violations.append(
                                    f"[SSOT] {rel}:{header_lineno}: missing required 'Inv. Drift' column in leaderboard table"
                                )
                            if rt_idx is None and any(
                                isinstance(r.get("overall"), dict)
                                and r["overall"].get("median_runtime_sec") is not None
                                for r in seen_rows
                            ):
                                violations.append(
                                    f"[SSOT] {rel}:{header_lineno}: missing required 'Med / Mean RT' column in leaderboard table"
                                )
                        if pre_idx is None and any(
                            isinstance(r.get("preformed"), dict) and r["preformed"].get("mean_pr_auc") is not None
                            for r in seen_rows
                        ):
                            violations.append(
                                f"[SSOT] {rel}:{header_lineno}: missing required 'Pre' column in leaderboard table"
                            )
                        if cry_idx is None and any(
                            isinstance(r.get("cryptic"), dict) and r["cryptic"].get("mean_pr_auc") is not None
                            for r in seen_rows
                        ):
                            violations.append(
                                f"[SSOT] {rel}:{header_lineno}: missing required 'Cry' column in leaderboard table"
                            )
                        if not is_aux_kinase and not is_ablation_table:
                            if leakage_l2_lookup and l2_clean_idx is None:
                                violations.append(
                                    f"[SSOT] {rel}:{header_lineno}: missing required 'L2/L3 Clean' column in leaderboard table"
                                )
                            if leakage_l0_lookup and strict_l0_idx is None:
                                violations.append(
                                    f"[SSOT] {rel}:{header_lineno}: missing required 'Strict-L0' column in leaderboard table"
                                )
                        if is_ablation_table and detrending_lookup:
                            for col_name, col_val in (
                                ("ΔPR-AUC vs Raw", abl_dpr_idx),
                                ("ΔAUROC vs Raw", abl_dau_idx),
                                ("p_1sided", abl_p1_idx),
                                ("p_Holm", abl_ph_idx),
                                ("r_rb", abl_rrb_idx),
                            ):
                                if col_val is None:
                                    violations.append(
                                        f"[SSOT] {rel}:{header_lineno}: missing required '{col_name}' column in ablation leaderboard table"
                                    )
                    continue

                # 3. Zero-Leakage (L2/L3 + Strict-L0) Paired Comparison Table (*_tier1_leakage_comparisons.json)
                if (
                    paradigm_key is not None
                    and solver_idx is not None
                    and leakage_l2_lookup
                    and any("l2/l3" in h for h in headers)
                    and any("strict-l0" in h for h in headers)
                ):
                    matched_leakage_cmp_tables += 1
                    l2_nc_idx = next((idx for idx, h in enumerate(headers) if "l2/l3" in h and "n_clean" in h), None)
                    l2_bp_idx = next((idx for idx, h in enumerate(headers) if "l2/l3" in h and "base pr" in h), None)
                    l2_cp_idx = next((idx for idx, h in enumerate(headers) if "l2/l3" in h and "cand pr" in h), None)
                    l2_dp_idx = next(
                        (idx for idx, h in enumerate(headers) if "l2/l3" in h and ("δpr" in h or "delta" in h)),
                        None,
                    )
                    l2_p1_idx = next((idx for idx, h in enumerate(headers) if "l2/l3" in h and "p_1sided" in h), None)
                    l2_ph_idx = next((idx for idx, h in enumerate(headers) if "l2/l3" in h and "p_holm" in h), None)
                    l2_inf_idx = next((idx for idx, h in enumerate(headers) if "l2/l3" in h and "inf" in h), None)
                    l2_vd_idx = next((idx for idx, h in enumerate(headers) if "l2/l3" in h and "verdict" in h), None)
                    l0_nc_idx = next(
                        (idx for idx, h in enumerate(headers) if "strict-l0" in h and "n_clean" in h), None
                    )
                    l0_cp_idx = next(
                        (idx for idx, h in enumerate(headers) if "strict-l0" in h and "cand pr" in h), None
                    )
                    l0_dp_idx = next(
                        (idx for idx, h in enumerate(headers) if "strict-l0" in h and ("δpr" in h or "delta" in h)),
                        None,
                    )
                    l0_p1_idx = next(
                        (idx for idx, h in enumerate(headers) if "strict-l0" in h and "p_1sided" in h), None
                    )
                    l0_inf_idx = next((idx for idx, h in enumerate(headers) if "strict-l0" in h and "inf" in h), None)
                    l0_vd_idx = next(
                        (idx for idx, h in enumerate(headers) if "strict-l0" in h and "verdict" in h), None
                    )
                    lk_cols = (
                        ("L2/L3 N_clean", l2_nc_idx),
                        ("L2/L3 Base PR", l2_bp_idx),
                        ("L2/L3 Cand PR", l2_cp_idx),
                        ("L2/L3 ΔPR", l2_dp_idx),
                        ("L2/L3 p_1sided", l2_p1_idx),
                        ("L2/L3 p_Holm", l2_ph_idx),
                        ("L2/L3 Inf?", l2_inf_idx),
                        ("L2/L3 Verdict", l2_vd_idx),
                        ("Strict-L0 N_clean", l0_nc_idx),
                        ("Strict-L0 Cand PR", l0_cp_idx),
                        ("Strict-L0 ΔPR", l0_dp_idx),
                        ("Strict-L0 p_1sided", l0_p1_idx),
                        ("Strict-L0 Inf?", l0_inf_idx),
                        ("Strict-L0 Verdict", l0_vd_idx),
                    )
                    for col_lbl, col_i in lk_cols:
                        if col_i is None:
                            violations.append(
                                f"[SSOT] {rel}:{header_lineno}: missing required '{col_lbl}' column "
                                "in zero-leakage comparison table"
                            )
                    used_lk = [c for c in (solver_idx, *(ci for _, ci in lk_cols)) if c is not None]
                    for idx_h, raw_h in enumerate(raw_headers):
                        if idx_h not in used_lk:
                            violations.append(
                                f"[SSOT] {rel}:{header_lineno}: unrecognized column header {raw_h!r} "
                                "in zero-leakage comparison table"
                            )
                    min_cols = max(used_lk) + 1
                    table_seen_lk: set[str] = set()
                    while i < len(lines) and lines[i].strip().startswith("|"):
                        lineno = i + 1
                        cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                        if len(cells) < min_cols:
                            violations.append(
                                f"[SSOT] {rel}:{lineno}: truncated zero-leakage comparison row "
                                f"({len(cells)} column(s), expected >= {min_cols})"
                            )
                            i += 1
                            continue
                        sname = _extract_table_solver_name(cells[solver_idx])
                        if sname in table_seen_lk:
                            violations.append(
                                f"[SSOT] {rel}:{lineno}: duplicate solver row '{sname}' in zero-leakage comparison table"
                            )
                            i += 1
                            continue
                        table_seen_lk.add(sname)
                        if sname not in leakage_l2_lookup:
                            violations.append(
                                f"[SSOT] {rel}:{lineno}: solver '{sname}' not found in "
                                f"{paradigm_key}_tier1_leakage_comparisons.json"
                            )
                            i += 1
                            continue
                        seen_leakage_cmp.add(sname)
                        l2_row = leakage_l2_lookup[sname]
                        l2_cmp = l2_row.get("vs_classical_leader")
                        if l2_nc_idx is not None:
                            m_nc = re.search(r"(\d+)\s*/\s*(\d+)", _strip_md_formatting(cells[l2_nc_idx]))
                            if m_nc is None:
                                violations.append(
                                    f"[SSOT] {rel}:{lineno}: could not parse L2/L3 N_clean from "
                                    f"{cells[l2_nc_idx]!r} for '{sname}'"
                                )
                            else:
                                if int(m_nc.group(1)) != int(l2_row.get("n_clean", -1)):
                                    violations.append(
                                        f"[SSOT] {rel}:{lineno}: numeric drift for '{sname}' L2/L3 N_clean: "
                                        f"markdown={int(m_nc.group(1))} vs json={l2_row.get('n_clean')}"
                                    )
                                if int(m_nc.group(2)) != leakage_n_tot:
                                    violations.append(
                                        f"[SSOT] {rel}:{lineno}: numeric drift for '{sname}' L2/L3 total: "
                                        f"markdown={int(m_nc.group(2))} vs json={leakage_n_tot}"
                                    )
                        if isinstance(l2_cmp, dict):
                            l2_gate = l2_cmp.get("pr_auc_gate") or {}
                            if l2_bp_idx is not None:
                                _check_ssot_scalar_cell(
                                    violations,
                                    rel=rel,
                                    lineno=lineno,
                                    entity=sname,
                                    metric_label="L2/L3 Base PR",
                                    raw_cell=cells[l2_bp_idx],
                                    json_val=l2_cmp.get("mean_pr_auc_baseline"),
                                )
                            if l2_cp_idx is not None:
                                _check_ssot_scalar_cell(
                                    violations,
                                    rel=rel,
                                    lineno=lineno,
                                    entity=sname,
                                    metric_label="L2/L3 Cand PR",
                                    raw_cell=cells[l2_cp_idx],
                                    json_val=l2_cmp.get("mean_pr_auc_candidate"),
                                )
                            if l2_dp_idx is not None:
                                _check_ssot_scalar_cell(
                                    violations,
                                    rel=rel,
                                    lineno=lineno,
                                    entity=sname,
                                    metric_label="L2/L3 delta_pr_auc",
                                    raw_cell=cells[l2_dp_idx],
                                    json_val=l2_cmp.get("delta_pr_auc"),
                                )
                            if l2_p1_idx is not None:
                                _check_ssot_scalar_cell(
                                    violations,
                                    rel=rel,
                                    lineno=lineno,
                                    entity=sname,
                                    metric_label="L2/L3 p_1sided",
                                    raw_cell=cells[l2_p1_idx],
                                    json_val=l2_gate.get("p_one_sided_greater"),
                                )
                            if l2_ph_idx is not None:
                                _check_ssot_scalar_cell(
                                    violations,
                                    rel=rel,
                                    lineno=lineno,
                                    entity=sname,
                                    metric_label="L2/L3 p_Holm",
                                    raw_cell=cells[l2_ph_idx],
                                    json_val=l2_gate.get("p_holm"),
                                )
                            if l2_inf_idx is not None:
                                _check_ssot_inf_pair_cell(
                                    violations,
                                    rel=rel,
                                    lineno=lineno,
                                    entity=sname,
                                    metric_label="L2/L3 Inf?",
                                    raw_cell=cells[l2_inf_idx],
                                    exp_holm_inf=bool(l2_cmp.get("holm_mathematically_infeasible")),
                                    exp_global_inf=bool(l2_cmp.get("global_holm_mathematically_infeasible")),
                                )
                            if l2_vd_idx is not None:
                                _check_ssot_verdict_cell(
                                    violations,
                                    rel=rel,
                                    lineno=lineno,
                                    entity=sname,
                                    metric_label="L2/L3 Verdict",
                                    raw_cell=cells[l2_vd_idx],
                                    json_verdict=l2_cmp.get("verdict"),
                                )
                        else:
                            # Underpowered (n_clean < 2): no comparison dict in JSON
                            if l2_bp_idx is not None and not _is_explicit_md_na(_strip_md_formatting(cells[l2_bp_idx])):
                                violations.append(
                                    f"[SSOT] {rel}:{lineno}: fabricated L2/L3 Base PR "
                                    f"{cells[l2_bp_idx]!r} for '{sname}' (underpowered n<2)"
                                )
                            if l2_cp_idx is not None:
                                c_cp2 = _strip_md_formatting(cells[l2_cp_idx]).lower()
                                if re.search(r"[+-]?\d+\.\d+", c_cp2) or (
                                    not c_cp2.startswith("n<2") and not _is_explicit_md_na(c_cp2)
                                ):
                                    violations.append(
                                        f"[SSOT] {rel}:{lineno}: fabricated L2/L3 Cand PR "
                                        f"{cells[l2_cp_idx]!r} for '{sname}' (underpowered n<2)"
                                    )
                            if l2_dp_idx is not None and not _is_explicit_md_na(_strip_md_formatting(cells[l2_dp_idx])):
                                violations.append(
                                    f"[SSOT] {rel}:{lineno}: fabricated L2/L3 delta_pr_auc "
                                    f"{cells[l2_dp_idx]!r} for '{sname}' (underpowered n<2)"
                                )
                            if l2_p1_idx is not None and not _is_explicit_md_na(_strip_md_formatting(cells[l2_p1_idx])):
                                violations.append(
                                    f"[SSOT] {rel}:{lineno}: fabricated L2/L3 p_1sided "
                                    f"{cells[l2_p1_idx]!r} for '{sname}' (underpowered n<2)"
                                )
                            if l2_ph_idx is not None and not _is_explicit_md_na(_strip_md_formatting(cells[l2_ph_idx])):
                                violations.append(
                                    f"[SSOT] {rel}:{lineno}: fabricated L2/L3 p_Holm "
                                    f"{cells[l2_ph_idx]!r} for '{sname}' (underpowered n<2)"
                                )
                            if l2_inf_idx is not None:
                                _check_ssot_inf_pair_cell(
                                    violations,
                                    rel=rel,
                                    lineno=lineno,
                                    entity=sname,
                                    metric_label="L2/L3 Inf?",
                                    raw_cell=cells[l2_inf_idx],
                                    exp_holm_inf=True,
                                    exp_global_inf=True,
                                )
                            if l2_vd_idx is not None:
                                _check_ssot_verdict_cell(
                                    violations,
                                    rel=rel,
                                    lineno=lineno,
                                    entity=sname,
                                    metric_label="L2/L3 Verdict",
                                    raw_cell=cells[l2_vd_idx],
                                    json_verdict="UNDERPOWERED",
                                )
                        if sname in leakage_l0_lookup:
                            l0_row = leakage_l0_lookup[sname]
                            l0_cmp = l0_row.get("vs_classical_leader")
                            if l0_nc_idx is not None:
                                m_nc0 = re.search(r"(\d+)\s*/\s*(\d+)", _strip_md_formatting(cells[l0_nc_idx]))
                                if m_nc0 is None:
                                    violations.append(
                                        f"[SSOT] {rel}:{lineno}: could not parse Strict-L0 N_clean from "
                                        f"{cells[l0_nc_idx]!r} for '{sname}'"
                                    )
                                else:
                                    if int(m_nc0.group(1)) != int(l0_row.get("n_clean", -1)):
                                        violations.append(
                                            f"[SSOT] {rel}:{lineno}: numeric drift for '{sname}' Strict-L0 N_clean: "
                                            f"markdown={int(m_nc0.group(1))} vs json={l0_row.get('n_clean')}"
                                        )
                                    if int(m_nc0.group(2)) != leakage_n_tot:
                                        violations.append(
                                            f"[SSOT] {rel}:{lineno}: numeric drift for '{sname}' Strict-L0 total: "
                                            f"markdown={int(m_nc0.group(2))} vs json={leakage_n_tot}"
                                        )
                            if isinstance(l0_cmp, dict):
                                l0_gate = l0_cmp.get("pr_auc_gate") or {}
                                if l0_cp_idx is not None:
                                    _check_ssot_scalar_cell(
                                        violations,
                                        rel=rel,
                                        lineno=lineno,
                                        entity=sname,
                                        metric_label="Strict-L0 Cand PR",
                                        raw_cell=cells[l0_cp_idx],
                                        json_val=l0_cmp.get("mean_pr_auc_candidate"),
                                    )
                                if l0_dp_idx is not None:
                                    _check_ssot_scalar_cell(
                                        violations,
                                        rel=rel,
                                        lineno=lineno,
                                        entity=sname,
                                        metric_label="Strict-L0 delta_pr_auc",
                                        raw_cell=cells[l0_dp_idx],
                                        json_val=l0_cmp.get("delta_pr_auc"),
                                    )
                                if l0_p1_idx is not None:
                                    _check_ssot_scalar_cell(
                                        violations,
                                        rel=rel,
                                        lineno=lineno,
                                        entity=sname,
                                        metric_label="Strict-L0 p_1sided",
                                        raw_cell=cells[l0_p1_idx],
                                        json_val=l0_gate.get("p_one_sided_greater"),
                                    )
                                if l0_inf_idx is not None:
                                    _check_ssot_inf_pair_cell(
                                        violations,
                                        rel=rel,
                                        lineno=lineno,
                                        entity=sname,
                                        metric_label="Strict-L0 Inf?",
                                        raw_cell=cells[l0_inf_idx],
                                        exp_holm_inf=bool(l0_cmp.get("holm_mathematically_infeasible")),
                                        exp_global_inf=bool(l0_cmp.get("global_holm_mathematically_infeasible")),
                                    )
                                if l0_vd_idx is not None:
                                    _check_ssot_verdict_cell(
                                        violations,
                                        rel=rel,
                                        lineno=lineno,
                                        entity=sname,
                                        metric_label="Strict-L0 Verdict",
                                        raw_cell=cells[l0_vd_idx],
                                        json_verdict=l0_cmp.get("verdict"),
                                    )
                            else:
                                # Underpowered (n_clean < 2): no comparison dict in JSON
                                if l0_cp_idx is not None:
                                    c_cp = _strip_md_formatting(cells[l0_cp_idx]).lower()
                                    if re.search(r"[+-]?\d+\.\d+", c_cp) or (
                                        not c_cp.startswith("n<2") and not _is_explicit_md_na(c_cp)
                                    ):
                                        violations.append(
                                            f"[SSOT] {rel}:{lineno}: fabricated Strict-L0 Cand PR "
                                            f"{cells[l0_cp_idx]!r} for '{sname}' (underpowered n<2)"
                                        )
                                if l0_dp_idx is not None and not _is_explicit_md_na(
                                    _strip_md_formatting(cells[l0_dp_idx])
                                ):
                                    violations.append(
                                        f"[SSOT] {rel}:{lineno}: fabricated Strict-L0 delta_pr_auc "
                                        f"{cells[l0_dp_idx]!r} for '{sname}' (underpowered n<2)"
                                    )
                                if l0_p1_idx is not None and not _is_explicit_md_na(
                                    _strip_md_formatting(cells[l0_p1_idx])
                                ):
                                    violations.append(
                                        f"[SSOT] {rel}:{lineno}: fabricated Strict-L0 p_1sided "
                                        f"{cells[l0_p1_idx]!r} for '{sname}' (underpowered n<2)"
                                    )
                                if l0_inf_idx is not None:
                                    _check_ssot_inf_pair_cell(
                                        violations,
                                        rel=rel,
                                        lineno=lineno,
                                        entity=sname,
                                        metric_label="Strict-L0 Inf?",
                                        raw_cell=cells[l0_inf_idx],
                                        exp_holm_inf=True,
                                        exp_global_inf=True,
                                    )
                                if l0_vd_idx is not None:
                                    _check_ssot_verdict_cell(
                                        violations,
                                        rel=rel,
                                        lineno=lineno,
                                        entity=sname,
                                        metric_label="Strict-L0 Verdict",
                                        raw_cell=cells[l0_vd_idx],
                                        json_verdict="UNDERPOWERED",
                                    )
                        i += 1
                    continue

                # 4. Full Paired Comparison Tables (*_tier1_comparisons.json)
                cand_cmp_idx = next((idx for idx, h in enumerate(headers) if h in ("candidate", "solver")), None)
                base_cmp_idx = next((idx for idx, h in enumerate(headers) if "comparison baseline" in h), None)
                cmp_dpr_idx = next(
                    (idx for idx, h in enumerate(headers) if "δpr-auc" in h or "delta_pr_auc" in h),
                    None,
                )
                cmp_verdict_idx = next((idx for idx, h in enumerate(headers) if h.startswith("verdict")), None)
                if (
                    paradigm_key is not None
                    and comp_families
                    and cmp_dpr_idx is not None
                    and cmp_verdict_idx is not None
                    and (cand_cmp_idx is not None or base_cmp_idx is not None)
                ):
                    matched_full_cmp_tables += 1
                    p1_idx = next((idx for idx, h in enumerate(headers) if h == "p_1sided"), None)
                    ph_idx = next(
                        (
                            idx
                            for idx, h in enumerate(headers)
                            if h.startswith("p_holm") and "global" not in h and "vs " not in h
                        ),
                        None,
                    )
                    phg_idx = next((idx for idx, h in enumerate(headers) if "p_holm_global" in h), None)
                    rrb_idx = next((idx for idx, h in enumerate(headers) if h == "r_rb"), None)
                    bca_idx = next((idx for idx, h in enumerate(headers) if "bca" in h and "ci" in h), None)
                    dau_idx = next((idx for idx, h in enumerate(headers) if "δauroc" in h or "delta_auroc" in h), None)
                    ipw_idx = next((idx for idx, h in enumerate(headers) if "ipw" in h), None)
                    prev_idx = next((idx for idx, h in enumerate(headers) if h == "prev-np"), None)
                    bay_idx = next((idx for idx, h in enumerate(headers) if "bay" in h and "p(c>b)" in h), None)
                    base_pr_idx = next((idx for idx, h in enumerate(headers) if h == "base pr-auc"), None)
                    cand_pr_idx = next((idx for idx, h in enumerate(headers) if h == "cand pr-auc"), None)
                    rank1_idx = next((idx for idx, h in enumerate(headers) if "p(rank=1)" in h), None)
                    sec_idx = next(
                        (
                            idx
                            for idx, h in enumerate(headers)
                            if idx != cmp_dpr_idx and "vs " in h and ("δpr-auc" in h or "delta_pr_auc" in h)
                        ),
                        None,
                    )

                    used_cmp = [
                        c
                        for c in (
                            cand_cmp_idx,
                            base_cmp_idx,
                            base_pr_idx,
                            cand_pr_idx,
                            cmp_dpr_idx,
                            p1_idx,
                            ph_idx,
                            phg_idx,
                            rrb_idx,
                            bca_idx,
                            dau_idx,
                            ipw_idx,
                            prev_idx,
                            bay_idx,
                            rank1_idx,
                            cmp_verdict_idx,
                            sec_idx,
                        )
                        if c is not None
                    ]
                    for idx_h, raw_h in enumerate(raw_headers):
                        if idx_h not in used_cmp:
                            violations.append(
                                f"[SSOT] {rel}:{header_lineno}: unrecognized column header {raw_h!r} "
                                "in paired comparison table"
                            )
                    for req_lbl, req_i in (("p_1sided", p1_idx), ("p_Holm", ph_idx)):
                        if req_i is None:
                            violations.append(
                                f"[SSOT] {rel}:{header_lineno}: missing required '{req_lbl}' column "
                                "in paired comparison table"
                            )
                    min_cols = max(used_cmp) + 1

                    # Resolve primary & secondary baselines for candidate-per-row Layout A
                    primary_base: str | None = None
                    secondary_base: str | None = None
                    if cand_cmp_idx is not None:
                        m_b1 = re.search(r"\bvs\s+([A-Za-z0-9_.-]+)", headers[cmp_dpr_idx])
                        if m_b1 and m_b1.group(1) in comp_families:
                            primary_base = m_b1.group(1)
                        else:
                            for cand_b in comp_families:
                                if re.search(rf"(?<![A-Za-z0-9_]){re.escape(cand_b)}(?![A-Za-z0-9_])", current_heading):
                                    primary_base = cand_b
                                    break
                        if primary_base is None:
                            violations.append(
                                f"[SSOT] {rel}:{header_lineno}: could not resolve comparison baseline for table "
                                f"(header={raw_headers[cmp_dpr_idx]!r}, available={sorted(comp_families)})"
                            )
                        if sec_idx is not None:
                            m_b2 = re.search(r"\bvs\s+([A-Za-z0-9_.-]+)", headers[sec_idx])
                            if m_b2 and m_b2.group(1) in comp_families:
                                secondary_base = m_b2.group(1)
                            else:
                                violations.append(
                                    f"[SSOT] {rel}:{header_lineno}: could not resolve secondary comparison baseline "
                                    f"from header {raw_headers[sec_idx]!r}"
                                )

                    table_seen_cmp_keys: set[str] = set()
                    while i < len(lines) and lines[i].strip().startswith("|"):
                        lineno = i + 1
                        cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                        if len(cells) < min_cols:
                            violations.append(
                                f"[SSOT] {rel}:{lineno}: truncated paired comparison table row "
                                f"({len(cells)} column(s), expected >= {min_cols})"
                            )
                            i += 1
                            continue

                        if base_cmp_idx is not None:
                            # Layout B (quantum.md): baseline-per-row
                            row_base = _extract_table_solver_name(cells[base_cmp_idx])
                            if row_base in table_seen_cmp_keys:
                                violations.append(
                                    f"[SSOT] {rel}:{lineno}: duplicate baseline row '{row_base}' in comparison table"
                                )
                                i += 1
                                continue
                            table_seen_cmp_keys.add(row_base)
                            fam = comp_families.get(row_base)
                            if fam is None or not fam["comparisons"]:
                                violations.append(
                                    f"[SSOT] {rel}:{lineno}: comparison baseline '{row_base}' not found in "
                                    f"{paradigm_key}_tier1_comparisons.json"
                                )
                                i += 1
                                continue
                            row_cand, comp = next(iter(fam["comparisons"].items()))
                            entity_lbl = f"{row_cand} vs {row_base}"
                            seen_full_cmp_pairs.add((row_base, row_cand))
                        else:
                            assert cand_cmp_idx is not None
                            row_cand = _extract_table_solver_name(cells[cand_cmp_idx])
                            if row_cand in table_seen_cmp_keys:
                                violations.append(
                                    f"[SSOT] {rel}:{lineno}: duplicate candidate row '{row_cand}' in comparison table"
                                )
                                i += 1
                                continue
                            table_seen_cmp_keys.add(row_cand)
                            if primary_base is None:
                                i += 1
                                continue
                            fam = comp_families[primary_base]
                            comp = fam["comparisons"].get(row_cand)
                            if comp is None:
                                violations.append(
                                    f"[SSOT] {rel}:{lineno}: candidate '{row_cand}' not found in "
                                    f"{paradigm_key}_tier1_comparisons.json (baseline '{primary_base}')"
                                )
                                i += 1
                                continue
                            row_base = primary_base
                            entity_lbl = f"{row_cand} vs {row_base}"
                            seen_full_cmp_pairs.add((row_base, row_cand))

                        pr_gate = comp.get("pr_auc_gate") or {}
                        bay = comp.get("bayesian_signed_rank")
                        if base_pr_idx is not None:
                            _check_ssot_scalar_cell(
                                violations,
                                rel=rel,
                                lineno=lineno,
                                entity=entity_lbl,
                                metric_label="Base PR-AUC",
                                raw_cell=cells[base_pr_idx],
                                json_val=comp.get("mean_pr_auc_baseline"),
                            )
                        if cand_pr_idx is not None:
                            _check_ssot_scalar_cell(
                                violations,
                                rel=rel,
                                lineno=lineno,
                                entity=entity_lbl,
                                metric_label="Cand PR-AUC",
                                raw_cell=cells[cand_pr_idx],
                                json_val=comp.get("mean_pr_auc_candidate"),
                            )
                        _check_ssot_scalar_cell(
                            violations,
                            rel=rel,
                            lineno=lineno,
                            entity=entity_lbl,
                            metric_label="delta_pr_auc",
                            raw_cell=cells[cmp_dpr_idx],
                            json_val=comp.get("delta_pr_auc"),
                        )
                        if p1_idx is not None:
                            _check_ssot_scalar_cell(
                                violations,
                                rel=rel,
                                lineno=lineno,
                                entity=entity_lbl,
                                metric_label="p_1sided",
                                raw_cell=cells[p1_idx],
                                json_val=pr_gate.get("p_one_sided_greater"),
                            )
                        if ph_idx is not None:
                            _check_ssot_scalar_cell(
                                violations,
                                rel=rel,
                                lineno=lineno,
                                entity=entity_lbl,
                                metric_label="p_Holm",
                                raw_cell=cells[ph_idx],
                                json_val=pr_gate.get("p_holm"),
                            )
                        if phg_idx is not None:
                            _check_ssot_scalar_cell(
                                violations,
                                rel=rel,
                                lineno=lineno,
                                entity=entity_lbl,
                                metric_label="p_Holm_global",
                                raw_cell=cells[phg_idx],
                                json_val=pr_gate.get("p_holm_global"),
                            )
                        if rrb_idx is not None:
                            _check_ssot_scalar_cell(
                                violations,
                                rel=rel,
                                lineno=lineno,
                                entity=entity_lbl,
                                metric_label="r_rb",
                                raw_cell=cells[rrb_idx],
                                json_val=pr_gate.get("r_rb"),
                            )
                        if bca_idx is not None:
                            _check_ssot_bca_ci_cell(
                                violations,
                                rel=rel,
                                lineno=lineno,
                                entity=entity_lbl,
                                raw_cell=cells[bca_idx],
                                json_ci=pr_gate.get("bca_ci"),
                            )
                        if dau_idx is not None:
                            _check_ssot_scalar_cell(
                                violations,
                                rel=rel,
                                lineno=lineno,
                                entity=entity_lbl,
                                metric_label="delta_auroc",
                                raw_cell=cells[dau_idx],
                                json_val=comp.get("delta_auroc"),
                            )
                        if ipw_idx is not None:
                            _check_ssot_scalar_cell(
                                violations,
                                rel=rel,
                                lineno=lineno,
                                entity=entity_lbl,
                                metric_label="ipw_mean_diff",
                                raw_cell=cells[ipw_idx],
                                json_val=pr_gate.get("ipw_mean_diff"),
                            )
                        if prev_idx is not None:
                            _check_ssot_bool_cell(
                                violations,
                                rel=rel,
                                lineno=lineno,
                                entity=entity_lbl,
                                metric_label="Prev-NP",
                                raw_cell=cells[prev_idx],
                                json_val=comp.get("prevalence_neutral_pass"),
                            )
                        if bay_idx is not None:
                            bay_dict = bay if isinstance(bay, dict) else {}
                            _check_ssot_scalar_cell(
                                violations,
                                rel=rel,
                                lineno=lineno,
                                entity=entity_lbl,
                                metric_label="Bay P(C>B)",
                                raw_cell=cells[bay_idx],
                                json_val=bay_dict.get("p_candidate_greater"),
                                occurrence=0,
                            )
                            if "p(b>c)" in headers[bay_idx]:
                                _check_ssot_scalar_cell(
                                    violations,
                                    rel=rel,
                                    lineno=lineno,
                                    entity=entity_lbl,
                                    metric_label="Bay P(B>C)",
                                    raw_cell=cells[bay_idx],
                                    json_val=bay_dict.get("p_baseline_greater"),
                                    occurrence=1,
                                )
                            elif len(re.findall(r"[+-]?\d+\.\d+", _strip_md_formatting(cells[bay_idx]))) >= 2:
                                violations.append(
                                    f"[SSOT] {rel}:{lineno}: unexpected extra Bayesian token in "
                                    f"{cells[bay_idx]!r} for '{entity_lbl}' (header omits P(B>C))"
                                )
                        if rank1_idx is not None:
                            r1_map = fam.get("rank1_stability") or {}
                            _check_ssot_scalar_cell(
                                violations,
                                rel=rel,
                                lineno=lineno,
                                entity=entity_lbl,
                                metric_label="P(rank=1)",
                                raw_cell=cells[rank1_idx],
                                json_val=r1_map.get(row_cand),
                            )
                        _check_ssot_verdict_cell(
                            violations,
                            rel=rel,
                            lineno=lineno,
                            entity=entity_lbl,
                            metric_label="Verdict",
                            raw_cell=cells[cmp_verdict_idx],
                            json_verdict=comp.get("verdict"),
                        )
                        if sec_idx is not None and secondary_base is not None:
                            sec_fam = comp_families[secondary_base]
                            if row_cand == secondary_base:
                                _check_ssot_secondary_cmp_cell(
                                    violations,
                                    rel=rel,
                                    lineno=lineno,
                                    entity=row_cand,
                                    base_label=secondary_base,
                                    raw_cell=cells[sec_idx],
                                    comp=None,
                                )
                            else:
                                sec_comp = sec_fam["comparisons"].get(row_cand)
                                if sec_comp is None:
                                    violations.append(
                                        f"[SSOT] {rel}:{lineno}: candidate '{row_cand}' not found in "
                                        f"{paradigm_key}_tier1_comparisons.json (baseline '{secondary_base}')"
                                    )
                                else:
                                    seen_full_cmp_pairs.add((secondary_base, row_cand))
                                    _check_ssot_secondary_cmp_cell(
                                        violations,
                                        rel=rel,
                                        lineno=lineno,
                                        entity=row_cand,
                                        base_label=secondary_base,
                                        raw_cell=cells[sec_idx],
                                        comp=sec_comp,
                                    )
                        i += 1
                    continue

                # 5. Synthetic R1->R2 / R1->R3 ablations & aux_rigid_negatives specificity table
                r2_idx = next((idx for idx, h in enumerate(headers) if "r1->r2" in h or "r1→r2" in h), None)
                r3_idx = next((idx for idx, h in enumerate(headers) if "r1->r3" in h or "r1→r3" in h), None)
                z_idx = next((idx for idx, h in enumerate(headers) if h == "z_spatial"), None)
                z_sr_idx = next(
                    (
                        idx
                        for idx, h in enumerate(headers)
                        if "size-resid" in h
                        and re.search(r"\bz(?:_spatial)?\b", h)
                        and not any(tok in h for tok in ("h*_ann", "h_ann", "h*"))
                    ),
                    None,
                )
                h_idx = next((idx for idx, h in enumerate(headers) if h == "h*_ann"), None)
                h_sr_idx = next((idx for idx, h in enumerate(headers) if "size-resid" in h and "h*" in h), None)
                far_idx = next((idx for idx, h in enumerate(headers) if "adaptive far" in h), None)
                far_ann_idx = next((idx for idx, h in enumerate(headers) if "annular far" in h), None)
                psd_idx = next((idx for idx, h in enumerate(headers) if "pseudo-seed" in h), None)

                has_abl_cols = (r2_idx is not None and bool(r2_lookup)) or (r3_idx is not None and bool(r3_lookup))
                has_sp_cols = bool(sp_lookup) and any(
                    c is not None for c in (z_idx, z_sr_idx, h_idx, h_sr_idx, far_idx, far_ann_idx)
                )
                if paradigm_key is not None and solver_idx is not None and (has_abl_cols or has_sp_cols):
                    if r2_idx is not None and r2_lookup:
                        matched_r2_tables += 1
                    if r3_idx is not None and r3_lookup:
                        matched_r3_tables += 1
                    if has_sp_cols:
                        matched_sp_tables += 1
                    used_cols = [
                        c
                        for c in (
                            solver_idx,
                            r2_idx if r2_lookup else None,
                            r3_idx if r3_lookup else None,
                            z_idx if has_sp_cols else None,
                            z_sr_idx if has_sp_cols else None,
                            h_idx if has_sp_cols else None,
                            h_sr_idx if has_sp_cols else None,
                            far_idx if has_sp_cols else None,
                            far_ann_idx if has_sp_cols else None,
                            psd_idx if has_sp_cols else None,
                        )
                        if c is not None
                    ]
                    known_sp_cols = set(used_cols)
                    sp_meta_headers = {"r3 policy", "r3", "track"}
                    for idx_h, (raw_h, norm_h) in enumerate(zip(raw_headers, headers)):
                        if idx_h in known_sp_cols or norm_h in sp_meta_headers:
                            continue
                        violations.append(
                            f"[SSOT] {rel}:{header_lineno}: unrecognized column header {raw_h!r} "
                            "in ablation/specificity table (possible renamed metric header)"
                        )
                    if has_sp_cols:
                        sp_rows_all = list(sp_lookup.values())
                        required_sp_specs = (
                            ("z_spatial_sep_auroc", z_idx),
                            ("size_residualized_sep_auroc", z_sr_idx),
                            ("h_star_annular_sep_auroc", h_idx),
                            ("h_star_annular_size_residualized_sep_auroc", h_sr_idx),
                            ("adaptive_far", far_idx),
                            ("adaptive_far_annular", far_ann_idx),
                        )
                        for jkey, col_i in required_sp_specs:
                            if col_i is None and any(r.get(jkey) is not None for r in sp_rows_all):
                                violations.append(
                                    f"[SSOT] {rel}:{header_lineno}: missing required specificity column for '{jkey}'"
                                )
                        if psd_idx is None and any(
                            isinstance(r.get("pseudo_seed_diagnostic"), dict) for r in sp_rows_all
                        ):
                            violations.append(
                                f"[SSOT] {rel}:{header_lineno}: missing required specificity column "
                                "for 'pseudo_seed_diagnostic'"
                            )
                    min_cols = max(used_cols) + 1
                    table_seen_sp_solvers: set[str] = set()
                    while i < len(lines) and lines[i].strip().startswith("|"):
                        lineno = i + 1
                        cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                        if len(cells) < min_cols:
                            violations.append(
                                f"[SSOT] {rel}:{lineno}: truncated ablation/specificity table row "
                                f"({len(cells)} column(s), expected >= {min_cols})"
                            )
                            i += 1
                            continue
                        sname = _extract_table_solver_name(cells[solver_idx])
                        if sname in table_seen_sp_solvers:
                            violations.append(
                                f"[SSOT] {rel}:{lineno}: duplicate solver row '{sname}' in ablation/specificity table"
                            )
                            i += 1
                            continue
                        table_seen_sp_solvers.add(sname)
                        if r2_idx is not None and r2_lookup:
                            if sname not in r2_lookup:
                                violations.append(
                                    f"[SSOT] {rel}:{lineno}: solver '{sname}' not found in "
                                    f"{paradigm_key}_tier1_ablations.json (r1_to_r2_ablation)"
                                )
                            else:
                                seen_r2.add(sname)
                                _check_ssot_ablation_cell(
                                    violations,
                                    rel=rel,
                                    lineno=lineno,
                                    sname=sname,
                                    prefix="r2",
                                    raw_cell=cells[r2_idx],
                                    abl_row=r2_lookup[sname],
                                )
                        if r3_idx is not None and r3_lookup:
                            if sname not in r3_lookup:
                                violations.append(
                                    f"[SSOT] {rel}:{lineno}: solver '{sname}' not found in "
                                    f"{paradigm_key}_tier1_ablations.json (r1_to_r3_ablation)"
                                )
                            else:
                                seen_r3.add(sname)
                                _check_ssot_ablation_cell(
                                    violations,
                                    rel=rel,
                                    lineno=lineno,
                                    sname=sname,
                                    prefix="r3",
                                    raw_cell=cells[r3_idx],
                                    abl_row=r3_lookup[sname],
                                )
                        if has_sp_cols:
                            if sname not in sp_lookup:
                                violations.append(
                                    f"[SSOT] {rel}:{lineno}: solver '{sname}' not found in "
                                    f"{paradigm_key}_aux_rigid_specificity.json"
                                )
                            else:
                                seen_sp.add(sname)
                                sp_row = sp_lookup[sname]
                                if z_idx is not None:
                                    _check_ssot_scalar_cell(
                                        violations,
                                        rel=rel,
                                        lineno=lineno,
                                        entity=sname,
                                        metric_label="Z_spatial",
                                        raw_cell=cells[z_idx],
                                        json_val=sp_row.get("z_spatial_sep_auroc"),
                                    )
                                if z_sr_idx is not None:
                                    _check_ssot_scalar_cell(
                                        violations,
                                        rel=rel,
                                        lineno=lineno,
                                        entity=sname,
                                        metric_label="Size-Resid Z",
                                        raw_cell=cells[z_sr_idx],
                                        json_val=sp_row.get("size_residualized_sep_auroc"),
                                    )
                                if h_idx is not None:
                                    _check_ssot_scalar_cell(
                                        violations,
                                        rel=rel,
                                        lineno=lineno,
                                        entity=sname,
                                        metric_label="H*_ann",
                                        raw_cell=cells[h_idx],
                                        json_val=sp_row.get("h_star_annular_sep_auroc"),
                                    )
                                if h_sr_idx is not None:
                                    _check_ssot_scalar_cell(
                                        violations,
                                        rel=rel,
                                        lineno=lineno,
                                        entity=sname,
                                        metric_label="Size-Resid H*_ann",
                                        raw_cell=cells[h_sr_idx],
                                        json_val=sp_row.get("h_star_annular_size_residualized_sep_auroc"),
                                    )
                                if far_idx is not None:
                                    _check_ssot_far_cell(
                                        violations,
                                        rel=rel,
                                        lineno=lineno,
                                        sname=sname,
                                        metric_label="Adaptive FAR",
                                        raw_cell=cells[far_idx],
                                        json_far=sp_row.get("adaptive_far"),
                                        json_count=sp_row.get("n_false_alarms"),
                                        json_neg_total=sp_row.get("n_negative_total"),
                                    )
                                if far_ann_idx is not None:
                                    _check_ssot_far_cell(
                                        violations,
                                        rel=rel,
                                        lineno=lineno,
                                        sname=sname,
                                        metric_label="Annular FAR",
                                        raw_cell=cells[far_ann_idx],
                                        json_far=sp_row.get("adaptive_far_annular"),
                                        json_count=sp_row.get("n_false_alarms_annular"),
                                        json_neg_total=sp_row.get("n_negative_total"),
                                    )
                                if psd_idx is not None:
                                    _check_ssot_pseudo_seed_cell(
                                        violations,
                                        rel=rel,
                                        lineno=lineno,
                                        sname=sname,
                                        raw_cell=cells[psd_idx],
                                        psd=sp_row.get("pseudo_seed_diagnostic"),
                                    )
                        i += 1
                    continue

                while i < len(lines) and lines[i].strip().startswith("|"):
                    i += 1
                continue
            i += 1

        # Post-file presence & row-completeness assertions (prevents silent-skip header renames & row deletions)
        if paradigm_key is None:
            if active_lookup:
                if matched_tier1_tables == 0:
                    violations.append(
                        f"[SSOT] {rel}:1: missing expected executive tier1_dev leaderboard table "
                        "(check table headers: Solver, PR-AUC, AUROC, max-JI@5, Top-5)"
                    )
                elif not seen_tier1_active:
                    violations.append(
                        f"[SSOT] {rel}:1: executive tier1_dev leaderboard table has no valid solver data rows"
                    )
            if champions_pairs:
                if matched_champions_tables == 0:
                    violations.append(
                        f"[SSOT] {rel}:1: missing expected cross-paradigm champions head-to-head table "
                        "matching cross_paradigm_tier1_champions.json"
                    )
                else:
                    for missing_pair in sorted(set(champions_pairs) - seen_champion_pairs):
                        violations.append(
                            f"[SSOT] {rel}:1: champion pair '{missing_pair}' from cross_paradigm_tier1_champions.json "
                            "is missing from champions head-to-head table"
                        )
        else:
            if active_lookup:
                if matched_tier1_tables == 0:
                    violations.append(
                        f"[SSOT] {rel}:1: missing expected primary tier1_dev leaderboard table "
                        f"matching {paradigm_key}_tier1_summary.json"
                    )
                else:
                    for missing_s in sorted(set(active_lookup) - seen_tier1_active):
                        violations.append(
                            f"[SSOT] {rel}:1: solver '{missing_s}' present in {paradigm_key}_tier1_summary.json "
                            "is missing from primary tier1_dev leaderboard table(s)"
                        )
            if ablation_lookup:
                if matched_ablation_leaderboards == 0:
                    violations.append(
                        f"[SSOT] {rel}:1: missing expected quarantined ablation leaderboard table "
                        f"matching {paradigm_key}_tier1_summary.json (ablation_solvers)"
                    )
                else:
                    for missing_a in sorted(set(ablation_lookup) - seen_tier1_ablation):
                        violations.append(
                            f"[SSOT] {rel}:1: ablation solver '{missing_a}' present in "
                            f"{paradigm_key}_tier1_summary.json is missing from ablation leaderboard table"
                        )
            if comp_families:
                if matched_full_cmp_tables == 0:
                    violations.append(
                        f"[SSOT] {rel}:1: missing expected paired comparison table(s) "
                        f"matching {paradigm_key}_tier1_comparisons.json"
                    )
                else:
                    for base_name, fam in sorted(comp_families.items()):
                        for cand_name in sorted(fam["comparisons"]):
                            if (base_name, cand_name) not in seen_full_cmp_pairs and (
                                cand_name,
                                base_name,
                            ) not in seen_full_cmp_pairs:
                                violations.append(
                                    f"[SSOT] {rel}:1: paired comparison '{cand_name}' vs '{base_name}' from "
                                    f"{paradigm_key}_tier1_comparisons.json is missing from comparison table(s)"
                                )
            if leakage_l2_lookup:
                if matched_leakage_cmp_tables == 0:
                    violations.append(
                        f"[SSOT] {rel}:1: missing expected zero-leakage paired comparison table "
                        f"matching {paradigm_key}_tier1_leakage_comparisons.json"
                    )
                else:
                    for missing_lk in sorted(set(leakage_l2_lookup) - seen_leakage_cmp):
                        violations.append(
                            f"[SSOT] {rel}:1: solver '{missing_lk}' present in "
                            f"{paradigm_key}_tier1_leakage_comparisons.json is missing from zero-leakage table"
                        )
            if kinase_lookup:
                if matched_kinase_tables == 0:
                    violations.append(
                        f"[SSOT] {rel}:1: missing expected aux_kinase_allostery table "
                        f"matching {paradigm_key}_aux_kinase_summary.json"
                    )
                else:
                    for missing_k in sorted(set(kinase_lookup) - seen_kinase):
                        violations.append(
                            f"[SSOT] {rel}:1: solver '{missing_k}' present in {paradigm_key}_aux_kinase_summary.json "
                            "is missing from aux_kinase_allostery table"
                        )
            if r2_lookup:
                if matched_r2_tables == 0:
                    violations.append(
                        f"[SSOT] {rel}:1: missing expected R1->R2 ablation table "
                        f"matching {paradigm_key}_tier1_ablations.json"
                    )
                else:
                    for missing_r2 in sorted(set(r2_lookup) - seen_r2):
                        violations.append(
                            f"[SSOT] {rel}:1: solver '{missing_r2}' present in {paradigm_key}_tier1_ablations.json "
                            "(r1_to_r2_ablation) is missing from ablation table"
                        )
            if r3_lookup:
                if matched_r3_tables == 0:
                    violations.append(
                        f"[SSOT] {rel}:1: missing expected R1->R3 ablation table "
                        f"matching {paradigm_key}_tier1_ablations.json"
                    )
                else:
                    for missing_r3 in sorted(set(r3_lookup) - seen_r3):
                        violations.append(
                            f"[SSOT] {rel}:1: solver '{missing_r3}' present in {paradigm_key}_tier1_ablations.json "
                            "(r1_to_r3_ablation) is missing from ablation table"
                        )
            if sp_lookup:
                if matched_sp_tables == 0:
                    violations.append(
                        f"[SSOT] {rel}:1: missing expected aux_rigid_negatives specificity table "
                        f"matching {paradigm_key}_aux_rigid_specificity.json"
                    )
                else:
                    for missing_sp in sorted(set(sp_lookup) - seen_sp):
                        violations.append(
                            f"[SSOT] {rel}:1: solver '{missing_sp}' present in "
                            f"{paradigm_key}_aux_rigid_specificity.json is missing from specificity table"
                        )

    return violations


def _normalize_bib_title(raw_title: str) -> str:
    """Normalize a BibTeX title value for duplicate and retraction detection."""
    cleaned = raw_title.replace("\\\\", " ")
    cleaned = re.sub(r"\\[-/'\"~^=`.!@,;:]", "", cleaned)

    def _replace_tex_macro(match: re.Match[str]) -> str:
        name = match.group(1)
        if name in TEX_LATIN_LETTER_MACROS:
            return TEX_LATIN_LETTER_MACROS[name]
        low = name.lower()
        if low in TEX_GREEK_MACROS:
            return f" {low} "
        return ""

    cleaned = re.sub(r"\\([a-zA-Z]+)\*?", _replace_tex_macro, cleaned)
    cleaned = re.sub(r"[{}]", "", cleaned)
    cleaned = re.sub(r"[^a-z0-9]+", " ", cleaned.lower()).strip()
    return cleaned


def _unwrap_bib_value(raw_val: str) -> str:
    """Strip balanced outer ``{...}`` or ``\"...\"`` wrappers from a BibTeX field value."""
    s = raw_val.strip()
    while len(s) >= 2 and ((s[0] == "{" and s[-1] == "}") or (s[0] == '"' and s[-1] == '"')):
        if s[0] == "{":
            # Only unwrap if the opening brace matches the very last closing brace.
            depth = 0
            matches_end = True
            for idx, ch in enumerate(s):
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0 and idx != len(s) - 1:
                        matches_end = False
                        break
            if not matches_end or depth != 0:
                break
        s = s[1:-1].strip()
    return s


def _parse_bibtex_fields_body(
    body: str,
    *,
    start_line: int,
    duplicate_fields: list[tuple[str, int, int, str]] | None = None,
    syntax_errors: list[tuple[int, str]] | None = None,
) -> dict[str, tuple[int, str]]:
    """Parse ``field = value`` pairs from a BibTeX entry body (single-line or multi-line).

    Flags missing commas between adjacent fields (multiple top-level ``=`` assignments or
    unexpected unconcatenated tokens following a closed braced/quoted value).
    """
    fields: dict[str, tuple[int, str]] = {}
    cur_line = start_line
    brace_depth = 0
    in_quote = False
    quote_open_line: int | None = None
    escaped = False
    chunk_chars: list[str] = []
    chunk_line: int | None = None
    top_eq_count = 0
    extra_eq_line: int | None = None
    value_closed = False
    expecting_concat_value = False
    trailing_token_line: int | None = None

    def _flush() -> None:
        nonlocal chunk_chars, chunk_line, top_eq_count, extra_eq_line
        nonlocal value_closed, expecting_concat_value, trailing_token_line
        nonlocal in_quote, quote_open_line
        raw = "".join(chunk_chars)
        collapsed = " ".join(raw.split())
        if collapsed:
            fline = chunk_line if chunk_line is not None else start_line
            if in_quote:
                if syntax_errors is not None:
                    syntax_errors.append(
                        (
                            quote_open_line if quote_open_line is not None else fline,
                            f"unclosed double quote '\"' in field value ({collapsed[:80]!r})",
                        )
                    )
            elif top_eq_count > 1:
                if syntax_errors is not None:
                    syntax_errors.append(
                        (
                            extra_eq_line if extra_eq_line is not None else fline,
                            f"missing trailing comma between fields (merged chunk: {collapsed[:80]!r})",
                        )
                    )
            elif trailing_token_line is not None:
                if syntax_errors is not None:
                    syntax_errors.append(
                        (
                            trailing_token_line,
                            f"unexpected trailing token after field value (possible missing comma: {collapsed[:80]!r})",
                        )
                    )
            else:
                fm = BIBTEX_FIELD_RE.match(collapsed)
                if fm:
                    fname = fm.group(1).lower()
                    fval = fm.group(2).rstrip(",").strip()
                    if fname in fields:
                        if duplicate_fields is not None:
                            duplicate_fields.append((fname, fline, fields[fname][0], fval))
                    else:
                        fields[fname] = (fline, fval)
                elif syntax_errors is not None and not collapsed.startswith("%"):
                    syntax_errors.append(
                        (fline, f"malformed field entry (expected 'field = value': {collapsed[:80]!r})")
                    )
        chunk_chars = []
        chunk_line = None
        top_eq_count = 0
        extra_eq_line = None
        value_closed = False
        expecting_concat_value = False
        trailing_token_line = None
        in_quote = False
        quote_open_line = None

    for ch in body:
        if chunk_line is None and not ch.isspace():
            chunk_line = cur_line
        if ch == "\n":
            cur_line += 1
        if escaped:
            chunk_chars.append(ch)
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            chunk_chars.append(ch)
            continue
        if ch == "{":
            if brace_depth == 0 and not in_quote and top_eq_count == 1:
                if value_closed and not expecting_concat_value and trailing_token_line is None:
                    trailing_token_line = cur_line
                value_closed = False
                expecting_concat_value = False
            brace_depth += 1
            chunk_chars.append(ch)
        elif ch == "}":
            brace_depth = max(0, brace_depth - 1)
            if brace_depth == 0 and not in_quote and top_eq_count == 1:
                value_closed = True
            chunk_chars.append(ch)
        elif ch == '"' and brace_depth == 0:
            if not in_quote:
                quote_open_line = cur_line
                if top_eq_count == 1:
                    if value_closed and not expecting_concat_value and trailing_token_line is None:
                        trailing_token_line = cur_line
                    value_closed = False
                    expecting_concat_value = False
            else:
                quote_open_line = None
                if top_eq_count == 1:
                    value_closed = True
            in_quote = not in_quote
            chunk_chars.append(ch)
        elif ch == "," and brace_depth == 0 and not in_quote:
            _flush()
        else:
            if brace_depth == 0 and not in_quote:
                if ch == "=":
                    top_eq_count += 1
                    if top_eq_count == 2 and extra_eq_line is None:
                        extra_eq_line = cur_line
                elif top_eq_count == 1 and value_closed and not ch.isspace():
                    if ch == "#":
                        expecting_concat_value = True
                        value_closed = False
                    elif not expecting_concat_value and trailing_token_line is None:
                        trailing_token_line = cur_line
            chunk_chars.append(ch)

    _flush()
    return fields


def _scan_bibtex_block_end(
    text: str,
    start_idx: int,
    opener: str,
    lineno: int,
) -> tuple[int, int, str | None]:
    """Scan a BibTeX ``{...}`` or ``(...)`` block from ``start_idx`` to its matching closing delimiter."""
    n = len(text)
    j = start_idx
    escaped = False
    if opener == "{":
        entry_depth = 1
        while j < n and entry_depth > 0:
            c = text[j]
            if c == "\n":
                lineno += 1
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == "{":
                entry_depth += 1
            elif c == "}":
                entry_depth -= 1
                if entry_depth == 0:
                    break
            j += 1
        if entry_depth != 0:
            return (
                j,
                lineno,
                f"[BIB] docs/references.bib:1: unbalanced braces in BibTeX (unclosed '{{' count: {entry_depth})",
            )
        return j, lineno, None

    paren_depth = 1
    brace_depth = 0
    in_quote = False
    while j < n and paren_depth > 0:
        c = text[j]
        if c == "\n":
            lineno += 1
        if escaped:
            escaped = False
        elif c == "\\":
            escaped = True
        elif c == "{":
            brace_depth += 1
        elif c == "}":
            if brace_depth == 0:
                return j, lineno, f"[BIB] docs/references.bib:{lineno}: unmatched closing brace '}}' in BibTeX"
            brace_depth -= 1
        elif c == '"' and brace_depth == 0:
            in_quote = not in_quote
        elif c == "(" and brace_depth == 0 and not in_quote:
            paren_depth += 1
        elif c == ")" and brace_depth == 0 and not in_quote:
            paren_depth -= 1
            if paren_depth == 0:
                break
        j += 1
    if brace_depth != 0:
        return (
            j,
            lineno,
            f"[BIB] docs/references.bib:1: unbalanced braces in BibTeX (unclosed '{{' count: {brace_depth})",
        )
    if in_quote:
        return (
            j,
            lineno,
            f"[BIB] docs/references.bib:{lineno}: unclosed double quote '\"' in BibTeX entry",
        )
    if paren_depth != 0:
        return (
            j,
            lineno,
            f"[BIB] docs/references.bib:1: unbalanced parentheses in BibTeX (unclosed '(' count: {paren_depth})",
        )
    return j, lineno, None


def _parse_bibtex_entries(text: str) -> tuple[list[dict[str, object]], list[str]]:
    """Parse top-level BibTeX entries (multi-line & single-line) with line numbers and brace checks."""
    violations: list[str] = []
    entries: list[dict[str, object]] = []
    n = len(text)
    i = 0
    lineno = 1
    depth = 0

    while i < n:
        ch = text[i]
        if depth == 0:
            if ch == "%":
                nl = text.find("\n", i)
                if nl == -1:
                    break
                lineno += 1
                i = nl + 1
                continue
            if ch == "@":
                m_start = BIBTEX_ENTRY_START_RE.match(text, i)
                if m_start:
                    raw_etype = m_start.group(1)
                    etype_low = raw_etype.lower()
                    start_opener = m_start.group(2)
                    entry_line = lineno
                    if etype_low in BIBTEX_DIRECTIVE_TYPES:
                        lineno += m_start.group(0).count("\n")
                        j, lineno, scan_err = _scan_bibtex_block_end(text, m_start.end(), start_opener, lineno)
                        if scan_err is not None:
                            violations.append(scan_err)
                            return entries, violations
                        i = j + 1
                        continue
                    m = BIBTEX_ENTRY_HEADER_RE.match(text, i)
                    if m is None:
                        snippet = " ".join(text[i : i + 60].splitlines()).strip()
                        violations.append(
                            f"[BIB] docs/references.bib:{entry_line}: malformed BibTeX entry header "
                            f"(missing comma after citation key or invalid header: {snippet!r})"
                        )
                        lineno += m_start.group(0).count("\n")
                        j, lineno, scan_err = _scan_bibtex_block_end(text, m_start.end(), start_opener, lineno)
                        if scan_err is not None:
                            violations.append(scan_err)
                            return entries, violations
                        i = j + 1
                        continue
                    etype = m.group(1).lower()
                    opener = m.group(2)
                    key = m.group(3)
                    lineno += m.group(0).count("\n")
                    body_start = m.end()
                    body_start_line = lineno
                    j, lineno, scan_err = _scan_bibtex_block_end(text, body_start, opener, lineno)
                    if scan_err is not None:
                        violations.append(scan_err)
                        return entries, violations
                    body = text[body_start:j]
                    dup_fields: list[tuple[str, int, int, str]] = []
                    field_syntax_errors: list[tuple[int, str]] = []
                    parsed_fields = _parse_bibtex_fields_body(
                        body,
                        start_line=body_start_line,
                        duplicate_fields=dup_fields,
                        syntax_errors=field_syntax_errors,
                    )
                    for err_line, err_msg in field_syntax_errors:
                        violations.append(
                            f"[BIB] docs/references.bib:{err_line}: syntax error in entry '{key}': {err_msg}"
                        )
                    for fname, dup_line, first_line, _ in dup_fields:
                        violations.append(
                            f"[BIB] docs/references.bib:{dup_line}: duplicate field '{fname}' "
                            f"in entry '{key}' (first defined at line {first_line})"
                        )
                    entries.append(
                        {
                            "type": etype,
                            "key": key,
                            "line": entry_line,
                            "fields": parsed_fields,
                            "duplicate_fields": dup_fields,
                        }
                    )
                    i = j + 1
                    continue

        if ch == "\n":
            lineno += 1
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                violations.append(f"[BIB] docs/references.bib:{lineno}: unmatched closing brace '}}' in BibTeX")
                return entries, violations
        i += 1

    if depth != 0:
        violations.append(f"[BIB] docs/references.bib:1: unbalanced braces in BibTeX (unclosed '{{' count: {depth})")
    return entries, violations


def check_canonical_bibliography(root: Path = ROOT) -> list[str]:
    """(k) Enforce strict BibTeX integrity, zero orphan keys, and 100% target-catalog DOI coverage."""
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
    bib_dois: set[str] = set()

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

        # 3. Zero pruned legacy orphan PDB keys
        if key_low in PRUNED_BIBTEX_KEYS:
            violations.append(f"[BIB] {rel}:{lineno}: pruned legacy benchmark orphan key '{key}' must be removed")

        # 4. Zero retracted entries & zero stray trailing commas in titles
        title_line, raw_title = fields.get("title", (lineno, ""))
        norm_title = _normalize_bib_title(raw_title)
        if "retracted" in key_low or "retracted" in raw_title.lower() or "retracted" in norm_title:
            violations.append(f"[BIB] {rel}:{title_line}: retracted entry '{key}' must not remain in bibliography")
        if raw_title and _unwrap_bib_value(raw_title).endswith(","):
            violations.append(f"[BIB] {rel}:{title_line}: stray trailing comma inside title field of entry '{key}'")

        dup_fields_entry: list[tuple[str, int, int, str]] = entry.get("duplicate_fields", [])  # type: ignore[assignment]
        for fname, dup_line, _, dup_val in dup_fields_entry:
            if fname == "title":
                dup_norm_title = _normalize_bib_title(dup_val)
                if "retracted" in dup_val.lower() or "retracted" in dup_norm_title:
                    violations.append(
                        f"[BIB] {rel}:{dup_line}: retracted entry '{key}' must not remain in bibliography"
                    )
                if _unwrap_bib_value(dup_val).endswith(","):
                    violations.append(
                        f"[BIB] {rel}:{dup_line}: stray trailing comma inside title field of entry '{key}'"
                    )

        # 5. Zero invalid @article with booktitle
        if etype == "article" and "booktitle" in fields:
            bt_line, _ = fields["booktitle"]
            violations.append(f"[BIB] {rel}:{bt_line}: invalid 'booktitle' field on @article entry '{key}'")

        # 6. Zero unescaped '&' in non-URL/DOI fields + collect normalized DOIs
        all_field_items: list[tuple[str, int, str]] = [(fname, flino, fval) for fname, (flino, fval) in fields.items()]
        all_field_items.extend((fname, dup_line, dup_val) for fname, dup_line, _, dup_val in dup_fields_entry)
        for fname, flino, fval in all_field_items:
            if fname == "doi":
                norm_d = _normalize_doi(fval)
                if norm_d:
                    bib_dois.add(norm_d)
            if fname in ("url", "doi", "eprint", "howpublished"):
                for m_doi in DOI_RE.finditer(fval):
                    bib_dois.add(_normalize_doi(m_doi.group(0)))
                continue
            if UNESCAPED_AMP_RE.search(fval):
                violations.append(f"[BIB] {rel}:{flino}: unescaped '&' in field '{fname}' of entry '{key}' (use '\\&')")

        # 7. Zero duplicate normalized titles
        if norm_title:
            if norm_title in seen_titles:
                prev_key, prev_line = seen_titles[norm_title]
                violations.append(
                    f"[BIB] {rel}:{title_line}: duplicate normalized title in '{key}' "
                    f"(matches '{prev_key}' at line {prev_line})"
                )
            else:
                seen_titles[norm_title] = (key, title_line)

    # 8. 100% DOI coverage of docs/background/benchmark_target_catalog.md (fail closed if catalog is missing)
    catalog_path = root / "docs" / "background" / "benchmark_target_catalog.md"
    if not catalog_path.is_file():
        violations.append(
            "[BIB] docs/background/benchmark_target_catalog.md:1: missing benchmark target catalog "
            "(cannot verify 100% DOI coverage)"
        )
    else:
        catalog_dois = _extract_catalog_dois(catalog_path)
        for missing_doi in sorted(catalog_dois - bib_dois):
            violations.append(
                f"[BIB] {rel}:1: missing DOI '{missing_doi}' cited in docs/background/benchmark_target_catalog.md"
            )

    return violations


def _expected_mirrored_test_name(src_root: Path, py_file: Path) -> str:
    """Compute canonical flat mirrored test filename ``test_[<subpkg>_]<mod>.py`` for ``py_file``."""
    rel_parts = py_file.relative_to(src_root).parts
    mod_stem = py_file.stem.lstrip("_")
    if len(rel_parts) == 1:
        return f"test_{mod_stem}.py"
    prefix = "_".join(p.lstrip("_") for p in rel_parts[:-1])
    return f"test_{prefix}_{mod_stem}.py"


def check_test_mirroring(root: Path = ROOT) -> list[str]:
    """(l) Enforce bidirectional 1-to-1 test mirroring for ``src/evalpipe``, ``src/allostery``, ``scripts``, and ``submissions``."""
    violations: list[str] = []

    mirrored_roots: tuple[tuple[str, str], ...] = (
        ("src/evalpipe", "tests/evalpipe"),
        ("src/allostery", "tests/allostery"),
        ("scripts", "tests/scripts"),
    )
    for src_rel, test_rel in mirrored_roots:
        src_dir = root / src_rel
        test_dir = root / test_rel
        expected_tests: set[str] = set()
        if src_dir.is_dir():
            for py_file in sorted(src_dir.rglob("*.py")):
                if "__pycache__" in py_file.parts or py_file.name == "__init__.py":
                    continue
                rel_src = py_file.relative_to(root).as_posix()
                if py_file.name == "conftest.py":
                    violations.append(
                        f"[MIRROR] {rel_src}:1: 'conftest.py' is forbidden inside {src_rel}/ "
                        f"(place pytest fixtures under {test_rel}/)"
                    )
                    continue
                expected_name = _expected_mirrored_test_name(src_dir, py_file)
                expected_tests.add(expected_name)
                expected = test_dir / expected_name
                if not expected.is_file():
                    rel_exp = expected.relative_to(root).as_posix()
                    violations.append(f"[MIRROR] {rel_src}:1: missing mirrored test '{rel_exp}'")

        if test_dir.is_dir():
            for test_file in sorted(test_dir.rglob("*.py")):
                if "__pycache__" in test_file.parts or test_file.name in {"__init__.py", "conftest.py"}:
                    continue
                if test_file.parent != test_dir or test_file.name not in expected_tests:
                    rel_t = test_file.relative_to(root).as_posix()
                    violations.append(
                        f"[MIRROR] {rel_t}:1: orphan test file has no mirrored source module under {src_rel}/"
                    )

    # Flag orphan Python files directly under tests/ or inside unexpected tests/<other>/ subdirs
    allowed_test_subdirs = {Path(test_rel).name for _, test_rel in mirrored_roots}
    ignored_test_caches = {"__pycache__", ".pytest_cache", ".ruff_cache"}
    tests_dir = root / "tests"
    if tests_dir.is_dir():
        for entry in sorted(tests_dir.iterdir()):
            if entry.name in ignored_test_caches:
                continue
            if entry.is_file():
                if entry.suffix == ".py" and entry.name not in {"__init__.py", "conftest.py"}:
                    rel_t = entry.relative_to(root).as_posix()
                    violations.append(
                        f"[MIRROR] {rel_t}:1: orphan test file directly under tests/ "
                        f"(place mirrored tests under tests/{{{','.join(sorted(allowed_test_subdirs))}}}/)"
                    )
            elif entry.is_dir() and entry.name not in allowed_test_subdirs:
                if entry.name.startswith("."):
                    dot_py_files = [p for p in sorted(entry.rglob("*.py")) if "__pycache__" not in p.parts]
                    for py_file in dot_py_files:
                        rel_t = py_file.relative_to(root).as_posix()
                        violations.append(
                            f"[MIRROR] {rel_t}:1: orphan test file in hidden directory tests/{entry.name}/ "
                            f"(allowed test subdirs: {sorted(allowed_test_subdirs)})"
                        )
                    continue
                py_files = [
                    p
                    for p in sorted(entry.rglob("*.py"))
                    if "__pycache__" not in p.parts and p.name not in {"__init__.py", "conftest.py"}
                ]
                if py_files:
                    for py_file in py_files:
                        rel_t = py_file.relative_to(root).as_posix()
                        violations.append(
                            f"[MIRROR] {rel_t}:1: orphan test file in unexpected directory tests/{entry.name}/ "
                            f"(allowed test subdirs: {sorted(allowed_test_subdirs)})"
                        )
                else:
                    rel_d = entry.relative_to(root).as_posix()
                    violations.append(
                        f"[MIRROR] {rel_d}/:1: unexpected test subdirectory under tests/ "
                        f"(allowed test subdirs: {sorted(allowed_test_subdirs)})"
                    )

    # 4. submissions/<name>/**/*.py <-> submissions/<name>/test_*.py (recursive + reverse orphan check)
    submissions_dir = root / "submissions"
    if submissions_dir.is_dir():
        for top_py in sorted(submissions_dir.glob("*.py")):
            if top_py.name == "__init__.py":
                continue
            rel_top = top_py.relative_to(root).as_posix()
            violations.append(
                f"[MIRROR] {rel_top}:1: top-level Python module under submissions/ must live inside a "
                "named submission directory 'submissions/<name>/'"
            )
        for sub_dir in sorted(p for p in submissions_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
            if sub_dir.name == "__pycache__":
                continue
            expected_sub_tests: set[str] = set()
            for py_file in sorted(sub_dir.rglob("*.py")):
                if "__pycache__" in py_file.parts or py_file.name in {"__init__.py", "conftest.py"}:
                    continue
                if py_file.name.startswith("test_"):
                    continue
                expected_name = _expected_mirrored_test_name(sub_dir, py_file)
                expected_sub_tests.add(expected_name)
                expected = sub_dir / expected_name
                if not expected.is_file():
                    rel_src = py_file.relative_to(root).as_posix()
                    rel_exp = expected.relative_to(root).as_posix()
                    violations.append(f"[MIRROR] {rel_src}:1: missing mirrored test '{rel_exp}'")

            for test_file in sorted(sub_dir.rglob("*.py")):
                if "__pycache__" in test_file.parts or not test_file.name.startswith("test_"):
                    continue
                if test_file.parent != sub_dir or test_file.name not in expected_sub_tests:
                    rel_t = test_file.relative_to(root).as_posix()
                    violations.append(
                        f"[MIRROR] {rel_t}:1: orphan test file has no mirrored source module under "
                        f"submissions/{sub_dir.name}/"
                    )

    return violations


def check_living_paradigm_reports(root: Path = ROOT) -> list[str]:
    """(m) Enforce all 5 required living paradigm reports under ``experiments/benchmarks/``.

    Strictly requires ``classical_physics.md``, ``traditional_ml.md``,
    ``deep_learning.md``, ``hybrid_methods.md``, and ``quantum.md`` while rejecting
    any unauthorized files (``.md`` or non-``.md``) or subdirectories under
    ``experiments/benchmarks/``. Separate exploratory logs under ``experiments/research/``
    and Architecture Decision Records under ``docs/adr/`` are explicitly permitted.
    """
    violations: list[str] = []
    bench_dir = root / "experiments" / "benchmarks"
    if not bench_dir.is_dir():
        return ["[REPORT] experiments/benchmarks/:1: missing living paradigm reports directory"]

    for fname in REQUIRED_PARADIGM_REPORTS:
        if not (bench_dir / fname).is_file():
            violations.append(f"[REPORT] experiments/benchmarks/{fname}:1: missing required living paradigm report")

    allowed = set(REQUIRED_PARADIGM_REPORTS)
    for entry in sorted(bench_dir.rglob("*")):
        if entry.parent == bench_dir and entry.name == ".gitkeep":
            continue
        rel = entry.relative_to(root).as_posix()
        if entry.is_dir():
            violations.append(
                f"[REPORT] {rel}/:1: unexpected subdirectory under experiments/benchmarks/ "
                f"(allowed files: {sorted(allowed)}; place exploratory studies in experiments/research/)"
            )
        elif entry.parent != bench_dir or entry.name not in allowed:
            violations.append(
                f"[REPORT] {rel}:1: unexpected file under experiments/benchmarks/ "
                f"(allowed: {sorted(allowed)}; place exploratory studies in experiments/research/)"
            )
    return violations


def check_research_note_frontmatter(root: Path = ROOT) -> list[str]:
    """(n) Enforce explicit valid ``Status:`` metadata line on every research note under ``experiments/research/``."""
    violations: list[str] = []
    research_dir = root / "experiments" / "research"
    if not research_dir.is_dir():
        return violations

    for md_file in sorted(research_dir.rglob("*.md")):
        if md_file == research_dir / "README.md":
            continue
        rel = md_file.relative_to(root).as_posix()
        fence_char: str | None = None
        fence_len = 0
        found_status = False
        for lineno, line in enumerate(md_file.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            fence_char, fence_len, is_fenced = _update_md_fence_state(line, fence_char, fence_len)
            if is_fenced:
                continue
            m = RESEARCH_STATUS_LINE_RE.match(line.strip())
            if m:
                found_status = True
                raw_val = m.group(1).strip()
                if len(raw_val) >= 2 and raw_val.startswith("`") and raw_val.endswith("`"):
                    raw_val = raw_val[1:-1].strip()
                if raw_val not in VALID_RESEARCH_STATUSES:
                    violations.append(
                        f"[RESEARCH] {rel}:{lineno}: invalid research note Status={raw_val!r} "
                        f"(must be one of {sorted(VALID_RESEARCH_STATUSES)})"
                    )
                break
        if not found_status:
            violations.append(
                f"[RESEARCH] {rel}:1: missing required 'Status:' metadata line "
                f"(expected one of {sorted(VALID_RESEARCH_STATUSES)})"
            )
    return violations


def run_all_checks(root: Path = ROOT, *, allow_dirty_results: bool = False) -> list[str]:
    """Run all automated 10-Factor Policy-as-Code hygiene gates and return list of violations."""
    tracked = _git_ls_files(root)
    untracked = _git_untracked_files(root)
    all_working_files = sorted(set(tracked) | set(untracked))

    violations: list[str] = []
    violations.extend(check_ast_import_isolation(root))
    violations.extend(check_private_api_isolation(root))
    violations.extend(check_git_tracking_and_size_boundary(tracked, all_working_files, root))
    violations.extend(check_forbidden_filenames(all_working_files))
    violations.extend(check_markdown_links(all_working_files, root))
    violations.extend(check_stale_references(all_working_files, root))
    violations.extend(check_process_ticket_scars(all_working_files, root))
    violations.extend(check_version_consistency(root))
    violations.extend(check_result_json_provenance_and_schema(root, allow_dirty_results=allow_dirty_results))
    violations.extend(check_md_json_numeric_ssot(root))
    violations.extend(check_canonical_bibliography(root))
    violations.extend(check_test_mirroring(root))
    violations.extend(check_living_paradigm_reports(root))
    violations.extend(check_research_note_frontmatter(root))
    return violations


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the repository Policy-as-Code gatekeeper."""
    parser = argparse.ArgumentParser(description="Run the 10-Factor Repository Policy-as-Code Gatekeeper.")
    parser.add_argument(
        "--allow-dirty-results",
        action="store_true",
        help="Allow '-dirty' git_commit_sha stamps in experiments/results/*.json during pre-commit local dev.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    violations = run_all_checks(ROOT, allow_dirty_results=args.allow_dirty_results)
    if violations:
        print(f"Repository Hygiene Check FAILED ({len(violations)} violation(s)):", file=sys.stderr)
        for v in violations:
            print(f"  {v}", file=sys.stderr)
        return 1
    print("Repository Hygiene Check PASSED (0 violations).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
