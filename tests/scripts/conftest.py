"""Shared pytest configuration for scripts/ test suites.

Adds ``scripts/`` to ``sys.path`` once so individual test modules import script
modules cleanly without repeating path boilerplate or ``E402`` suppressions.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
