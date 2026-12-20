"""Canonical version constants for the evalpipe harness, protocol, dataset, and distilled schemas."""

from __future__ import annotations

HARNESS_VERSION: str = "0.6.0"
__version__: str = HARNESS_VERSION
PROTOCOL_VERSION: str = "3.5"
DATASET_VERSION: str = "1.3"
DISTILLED_SCHEMA_VERSION: str = "4.0.0"

__all__ = [
    "DATASET_VERSION",
    "DISTILLED_SCHEMA_VERSION",
    "HARNESS_VERSION",
    "PROTOCOL_VERSION",
    "__version__",
]
