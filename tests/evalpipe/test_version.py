"""Unit tests for canonical evalpipe version constants."""

from __future__ import annotations

import re

import evalpipe
from evalpipe import _version


def test_version_constants_are_consistent_and_well_formed() -> None:
    semver_re = re.compile(r"^\d+\.\d+\.\d+$")
    major_minor_re = re.compile(r"^\d+\.\d+$")

    assert semver_re.match(_version.HARNESS_VERSION)
    assert _version.__version__ == _version.HARNESS_VERSION
    assert major_minor_re.match(_version.PROTOCOL_VERSION)
    assert major_minor_re.match(_version.DATASET_VERSION)
    assert semver_re.match(_version.DISTILLED_SCHEMA_VERSION)

    assert _version.HARNESS_VERSION == "0.6.0"
    assert _version.PROTOCOL_VERSION == "3.5"
    assert _version.DATASET_VERSION == "1.3"
    assert _version.DISTILLED_SCHEMA_VERSION == "4.0.0"


def test_top_level_package_reexports_version_constants() -> None:
    assert evalpipe.HARNESS_VERSION == _version.HARNESS_VERSION
    assert evalpipe.__version__ == _version.__version__
    assert evalpipe.PROTOCOL_VERSION == _version.PROTOCOL_VERSION
    assert evalpipe.DATASET_VERSION == _version.DATASET_VERSION
    assert evalpipe.DISTILLED_SCHEMA_VERSION == _version.DISTILLED_SCHEMA_VERSION
