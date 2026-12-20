"""Centralized strict numeric, boolean, array, constancy, and JSON validation primitives for evalpipe."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

INT64_MIN: int = -(1 << 63)
INT64_MAX: int = (1 << 63) - 1
DBL_MAX: float = float(np.finfo(np.float64).max)


def is_real_numeric_dtype(dt: np.dtype[Any]) -> bool:
    """Return True iff ``dt`` is a real integer or floating dtype (never bool, complex, or object)."""
    return bool((np.issubdtype(dt, np.floating) or np.issubdtype(dt, np.integer)) and not np.issubdtype(dt, np.bool_))


def contains_bool_recursive(obj: Any) -> bool:
    """Return True if ``obj`` is or recursively contains a ``bool`` or ``np.bool_``."""
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.bool_:
            return True
        if obj.dtype == object:
            return any(contains_bool_recursive(item) for item in obj.flat)
        return False
    if isinstance(obj, Iterable) and not isinstance(obj, (str, bytes, bytearray, Mapping)):
        return any(contains_bool_recursive(item) for item in obj)
    return False


def as_real_float_array(
    values: Any,
    name: str = "values",
    *,
    reject_bool: bool = True,
) -> np.ndarray:
    """Convert numeric input to float64 while strictly rejecting complex (and optionally bool) values."""
    if isinstance(values, Iterable) and not isinstance(
        values, (np.ndarray, list, tuple, str, bytes, bytearray, Mapping)
    ):
        values = list(values)
    if reject_bool and contains_bool_recursive(values):
        raise ValueError(f"{name} must contain real numeric values (not bool).")
    raw = np.asarray(values)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must contain real numeric values (not complex).")
    if reject_bool and raw.dtype == np.bool_:
        raise ValueError(f"{name} must contain real numeric values (not bool).")
    if raw.dtype == object:
        for item in raw.flat:
            if isinstance(item, (complex, np.complexfloating)):
                raise ValueError(f"{name} must contain real numeric values (not complex).")
            if reject_bool and isinstance(item, (bool, np.bool_)):
                raise ValueError(f"{name} must contain real numeric values (not bool).")
    return np.asarray(raw, dtype=np.float64)


def validate_finite_float(
    val: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_low: bool = False,
    strict_high: bool = False,
) -> float:
    """Strictly validate a finite real non-bool numeric scalar against optional bounds."""
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number, not {type(val).__name__} ({val!r}).")
    try:
        fv = float(val)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite, got {val!r}.") from exc
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    if min_value is not None and (fv <= min_value if strict_low else fv < min_value):
        op = ">" if strict_low else ">="
        raise ValueError(f"{name} must be {op} {min_value}, got {fv}.")
    if max_value is not None and (fv >= max_value if strict_high else fv > max_value):
        op = "<" if strict_high else "<="
        raise ValueError(f"{name} must be {op} {max_value}, got {fv}.")
    return fv


def validate_strict_int(
    val: Any,
    name: str,
    *,
    min_value: int = 0,
    max_value: int | None = None,
) -> int:
    """Strictly validate a non-bool integer scalar within optional bounds."""
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {min_value}, not {type(val).__name__} ({val!r}).")
    iv = int(val)
    if iv < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {iv}.")
    if max_value is not None and iv > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {iv}.")
    return iv


def validate_strict_int_sequence(
    values: Any,
    name: str,
    *,
    int64_bounds: bool = True,
) -> list[int]:
    """Validate a 1D sequence of strict non-bool integers (optionally bounded to signed int64)."""
    if isinstance(values, np.ndarray):
        if values.dtype == np.bool_ or values.ndim != 1:
            raise ValueError(f"{name} must be a 1D sequence of strict signed int64 integers (no bools).")
        seq = values.tolist()
    elif isinstance(values, (list, tuple)):
        seq = list(values)
    else:
        raise ValueError(f"{name} must be a sequence of strict signed int64 integers, got {type(values).__name__}.")
    checked: list[int] = []
    for item in seq:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
            raise ValueError(f"{name} must contain strict integers (not bool/float/str), got {type(item).__name__}.")
        iv = int(item)
        if int64_bounds and (iv < INT64_MIN or iv > INT64_MAX):
            raise ValueError(f"{name} integer {iv} exceeds signed int64 bounds [{INT64_MIN}, {INT64_MAX}].")
        checked.append(iv)
    return checked


def is_constant_array(
    values: np.ndarray,
    *,
    rel_tol: float = 0.0,
    treat_nonfinite_as_constant: bool = False,
) -> bool:
    """Overflow-safe constancy check using an optional scale-relative tolerance ``rel_tol``."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size <= 1:
        return True
    if treat_nonfinite_as_constant and not bool(np.all(np.isfinite(arr))):
        return True
    s_min = float(np.min(arr))
    s_max = float(np.max(arr))
    if s_min == s_max:
        return True
    if rel_tol <= 0.0:
        return False
    s_mag = max(abs(s_min), abs(s_max))
    if not math.isfinite(s_mag) or s_mag == 0.0:
        return True
    if 1e-100 <= s_mag <= 1e100:
        return (s_max - s_min) <= rel_tol * s_mag
    return ((s_max / s_mag) - (s_min / s_mag)) <= rel_tol


def reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Fail closed on duplicate JSON object keys at any nesting depth."""
    obj: dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON object key detected: {key!r}.")
        obj[key] = val
    return obj


def loads_json_no_duplicate_keys(text: str) -> Any:
    """Parse JSON while rejecting duplicate object keys at any nesting depth."""
    return json.loads(text, object_pairs_hook=reject_duplicate_json_keys)


def reject_bool_int_before(v: Any, field_name: str) -> Any:
    """Pydantic ``before`` helper rejecting ``bool`` / ``np.bool_`` for integer fields."""
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        raise ValueError(f"{field_name} must be an integer, not bool.")
    return v


def reject_bool_float_before(v: Any, field_name: str) -> Any:
    """Pydantic ``before`` helper rejecting bool, complex, and non-finite numeric scalars."""
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        raise ValueError(f"{field_name} must be a finite real float, not bool.")
    if isinstance(v, (complex, np.complexfloating)):
        raise ValueError(f"{field_name} must be a finite real float, not complex.")
    if isinstance(v, (int, float, np.integer, np.floating)):
        try:
            fv = float(v)
        except OverflowError as exc:
            raise ValueError(f"{field_name} must be finite, got {v!r}.") from exc
        if not math.isfinite(fv):
            raise ValueError(f"{field_name} must be finite, got {v!r}.")
    return v


def validate_finite_float_after(v: float | None, field_name: str) -> float | None:
    """Pydantic ``after`` helper rejecting non-finite float values (including coerced strings)."""
    if v is not None and not math.isfinite(float(v)):
        raise ValueError(f"{field_name} must be finite, got {v!r}.")
    return v


def reject_bool_float_seq_before(v: Any, field_name: str) -> Any:
    """Pydantic ``before`` helper rejecting bool, complex, or non-finite elements in a float sequence."""
    if v is None:
        return None
    if isinstance(v, Iterable) and not isinstance(v, (str, bytes, bytearray, Mapping)):
        items = list(v)
        for idx, item in enumerate(items):
            reject_bool_float_before(item, f"{field_name}[{idx}]")
        return v if isinstance(v, (list, tuple)) else items
    return v


def reject_nested_bools(v: Any, field_name: str) -> Any:
    """Pydantic ``before`` helper rejecting bool and complex values inside nested numeric containers."""
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        raise ValueError(f"{field_name} must contain finite real numeric values, not bool.")
    if isinstance(v, (complex, np.complexfloating)):
        raise ValueError(f"{field_name} must contain finite real numeric values, not complex.")
    if isinstance(v, np.ndarray):
        if v.dtype == np.bool_:
            raise ValueError(f"{field_name} must contain finite real numeric values, not bool.")
        if np.iscomplexobj(v):
            raise ValueError(f"{field_name} must contain finite real numeric values, not complex.")
        if v.dtype == object:
            for item in v.flat:
                reject_nested_bools(item, field_name)
        return v
    if isinstance(v, Iterable) and not isinstance(v, (str, bytes, bytearray, Mapping)):
        items = list(v)
        for item in items:
            reject_nested_bools(item, field_name)
        return v if isinstance(v, (list, tuple)) else items
    return v


def reject_bool_dict_floats(v: Any, field_name: str) -> Any:
    """Pydantic ``before`` helper rejecting bool, complex, and non-finite values inside float dicts."""
    if v is None:
        return None
    if isinstance(v, Mapping):
        for k, val in v.items():
            reject_bool_float_before(val, f"{field_name}[{k!r}]")
    return v


def validate_finite_dict_floats(v: dict[str, float] | None, field_name: str) -> dict[str, float] | None:
    """Pydantic ``after`` helper rejecting non-finite float values inside validated float dicts."""
    if v is not None:
        for k, val in v.items():
            if not math.isfinite(float(val)):
                raise ValueError(f"{field_name}[{k!r}] must be finite, got {val!r}.")
    return v


def finite_nonbool_float(val: Any) -> float | None:
    """Return finite float if ``val`` is a real non-bool number, otherwise ``None``."""
    if val is None or isinstance(val, (bool, np.bool_)):
        return None
    if not isinstance(val, (int, float, np.integer, np.floating)):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return fv if math.isfinite(fv) else None


def nonbool_int(val: Any, default: int = 0) -> int:
    """Return integer if ``val`` is a strict non-bool int or integral finite float, else ``default``."""
    if val is None or isinstance(val, (bool, np.bool_)):
        return default
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        return int(fv) if (math.isfinite(fv) and fv.is_integer()) else default
    return default


def round_opt(val: Any, digits: int = 6) -> float | None:
    """Round finite non-bool numeric value to ``digits`` decimals, returning ``None`` if invalid."""
    if val is None or isinstance(val, (bool, np.bool_)):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return round(f, digits) if math.isfinite(f) else None


def round_finite(val: Any, digits: int = 6, default: float = 0.0) -> float:
    """Round finite non-bool numeric value to ``digits`` decimals, falling back to ``default``."""
    rounded = round_opt(val, digits=digits)
    return default if rounded is None else rounded


def validate_target_ids_selection(
    available_ids: Sequence[str],
    target_ids: Sequence[str] | None,
    *,
    label: str = "target_ids",
) -> list[str]:
    """Strictly validate an optional ``target_ids`` subset against ``available_ids``.

    Rejects raw strings/bytes, empty selections, non-string/blank elements, duplicates,
    and unknown IDs cleanly before any structure loading or solver execution begins.
    """
    if target_ids is None:
        return list(available_ids)
    if isinstance(target_ids, (str, bytes, bytearray)):
        raise ValueError(f"{label} must be a sequence of target ID strings, not {type(target_ids).__name__}.")
    requested = list(target_ids)
    if not requested:
        raise ValueError(f"{label} must be non-empty when explicitly provided.")
    cleaned: list[str] = []
    seen: set[str] = set()
    duplicates: list[str] = []
    for item in requested:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{label} entries must be non-empty strings, got {item!r}.")
        if item in seen:
            duplicates.append(item)
        seen.add(item)
        cleaned.append(item)
    if duplicates:
        raise ValueError(f"{label} contains duplicate target ID(s): {duplicates}.")
    available_set = set(available_ids)
    unknown = [tid for tid in cleaned if tid not in available_set]
    if unknown:
        raise ValueError(f"Unknown {label}: {unknown}.")
    return cleaned


__all__ = [
    "DBL_MAX",
    "INT64_MAX",
    "INT64_MIN",
    "as_real_float_array",
    "contains_bool_recursive",
    "finite_nonbool_float",
    "is_constant_array",
    "is_real_numeric_dtype",
    "loads_json_no_duplicate_keys",
    "nonbool_int",
    "reject_bool_dict_floats",
    "reject_bool_float_before",
    "reject_bool_float_seq_before",
    "reject_bool_int_before",
    "reject_duplicate_json_keys",
    "reject_nested_bools",
    "round_finite",
    "round_opt",
    "validate_finite_dict_floats",
    "validate_finite_float",
    "validate_finite_float_after",
    "validate_strict_int",
    "validate_strict_int_sequence",
    "validate_target_ids_selection",
]
