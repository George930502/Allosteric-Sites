"""Unit tests for centralized numeric, boolean, array, constancy, and JSON validators."""

from __future__ import annotations

import numpy as np
import pytest

from evalpipe._validation import (
    INT64_MAX,
    INT64_MIN,
    as_real_float_array,
    contains_bool_recursive,
    finite_nonbool_float,
    is_constant_array,
    is_real_numeric_dtype,
    loads_json_no_duplicate_keys,
    nonbool_int,
    reject_bool_dict_floats,
    reject_bool_float_before,
    reject_bool_float_seq_before,
    reject_bool_int_before,
    reject_nested_bools,
    round_finite,
    round_opt,
    validate_finite_dict_floats,
    validate_finite_float,
    validate_finite_float_after,
    validate_strict_int,
    validate_strict_int_sequence,
    validate_target_ids_selection,
)


def test_is_real_numeric_dtype_accepts_int_and_float_and_rejects_bool_complex_object() -> None:
    assert is_real_numeric_dtype(np.dtype(np.float64)) is True
    assert is_real_numeric_dtype(np.dtype(np.int32)) is True
    assert is_real_numeric_dtype(np.dtype(np.bool_)) is False
    assert is_real_numeric_dtype(np.dtype(np.complex128)) is False
    assert is_real_numeric_dtype(np.dtype(object)) is False


def test_contains_bool_recursive_and_as_real_float_array() -> None:
    assert contains_bool_recursive([1, 2, [True]]) is True
    assert contains_bool_recursive(np.array([1.0, False], dtype=object)) is True
    assert contains_bool_recursive(np.array([1.0, 2.0])) is False

    arr = as_real_float_array((i * 0.5 for i in range(4)), "gen")
    assert arr.dtype == np.float64
    assert arr.tolist() == [0.0, 0.5, 1.0, 1.5]

    with pytest.raises(ValueError, match="not bool"):
        as_real_float_array([1.0, True], "x")
    with pytest.raises(ValueError, match="not complex"):
        as_real_float_array([1.0, 2.0 + 1j], "x")
    with pytest.raises(ValueError, match="not complex"):
        as_real_float_array(np.array([1.0, 2.0 + 1j], dtype=object), "x")

    allowed_bool = as_real_float_array([True, False], "mask", reject_bool=False)
    assert allowed_bool.tolist() == [1.0, 0.0]


@pytest.mark.parametrize(
    "bad_val",
    [True, False, np.bool_(True), float("nan"), float("inf"), float("-inf"), "1.0", 1 + 2j, None],
)
def test_validate_finite_float_rejects_invalid_types_and_nonfinite(bad_val: object) -> None:
    with pytest.raises(ValueError):
        validate_finite_float(bad_val, "param")


def test_validate_finite_float_enforces_inclusive_and_strict_bounds() -> None:
    assert validate_finite_float(0.0, "p", min_value=0.0, max_value=1.0) == 0.0
    assert validate_finite_float(1.0, "p", min_value=0.0, max_value=1.0) == 1.0
    with pytest.raises(ValueError, match=r"> 0\.0"):
        validate_finite_float(0.0, "p", min_value=0.0, strict_low=True)
    with pytest.raises(ValueError, match=r"< 1\.0"):
        validate_finite_float(1.0, "p", max_value=1.0, strict_high=True)
    with pytest.raises(ValueError, match="must be finite"):
        validate_finite_float(10**400, "p")


def test_validate_strict_int_and_sequence_enforce_bounds_and_reject_bool() -> None:
    assert validate_strict_int(3, "k", min_value=1, max_value=5) == 3
    for bad in (True, False, 1.5, "3", -1, 6):
        with pytest.raises(ValueError):
            validate_strict_int(bad, "k", min_value=0, max_value=5)

    assert validate_strict_int_sequence(np.array([0, 1, 2], dtype=np.int64), "blocks") == [0, 1, 2]
    with pytest.raises(ValueError, match="strict signed int64"):
        validate_strict_int_sequence(np.array([True, False]), "blocks")
    with pytest.raises(ValueError, match="strict integers"):
        validate_strict_int_sequence([0, 1.0], "blocks")
    with pytest.raises(ValueError, match="exceeds signed int64 bounds"):
        validate_strict_int_sequence([INT64_MAX + 1], "blocks")
    with pytest.raises(ValueError, match="exceeds signed int64 bounds"):
        validate_strict_int_sequence([INT64_MIN - 1], "blocks")


def test_is_constant_array_handles_extreme_scales_without_overflow() -> None:
    assert is_constant_array(np.array([])) is True
    assert is_constant_array(np.array([42.0])) is True
    assert is_constant_array(np.array([1e308, 1e308]), rel_tol=1e-12) is True
    assert is_constant_array(np.array([1e308, -1e308]), rel_tol=1e-12) is False
    assert is_constant_array(np.array([1.0, 1.0 + 1e-13]), rel_tol=1e-12) is True
    assert is_constant_array(np.array([1.0, 1.0 + 1e-13]), rel_tol=0.0) is False
    assert is_constant_array(np.array([1.0, float("nan")]), treat_nonfinite_as_constant=True) is True


def test_loads_json_no_duplicate_keys_rejects_nested_duplicates() -> None:
    assert loads_json_no_duplicate_keys('{"a": 1, "b": {"c": 2}}') == {"a": 1, "b": {"c": 2}}
    with pytest.raises(ValueError, match="Duplicate JSON object key"):
        loads_json_no_duplicate_keys('{"a": 1, "a": 2}')
    with pytest.raises(ValueError, match="Duplicate JSON object key"):
        loads_json_no_duplicate_keys('{"outer": {"k": 1, "k": 2}}')


def test_pydantic_and_coercion_helpers() -> None:
    assert reject_bool_int_before(5, "x") == 5
    with pytest.raises(ValueError, match="not bool"):
        reject_bool_int_before(True, "x")

    assert reject_bool_float_before(1.5, "x") == 1.5
    with pytest.raises(ValueError, match="not bool"):
        reject_bool_float_before(False, "x")
    with pytest.raises(ValueError, match="not complex"):
        reject_bool_float_before(1j, "x")
    with pytest.raises(ValueError, match="must be finite"):
        reject_bool_float_before(float("inf"), "x")

    assert validate_finite_float_after(0.25, "x") == 0.25
    with pytest.raises(ValueError, match="must be finite"):
        validate_finite_float_after(float("nan"), "x")

    assert reject_bool_float_seq_before([1.0, 2.0], "coords") == [1.0, 2.0]
    with pytest.raises(ValueError, match="not bool"):
        reject_bool_float_seq_before([1.0, True], "coords")

    assert reject_nested_bools([[1.0, 2.0]], "mat") == [[1.0, 2.0]]
    with pytest.raises(ValueError, match="not bool"):
        reject_nested_bools([[1.0, False]], "mat")

    assert reject_bool_dict_floats({"a": 0.5}, "d") == {"a": 0.5}
    with pytest.raises(ValueError, match="not bool"):
        reject_bool_dict_floats({"a": True}, "d")
    with pytest.raises(ValueError, match="must be finite"):
        validate_finite_dict_floats({"a": float("nan")}, "d")

    assert finite_nonbool_float(True) is None
    assert finite_nonbool_float(1.25) == 1.25
    assert nonbool_int(True, default=-1) == -1
    assert nonbool_int(3.0, default=-1) == 3
    assert nonbool_int(3.5, default=-1) == -1
    assert round_opt(0.1234567, 4) == 0.1235
    assert round_opt(True) is None
    assert round_finite(float("nan"), default=0.5) == 0.5


def test_validate_target_ids_selection_strict_behavior() -> None:
    avail = ["T1", "T2", "T3"]
    assert validate_target_ids_selection(avail, None) == ["T1", "T2", "T3"]
    assert validate_target_ids_selection(avail, ["T3", "T1"]) == ["T3", "T1"]

    with pytest.raises(ValueError, match="sequence of target ID strings"):
        validate_target_ids_selection(avail, "T1")
    with pytest.raises(ValueError, match="non-empty"):
        validate_target_ids_selection(avail, [])
    with pytest.raises(ValueError, match="non-empty strings"):
        validate_target_ids_selection(avail, ["T1", ""])
    with pytest.raises(ValueError, match="duplicate"):
        validate_target_ids_selection(avail, ["T1", "T1"])
    with pytest.raises(ValueError, match="Unknown target_ids"):
        validate_target_ids_selection(avail, ["T1", "NOPE"])
