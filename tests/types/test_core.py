import nastro.types.core as nt  # type: ignore
import numpy as np
from typing import Callable, Any
import pytest

TYPE_COLLECTIONS: dict[str, list[type]] = {
    "floating": [float, np.half, np.single, np.double, np.longdouble],
    "signed int": [int, np.byte, np.short, np.intc, np.int_, np.longlong],
    "unsigned int": [np.ubyte, np.ushort, np.uintc, np.uint, np.ulonglong],
    "complex": [complex, np.csingle, np.cdouble, np.clongdouble],
}


def check_narrower_with_values(
    type_narrower: Callable[[Any], bool],
    values: list[Any],
    expected_success: bool,
) -> None:
    """Test the behavior of a type narrower with a collection of values

    :param type_narrower: Function that narrows down the type of the input
    :param values: List of values to be checked
    :param expected_success: True if checks should pass, False otherwise
    """

    for value in values:
        if expected_success:
            assert type_narrower(value)
        else:
            assert not type_narrower(value)

    return None


def check_narrower_with_scalar_input(
    type_narrower: Callable[[Any], bool],
    type_collection_id: str,
    expected_success: bool,
) -> None:
    """Check narrower with scalar values of a pre-defined set of types

    :param type_narrower: Function that narrows down the type of the input
    :param type_collection_id: ID of entry of TYPE_COLLECTIONS with types to be checked
    :param expected_success: True if checks should pass, and False otherwise
    """

    check_narrower_with_values(
        type_narrower,
        [ctype(1.0) for ctype in TYPE_COLLECTIONS[type_collection_id]],
        expected_success,
    )

    return None


def check_narrower_with_1d_array_input(
    type_narrower: Callable[[Any], bool],
    type_collection_id: str,
    expected_success: bool,
) -> None:
    """Check narrower with 1-D numpy arrays of a pre-defined set of types

    :param type_narrower: Function that narrows down the type of the input
    :param type_collection_id: ID of entry of TYPE_COLLECTIONS with types to be checked
    :param expected_success: True if checks should pass, and False otherwise
    """

    # Test with 1-D array
    check_narrower_with_values(
        type_narrower,
        [
            np.array([1.0, 2.0, 3.0], dtype=ctype)
            for ctype in TYPE_COLLECTIONS[type_collection_id]
        ],
        expected_success,
    )

    # Make sure it fails for scalar arrays
    check_narrower_with_values(
        type_narrower,
        [
            np.array(1.0, dtype=ctype)
            for ctype in TYPE_COLLECTIONS[type_collection_id]
        ],
        False,
    )

    return None


def check_narrower_with_nd_array_input(
    type_narrower: Callable[[Any], bool],
    type_collection_id: str,
    expected_success: bool,
) -> None:
    """Check narrower with N-D numpy arrays of a pre-defined set of types

    :param type_narrower: Function that narrows down the type of the input
    :param type_collection_id: ID of entry of TYPE_COLLECTIONS with types to be checked
    :param expected_success: True if checks should pass, and False otherwise
    """

    # Test with 3-D array with content along first axis
    check_narrower_with_values(
        type_narrower,
        [
            np.array([1.0, 2.0, 3.0], dtype=ctype)[:, None, None]
            for ctype in TYPE_COLLECTIONS[type_collection_id]
        ],
        expected_success,
    )

    # Test with 3-D array with content along middle axis
    check_narrower_with_values(
        type_narrower,
        [
            np.array([1.0, 2.0, 3.0], dtype=ctype)[None, :, None]
            for ctype in TYPE_COLLECTIONS[type_collection_id]
        ],
        expected_success,
    )

    # Test with 3-D array with content along last axis
    check_narrower_with_values(
        type_narrower,
        [
            np.array([1.0, 2.0, 3.0], dtype=ctype)[None, None, :]
            for ctype in TYPE_COLLECTIONS[type_collection_id]
        ],
        expected_success,
    )

    return None


@pytest.mark.parametrize(
    argnames=[
        "type_narrower",
        "expected_scalar_outcomes",
        "expected_1d_array_outcomes",
        "expected_nd_array_outcomes",
    ],
    argvalues=[
        (
            nt.is_floating,
            (True, False, False, False),
            (False, False, False, False),
            (False, False, False, False),
        ),
        (
            nt.is_integer,
            (False, True, True, False),
            (False, False, False, False),
            (False, False, False, False),
        ),
        (
            nt.is_real,
            (True, True, True, False),
            (False, False, False, False),
            (False, False, False, False),
        ),
        (
            nt.is_floating_vector,
            (False, False, False, False),
            (True, False, False, False),
            (False, False, False, False),
        ),
        (
            nt.is_integer_vector,
            (False, False, False, False),
            (False, True, True, False),
            (False, False, False, False),
        ),
        (
            nt.is_vector,
            (False, False, False, False),
            (True, True, True, False),
            (False, False, False, False),
        ),
    ],
    ids=[
        "is_floating",
        "is_integer",
        "is_real",
        "is_floating_vector",
        "is_integer_vector",
        "is_vector",
    ],
)
def test_type_narrowing_functions(
    type_narrower: Callable[[Any], bool],
    expected_scalar_outcomes: tuple[bool, bool, bool, bool],
    expected_1d_array_outcomes: tuple[bool, bool, bool, bool],
    expected_nd_array_outcomes: tuple[bool, bool, bool, bool],
) -> None:

    for idx, type_collection_id in enumerate(TYPE_COLLECTIONS):

        # Check scalar input
        check_narrower_with_scalar_input(
            type_narrower=type_narrower,
            type_collection_id=type_collection_id,
            expected_success=expected_scalar_outcomes[idx],
        )

        # Check 1d array input
        check_narrower_with_1d_array_input(
            type_narrower=type_narrower,
            type_collection_id=type_collection_id,
            expected_success=expected_1d_array_outcomes[idx],
        )

        # Check nd array input
        check_narrower_with_nd_array_input(
            type_narrower=type_narrower,
            type_collection_id=type_collection_id,
            expected_success=expected_nd_array_outcomes[idx],
        )

    return None


def test_isinstance() -> None:

    # Array
    assert not nt.is_array(1)
    assert not nt.is_array(1.0)
    assert not nt.is_array(np.int32(1))
    assert not nt.is_array(np.int64(1))
    assert not nt.is_array(np.float64(1.0))
    assert not nt.is_array(np.float128(1.0))
    assert nt.is_array(np.array([1.0]))
    assert nt.is_array(np.array([1]))
    assert nt.is_array([1.0])

    return None
