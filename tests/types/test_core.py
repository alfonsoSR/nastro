import nastro.types.core as nt  # type: ignore
import numpy as np


def test_isinstance() -> None:

    # Real
    assert nt.is_real(1)
    assert nt.is_real(1.0)
    assert nt.is_real(np.int32(1))
    assert nt.is_real(np.int64(1))
    assert nt.is_real(np.float64(1.0))
    assert nt.is_real(np.float128(1.0))
    assert not nt.is_real(np.array([1.0]))
    assert not nt.is_real(np.array([1]))
    assert not nt.is_real([1.0])

    # Floating
    assert not nt.is_floating(1)
    assert nt.is_floating(1.0)
    assert not nt.is_floating(np.int32(1))
    assert not nt.is_floating(np.int64(1))
    assert nt.is_floating(np.float64(1.0))
    assert not nt.is_floating(np.float128(1.0))
    assert not nt.is_floating(np.array([1.0]))
    assert not nt.is_floating(np.array([1]))
    assert not nt.is_floating([1.0])

    # Vector
    assert not nt.is_vector(1)
    assert not nt.is_vector(1.0)
    assert not nt.is_vector(np.int32(1))
    assert not nt.is_vector(np.int64(1))
    assert not nt.is_vector(np.float64(1.0))
    assert not nt.is_vector(np.float128(1.0))
    assert nt.is_vector(np.array([1.0]))
    assert not nt.is_vector(np.array([1]))
    assert not nt.is_vector([1.0])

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
