import numpy as np
import numpy.typing as npt
from typing import Sequence, TypeVar, Any, TypeIs, TypeGuard

# Scalar types
type Floating = float | np.floating
"""All types of representations for floating point numbers"""
type Integer = int | np.integer
"""All types of representations for integers"""
type Real = Floating | int | np.integer
"""All types of representations for real numbers"""

# Array types
type FloatingVector = np.ndarray[tuple[int], np.dtype[np.floating]]
"""One-dimensional array of floating point numbers"""
type IntegerVector = np.ndarray[tuple[int], np.dtype[np.integer]]
"""One-dimensional array of integers"""
type Vector = FloatingVector | IntegerVector
"""One-dimensional array of real numbers"""


# Scalar type narrowers
def is_floating(value: Any) -> TypeIs[Floating]:
    return isinstance(value, float) or isinstance(value, np.floating)


def is_integer(value: Any) -> TypeIs[Integer]:
    return isinstance(value, int) or isinstance(value, np.integer)


def is_real(value: Any) -> TypeIs[Real]:
    return is_integer(value) or is_floating(value)


# Array type narrowers
def is_floating_vector(value: Any) -> TypeIs[FloatingVector]:

    # It must be a numpy array
    if not isinstance(value, np.ndarray):
        return False

    # It must be one-dimensional
    if len(value.shape) != 1:
        return False

    # Elements must be of Floating type
    if not is_floating(value.dtype.type(1.0)):
        return False

    return True


def is_integer_vector(value: Any) -> TypeIs[IntegerVector]:

    # It must be a numpy array
    if not isinstance(value, np.ndarray):
        return False

    # It must be one-dimensional
    if len(value.shape) != 1:
        return False

    # Elements must be of Integer type
    if not is_integer(value.dtype.type(1.0)):
        return False

    return True


def is_vector(value: Any) -> TypeIs[Vector]:
    return is_floating_vector(value) or is_integer_vector(value)


Array = npt.NDArray[Any] | Sequence[int | float]
# T = TypeVar("T", Floating, FloatingVector)


def is_array(x: Any) -> TypeGuard[Array]:
    return (isinstance(x, np.ndarray) or isinstance(x, Sequence)) and is_real(
        x[0]
    )
