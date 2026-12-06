import numpy as np
import numpy.typing as npt
from typing import Sequence, TypeVar, Any, TypeGuard

type Real = int | float | np.float64 | np.int_
type Floating = float | np.float64
Vector = npt.NDArray[np.float64]
Array = npt.NDArray[Any] | Sequence[int | float]
T = TypeVar("T", Floating, Vector)


def is_real(x: Any) -> TypeGuard[Floating]:
    return (
        isinstance(x, int) or isinstance(x, float) or isinstance(x, np.number)
    )


def is_floating(x: Any) -> TypeGuard[Floating]:
    return isinstance(x, float)


def is_vector(x: Any) -> TypeGuard[Vector]:
    return isinstance(x, np.ndarray) and is_floating(x[0])


def is_array(x: Any) -> TypeGuard[Array]:
    return (isinstance(x, np.ndarray) or isinstance(x, Sequence)) and is_real(
        x[0]
    )
