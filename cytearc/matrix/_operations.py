from collections.abc import Callable
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray


type BType = Literal["scalar", "col", "row", "full"]
type UfuncSide = Literal["left", "right"]


class _Op:
    """One deferred element-wise operation.

    ``func`` takes a block and then the operands, or with ``side="right"`` the
    operands first. Each operand is paired with how it broadcasts against the
    matrix. An array with one value per row or column must be an operand: a
    selection of the matrix's rows or columns cuts the operands, and cannot cut
    an array that ``func`` captures.
    """

    __slots__ = ("func", "operands", "side")

    def __init__(
        self,
        func: Callable[..., NDArray[Any]],
        operands: tuple[tuple[BType, object], ...] = (),
        side: UfuncSide = "left",
    ) -> None:
        self.func = func
        self.operands = operands
        self.side = side

    def apply(self, a: NDArray[Any], start: int, end: int) -> NDArray[Any]:
        operands = [
            np.asarray(operand)[start:end] if btype in ("col", "full") else operand
            for btype, operand in self.operands
        ]
        return (
            np.asarray(self.func(a, *operands))
            if self.side == "left"
            else np.asarray(self.func(*operands, a))
        )

    def subset_cols(self, col_idx: np.ndarray) -> "_Op":
        return _Op(
            self.func,
            tuple(
                (btype, np.asarray(operand)[..., col_idx])
                if btype in ("row", "full")
                else (btype, operand)
                for btype, operand in self.operands
            ),
            self.side,
        )

    def subset_rows(self, row_idx: np.ndarray) -> "_Op":
        return _Op(
            self.func,
            tuple(
                (btype, np.asarray(operand)[row_idx])
                if btype in ("col", "full")
                else (btype, operand)
                for btype, operand in self.operands
            ),
            self.side,
        )


def _classify_operand(
    other: object,
    n_rows: int,
    n_cols: int,
) -> tuple[BType, object]:
    """Classify an operand by how NumPy broadcasts it against the matrix.

    A one-dimensional operand aligns with the columns, as in NumPy. Rows are
    scaled only by an explicit ``(n_rows, 1)`` operand.
    """
    if np.isscalar(other):
        return "scalar", other
    array = np.asarray(other)
    if array.ndim <= 2 and array.size == 1:
        return "scalar", array.reshape(())
    if array.shape == (n_cols,):
        return "row", array
    if array.ndim == 2:
        if array.shape == (n_rows, n_cols):
            return "full", array
        if array.shape == (1, n_cols):
            return "row", array
        if array.shape == (n_rows, 1):
            return "col", array
    raise ValueError(
        f"An operand of shape {array.shape} does not broadcast against a "
        f"ChunkedArray of shape {(n_rows, n_cols)}; scale rows with a "
        f"({n_rows}, 1) array"
    )
