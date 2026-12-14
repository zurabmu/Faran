from dataclasses import dataclass

from faran.types import Measurements

from numpy.typing import ArrayLike

import numpy as np

GROWTH_FACTOR = 2


@dataclass
class ArrayBuffer:
    storage: np.ndarray
    length: int

    def extend(self, values: np.ndarray) -> None:
        extended_length = self.length + len(values)

        if extended_length > len(self.storage):
            self.storage = self._storage_for(extended_length)

        self.storage[self.length : extended_length] = values
        self.length = extended_length

    def _storage_for(self, length: int) -> np.ndarray:
        storage = np.empty(
            (max(length, GROWTH_FACTOR * len(self.storage)), *self.storage.shape[1:]),
            dtype=self.storage.dtype,
        )
        storage[: self.length] = self.storage[: self.length]

        return storage


@dataclass(frozen=True)
class GrowingArray(Measurements):
    buffer: ArrayBuffer
    length: int

    @staticmethod
    def of(values: ArrayLike) -> "GrowingArray":
        array = np.asarray(values)

        return GrowingArray(
            buffer=ArrayBuffer(storage=array, length=len(array)), length=len(array)
        )

    def append(self, later: "GrowingArray") -> "GrowingArray":
        assert self.length == self.buffer.length, (
            f"Expected to append to the latest measurements, which hold "
            f"{self.buffer.length} steps, but these measurements hold {self.length} "
            "steps."
        )
        self.buffer.extend(later.array)

        return GrowingArray(buffer=self.buffer, length=self.buffer.length)

    @property
    def array(self) -> np.ndarray:
        # Results share the buffer with later measurements, so a change to a result
        # would change the results of later reads.
        view = self.buffer.storage[: self.length]
        view.flags.writeable = False

        return view
