from dataclasses import dataclass

from faran.types import Array, Measurements

from jaxtyping import Shaped

import numpy as np

GROWTH_FACTOR = 2


@dataclass
class ArrayBuffer:
    storage: Shaped[Array, " N *R"]
    length: int

    def extend(self, values: Shaped[Array, " L *R"]) -> None:
        extended_length = self.length + len(values)

        if extended_length > len(self.storage):
            self.storage = self._storage_for(extended_length)

        self.storage[self.length : extended_length] = values
        self.length = extended_length

    def _storage_for(self, length: int) -> Shaped[Array, " N *R"]:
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
    def of(values: Shaped[Array, " T *R"]) -> "GrowingArray":
        return GrowingArray(
            buffer=ArrayBuffer(storage=values, length=len(values)), length=len(values)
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
    def array(self) -> Shaped[Array, " T *R"]:
        return self.buffer.storage[: self.length]
