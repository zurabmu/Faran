from dataclasses import dataclass
from typing import Final
from xml.etree.ElementTree import Element

BACKENDS: Final = ("NumPy", "JAX")


class BackendsError(Exception):
    """Raised when a backends block does not contain one part for each backend."""


@dataclass(frozen=True)
class Part:
    """The contents of a backends block for one backend."""

    backend: str
    contents: Element


class parse:
    """Functions that read backends blocks."""

    @staticmethod
    def parts(children: list[Element]) -> list[Part]:
        """Pairs each of `children` with a backend, in the order of the backends. Raises
        `BackendsError` unless there is one child for each backend."""
        if len(children) != len(BACKENDS):
            raise BackendsError(
                "Expected a backends block to contain one part for each of "
                f"{', '.join(BACKENDS)}, but the block contains {len(children)} parts."
            )
        return [
            Part(backend=backend, contents=contents)
            for backend, contents in zip(BACKENDS, children, strict=True)
        ]
