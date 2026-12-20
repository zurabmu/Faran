from dataclasses import dataclass
from xml.etree.ElementTree import Element


class BackendsError(Exception):
    """Raised when a backends block does not contain one part for each backend."""


@dataclass(frozen=True)
class Part:
    """The contents of a backends block for one backend."""

    backend: str
    contents: Element


@dataclass(frozen=True)
class BackendsParser:
    """Reads backends blocks."""

    backends: tuple[str, ...]

    def parts(self, children: list[Element]) -> list[Part]:
        """Pairs each of `children` with a backend, in the order of the backends. Raises
        `BackendsError` unless there is one child for each backend."""
        if len(children) != len(self.backends):
            raise BackendsError(
                "Expected a backends block to contain one part for each of "
                f"{', '.join(self.backends)}, but the block contains {len(children)} "
                "parts."
            )
        return [
            Part(backend=backend, contents=contents)
            for backend, contents in zip(self.backends, children, strict=True)
        ]
