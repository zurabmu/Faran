from dataclasses import dataclass
from xml.etree.ElementTree import Element


class BackendsError(Exception):
    pass


@dataclass(frozen=True)
class Part:
    backend: str
    contents: Element


@dataclass(frozen=True)
class BackendsReader:
    backends: tuple[str, ...]

    def parts(self, children: list[Element]) -> list[Part]:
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
