from dataclasses import dataclass
from xml.etree.ElementTree import Element


class BackendsError(Exception):
    pass


@dataclass(frozen=True)
class BackendClass:
    backend: str
    documentation: Element


@dataclass(frozen=True)
class BackendsReader:
    backends: tuple[str, ...]

    def classes(self, children: list[Element]) -> list[BackendClass]:
        if len(children) != len(self.backends):
            raise BackendsError(
                "Expected a backends block to contain the class of each of "
                f"{', '.join(self.backends)}, but the block contains {len(children)} "
                "classes."
            )
        return [
            BackendClass(backend=backend, documentation=documentation)
            for backend, documentation in zip(self.backends, children, strict=True)
        ]
