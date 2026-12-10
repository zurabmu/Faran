from typing import Any
from dataclasses import dataclass


@dataclass(frozen=True)
class JupyterMarkdownCell:
    cell_type: str
    metadata: dict[str, Any]
    source: list[str]


@dataclass(frozen=True)
class JupyterCodeCell:
    cell_type: str
    metadata: dict[str, Any]
    source: list[str]
    outputs: list[Any]
    execution_count: int | None


type JupyterCell = JupyterMarkdownCell | JupyterCodeCell


@dataclass(frozen=True)
class NotebookMetadata:
    kernelspec: dict[str, str]
    language_info: dict[str, str]


@dataclass(frozen=True)
class JupyterNotebook:
    nbformat: int
    nbformat_minor: int
    metadata: NotebookMetadata
    cells: list[JupyterCell]


def source_lines(text: str) -> list[str]:
    lines = text.split("\n")
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]
