from typing import Protocol, Final
from dataclasses import dataclass

from .jupyter import JupyterCell, JupyterCodeCell, JupyterMarkdownCell, source_lines


class Cell(Protocol):
    @property
    def content(self) -> str:
        """The source of the cell."""
        ...

    def jupyter(self) -> JupyterCell:
        """Returns the cell in the format of Jupyter notebooks."""
        ...


@dataclass(frozen=True)
class MarkdownCell:
    content: str

    def jupyter(self) -> JupyterMarkdownCell:
        return JupyterMarkdownCell(
            cell_type="markdown", metadata={}, source=source_lines(self.content)
        )


@dataclass(frozen=True)
class CodeCell:
    content: str

    def jupyter(self) -> JupyterCodeCell:
        return JupyterCodeCell(
            cell_type="code",
            metadata={},
            source=source_lines(self.content),
            outputs=[],
            execution_count=None,
        )


class cell:
    markdown: Final = MarkdownCell
    code: Final = CodeCell
