from typing import Final, Protocol, Sequence

from .cells import Cell, cell
from .jupyter import JupyterNotebook, NotebookMetadata

import msgspec

NOTEBOOK_VERSION: Final = 4
NOTEBOOK_MINOR_VERSION: Final = 5
KERNEL_SPEC: Final = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}
LANGUAGE_INFO: Final = {
    "name": "python",
    "version": "3.13.0",
    "mimetype": "text/x-python",
    "file_extension": ".py",
}


class Notebook(Protocol):
    @property
    def title(self) -> str:
        """Return the title of this notebook."""
        ...

    @property
    def description(self) -> str:
        """Return the description of this notebook."""
        ...

    @property
    def cells(self) -> Sequence[Cell]:
        """Return the cells of this notebook in order."""
        ...

    @property
    def header(self) -> Cell:
        """Return the combined title and description as a markdown header."""
        ...


class SerializeNotebookMixin:
    @property
    def header(self: Notebook) -> Cell:
        """Return the combined title and description as a markdown header."""
        header = f"# {self.title}"

        if self.description != "":
            header += f"\n\n{self.description}"

        return cell.markdown(header)

    def json(self: Notebook) -> str:
        """Serialize this notebook to a JSON string in the Jupyter format."""
        notebook = JupyterNotebook(
            nbformat=NOTEBOOK_VERSION,
            nbformat_minor=NOTEBOOK_MINOR_VERSION,
            metadata=NotebookMetadata(
                kernelspec=KERNEL_SPEC, language_info=LANGUAGE_INFO
            ),
            cells=[
                notebook_cell.jupyter() for notebook_cell in [self.header, *self.cells]
            ],
        )

        encoded = msgspec.json.encode(notebook)
        formatted = msgspec.json.format(encoded, indent=1)

        return formatted.decode("utf-8") + "\n"
