import asyncio
from typing import Final, Sequence
from pathlib import Path

from .cells import Cell, cell
from .parse import NotebookParser

import anyio


DISPLAY_CODE: Final = """\
from faran_visualizer import show

show("mpcc-simulation/visualization.frn")
""".strip()


class defaults:
    examples_directory: Final = Path("docs/examples")
    output_directory: Final = Path("notebooks")
    install_command: Final = "!pip install -q faran faran-visualizer[notebook]"
    visualization_cells: Final[Sequence[Cell]] = (cell.code(DISPLAY_CODE),)


async def generate(
    *,
    examples_directory: Path = defaults.examples_directory,
    output_directory: Path = defaults.output_directory,
    install_command: str = defaults.install_command,
    trailing_cells: Sequence[Cell] = defaults.visualization_cells,
) -> Sequence[Path]:
    """Saves a notebook for each example in `examples_directory` whose file name starts
    with a digit, and returns the paths of the notebooks."""
    await anyio.Path(output_directory).mkdir(parents=True, exist_ok=True)

    example_files = sorted(examples_directory.glob("[0-9]*.py"))
    parser = NotebookParser(
        install_command=install_command, trailing_cells=trailing_cells
    )

    async def process(source_path: Path) -> Path:
        source = await anyio.Path(source_path).read_text(encoding="utf-8")
        notebook = parser.parse(source)
        output_path = output_directory / (source_path.stem + ".ipynb")
        await anyio.Path(output_path).write_text(notebook.json(), encoding="utf-8")
        return output_path

    return await asyncio.gather(*[process(path) for path in example_files])
