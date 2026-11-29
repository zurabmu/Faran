from typing import Sequence

from faran_visualizer.renderers.rerun.entities import entities
from faran_visualizer.visualization import VisualizationData

import rerun as rr


def log_info(stream: rr.RecordingStream, *, frame: VisualizationData.Frame) -> None:
    """Logs the info table of the frame at the step that is set on the stream."""
    stream.log(
        entities.info,
        rr.TextDocument(markdown_table(frame.info), media_type=rr.MediaType.MARKDOWN),
    )


def markdown_table(rows: Sequence[VisualizationData.InfoRow]) -> str:
    return "\n".join(
        ["| | |", "|---|---|", *(f"| {row.label} | {text_of(row)} |" for row in rows)]
    )


def text_of(row: VisualizationData.InfoRow) -> str:
    value = f"{row.value:.2f}"
    return value if row.unit is None else f"{value} {row.unit}"
