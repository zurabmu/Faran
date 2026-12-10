from typing import Sequence

from faran_visualizer.visualization.data import VisualizationData
from faran_visualizer.visualization.description import Info, VisualizationDescription


def rows_of(
    info: Sequence[Info], *, frame: VisualizationDescription.Frame, step: int
) -> list[VisualizationData.InfoRow]:
    return [row_of(row, frame=frame, step=step) for row in info]


def row_of(
    row: Info, *, frame: VisualizationDescription.Frame, step: int
) -> VisualizationData.InfoRow:
    assert row in frame.info, (
        f"Expected the frame of step {step} to contain a sample for the info row "
        f"'{row.label}', but the frame contains samples only for "
        f"{[it.label for it in frame.info]}."
    )
    return VisualizationData.InfoRow(
        label=row.label, value=float(frame.info[row]), unit=row.unit
    )
