from typing import Sequence

from faran_visualizer.visualization.data import VisualizationData
from faran_visualizer.visualization.description import Info


def rows_at(info: Sequence[Info], *, step: int) -> list[VisualizationData.InfoRow]:
    return [
        VisualizationData.InfoRow(
            label=it.label, value=float(it.values[step]), unit=it.unit
        )
        for it in info
    ]
