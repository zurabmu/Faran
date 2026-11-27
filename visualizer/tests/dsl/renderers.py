from typing import Sequence
from dataclasses import dataclass, field

from faran_visualizer import VisualizationData, Visualization


@dataclass
class CapturingRenderer:
    """A renderer that keeps the visualization data it is given in memory."""

    captured: list[VisualizationData] = field(default_factory=list)

    @property
    def name(self) -> str:
        return "captured"

    def encode(self, data: VisualizationData, *, title: str) -> Visualization:
        self.captured.append(data)
        return Visualization(title=title, contents=b"")

    def view(self, visualizations: Sequence[Visualization]) -> None:
        raise NotImplementedError

    def show(self, visualization: Visualization) -> None:
        raise NotImplementedError


@dataclass
class StubRenderer:
    """A renderer that encodes all visualization data as the same contents and keeps the
    visualizations it is asked to view."""

    name: str
    contents: bytes = b""
    viewed: list[Visualization] = field(default_factory=list)

    def encode(self, data: VisualizationData, *, title: str) -> Visualization:
        return Visualization(title=title, contents=self.contents)

    def view(self, visualizations: Sequence[Visualization]) -> None:
        self.viewed.extend(visualizations)

    def show(self, visualization: Visualization) -> None:
        raise NotImplementedError
