from faran_visualizer import VisualizationDescription, render

import numpy as np


class robot:
    @staticmethod
    def at(x: float) -> VisualizationDescription.Frame:
        """Returns a frame that renders a robot as a dot at `x` on the x axis."""
        return VisualizationDescription.Frame(
            renderings=[
                render.dots(
                    name="robot",
                    label="robot",
                    positions=np.array([[x, 0.0]]),
                    color="red",
                )
            ]
        )
