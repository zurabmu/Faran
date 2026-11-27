from typing import Final

from faran_visualizer.visualization import Visualization

import rerun as rr

NOTEBOOK_VIEWER_HEIGHT: Final = 600


def show(visualization: Visualization) -> None:
    """Shows the visualization in the output of the current Jupyter notebook cell."""
    stream = rr.RecordingStream(application_id="faran")
    stream.log_file_from_contents(f"{visualization.title}.rrd", visualization.contents)
    stream.notebook_show(height=NOTEBOOK_VIEWER_HEIGHT)
