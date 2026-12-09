import math

from faran_visualizer.visualization import VisualizationData


def plotted_sample(sample: float, *, chart: VisualizationData.Chart) -> float:
    # NOTE: The plots of the Rerun viewer have no log axis, so the samples of a chart
    # with a log scale are plotted as log10 values.
    match chart.scale:
        case "linear":
            return sample
        case "log":
            return math.log10(sample)


def axis_label(chart: VisualizationData.Chart) -> str:
    match chart.scale:
        case "linear":
            return chart.y_label
        case "log":
            return f"log10 {chart.y_label}"
