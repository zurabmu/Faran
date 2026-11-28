import math

from faran_visualizer.visualization import VisualizationData


def plotted_number(number: float, *, chart: VisualizationData.Chart) -> float:
    # NOTE: The plots of the viewer have no log axis, so log scales plot log10 numbers.
    match chart.scale:
        case "linear":
            return number
        case "log":
            return math.log10(number)


def axis_label(chart: VisualizationData.Chart) -> str:
    match chart.scale:
        case "linear":
            return chart.y_label
        case "log":
            return f"log10 {chart.y_label}"
