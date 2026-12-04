from typing import Final, Sequence
from itertools import groupby

from faran_visualizer.renderers.rerun.entities import entities
from faran_visualizer.renderers.rerun.legend import legend_bounds, legend_rows
from faran_visualizer.renderers.rerun.scales import axis_label
from faran_visualizer.renderers.rerun.timeline import Timeline
from faran_visualizer.visualization import (
    VisualizationData,
    Color,
    FittedRegion,
    FixedRegion,
    Region,
)

import rerun.blueprint as rrb

INFO_SHARE: Final = 1.0
CHARTS_SHARE: Final = 3.0
LEGEND_SHARE_PER_ROW: Final = 0.45


def blueprint_for(data: VisualizationData, *, timeline: Timeline) -> rrb.Blueprint:
    """Returns the default layout: the scene on the left, and the legend and the info
    table above one tab per chart on the right. The charts of a group share one tab."""
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial2DView(
                origin="/",
                contents=f"/{entities.scene}/**",
                name="Scene",
                background=tuple(data.background_color),
                visual_bounds=visual_bounds_of(data.region),
            ),
            rrb.Vertical(
                *legend_views(data),
                info_view(),
                *chart_tabs(data),
                row_shares=[
                    *legend_shares(data),
                    INFO_SHARE,
                    *(CHARTS_SHARE for _ in chart_tabs(data)),
                ],
            ),
            column_shares=[3.0, 2.0],
        ),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
        timeline.time_panel(),
    )


def visual_bounds_of(region: Region) -> rrb.VisualBounds2D | None:
    match region:
        case FittedRegion():
            return None
        case FixedRegion(left=left, bottom=bottom, right=right, top=top):
            # NOTE: The scene is flipped so that y points up, so the view sees -y.
            return rrb.VisualBounds2D(x_range=[left, right], y_range=[-top, -bottom])


def legend_views(data: VisualizationData) -> list[rrb.Spatial2DView]:
    if len(data.legend) == 0:
        return []

    x_range, y_range = legend_bounds(data.legend)
    return [
        rrb.Spatial2DView(
            origin=f"/{entities.legend}",
            name="Legend",
            background=tuple(data.background_color),
            visual_bounds=rrb.VisualBounds2D(x_range=x_range, y_range=y_range),
        )
    ]


def legend_shares(data: VisualizationData) -> list[float]:
    return [LEGEND_SHARE_PER_ROW * legend_rows(data.legend) for _ in legend_views(data)]


def info_view() -> rrb.TextDocumentView:
    return rrb.TextDocumentView(origin=f"/{entities.info}", name="Simulation State")


def chart_tabs(data: VisualizationData) -> list[rrb.Tabs]:
    if len(data.charts) == 0:
        return []

    return [
        rrb.Tabs(
            *(
                tab
                for group, charts in groupby(data.charts, key=lambda it: it.group)
                for tab in tabs_of(
                    list(charts), group=group, background=data.background_color
                )
            )
        )
    ]


def tabs_of(
    charts: Sequence[VisualizationData.Chart], *, group: str | None, background: Color
) -> Sequence[rrb.TimeSeriesView | rrb.Vertical]:
    views = [chart_view(chart, background=background) for chart in charts]

    if group is None:
        return views

    return [rrb.Vertical(*views, name=group)]


def chart_view(
    chart: VisualizationData.Chart, *, background: Color
) -> rrb.TimeSeriesView:
    return rrb.TimeSeriesView(
        origin=f"/{entities.chart(chart.id)}",
        name=axis_label(chart),
        background=rrb.archetypes.PlotBackground(color=tuple(background)),
    )
