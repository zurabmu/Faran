from typing import Mapping, Sequence
from types import MappingProxyType
from dataclasses import dataclass

from faran import Control, DataType, DebugData
from faran.numpy import types
from faran_visualizer import (
    Array,
    JaxArray,
    MpccVisualizationDescription,
    Plot,
    PlotSelection,
    frames,
)
from tests.dsl.backends import Backend

from jaxtyping import Float

import numpy as np


@dataclass(frozen=True)
class StubRisk:
    """Placeholder for the risk of each rollout over the horizon."""

    values: Float[Array, "T M"] | Float[JaxArray, "T M"]

    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T M"]:
        return np.asarray(self.values, dtype=dtype)

    @property
    def horizon(self) -> int:
        return self.values.shape[0]

    @property
    def rollout_count(self) -> int:
        return self.values.shape[1]


@dataclass(frozen=True)
class StubWeights:
    """Placeholder for the trajectory weights a planner computes for its rollouts."""

    values: Float[Array, " M"] | Float[JaxArray, " M"]

    def __array__(self, dtype: DataType | None = None) -> Float[Array, " M"]:
        return np.asarray(self.values, dtype=dtype)

    @property
    def rollout_count(self) -> int:
        return self.values.shape[0]


@dataclass(frozen=True)
class MpccData:
    """Builds MPCC visualization descriptions with the arrays of one backend."""

    backend: Backend

    def frame(
        self,
        *,
        x: float = 0.0,
        y: float = 0.0,
        path_parameter: float = 0.0,
        contouring_error: float = 0.0,
        lag_error: float = 0.0,
        control: Control | None = None,
        risk: StubRisk | None = None,
        lines: Mapping[Plot.Line, float] = MappingProxyType({}),
    ) -> MpccVisualizationDescription.Frame:
        state = self.backend.state(x=x, y=y, path_parameter=path_parameter)
        return MpccVisualizationDescription.Frame(
            state=state,
            traveled=[state],
            contouring_error=contouring_error,
            lag_error=lag_error,
            control=control,
            risk=risk,
            lines=lines,
        )

    def control(self, *, weights: Sequence[float]) -> Control:
        no_inputs = self.backend.no_inputs()
        return Control(
            optimal=no_inputs,
            nominal=no_inputs,
            debug=DebugData(
                trajectory_weights=StubWeights(self.backend.array(weights))
            ),
        )

    def risk(self, values: Sequence[Sequence[float]]) -> StubRisk:
        """Creates the risk of each rollout (columns) over the horizon (rows)."""
        return StubRisk(self.backend.array(values))

    def description(
        self,
        *,
        frames_of_steps: Sequence[MpccVisualizationDescription.Frame] | None = None,
        path_length: float = 10.0,
        max_contouring_error: float | None = None,
        max_lag_error: float | None = None,
        plots: PlotSelection = lambda plots: plots.default,
    ) -> MpccVisualizationDescription:
        steps = (
            frames_of_steps
            if frames_of_steps is not None
            else [self.frame(), self.frame(x=1.0)]
        )
        return MpccVisualizationDescription(
            reference=self.backend.reference(path_length=path_length),
            time=types.time(step_size=0.1),
            frames=frames.of(steps),
            path_parameter=self.backend.path_parameter_of,
            wheelbase=2.0,
            vehicle_width=1.0,
            max_contouring_error=max_contouring_error,
            max_lag_error=max_lag_error,
            plots=plots,
        )
