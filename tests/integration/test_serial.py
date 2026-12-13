from typing import Protocol, Sequence

from faran import (
    ControlInputBatch,
    ControlInputSequence,
    DynamicalModel,
    ExternalPoseReference,
    MetricRegistry,
    Mppi,
    PlanarPoseReference,
    PlanarPoseTrajectory,
    PlanarPoseTrackingErrorMetric,
    StateBatch,
    StateSequence,
    Time,
    access,
)
from faran.types import PlanarFramePoseExtractor
from faran_visualizer import (
    VisualizationDescription,
    visualizer,
    configure as configure_visualizer,
)

import numpy as np
from pytest import fixture, mark

from tests.dsl import backends
from tests.examples import arm
from tests.utilities import VisualizationData, arm_visualization, project_root


@fixture(scope="session", autouse=True)
def configure_visualizer_output_directory() -> None:
    configure_visualizer(output_directory=project_root() / "tests" / "visualizations")


class ArmPlannerConfiguration[
    StateT,
    StateBatchT: StateBatch,
    InputSequenceT: ControlInputSequence,
    InputBatchT: ControlInputBatch,
](Protocol):
    @property
    def planner(self) -> Mppi[StateT, InputSequenceT]:
        """Returns the planner of the arm."""
        ...

    @property
    def model(
        self,
    ) -> DynamicalModel[
        StateT, StateSequence, StateBatchT, InputSequenceT, InputBatchT
    ]:
        """Returns the model of the arm."""
        ...

    @property
    def time(self) -> Time:
        """Returns the time configuration of the arm."""
        ...

    @property
    def trajectory(self) -> PlanarPoseTrajectory[PlanarPoseReference]:
        """Returns the trajectory that the tip of the arm tracks."""
        ...

    @property
    def reference(self) -> ExternalPoseReference[PlanarPoseReference]:
        """Returns the reference of the planner, which is replaced in each step."""
        ...

    @property
    def tip(self) -> PlanarFramePoseExtractor[StateBatchT]:
        """Returns the tracked frame at the tip of the arm."""
        ...

    @property
    def joints(self) -> Sequence[PlanarFramePoseExtractor[StateBatchT]]:
        """Returns the frames of the joints of the arm, from the mount to the tip."""
        ...

    @property
    def registry(self) -> MetricRegistry:
        """Returns the metric registry used by the planner."""
        ...

    @property
    def error_metric(self) -> PlanarPoseTrackingErrorMetric[StateBatchT]:
        """Returns the metric of the distance between the tip and the trajectory of the tip."""
        ...

    @property
    def temperature(self) -> float:
        """Returns the temperature parameter to be used by the MPPI planner."""
        ...

    @property
    def initial_state(self) -> StateT:
        """Returns the initial state of the arm."""
        ...

    @property
    def nominal_input(self) -> InputSequenceT:
        """Returns the nominal control input sequence."""
        ...


class test_that_tracked_frame_of_serial_chain_stays_close_to_reference:
    @staticmethod
    def cases(arm, backend: str) -> Sequence[tuple]:
        return [
            (
                configuration := arm.tip_following_circle(),
                step_count := 400,
                settling_step_count := 200,
                max_mean_error := 0.04,
                configuration_name := f"{backend}-tip-following-circle",
            ),
        ]

    @backends.parametrize(
        [
            "configuration",
            "step_count",
            "settling_step_count",
            "max_mean_error",
            "configuration_name",
        ],
        numpy=cases(arm=arm.numpy, backend="numpy"),
        jax=lambda cases=cases: cases(arm=arm.jax, backend="jax"),
    )
    @mark.visualize.with_args(visualizer.simulation, lambda seed: f"arm-{seed}")
    @mark.filterwarnings("error")
    @mark.integration
    def test[
        StateT,
        StateBatchT: StateBatch,
        InputSequenceT: ControlInputSequence,
        InputBatchT: ControlInputBatch,
    ](
        self,
        visualization: VisualizationData[VisualizationDescription],
        configuration: ArmPlannerConfiguration[
            StateT, StateBatchT, InputSequenceT, InputBatchT
        ],
        step_count: int,
        settling_step_count: int,
        max_mean_error: float,
        configuration_name: str,
    ) -> None:
        planner = configuration.planner
        model = configuration.model
        trajectory = configuration.trajectory
        registry = configuration.registry
        time = configuration.time

        current_state = configuration.initial_state
        nominal_input = configuration.nominal_input
        horizon_steps = np.arange(1, nominal_input.horizon + 1)

        for step in range(step_count):
            configuration.reference.replace(
                trajectory.query(time.at(step + horizon_steps))
            )
            control = planner.step(
                temperature=configuration.temperature,
                nominal_input=nominal_input,
                initial_state=current_state,
            )
            nominal_input = control.nominal
            current_state = model.step(inputs=control.optimal, state=current_state)

        errors = registry.get(configuration.error_metric)

        visualization.data_is(
            arm_visualization(
                states=registry.data(
                    access.states.assume(StateSequence[StateBatchT]).require()
                ),
                trajectories=registry.data(access.trajectories.require()),
                joints=configuration.joints,
                tip=configuration.tip,
                errors=errors,
                time=time,
            )
        ).seed_is(configuration_name)

        assert (
            mean_error := errors.position[settling_step_count:].mean()
        ) < max_mean_error, (
            f"The tracked frame deviated too far from the reference after step "
            f"{settling_step_count}. Mean error: {mean_error:.3f} m, "
            f"expected < {max_mean_error} m"
        )
