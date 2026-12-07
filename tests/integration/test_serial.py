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
    PoseTrackingErrorMetric,
    StateBatch,
    StateSequence,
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
    def circle(self) -> PlanarPoseTrajectory[PlanarPoseReference]:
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
    def error_metric(self) -> PoseTrackingErrorMetric[StateBatchT]:
        """Returns the metric of the distance between the tip and the circle."""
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


@backends.parametrize(
    ["configuration", "configuration_name"],
    numpy=[(arm.numpy.tip_following_circle(), "numpy-tip-following-circle")],
    jax=lambda: [(arm.jax.tip_following_circle(), "jax-tip-following-circle")],
)
@mark.visualize.with_args(visualizer.simulation, lambda seed: f"arm-{seed}")
@mark.filterwarnings("error")
@mark.integration
def test_that_tracked_frame_of_serial_chain_stays_close_to_reference[
    StateT,
    StateBatchT: StateBatch,
    InputSequenceT: ControlInputSequence,
    InputBatchT: ControlInputBatch,
](
    visualization: VisualizationData[VisualizationDescription],
    configuration: ArmPlannerConfiguration[
        StateT, StateBatchT, InputSequenceT, InputBatchT
    ],
    configuration_name: str,
) -> None:
    planner = configuration.planner
    model = configuration.model
    circle = configuration.circle
    registry = configuration.registry
    time_step_size = model.time_step_size

    current_state = configuration.initial_state
    nominal_input = configuration.nominal_input
    horizon_times = time_step_size * np.arange(1, nominal_input.horizon + 1)

    for step in range(400):
        configuration.reference.replace(
            circle.query(step * time_step_size + horizon_times)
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
            circle=circle,
            errors=errors,
            time_step_size=time_step_size,
        )
    ).seed_is(configuration_name)

    # The second revolution, on a circle with a radius of 0.15 m
    assert (mean_error := errors.position[200:].mean()) < (max_mean_error := 0.04), (
        f"The tip of the arm deviated too far from the circle in the second "
        f"revolution. Mean error: {mean_error:.3f} m, expected < {max_mean_error} m"
    )
