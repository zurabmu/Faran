from faran import access
from faran_visualizer import (
    VisualizationDescription,
    visualizer,
    configure as configure_visualizer,
)

import numpy as np
from pytest import fixture, mark

from tests.dsl import backends
from tests.examples import arm
from tests.utilities import (
    VisualizationData,
    arm_visualization,
    positions_of,
    project_root,
)


@fixture(scope="session", autouse=True)
def configure_visualizer_output_directory() -> None:
    configure_visualizer(output_directory=project_root() / "tests" / "visualizations")


@backends.parametrize(
    ["configuration", "configuration_name"],
    numpy=[(arm.numpy.tip_following_circle(), "numpy-tip-following-circle")],
    jax=lambda: [(arm.jax.tip_following_circle(), "jax-tip-following-circle")],
)
@mark.visualize.with_args(visualizer.simulation, lambda seed: f"arm-{seed}")
@mark.filterwarnings("error")
@mark.integration
def test_that_planner_makes_tip_of_arm_follow_circle(
    visualization: VisualizationData[VisualizationDescription],
    configuration: arm.ArmPlannerConfiguration,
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

    for step in range(step_count := 400):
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

    states = registry.data(access.states.require()).batched()
    chain = np.stack(
        [
            positions_of(frame.poses(states))
            for frame in [*configuration.joints, configuration.tip]
        ],
        axis=1,
    )
    targets = circle.query(time_step_size * np.arange(step_count)).poses()
    references = np.stack([targets.x(), targets.y()], axis=1)
    errors = np.linalg.norm(chain[:, -1] - references, axis=1)

    visualization.data_is(
        arm_visualization(
            chain=chain,
            plans=[
                positions_of(configuration.tip.poses(trajectory.optimal.batched()))
                for trajectory in registry.data(access.trajectories.require())
            ],
            references=references,
            errors=errors,
            time_step_size=time_step_size,
        )
    ).seed_is(configuration_name)

    # The second revolution, on a circle with a radius of 0.15 m
    assert (mean_error := errors[200:].mean()) < (max_mean_error := 0.04), (
        f"The tip of the arm deviated too far from the circle in the second "
        f"revolution. Mean error: {mean_error:.3f} m, expected < {max_mean_error} m"
    )
