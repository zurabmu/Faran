from typing import Sequence

from faran import (
    PlanarPose,
    ilqr as create_ilqr,
    costs as create_costs,
    extract as create_extract,
    trajectory as create_trajectory,
    types,
)

import numpy as np
from pytest import approx

from needy import needs
from tests.dsl import backends, probe, serial

with needs.modules(probe.jax):
    from faran import Ilqr
    from faran.types import JaxState, JaxControlInputSequence


class test_that_the_optimum_is_reached_in_one_iteration_when_dynamics_are_linear_and_costs_are_quadratic:
    @staticmethod
    def cases(
        create_ilqr, create_costs, create_extract, create_trajectory, types, serial
    ) -> Sequence[tuple]:
        # NOTE: A cart that slides along x is not affected by gravity, so the dynamics
        # are linear, and the tracking cost of the cart position is quadratic.
        cart = serial.chain_on_rail(
            links=[],
            cart_mass=2.0,
            gravity=9.81,
            time=(time := types.time(step_size=0.1)),
            substep_count=1,
        )
        target = create_trajectory.planar.pose.constant(PlanarPose.of(x=1.0))

        return [
            (
                planner := create_ilqr.base(
                    model=cart,
                    cost_function=create_costs.combined(
                        create_costs.tracking.planar_pose(
                            reference=create_costs.tracking.reference.external(
                                target.query(time.at(np.arange(1, (horizon := 20) + 1)))
                            ),
                            frame=create_extract.serial.frame(cart, link=1),
                            time=time,
                            position_weights={"along": 10.0, "across": 10.0},
                            velocity_weights={"x": 1.0},
                        ),
                        create_costs.comfort.control_effort(weights=np.array([0.01])),
                    ),
                    to_states=types.serial.state_batch.wrap,
                    to_inputs=types.simple.control_input_batch.create,
                    iterations=2,
                ),
                nominal_input := types.serial.control_input_sequence.create(
                    efforts=np.zeros((horizon, 1))
                ),
                initial_state := types.serial.state.create(
                    positions=np.zeros(1), velocities=np.zeros(1)
                ),
            ),
        ]

    @backends.parametrize(
        ["planner", "nominal_input", "initial_state"],
        numpy=[],
        jax=lambda cases=cases: cases(
            create_ilqr=create_ilqr.jax,
            create_costs=create_costs.jax,
            create_extract=create_extract.jax,
            create_trajectory=create_trajectory.jax,
            types=types.jax,
            serial=serial.jax,
        ),
    )
    def test[InputSequenceT: JaxControlInputSequence](
        self,
        planner: "Ilqr[JaxState, InputSequenceT]",
        nominal_input: InputSequenceT,
        initial_state: "JaxState",
    ) -> None:
        control = planner.step(nominal_input=nominal_input, initial_state=initial_state)
        nominal_cost, first_cost, second_cost = np.asarray(control.debug.costs).sum(
            axis=1
        )

        assert first_cost < nominal_cost
        assert second_cost == approx(first_cost, rel=1e-6)
