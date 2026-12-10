from typing import Any, Protocol, Sequence

from faran import DynamicalModel, PlanarPoint, model as create_model, types

import numpy as np

from needy import needs
from tests.dsl import backends, probe, serial

with needs.modules(probe.jax):
    from faran.types import (
        JaxState,
        JaxStateBatch,
        JaxControlInputBatch,
        JaxTransition,
        JaxStateBatchCreator,
        JaxControlInputBatchCreator,
    )

    import jax.numpy as jnp


class TransitionModel[StateT, StateBatchT, InputBatchT](
    DynamicalModel[StateT, Any, StateBatchT, Any, InputBatchT], Protocol
):
    def transition(self, *, horizon: int) -> "JaxTransition[StateBatchT, InputBatchT]":
        """Returns the transition for each time step of a horizon."""
        ...


class test_that_simulated_states_are_reproduced_by_the_transition_of_each_time_step:
    @staticmethod
    def cases(create_model, types, serial) -> Sequence[tuple]:
        rng = np.random.default_rng(seed=0)
        horizon, rollout_count = 12, 3

        def inputs_of(dimension: int) -> np.ndarray:
            return rng.normal(size=(horizon, dimension, rollout_count))

        return [
            (
                model := create_model.bicycle.dynamical(
                    time=types.time(step_size=0.1),
                    wheelbase=2.5,
                    speed_limits=(0.0, 15.0),
                    steering_limits=(-0.5, 0.5),
                    acceleration_limits=(-3.0, 3.0),
                ),
                inputs := types.bicycle.control_input_batch.create(array=inputs_of(2)),
                initial_state := types.bicycle.state.create(
                    x=1.0, y=2.0, heading=0.3, speed=4.0
                ),
                to_states := types.bicycle.state_batch.wrap,
                to_inputs := types.bicycle.control_input_batch.create,
            ),
            (
                model := create_model.unicycle.dynamical(
                    time=types.time(step_size=0.1),
                    speed_limits=(0.0, 2.0),
                    angular_velocity_limits=(-1.0, 1.0),
                ),
                inputs := types.unicycle.control_input_batch.create(array=inputs_of(2)),
                initial_state := types.unicycle.state.create(x=1.0, y=2.0, heading=0.3),
                to_states := types.unicycle.state_batch.wrap,
                to_inputs := types.unicycle.control_input_batch.create,
            ),
            (
                model := create_model.integrator.dynamical(
                    time=types.time(step_size=0.1), state_limits=(-1.0, 1.0)
                ),
                inputs := types.simple.control_input_batch.create(inputs_of(2)),
                initial_state := types.simple.state.create(np.array([0.5, -0.5])),
                to_states := types.simple.state_batch.wrap,
                to_inputs := types.simple.control_input_batch.create,
            ),
            (
                model := create_model.serial.dynamical(
                    mount=create_model.serial.mount.moving(
                        motion=create_model.serial.mount.motion.external(
                            types.serial.motion.create(
                                accelerations=types.serial.acceleration_sequence.create(
                                    x=rng.normal(size=horizon),
                                    y=rng.normal(size=horizon),
                                    angular=rng.normal(size=horizon),
                                )
                            )
                        )
                    ),
                    links=serial.triple_pendulum_links(),
                    tip=create_model.serial.tip.loaded(
                        wrench=create_model.serial.tip.wrench.external(
                            types.serial.wrench_sequence.create(
                                force_x=rng.normal(size=horizon),
                                force_y=rng.normal(size=horizon),
                                moment=rng.normal(size=horizon),
                            )
                        ),
                        point=PlanarPoint.of(x=0.5),
                    ),
                    gravity=9.81,
                    integration_scheme=create_model.serial.integration_scheme.semi_implicit_euler(
                        time=types.time(step_size=0.02), substep_count=2
                    ),
                ),
                inputs := types.simple.control_input_batch.create(inputs_of(3)),
                initial_state := types.serial.state.create(
                    positions=np.array([0.1, -0.4, 0.7]),
                    velocities=np.array([0.0, 0.5, -0.2]),
                ),
                to_states := types.serial.state_batch.wrap,
                to_inputs := types.simple.control_input_batch.create,
            ),
        ]

    @backends.parametrize(
        ["model", "inputs", "initial_state", "to_states", "to_inputs"],
        numpy=[],
        jax=lambda cases=cases: cases(
            create_model=create_model.jax, types=types.jax, serial=serial.jax
        ),
    )
    def test[
        StateT: JaxState,
        StateBatchT: JaxStateBatch,
        InputBatchT: JaxControlInputBatch,
    ](
        self,
        model: TransitionModel[StateT, StateBatchT, InputBatchT],
        inputs: InputBatchT,
        initial_state: StateT,
        to_states: "JaxStateBatchCreator[StateBatchT]",
        to_inputs: "JaxControlInputBatchCreator[InputBatchT]",
    ) -> None:
        transition = model.transition(horizon=inputs.horizon)
        states = to_states(
            array=jnp.tile(
                initial_state.array[None, :, None], (1, 1, inputs.rollout_count)
            )
        )
        stepped = []

        for time_step in range(inputs.horizon):
            states = transition(
                inputs=to_inputs(array=inputs.array[time_step : time_step + 1]),
                states=states,
                time_step=jnp.asarray(time_step),
            )
            stepped.append(np.asarray(states)[0])

        assert np.allclose(stepped, model.simulate(inputs, initial_state), atol=1e-5)
