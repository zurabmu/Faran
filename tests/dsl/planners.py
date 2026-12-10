from typing import Any, NamedTuple, Protocol

from faran import Control, Sampler, mppi as create_mppi, temperature, types

import numpy as np

from tests.dsl import stubs, mppi as data


class PlannerStep[InputSequenceT, WeightsT](Protocol):
    def __call__(self) -> Control[InputSequenceT, WeightsT]:
        """Runs one step of the planner and returns its control."""
        ...


class SamplerDecorator[S: Sampler[Any, Any]](Protocol):
    def __call__(self, sampler: Sampler[Any, Any], /) -> S:
        """Returns a sampler that wraps `sampler`."""
        ...


class PlannerWithSampler[InputSequenceT, WeightsT, S, InputBatchT](NamedTuple):
    step: PlannerStep[InputSequenceT, WeightsT]
    sampler: S
    samples: InputBatchT


def undecorated[S: Sampler[Any, Any]](sampler: S) -> S:
    return sampler


class numpy:
    @staticmethod
    def stepping_with(
        cost_function: types.numpy.CostFunction,
    ) -> PlannerStep[types.numpy.simple.ControlInputSequence, types.numpy.Weights]:
        """Returns a function that runs one step of a planner with the given cost function."""
        return numpy.stepping_with_sampler(cost_function, decorate=undecorated).step

    @staticmethod
    def stepping_with_sampler[S: Sampler[Any, Any]](
        cost_function: types.numpy.CostFunction,
        *,
        decorate: SamplerDecorator[S],
    ) -> PlannerWithSampler[
        types.numpy.simple.ControlInputSequence,
        types.numpy.Weights,
        S,
        types.numpy.simple.ControlInputBatch,
    ]:
        """Returns a function that runs one step of a planner whose sampler `decorate`
        wraps, the wrapped sampler, and the samples it draws."""
        mppi = create_mppi.numpy.base(
            model=stubs.DynamicalModel.returns(
                rollouts=data.numpy.state_batch(
                    np.random.rand(T := 3, D_x := 2, M := 2)
                ),
                when_control_inputs_are=(
                    samples := data.numpy.control_input_batch(
                        np.random.rand(T, D_u := 2, M)
                    )
                ),
                and_initial_state_is=(initial_state := data.numpy.state(np.zeros(D_x))),
            ),
            cost_function=cost_function,
            sampler=(
                sampler := decorate(
                    stubs.Sampler.returns(
                        samples,
                        when_nominal_input_is=(
                            nominal_input := data.numpy.control_input_sequence(
                                np.zeros((T, D_u))
                            )
                        ),
                    )
                )
            ),
            temperature=temperature.numpy.constant(1.0),
        )

        return PlannerWithSampler(
            step=lambda: mppi.step(
                nominal_input=nominal_input,
                initial_state=initial_state,
            ),
            sampler=sampler,
            samples=samples,
        )


class jax:
    @staticmethod
    def stepping_with(
        cost_function: "types.jax.CostFunction",
    ) -> "PlannerStep[types.jax.simple.ControlInputSequence, types.jax.Weights]":
        """Returns a function that runs one step of a planner with the given cost function."""
        return jax.stepping_with_sampler(cost_function, decorate=undecorated).step

    @staticmethod
    def stepping_with_sampler[S: Sampler[Any, Any]](
        cost_function: "types.jax.CostFunction",
        *,
        decorate: SamplerDecorator[S],
    ) -> "PlannerWithSampler[types.jax.simple.ControlInputSequence, types.jax.Weights, S, types.jax.simple.ControlInputBatch]":
        """Returns a function that runs one step of a planner whose sampler `decorate`
        wraps, the wrapped sampler, and the samples it draws."""
        mppi = create_mppi.jax.base(
            model=stubs.DynamicalModel.returns(
                rollouts=data.jax.state_batch(np.random.rand(T := 3, D_x := 2, M := 2)),
                when_control_inputs_are=(
                    samples := data.jax.control_input_batch(
                        np.random.rand(T, D_u := 2, M)
                    )
                ),
                and_initial_state_is=(initial_state := data.jax.state(np.zeros(D_x))),
            ),
            cost_function=cost_function,
            sampler=(
                sampler := decorate(
                    stubs.Sampler.returns(
                        samples,
                        when_nominal_input_is=(
                            nominal_input := data.jax.control_input_sequence(
                                np.zeros((T, D_u))
                            )
                        ),
                    )
                )
            ),
            temperature=temperature.jax.constant(1.0),
        )

        return PlannerWithSampler(
            step=lambda: mppi.step(
                nominal_input=nominal_input,
                initial_state=initial_state,
            ),
            sampler=sampler,
            samples=samples,
        )
