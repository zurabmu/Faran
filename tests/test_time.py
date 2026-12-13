from typing import Sequence

from faran import types, Time

import numpy as np
from needy import needs
from pytest import approx

from tests.dsl import backends, probe

with needs.modules(probe.jax):
    from faran.types import JaxTime

    import jax
    import jax.numpy as jnp


class test_that_time_of_a_step_is_the_step_times_the_step_size:
    @staticmethod
    def cases(types) -> Sequence[tuple]:
        return [
            (time := types.time(step_size=0.5), step := 3, expected := 1.5),
        ]

    @backends.parametrize(
        ["time", "step", "expected"],
        numpy=cases(types=types.numpy),
        jax=lambda cases=cases: cases(types=types.jax),
    )
    def test(self, time: Time, step: int, expected: float) -> None:
        assert time.at(step) == approx(expected)


class test_that_times_of_steps_are_the_steps_times_the_step_size:
    @staticmethod
    def cases(types) -> Sequence[tuple]:
        return [
            (
                time := types.time(step_size=0.25),
                steps := np.array([0, 1, 4]),
                expected := np.array([0.0, 0.25, 1.0]),
            ),
        ]

    @backends.parametrize(
        ["time", "steps", "expected"],
        numpy=cases(types=types.numpy),
        jax=lambda cases=cases: cases(types=types.jax),
    )
    def test(self, time: Time, steps: np.ndarray, expected: np.ndarray) -> None:
        times = time.at(steps)

        assert isinstance(times, np.ndarray)
        assert np.allclose(times, expected)


class test_that_times_of_jax_steps_are_jax_arrays_of_the_shape_of_the_steps:
    @staticmethod
    def cases(types) -> Sequence[tuple]:
        return [
            (
                time := types.time(step_size=0.5),
                steps := jnp.array([[1, 2], [3, 4]]),
                expected := np.array([[0.5, 1.0], [1.5, 2.0]]),
            ),
        ]

    @backends.parametrize(
        ["time", "steps", "expected"],
        numpy=[],
        jax=lambda cases=cases: cases(types=types.jax),
    )
    def test(self, time: "JaxTime", steps: "jax.Array", expected: np.ndarray) -> None:
        times = time.at(steps)

        assert isinstance(times, jax.Array)
        assert times.shape == expected.shape
        assert np.allclose(times, expected)


class test_that_time_of_a_traced_step_is_computed_inside_a_compiled_function:
    @staticmethod
    def cases(types) -> Sequence[tuple]:
        return [
            (
                time := types.time(step_size=0.5),
                step := jnp.asarray(3),
                expected := 1.5,
            ),
        ]

    @backends.parametrize(
        ["time", "step", "expected"],
        numpy=[],
        jax=lambda cases=cases: cases(types=types.jax),
    )
    def test(self, time: "JaxTime", step: "jax.Array", expected: float) -> None:
        at = jax.jit(lambda time, step: time.at(step))

        assert at(time, step) == approx(expected)
