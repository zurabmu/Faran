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


class test_that_step_size_is_correct:
    @staticmethod
    def cases(types) -> Sequence[tuple]:
        return [
            (time := types.time(step_size=0.25), expected := 0.25),
        ]

    @backends.parametrize(
        ["time", "expected"],
        numpy=cases(types=types.numpy),
        jax=lambda cases=cases: cases(types=types.jax),
    )
    def test(self, time: Time, expected: float) -> None:
        assert time.step_size == approx(expected)


class test_that_time_of_one_step_is_returned_as_a_float:
    @staticmethod
    def cases(types) -> Sequence[tuple]:
        return [
            (time := types.time(step_size=0.25), step := 4, expected := 1.0),
        ]

    @backends.parametrize(
        ["time", "step", "expected"],
        numpy=cases(types=types.numpy),
        jax=lambda cases=cases: cases(types=types.jax),
    )
    def test(self, time: Time, step: int, expected: float) -> None:
        at = time.at(step)

        assert isinstance(at, float)
        assert at == approx(expected)


class test_that_times_of_numpy_steps_are_returned_as_a_numpy_array:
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


class test_that_step_size_as_a_jax_scalar_is_correct:
    @staticmethod
    def cases(types) -> Sequence[tuple]:
        return [
            (time := types.time(step_size=0.25), expected := 0.25),
        ]

    @backends.parametrize(
        ["time", "expected"],
        numpy=[],
        jax=lambda cases=cases: cases(types=types.jax),
    )
    def test(self, time: "JaxTime", expected: float) -> None:
        step_size = time.step_size_scalar

        assert isinstance(step_size, jax.Array)
        assert step_size.shape == ()
        assert float(step_size) == approx(expected)


class test_that_times_of_jax_steps_are_returned_as_a_jax_array_of_the_same_shape:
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


class test_that_times_of_traced_steps_are_computed_in_a_compiled_function:
    @staticmethod
    def cases(types) -> Sequence[tuple]:
        return [
            (
                time := types.time(step_size=0.5),
                steps := jnp.asarray(3),
                expected := np.array(1.5),
            ),
            (
                time := types.time(step_size=0.5),
                steps := jnp.array([0, 1, 3]),
                expected := np.array([0.0, 0.5, 1.5]),
            ),
        ]

    @backends.parametrize(
        ["time", "steps", "expected"],
        numpy=[],
        jax=lambda cases=cases: cases(types=types.jax),
    )
    def test(self, time: "JaxTime", steps: "jax.Array", expected: np.ndarray) -> None:
        at = jax.jit(lambda time, steps: time.at(steps))

        times = at(time, steps)

        assert times.shape == expected.shape
        assert np.allclose(times, expected)
