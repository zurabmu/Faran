from typing import Protocol, Sequence

from faran import State, types

import numpy as np

from tests.dsl import backends


class SequenceOfStates(Protocol):
    def step(self, index: int) -> State:
        """Returns the state at the given time step index."""
        ...


class test_that_simple_state_sequence_returns_the_state_at_a_step:
    @staticmethod
    def cases(types) -> Sequence[tuple]:
        return [
            (
                types.simple.state_sequence.of_states(
                    [
                        types.simple.state.create(np.array([0.0, 1.0])),
                        types.simple.state.create(np.array([2.0, 3.0])),
                    ]
                ),
                1,
                np.array([2.0, 3.0]),
            )
        ]

    @backends.parametrize(
        ["sequence", "index", "expected"],
        numpy=cases(types=types.numpy),
        jax=lambda cases=cases: cases(types=types.jax),
    )
    def test(
        self, sequence: SequenceOfStates, index: int, expected: np.ndarray
    ) -> None:
        assert np.allclose(sequence.step(index), expected)


class test_that_augmented_state_sequence_returns_the_state_at_a_step:
    @staticmethod
    def cases(types) -> Sequence[tuple]:
        return [
            (
                types.augmented.state_sequence.of(
                    physical=types.simple.state_sequence.of_states(
                        [
                            types.simple.state.create(np.array([0.0, 1.0])),
                            types.simple.state.create(np.array([2.0, 3.0])),
                        ]
                    ),
                    virtual=types.simple.state_sequence.of_states(
                        [
                            types.simple.state.create(np.array([10.0])),
                            types.simple.state.create(np.array([20.0])),
                        ]
                    ),
                ),
                1,
                np.array([2.0, 3.0, 20.0]),
            )
        ]

    @backends.parametrize(
        ["sequence", "index", "expected"],
        numpy=cases(types=types.numpy),
        jax=lambda cases=cases: cases(types=types.jax),
    )
    def test(
        self, sequence: SequenceOfStates, index: int, expected: np.ndarray
    ) -> None:
        assert np.allclose(sequence.step(index), expected)
