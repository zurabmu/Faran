from typing import Sequence

from faran import State, StateSequence, types

import numpy as np

from tests.dsl import backends


class test_that_state_sequence_returns_the_state_at_a_step:
    @staticmethod
    def cases(types) -> Sequence[tuple]:
        bicycle = [
            types.bicycle.state.create(x=0.0, y=1.0, heading=0.5, speed=2.0),
            types.bicycle.state.create(x=3.0, y=4.0, heading=1.0, speed=5.0),
        ]
        unicycle = [
            types.unicycle.state.create(x=0.0, y=1.0, heading=0.5),
            types.unicycle.state.create(x=3.0, y=4.0, heading=1.0),
        ]
        simple = [
            types.simple.state.create(np.array([10.0])),
            types.simple.state.create(np.array([20.0])),
        ]
        return [
            (types.bicycle.state_sequence.of_states(bicycle), 1, bicycle[1]),
            (types.unicycle.state_sequence.of_states(unicycle), 1, unicycle[1]),
            (types.simple.state_sequence.of_states(simple), 1, simple[1]),
            (
                types.augmented.state_sequence.of(
                    physical=types.bicycle.state_sequence.of_states(bicycle),
                    virtual=types.simple.state_sequence.of_states(simple),
                ),
                1,
                types.augmented.state.of(physical=bicycle[1], virtual=simple[1]),
            ),
        ]

    @backends.parametrize(
        ["sequence", "index", "expected"],
        numpy=cases(types=types.numpy),
        jax=lambda cases=cases: cases(types=types.jax),
    )
    def test(self, sequence: StateSequence, index: int, expected: State) -> None:
        assert np.allclose(sequence.step(index), expected)
