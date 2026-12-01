from typing import Sequence

from faran import State, StateSequence, types

import numpy as np

from tests.dsl import backends


class test_that_state_sequence_returns_the_state_at_a_step:
    @staticmethod
    def cases(types) -> Sequence[tuple]:
        return [
            (
                sequence := types.bicycle.state_sequence.of_states(
                    bicycle := [
                        types.bicycle.state.create(
                            x=0.0, y=1.0, heading=0.5, speed=2.0
                        ),
                        types.bicycle.state.create(
                            x=3.0, y=4.0, heading=1.0, speed=5.0
                        ),
                    ]
                ),
                index := 1,
                expected := bicycle[index],
            ),
            (
                sequence := types.unicycle.state_sequence.of_states(
                    unicycle := [
                        types.unicycle.state.create(x=0.0, y=1.0, heading=0.5),
                        types.unicycle.state.create(x=3.0, y=4.0, heading=1.0),
                    ]
                ),
                index := 1,
                expected := unicycle[index],
            ),
            (
                sequence := types.simple.state_sequence.of_states(
                    simple := [
                        types.simple.state.create(np.array([10.0])),
                        types.simple.state.create(np.array([20.0])),
                    ]
                ),
                index := 1,
                expected := simple[index],
            ),
            (
                sequence := types.augmented.state_sequence.of(
                    physical=types.bicycle.state_sequence.of_states(bicycle),
                    virtual=types.simple.state_sequence.of_states(simple),
                ),
                index := 1,
                expected := types.augmented.state.of(
                    physical=bicycle[index], virtual=simple[index]
                ),
            ),
            (
                sequence := types.serial.state_sequence.of_states(
                    serial := [
                        types.serial.state.create(
                            positions=np.array([0.2, 0.9]),
                            velocities=np.array([0.1, -0.3]),
                        ),
                        types.serial.state.create(
                            positions=np.array([0.4, 1.1]),
                            velocities=np.array([0.5, 0.7]),
                        ),
                    ]
                ),
                index := 1,
                expected := serial[index],
            ),
        ]

    @backends.parametrize(
        ["sequence", "index", "expected"],
        numpy=cases(types=types.numpy),
        jax=lambda cases=cases: cases(types=types.jax),
    )
    def test(self, sequence: StateSequence, index: int, expected: State) -> None:
        assert np.allclose(sequence.step(index), expected)
