from typing import NamedTuple

from faran.types import (
    Array,
    NumPyIlqrDerivatives,
    NumPyIlqrDerivativeProvider,
    NumPyIlqrLineSearch,
    NumPyIlqrRegularization,
)
from faran.ilqr.basic.backward import backward_pass
from faran.ilqr.basic.problem import Problem, Trajectory
from faran.ilqr.basic.search import Direction

from jaxtyping import Float

import numpy as np


class Iteration(NamedTuple):
    trajectory: Trajectory
    regularization: NumPyIlqrRegularization


class Attempt(NamedTuple):
    iteration: Iteration
    finished: bool


def improved(
    problem: Problem,
    trajectory: Trajectory,
    *,
    iterations: int,
    derivatives: NumPyIlqrDerivativeProvider,
    regularization: NumPyIlqrRegularization,
    search: NumPyIlqrLineSearch,
) -> tuple[Trajectory, Float[Array, "I T"]]:
    iteration = Iteration(trajectory=trajectory, regularization=regularization)
    costs = []

    for _ in range(iterations):
        # NOTE: As in the iLQG code of Tassa, the remaining iterations leave the
        # trajectory unchanged once the regularization exceeds its maximum.
        if not iteration.regularization.exceeded:
            iteration = iterated(
                problem, iteration, derivatives=derivatives, search=search
            )

        costs.append(iteration.trajectory.costs)

    return iteration.trajectory, np.stack(costs)


def iterated(
    problem: Problem,
    iteration: Iteration,
    *,
    derivatives: NumPyIlqrDerivativeProvider,
    search: NumPyIlqrLineSearch,
) -> Iteration:
    nominal = iteration.trajectory
    nominal_derivatives = derivatives(
        initial_state=nominal.states[0],
        states=nominal.states[1:],
        inputs=nominal.inputs,
    )
    attempt = Attempt(iteration=iteration, finished=False)

    while not attempt.finished:
        attempt = attempted(
            problem,
            nominal,
            nominal_derivatives,
            regularization=attempt.iteration.regularization,
            search=search,
        )

    return attempt.iteration


def attempted(
    problem: Problem,
    nominal: Trajectory,
    derivatives: NumPyIlqrDerivatives,
    *,
    regularization: NumPyIlqrRegularization,
    search: NumPyIlqrLineSearch,
) -> Attempt:
    policy = backward_pass(derivatives, regularization=regularization.value)

    if policy is None:
        increased = regularization.increased()

        return Attempt(
            iteration=Iteration(nominal, increased), finished=increased.exceeded
        )

    direction = Direction(problem=problem, nominal=nominal, policy=policy)
    selection = search.search(direction)
    candidate = direction.trajectory(selection.step_size)
    changed = regularization.after_line_search(
        accepted=selection.accepted,
        actual_reduction=nominal.cost - candidate.cost,
        expected_reduction=float(
            direction.expected_reductions(np.array([selection.step_size]))[0]
        ),
    )

    # NOTE: A rejected line search ends the iteration, as in the iLQG code of Tassa, so
    # that the line search runs once in each iteration.
    return Attempt(
        iteration=Iteration(candidate if selection.accepted else nominal, changed),
        finished=True,
    )
