from typing import NamedTuple

from faran.types import (
    JaxIlqrDerivativeProvider,
    JaxIlqrLineSearch,
    JaxIlqrRegularization,
)
from faran.ilqr.accelerated.backward import backward_pass
from faran.ilqr.accelerated.problem import Problem, Trajectory
from faran.ilqr.accelerated.search import Direction

from jaxtyping import Array as JaxArray, Bool, Float

import jax
import jax.numpy as jnp


class Iteration(NamedTuple):
    trajectory: Trajectory
    regularization: JaxIlqrRegularization


class Attempt(NamedTuple):
    iteration: Iteration
    finished: Bool[JaxArray, ""]


def improved(
    problem: Problem,
    trajectory: Trajectory,
    *,
    iterations: int,
    derivatives: JaxIlqrDerivativeProvider,
    regularization: JaxIlqrRegularization,
    search: JaxIlqrLineSearch,
) -> tuple[Trajectory, Float[JaxArray, "I T"]]:
    def iterate(
        iteration: Iteration, _: None
    ) -> tuple[Iteration, Float[JaxArray, " T"]]:
        # NOTE: As in the iLQG code of Tassa, the remaining iterations leave the
        # trajectory unchanged once the regularization exceeds its maximum.
        next_iteration = jax.lax.cond(
            iteration.regularization.exceeded,
            lambda: iteration,
            lambda: iterated(
                problem, iteration, derivatives=derivatives, search=search
            ),
        )

        return next_iteration, next_iteration.trajectory.costs

    last, costs = jax.lax.scan(
        iterate,
        Iteration(trajectory=trajectory, regularization=regularization),
        length=iterations,
    )

    return last.trajectory, costs


def iterated(
    problem: Problem,
    iteration: Iteration,
    *,
    derivatives: JaxIlqrDerivativeProvider,
    search: JaxIlqrLineSearch,
) -> Iteration:
    nominal = iteration.trajectory
    nominal_derivatives = derivatives(
        initial_state=nominal.states[0],
        states=nominal.states[1:],
        inputs=nominal.inputs,
    )

    def attempt(previous: Attempt) -> Attempt:
        regularization = previous.iteration.regularization
        policy = backward_pass(nominal_derivatives, regularization=regularization.value)

        def after_failed_backward_pass() -> Attempt:
            increased = regularization.increased()

            return Attempt(
                iteration=Iteration(nominal, increased), finished=increased.exceeded
            )

        def after_line_search() -> Attempt:
            direction = Direction(problem=problem, nominal=nominal, policy=policy)
            selection = search.search(direction)
            candidate = direction.trajectory(selection.step_size)
            changed = regularization.after_line_search(
                accepted=selection.accepted,
                actual_reduction=nominal.cost - candidate.cost,
                expected_reduction=direction.expected_reductions(
                    selection.step_size[None]
                )[0],
            )

            # NOTE: A rejected line search ends the iteration, as in the iLQG code of
            # Tassa, so that the line search runs once in each iteration.
            return Attempt(
                iteration=Iteration(
                    selected(selection.accepted, candidate, nominal), changed
                ),
                finished=jnp.asarray(True),
            )

        return jax.lax.cond(
            policy.failed, after_failed_backward_pass, after_line_search
        )

    return jax.lax.while_loop(
        lambda attempt: ~attempt.finished,
        attempt,
        Attempt(iteration=iteration, finished=jnp.asarray(False)),
    ).iteration


def selected[T](condition: Bool[JaxArray, ""], when_true: T, when_false: T) -> T:
    return jax.tree.map(
        lambda true, false: jnp.where(condition, true, false), when_true, when_false
    )
