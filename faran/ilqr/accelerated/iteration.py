from typing import NamedTuple

from faran.types import IlqrDerivativeProvider, IlqrLineSearch, IlqrRegularization
from faran.ilqr.accelerated.backward import backward_pass
from faran.ilqr.accelerated.problem import Problem, Trajectory
from faran.ilqr.accelerated.search import line_search

from jaxtyping import Array as JaxArray, Bool, Float

import jax
import jax.numpy as jnp


class Iteration(NamedTuple):
    trajectory: Trajectory
    regularization: IlqrRegularization


class Attempt(NamedTuple):
    iteration: Iteration
    finished: Bool[JaxArray, ""]


def improved(
    problem: Problem,
    trajectory: Trajectory,
    *,
    iterations: int,
    derivatives: IlqrDerivativeProvider,
    regularization: IlqrRegularization,
    search: IlqrLineSearch,
) -> tuple[Trajectory, Float[JaxArray, "I T"]]:
    def iterate(
        iteration: Iteration, _: None
    ) -> tuple[Iteration, Float[JaxArray, " T"]]:
        next_iteration = iterated(
            problem, iteration, derivatives=derivatives, search=search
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
    derivatives: IlqrDerivativeProvider,
    search: IlqrLineSearch,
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
        candidate = line_search(problem, nominal, policy, search=search)
        increased = regularization.increased()

        return Attempt(
            iteration=selected(
                candidate.accepted,
                Iteration(candidate.trajectory, regularization.decreased()),
                Iteration(nominal, increased),
            ),
            finished=candidate.accepted | increased.exceeded,
        )

    return jax.lax.while_loop(
        lambda attempt: ~attempt.finished,
        attempt,
        Attempt(iteration=iteration, finished=jnp.asarray(False)),
    ).iteration


def selected(
    condition: Bool[JaxArray, ""], when_true: Iteration, when_false: Iteration
) -> Iteration:
    return jax.tree.map(
        lambda true, false: jnp.where(condition, true, false), when_true, when_false
    )
