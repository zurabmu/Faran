from typing import NamedTuple

from faran.types import Array, NumPyIlqrDerivatives

from jaxtyping import Float

import numpy as np
from scipy.linalg import cho_solve


class Policy(NamedTuple):
    feedforward: Float[Array, "T D_u"]
    gains: Float[Array, "T D_u D_x"]
    linear_change: float
    quadratic_change: float

    def expected_change(self, step_sizes: Float[Array, " A"]) -> Float[Array, " A"]:
        return step_sizes * self.linear_change + step_sizes**2 * self.quadratic_change


class Value(NamedTuple):
    x: Float[Array, " D_x"]
    xx: Float[Array, "D_x D_x"]


class StagePolicy(NamedTuple):
    feedforward: Float[Array, " D_u"]
    gain: Float[Array, "D_u D_x"]
    linear_change: float
    quadratic_change: float


def backward_pass(
    derivatives: NumPyIlqrDerivatives, *, regularization: float
) -> Policy | None:
    value = Value(x=derivatives.cost_states[-1], xx=derivatives.cost_states_states[-1])
    stages: list[StagePolicy] = []

    for stage_derivatives in reversed(
        list(
            zip(
                of_states_before_time_steps(derivatives.cost_states),
                derivatives.cost_inputs,
                of_states_before_time_steps(derivatives.cost_states_states),
                derivatives.cost_inputs_inputs,
                derivatives.transition_states,
                derivatives.transition_inputs,
                strict=True,
            )
        )
    ):
        stage = stage_policy(value, stage_derivatives, regularization=regularization)

        if stage is None:
            return None

        value, policy = stage
        stages.append(policy)

    stages.reverse()

    return Policy(
        feedforward=np.stack([stage.feedforward for stage in stages]),
        gains=np.stack([stage.gain for stage in stages]),
        linear_change=sum(stage.linear_change for stage in stages),
        quadratic_change=sum(stage.quadratic_change for stage in stages),
    )


def stage_policy(
    value: Value, derivatives: tuple[Array, ...], *, regularization: float
) -> tuple[Value, StagePolicy] | None:
    cost_x, cost_u, cost_xx, cost_uu, transition_x, transition_u = derivatives
    q_x = cost_x + transition_x.T @ value.x
    q_u = cost_u + transition_u.T @ value.x
    q_xx = cost_xx + transition_x.T @ value.xx @ transition_x
    q_uu = cost_uu + transition_u.T @ value.xx @ transition_u
    q_ux = transition_u.T @ value.xx @ transition_x

    factor = cholesky_factor(q_uu + regularization * np.eye(q_uu.shape[0]))

    if factor is None:
        return None

    feedforward = -cho_solve((factor, True), q_u)
    gain = -cho_solve((factor, True), q_ux)

    # NOTE: This update of the value stays consistent when the regularization changes
    # the feedforward input and the gain (Tassa, Erez and Todorov, 2012, Equation
    # 11).
    next_xx = q_xx + gain.T @ q_uu @ gain + gain.T @ q_ux + q_ux.T @ gain

    return Value(
        x=q_x + gain.T @ q_uu @ feedforward + gain.T @ q_u + q_ux.T @ feedforward,
        xx=0.5 * (next_xx + next_xx.T),
    ), StagePolicy(
        feedforward=feedforward,
        gain=gain,
        linear_change=float(feedforward @ q_u),
        quadratic_change=float(0.5 * feedforward @ q_uu @ feedforward),
    )


def cholesky_factor(matrix: Float[Array, "D D"]) -> Float[Array, "D D"] | None:
    try:
        factor = np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError:
        return None

    # NOTE: The factorization of a matrix that holds NaN returns NaN instead of
    # failing.
    return None if np.isnan(factor).any() else factor


def of_states_before_time_steps(derivatives: Array) -> Array:
    # NOTE: Row t of the derivatives belongs to the state after time step t, and row t
    # of the result to the state before time step t. The initial state is given, so
    # the derivatives with respect to the initial state are zero.
    return np.concatenate([np.zeros_like(derivatives[:1]), derivatives[:-1]])
