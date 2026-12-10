from typing import NamedTuple

from faran.ilqr.accelerated.expansion import Expansion

from jaxtyping import Array as JaxArray, Bool, Float

import jax
import jax.numpy as jnp
from jax.scipy.linalg import cho_solve


class Policy(NamedTuple):
    feedforward: Float[JaxArray, "T D_u"]
    gains: Float[JaxArray, "T D_u D_x"]
    linear_change: Float[JaxArray, ""]
    quadratic_change: Float[JaxArray, ""]
    failed: Bool[JaxArray, ""]

    def expected_change(
        self, step_sizes: Float[JaxArray, " A"]
    ) -> Float[JaxArray, " A"]:
        return step_sizes * self.linear_change + step_sizes**2 * self.quadratic_change


class Value(NamedTuple):
    x: Float[JaxArray, " D_x"]
    xx: Float[JaxArray, "D_x D_x"]


class StagePolicy(NamedTuple):
    feedforward: Float[JaxArray, " D_u"]
    gain: Float[JaxArray, "D_u D_x"]
    linear_change: Float[JaxArray, ""]
    quadratic_change: Float[JaxArray, ""]
    failed: Bool[JaxArray, ""]


def backward_pass(
    expansion: Expansion, *, regularization: Float[JaxArray, ""]
) -> Policy:
    cost, transition = expansion

    def stage(
        value: Value,
        derivatives: tuple[JaxArray, ...],
    ) -> tuple[Value, StagePolicy]:
        cost_x, cost_u, cost_xx, cost_uu, cost_ux, transition_x, transition_u = (
            derivatives
        )
        q_x = cost_x + transition_x.T @ value.x
        q_u = cost_u + transition_u.T @ value.x
        q_xx = cost_xx + transition_x.T @ value.xx @ transition_x
        q_uu = cost_uu + transition_u.T @ value.xx @ transition_u
        q_ux = cost_ux + transition_u.T @ value.xx @ transition_x

        factor = jnp.linalg.cholesky(q_uu + regularization * jnp.eye(q_uu.shape[0]))
        feedforward = -cho_solve((factor, True), q_u)
        gain = -cho_solve((factor, True), q_ux)

        # NOTE: This update of the value stays consistent when the regularization
        # changes the feedforward input and the gain (Tassa, Erez and Todorov, 2012).
        next_xx = q_xx + gain.T @ q_uu @ gain + gain.T @ q_ux + q_ux.T @ gain

        return Value(
            x=q_x + gain.T @ q_uu @ feedforward + gain.T @ q_u + q_ux.T @ feedforward,
            xx=0.5 * (next_xx + next_xx.T),
        ), StagePolicy(
            feedforward=feedforward,
            gain=gain,
            linear_change=feedforward @ q_u,
            quadratic_change=0.5 * feedforward @ q_uu @ feedforward,
            # NOTE: The Cholesky factorization returns NaN when the matrix is not
            # positive definite.
            failed=jnp.isnan(factor).any(),
        )

    _, stages = jax.lax.scan(
        stage,
        Value(x=cost.final_x, xx=cost.final_xx),
        (
            cost.x,
            cost.u,
            cost.xx,
            cost.uu,
            cost.ux,
            transition.x,
            transition.u,
        ),
        reverse=True,
    )

    return Policy(
        feedforward=stages.feedforward,
        gains=stages.gain,
        linear_change=stages.linear_change.sum(),
        quadratic_change=stages.quadratic_change.sum(),
        failed=stages.failed.any(),
    )
