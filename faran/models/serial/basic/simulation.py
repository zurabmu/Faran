from faran.types import Array
from faran.models.serial.basic.chain import NumPySerialChain, clipped
from faran.models.serial.basic.dynamics import accelerations_of
from faran.models.serial.basic.frames import Frame, frame_at
from faran.models.serial.basic.integration import (
    NumPySerialIntegrationScheme,
    Integration,
)
from faran.models.serial.basic.spatial import Wrench, wrench_at

from jaxtyping import Float


def integrated_rollouts(
    *,
    inputs: Float[Array, "T D M"],
    positions: Float[Array, "D M"],
    velocities: Float[Array, "D M"],
    mount: Frame,
    tips: Wrench,
    chain: NumPySerialChain,
    integration_scheme: NumPySerialIntegrationScheme,
) -> Integration:
    clipped_inputs = clipped(inputs, chain=chain)

    def accelerations(
        positions: Float[Array, "D M"],
        velocities: Float[Array, "D M"],
        *,
        time_step: int,
        evaluation: int,
    ) -> Float[Array, "D M"]:
        return accelerations_of(
            chain=chain,
            mount=frame_at(mount, time_step=time_step, evaluation=evaluation),
            positions=positions,
            velocities=velocities,
            inputs=clipped_inputs[time_step],
            tip=wrench_at(tips, time_step=time_step),
        )

    return integration_scheme.integrate(
        positions=positions,
        velocities=velocities,
        horizon=inputs.shape[0],
        accelerations=accelerations,
    )
