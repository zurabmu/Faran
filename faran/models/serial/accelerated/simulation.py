from faran.models.serial.accelerated.chain import JaxSerialChain, clipped
from faran.models.serial.accelerated.dynamics import accelerations_of
from faran.models.serial.accelerated.frames import Frame
from faran.models.serial.accelerated.integration import (
    JaxSerialIntegrationScheme,
    Integration,
)
from faran.models.serial.accelerated.spatial import Wrench

from jaxtyping import Array as JaxArray, Float


def integrated_rollouts(
    *,
    inputs: Float[JaxArray, "T D M"],
    positions: Float[JaxArray, "D M"],
    velocities: Float[JaxArray, "D M"],
    mount: Frame,
    tips: Wrench,
    chain: JaxSerialChain,
    integration_scheme: JaxSerialIntegrationScheme,
) -> Integration:
    def accelerations(
        positions: Float[JaxArray, "D M"],
        velocities: Float[JaxArray, "D M"],
        step: tuple[Float[JaxArray, "D M"], Wrench],
        evaluation: Frame,
    ) -> Float[JaxArray, "D M"]:
        step_inputs, tip = step

        return accelerations_of(
            positions, velocities, step_inputs, evaluation, tip, chain=chain
        )

    return integration_scheme.integrate(
        positions,
        velocities,
        steps=(clipped(inputs, chain=chain), tips),
        evaluations=mount,
        accelerations=accelerations,
    )
