from dataclasses import dataclass

from faran.types import JaxControlInputBatch, JaxTransition
from faran.models.accelerated import assert_one_time_step
from faran.models.serial.accelerated.chain import JaxSerialChain
from faran.models.serial.accelerated.frames import Frame
from faran.models.serial.accelerated.integration import JaxSerialIntegrationScheme
from faran.models.serial.accelerated.simulation import integrated_rollouts
from faran.models.serial.accelerated.spatial import Wrench
from faran.models.serial.accelerated.states import JaxSerialStateBatch

from jaxtyping import Array as JaxArray, Int

import jax


@dataclass(kw_only=True, frozen=True)
class JaxSerialTransition(JaxTransition[JaxSerialStateBatch, JaxControlInputBatch]):
    mount: Frame
    tips: Wrench
    chain: JaxSerialChain
    integration_scheme: JaxSerialIntegrationScheme

    def __call__(
        self,
        *,
        inputs: JaxControlInputBatch,
        states: JaxSerialStateBatch,
        time_step: Int[JaxArray, ""],
    ) -> JaxSerialStateBatch:
        assert_one_time_step(inputs=inputs, states=states)

        integration = integrated_rollouts(
            inputs=inputs.array,
            positions=states.positions_array[0],
            velocities=states.velocities_array[0],
            mount=at_time_step(self.mount, time_step),
            tips=at_time_step(self.tips, time_step),
            chain=self.chain,
            integration_scheme=self.integration_scheme,
        )

        return JaxSerialStateBatch.of_coordinates(
            positions=integration.step_positions,
            velocities=integration.step_velocities,
        )


def at_time_step[ValuesT: (Frame, Wrench)](
    values: ValuesT, time_step: Int[JaxArray, ""]
) -> ValuesT:
    return jax.tree.map(
        lambda leaf: jax.lax.dynamic_slice_in_dim(leaf, time_step, 1), values
    )
