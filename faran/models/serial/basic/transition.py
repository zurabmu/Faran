from dataclasses import dataclass

from faran.types import NumPyControlInputBatch, NumPyTransition
from faran.models.basic import assert_one_time_step
from faran.models.serial.basic.chain import NumPySerialChain
from faran.models.serial.basic.frames import Frame
from faran.models.serial.basic.integration import NumPySerialIntegrationScheme
from faran.models.serial.basic.simulation import integrated_rollouts
from faran.models.serial.basic.spatial import Wrench
from faran.models.serial.basic.states import NumPySerialStateBatch


@dataclass(kw_only=True, frozen=True)
class NumPySerialTransition(
    NumPyTransition[NumPySerialStateBatch, NumPyControlInputBatch]
):
    mount: Frame
    tips: Wrench
    chain: NumPySerialChain
    integration_scheme: NumPySerialIntegrationScheme

    def __call__(
        self,
        *,
        inputs: NumPyControlInputBatch,
        states: NumPySerialStateBatch,
        time_step: int,
    ) -> NumPySerialStateBatch:
        assert_one_time_step(inputs=inputs, states=states)

        integration = integrated_rollouts(
            inputs=inputs.array,
            positions=states.positions()[0],
            velocities=states.velocities()[0],
            mount=at_time_step(self.mount, time_step),
            tips=at_time_step(self.tips, time_step),
            chain=self.chain,
            integration_scheme=self.integration_scheme,
        )

        return NumPySerialStateBatch.of_coordinates(
            positions=integration.step_positions,
            velocities=integration.step_velocities,
        )


def at_time_step[ValuesT: (Frame, Wrench)](values: ValuesT, time_step: int) -> ValuesT:
    return type(values)(*(leaf[time_step : time_step + 1] for leaf in values))
