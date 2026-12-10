from faran.types import (
    Mppi,
    NumPyState,
    NumPyStateSequence,
    NumPyStateBatch,
    NumPyControlInputSequence,
    NumPyControlInputBatch,
    NumPyDynamicalModel,
    NumPyCosts,
    NumPyCostFunction,
    NumPySampler,
    NumPyUpdateFunction,
    NumPyPaddingFunction,
    NumPyFilterFunction,
    TemperatureProvider,
    AugmentedStateCreator,
    AugmentedStateSequenceCreator,
    AugmentedStateBatchCreator,
    AugmentedControlInputBatchCreator,
)
from faran.mppi import NumPyWeights, NumPyMppi
from faran.states.augmented.basic import (
    NumPyAugmentedState,
    NumPyAugmentedStateSequence,
    NumPyAugmentedStateBatch,
    NumPyAugmentedControlInputSequence,
    NumPyAugmentedControlInputBatch,
)
from faran.states.augmented.common import AugmentedModel
from faran.states.augmented.mppi.common import AugmentedMppi, AugmentedMppiSetup


class NumPyAugmentedMppi:
    """Factory for NumPy MPPI planners with augmented state spaces."""

    @staticmethod
    def create[
        PS: NumPyState,
        PSS: NumPyStateSequence,
        PSB: NumPyStateBatch,
        PCS: NumPyControlInputSequence,
        PCB: NumPyControlInputBatch,
        VS: NumPyState,
        VSS: NumPyStateSequence,
        VSB: NumPyStateBatch,
        VCS: NumPyControlInputSequence,
        VCB: NumPyControlInputBatch,
        AS: NumPyAugmentedState,
        ASS: NumPyAugmentedStateSequence,
        ASB: NumPyAugmentedStateBatch,
        ACS: NumPyAugmentedControlInputSequence,
        C: NumPyCosts,
    ](
        *,
        planning_interval: int = 1,
        models: tuple[
            NumPyDynamicalModel[PS, PSS, PSB, PCS, PCB],
            NumPyDynamicalModel[VS, VSS, VSB, VCS, VCB],
        ],
        samplers: tuple[NumPySampler[PCS, PCB], NumPySampler[VCS, VCB]],
        cost: NumPyCostFunction,
        temperature: TemperatureProvider,
        state: AugmentedStateCreator[PS, VS, AS],
        state_sequence: AugmentedStateSequenceCreator[PSS, VSS, ASS],
        state_batch: AugmentedStateBatchCreator[PSB, VSB, ASB],
        input_batch: AugmentedControlInputBatchCreator[
            PCB, VCB, NumPyAugmentedControlInputBatch[PCB, VCB]
        ],
        update_function: NumPyUpdateFunction[ACS] | None = None,
        padding_function: NumPyPaddingFunction[ACS, NumPyAugmentedControlInputSequence]
        | None = None,
        filter_function: NumPyFilterFunction[ACS] | None = None,
    ) -> AugmentedMppiSetup[
        Mppi[AS, ACS, NumPyWeights],
        AugmentedModel[PS, PSS, PSB, PCS, PCB, VS, VSS, VSB, VCS, VCB, AS, ASS, ASB],
    ]:
        """Creates an MPPI planner whose state joins the state of a physical model and
        the state of a virtual model, such as the path parameter of MPCC.

        Args:
            models: The physical and the virtual dynamical model.
            samplers: Samplers for the physical and the virtual control inputs.
            cost: Scores each rollout of the augmented state.
            temperature: Provides the temperature of each planner step.
            state: Creates an augmented state from a physical and a virtual state.
            state_sequence: Creates an augmented state sequence.
            state_batch: Creates an augmented state batch.
            input_batch: Creates an augmented control input batch.
            planning_interval: The number of time steps by which the nominal
                sequence is shifted after each planner step. The interval must be
                positive.
            update_function: Computes the next nominal sequence from the optimal
                sequence. By default, the optimal sequence becomes the next nominal
                sequence.
            padding_function: Fills the time steps at the end of the shifted nominal
                sequence. By default, the time steps are filled with zero control
                inputs.
            filter_function: Smooths the optimal sequence, for example with a
                Savitzky-Golay filter. By default, the optimal sequence is not
                filtered.

        Returns:
            The planner, and the augmented model that simulates the rollouts of the
            planner.
        """
        return AugmentedMppi.create(
            mppi=lambda model, sampler, cost: NumPyMppi.create(
                planning_interval=planning_interval,
                model=model,
                cost_function=cost,
                sampler=sampler,
                temperature=temperature,
                update_function=update_function,
                padding_function=padding_function,
                filter_function=filter_function,
            ),
            models=models,
            samplers=samplers,
            cost=cost,
            state=state,
            state_sequence=state_sequence,
            state_batch=state_batch,
            input_batch=input_batch,
        )
