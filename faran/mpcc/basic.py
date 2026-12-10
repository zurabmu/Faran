from typing import TypedDict

from faran.types import (
    NumPyTime,
    NumPyState,
    Array,
    NumPyStateSequence,
    NumPyStateBatch,
    NumPyControlInputSequence,
    NumPyControlInputBatch,
    NumPyDynamicalModel,
    NumPySampler,
    NumPyCosts,
    NumPyCostFunction,
    NumPyUpdateFunction,
    NumPyPaddingFunction,
    NumPyFilterFunction,
    TemperatureProvider,
    Mppi,
    Path,
    NumPyPathParameters,
    NumPyReferencePoints,
    NumPyPositionExtractor,
)
from faran.states import (
    NumPySimpleState,
    NumPySimpleControlInputSequence,
    NumPyAugmentedState,
    NumPyAugmentedStateSequence,
    NumPyAugmentedStateBatch,
    NumPyAugmentedControlInputSequence,
    NumPyAugmentedControlInputBatch,
    NumPyAugmentedMppi,
    NumPySimpleControlInputBatch,
    AugmentedModel,
    NumPyMpccPathParameterExtractor,
    extract,
)
from faran.models import model as create_model
from faran.samplers import sampler as create_sampler
from faran.costs import costs as create_costs, NumPyContouringCost, NumPyLagCost
from faran.mppi import NumPyWeights
from faran.mpcc.common import MpccMppiSetup

from numtypes import array_1d
from jaxtyping import Float
from deepmerge import always_merger

type NumPyMpccVirtualState = NumPySimpleState
type NumPyMpccAugmentedState[S: NumPyState] = NumPyAugmentedState[
    S, NumPyMpccVirtualState
]

type NumPyMpccVirtualStateSequence = NumPyStateSequence
type NumPyMpccAugmentedStateSequence[SS: NumPyStateSequence] = (
    NumPyAugmentedStateSequence[SS, NumPyMpccVirtualStateSequence]
)

type NumPyMpccVirtualStateBatch = NumPyStateBatch
type NumPyMpccAugmentedStateBatch[SB: NumPyStateBatch] = NumPyAugmentedStateBatch[
    SB, NumPyMpccVirtualStateBatch
]

type NumPyMpccVirtualControlInputSequence = NumPySimpleControlInputSequence
type NumPyMpccAugmentedControlInputSequence[CS: NumPyControlInputSequence] = (
    NumPyAugmentedControlInputSequence[CS, NumPyMpccVirtualControlInputSequence]
)

type NumPyMpccVirtualControlInputBatch = NumPyControlInputBatch
type NumPyMpccAugmentedControlInputBatch[CB: NumPyControlInputBatch] = (
    NumPyAugmentedControlInputBatch[CB, NumPyMpccVirtualControlInputBatch]
)

type NumPyMpccCostFunction[
    CB: NumPyControlInputBatch,
    SB: NumPyStateBatch,
    C: NumPyCosts,
] = NumPyCostFunction


class NumPyMpccWeightConfig:
    """Weights of the contouring, lag and progress costs. Keys that are left out of
    the `config` of `mppi.mpcc` take default values.

    Attributes:
        contouring: Weight of the contouring cost.
        lag: Weight of the lag cost.
        progress: Weight of the progress cost.
    """

    class Full(TypedDict):
        contouring: float
        lag: float
        progress: float

    class Partial(TypedDict, total=False):
        contouring: float
        lag: float
        progress: float


class NumPyMpccVirtualStateConfig:
    """Settings of the path parameter, which is the virtual state of MPCC. Keys that
    are left out of the `config` of `mppi.mpcc` take default values.

    Attributes:
        state_limits: Bounds of the path parameter.
        velocity_limits: Bounds of the path velocity.
        sampling_standard_deviation: Standard deviation of the perturbations of the
            path velocity.
        sampling_seed: Seed of the sampler that perturbs the path velocity.
        periodic: Whether the path parameter wraps around at the state limits, for
            closed paths.
    """

    class Full(TypedDict):
        state_limits: tuple[float, float]
        velocity_limits: tuple[float, float]
        sampling_standard_deviation: float
        sampling_seed: int
        periodic: bool

    class Partial(TypedDict, total=False):
        state_limits: tuple[float, float]
        velocity_limits: tuple[float, float]
        sampling_standard_deviation: float
        sampling_seed: int
        periodic: bool


class NumPyMpccConfig:
    class Full(TypedDict):
        weights: NumPyMpccWeightConfig.Full
        virtual: NumPyMpccVirtualStateConfig.Full

    class Partial(TypedDict, total=False):
        weights: NumPyMpccWeightConfig.Partial
        virtual: NumPyMpccVirtualStateConfig.Partial


def fill_defaults(
    config: NumPyMpccConfig.Partial | None,
    *,
    reference: Path[NumPyPathParameters, NumPyReferencePoints],
) -> NumPyMpccConfig.Full:
    return always_merger.merge(  # type: ignore
        NumPyMpccConfig.Full(
            {
                "weights": {
                    "contouring": 20.0,
                    "lag": 10.0,
                    "progress": 500.0,
                },
                "virtual": {
                    "state_limits": (0.0, reference.path_length),
                    "velocity_limits": (0.0, 15.0),
                    "sampling_standard_deviation": 1.0,
                    "sampling_seed": 0,
                    "periodic": False,
                },
            }
        ),
        config if config is not None else NumPyMpccConfig.Partial({}),
    )


class NumPyMpccMppi:
    """Creates NumPy MPPI planners for model predictive contouring control (MPCC)."""

    @staticmethod
    def create[
        S: NumPyState,
        SS: NumPyStateSequence,
        SB: NumPyStateBatch,
        CS: NumPyControlInputSequence,
        CB: NumPyControlInputBatch,
        C: NumPyCosts,
    ](
        *,
        planning_interval: int = 1,
        model: NumPyDynamicalModel[S, SS, SB, CS, CB],
        time: NumPyTime,
        sampler: NumPySampler[CS, CB],
        temperature: TemperatureProvider,
        costs: tuple[NumPyMpccCostFunction[CB, SB, C], ...] = (),
        reference: Path[NumPyPathParameters, NumPyReferencePoints],
        position_extractor: NumPyPositionExtractor[NumPyMpccAugmentedStateBatch[SB]],
        config: NumPyMpccConfig.Partial | None = None,
        update_function: NumPyUpdateFunction[NumPyMpccAugmentedControlInputSequence[CS]]
        | None = None,
        padding_function: NumPyPaddingFunction[
            NumPyMpccAugmentedControlInputSequence[CS],
            NumPyMpccAugmentedControlInputSequence[CS],
        ]
        | None = None,
        filter_function: NumPyFilterFunction[NumPyMpccAugmentedControlInputSequence[CS]]
        | None = None,
    ) -> MpccMppiSetup[
        Mppi[
            NumPyMpccAugmentedState[S],
            NumPyMpccAugmentedControlInputSequence[CS],
            NumPyWeights,
        ],
        AugmentedModel[
            S,
            SS,
            SB,
            CS,
            CB,
            NumPyMpccVirtualState,
            NumPyMpccVirtualStateSequence,
            NumPyMpccVirtualStateBatch,
            NumPyMpccVirtualControlInputSequence,
            NumPyMpccVirtualControlInputBatch,
            NumPyMpccAugmentedState[S],
            NumPyMpccAugmentedStateSequence[SS],
            NumPyMpccAugmentedStateBatch[SB],
        ],
        NumPyContouringCost[NumPyMpccAugmentedStateBatch[SB]],
        NumPyLagCost[NumPyMpccAugmentedStateBatch[SB]],
    ]:
        """Creates an MPPI planner for model predictive contouring control. The state of
        `model` is augmented with the path parameter, and the contouring, lag and progress
        costs are added to `costs`.

        Args:
            model: Simulates the physical state of each rollout.
            time: The time configuration of the model.
            sampler: Draws the perturbations of the physical control inputs.
            temperature: Provides the temperature of each planner step.
            costs: Cost functions that are added to the contouring, lag and progress
                costs.
            reference: The reference path to follow.
            position_extractor: Extracts the (x, y) positions from an augmented
                state batch.
            config: Weights of the tracking costs and settings of the path
                parameter. Keys that are left out of `config` take default values.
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
            The planner, the augmented model and the contouring and lag costs.
        """
        full_config = fill_defaults(config, reference=reference)

        planner, augmented_model = NumPyAugmentedMppi.create(
            planning_interval=planning_interval,
            models=(
                model,
                create_model.numpy.integrator.dynamical(
                    time=time,
                    state_limits=full_config["virtual"]["state_limits"],
                    velocity_limits=full_config["virtual"]["velocity_limits"],
                    periodic=full_config["virtual"]["periodic"],
                ),
            ),
            samplers=(
                sampler,
                create_sampler.numpy.gaussian(
                    standard_deviation=array_1d(
                        (full_config["virtual"]["sampling_standard_deviation"],)
                    ),
                    rollout_count=sampler.rollout_count,
                    to_batch=NumPySimpleControlInputBatch.create,
                    seed=full_config["virtual"]["sampling_seed"],
                ),
            ),
            cost=create_costs.numpy.combined(  # type: ignore
                contouring_cost := create_costs.numpy.tracking.contouring(
                    reference=reference,
                    path_parameter_extractor=(
                        path_parameter_extractor := NumPyMpccPathParameterExtractor()
                    ),
                    position_extractor=position_extractor,
                    weight=full_config["weights"]["contouring"],
                ),
                lag_cost := create_costs.numpy.tracking.lag(
                    reference=reference,
                    path_parameter_extractor=path_parameter_extractor,
                    position_extractor=position_extractor,
                    weight=full_config["weights"]["lag"],
                ),
                create_costs.numpy.tracking.progress(  # type: ignore
                    path_velocity_extractor=extract.from_virtual(extract_path_velocity),
                    time=time,
                    weight=full_config["weights"]["progress"],
                ),
                *costs,
            ),
            state=NumPyAugmentedState,
            state_sequence=NumPyAugmentedStateSequence,
            state_batch=NumPyAugmentedStateBatch,  # type: ignore
            input_batch=NumPyAugmentedControlInputBatch,
            temperature=temperature,
            update_function=update_function,
            padding_function=padding_function,
            filter_function=filter_function,
        )

        return MpccMppiSetup(
            mppi=planner,  # type: ignore
            model=augmented_model,
            contouring_cost=contouring_cost,
            lag_cost=lag_cost,
        )


def extract_path_velocity(
    inputs: NumPyMpccVirtualControlInputBatch,
) -> Float[Array, "T M"]:
    return inputs.array[:, 0, :]
