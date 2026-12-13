from typing import TypedDict


from faran.types import (
    JaxTime,
    Mppi,
    Path,
    JaxState,
    JaxStateSequence,
    JaxStateBatch,
    JaxControlInputSequence,
    JaxControlInputBatch,
    JaxDynamicalModel,
    JaxSampler,
    JaxCosts,
    JaxCostFunction,
    JaxUpdateFunction,
    JaxPaddingFunction,
    JaxFilterFunction,
    JaxTemperatureProvider,
    JaxPathParameters,
    JaxReferencePoints,
    JaxPositionExtractor,
)
from faran.states import (
    JaxSimpleState,
    JaxSimpleControlInputSequence,
    JaxAugmentedState,
    JaxAugmentedStateSequence,
    JaxAugmentedStateBatch,
    JaxAugmentedControlInputSequence,
    JaxAugmentedControlInputBatch,
    JaxAugmentedMppi,
    JaxSimpleControlInputBatch,
    AugmentedModel,
    JaxMpccPathParameterExtractor,
    extract,
)
from faran.models import model as create_model
from faran.samplers import sampler as create_sampler
from faran.costs import (
    costs as create_costs,
    JaxContouringCost,
    JaxLagCost,
)
from faran.mppi import JaxWeights
from faran.mpcc.common import MpccMppiSetup

from jaxtyping import Float, Array as JaxArray
from deepmerge import always_merger

import jax.numpy as jnp
import jax.random as jrandom


type JaxMpccVirtualState = JaxSimpleState
type JaxMpccAugmentedState[S: JaxState] = JaxAugmentedState[S, JaxMpccVirtualState]

type JaxMpccVirtualStateSequence = JaxStateSequence
type JaxMpccAugmentedStateSequence[SS: JaxStateSequence] = JaxAugmentedStateSequence[
    SS, JaxMpccVirtualStateSequence
]

type JaxMpccVirtualStateBatch = JaxStateBatch
type JaxMpccAugmentedStateBatch[SB: JaxStateBatch] = JaxAugmentedStateBatch[
    SB, JaxMpccVirtualStateBatch
]

type JaxMpccVirtualControlInputSequence = JaxSimpleControlInputSequence
type JaxMpccAugmentedControlInputSequence[CS: JaxControlInputSequence] = (
    JaxAugmentedControlInputSequence[CS, JaxMpccVirtualControlInputSequence]
)

type JaxMpccVirtualControlInputBatch = JaxControlInputBatch
type JaxMpccAugmentedControlInputBatch[CB: JaxControlInputBatch] = (
    JaxAugmentedControlInputBatch[CB, JaxMpccVirtualControlInputBatch]
)

type JaxMpccCostFunction[CB: JaxControlInputBatch, SB: JaxStateBatch, C: JaxCosts] = (
    JaxCostFunction
)


class JaxMpccWeightConfig:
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


class JaxMpccVirtualStateConfig:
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


class JaxMpccConfig:
    class Full(TypedDict):
        weights: JaxMpccWeightConfig.Full
        virtual: JaxMpccVirtualStateConfig.Full

    class Partial(TypedDict, total=False):
        weights: JaxMpccWeightConfig.Partial
        virtual: JaxMpccVirtualStateConfig.Partial


def fill_defaults(
    config: JaxMpccConfig.Partial | None,
    *,
    reference: Path[JaxPathParameters, JaxReferencePoints],
) -> JaxMpccConfig.Full:
    return always_merger.merge(  # type: ignore
        JaxMpccConfig.Full(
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
        config if config is not None else JaxMpccConfig.Partial({}),
    )


class JaxMpccMppi:
    """Creates JAX MPPI planners for model predictive contouring control (MPCC)."""

    @staticmethod
    def create[
        S: JaxState,
        SS: JaxStateSequence,
        SB: JaxStateBatch,
        CS: JaxControlInputSequence,
        CB: JaxControlInputBatch,
        C: JaxCosts,
    ](
        *,
        planning_interval: int = 1,
        model: JaxDynamicalModel[S, SS, SB, CS, CB],
        time: JaxTime,
        sampler: JaxSampler[CS, CB],
        temperature: JaxTemperatureProvider,
        costs: tuple[JaxMpccCostFunction[CB, SB, C], ...] = (),
        reference: Path[JaxPathParameters, JaxReferencePoints],
        position_extractor: JaxPositionExtractor[JaxMpccAugmentedStateBatch[SB]],
        config: JaxMpccConfig.Partial | None = None,
        update_function: JaxUpdateFunction[JaxMpccAugmentedControlInputSequence[CS]]
        | None = None,
        padding_function: JaxPaddingFunction[
            JaxMpccAugmentedControlInputSequence[CS],
            JaxAugmentedControlInputSequence,
        ]
        | None = None,
        filter_function: JaxFilterFunction[JaxMpccAugmentedControlInputSequence[CS]]
        | None = None,
    ) -> MpccMppiSetup[
        Mppi[
            JaxMpccAugmentedState[S],
            JaxMpccAugmentedControlInputSequence[CS],
            JaxWeights,
        ],
        AugmentedModel[
            S,
            SS,
            SB,
            CS,
            CB,
            JaxMpccVirtualState,
            JaxMpccVirtualStateSequence,
            JaxMpccVirtualStateBatch,
            JaxMpccVirtualControlInputSequence,
            JaxMpccVirtualControlInputBatch,
            JaxMpccAugmentedState[S],
            JaxMpccAugmentedStateSequence[SS],
            JaxMpccAugmentedStateBatch[SB],
        ],
        JaxContouringCost[JaxMpccAugmentedStateBatch[SB]],
        JaxLagCost[JaxMpccAugmentedStateBatch[SB]],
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

        planner, augmented_model = JaxAugmentedMppi.create(
            planning_interval=planning_interval,
            models=(
                model,
                create_model.jax.integrator.dynamical(
                    time=time,
                    state_limits=full_config["virtual"]["state_limits"],
                    velocity_limits=full_config["virtual"]["velocity_limits"],
                    periodic=full_config["virtual"]["periodic"],
                ),
            ),
            samplers=(
                sampler,
                create_sampler.jax.gaussian(
                    standard_deviation=jnp.array(
                        [full_config["virtual"]["sampling_standard_deviation"]]
                    ),
                    rollout_count=sampler.rollout_count,
                    to_batch=JaxSimpleControlInputBatch.create,
                    key=jrandom.key(full_config["virtual"]["sampling_seed"]),
                ),
            ),
            cost=create_costs.jax.combined(  # type: ignore
                contouring_cost := create_costs.jax.tracking.contouring(
                    reference=reference,
                    path_parameter_extractor=(
                        path_parameter_extractor := JaxMpccPathParameterExtractor()
                    ),
                    position_extractor=position_extractor,
                    weight=full_config["weights"]["contouring"],
                ),
                lag_cost := create_costs.jax.tracking.lag(
                    reference=reference,
                    path_parameter_extractor=path_parameter_extractor,
                    position_extractor=position_extractor,
                    weight=full_config["weights"]["lag"],
                ),
                create_costs.jax.tracking.progress(  # type: ignore
                    path_velocity_extractor=extract.from_virtual(extract_path_velocity),
                    time=time,
                    weight=full_config["weights"]["progress"],
                ),
                *costs,
            ),
            state=JaxAugmentedState,
            state_sequence=JaxAugmentedStateSequence,
            state_batch=JaxAugmentedStateBatch,  # type: ignore
            input_batch=JaxAugmentedControlInputBatch,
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
    inputs: JaxMpccVirtualControlInputBatch,
) -> Float[JaxArray, "T M"]:
    return inputs.array[:, 0, :]
