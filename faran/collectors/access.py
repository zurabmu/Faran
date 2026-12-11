from typing import Final, Sequence

from faran.types import (
    SimulationDataAccessor,
    StateSequence,
    Control,
    Risk,
    ControlInputBatch,
    ObstacleStates,
    StateTrajectories,
    StateBatch,
)


class access:
    """Namespace of typed accessors that read the data of each collector from the
    simulation data.

    Attributes:
        states: Initial state of each planning step, or the state that each step of
            a decorated model starts from.
        controls: Control output of each planning step.
        risks: Risk of each evaluation of the risk metric.
        trajectories: Optimal and nominal trajectories of each planning step.
        samples: Sampled control input batch of each planning step.
        rollouts: Simulated states of the sampled control inputs of each planning step.
        obstacle_states: Obstacle states of each time step, before noise is added.
        obstacle_observations: Observed obstacle states of each time step.
        obstacle_forecasts: Predicted obstacle states of each planning step.
    """

    states: Final = SimulationDataAccessor.create(StateSequence, key="states")
    controls: Final = SimulationDataAccessor.create(Sequence[Control], key="controls")
    risks: Final = SimulationDataAccessor.create(Sequence[Risk], key="risks")
    trajectories: Final = SimulationDataAccessor.create(
        Sequence[StateTrajectories], key="trajectories"
    )
    samples: Final = SimulationDataAccessor.create(
        Sequence[ControlInputBatch], key="samples"
    )
    rollouts: Final = SimulationDataAccessor.create(
        Sequence[StateBatch], key="rollouts"
    )
    obstacle_states: Final = SimulationDataAccessor.create(
        ObstacleStates, key="obstacle_states"
    )
    obstacle_observations: Final = SimulationDataAccessor.create(
        ObstacleStates, key="obstacle_observations"
    )
    obstacle_forecasts: Final = SimulationDataAccessor.create(
        Sequence[ObstacleStates], key="obstacle_forecasts"
    )
