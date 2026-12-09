from typing import Protocol, Self, Any
from dataclasses import dataclass

from faran.types.array import Array, DataType

from jaxtyping import Float, Int


@dataclass(kw_only=True, frozen=True)
class EstimatedObstacleStates[StatesT, InputsT, CovarianceT]:
    states: StatesT
    inputs: InputsT
    covariance: CovarianceT | None


class ObstacleStatesHistory[ObstacleStatesForTimeStepT = Any](Protocol):
    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T D_o K"]:
        """Returns the history of obstacle states as a NumPy array."""
        ...

    def last(self) -> ObstacleStatesForTimeStepT:
        """Returns the obstacle states at the last time step."""
        ...

    @property
    def horizon(self) -> int:
        """The time horizon of the history of obstacle states."""
        ...

    @property
    def dimension(self) -> int:
        """The dimension of the obstacle states."""
        ...

    @property
    def count(self) -> int:
        """The number of obstacles."""
        ...


class ObstacleIds(Protocol):
    def __array__(self, dtype: DataType | None = None) -> Int[Array, " K"]:
        """Returns the obstacle IDs as a NumPy array."""
        ...

    @property
    def count(self) -> int:
        """The number of obstacles."""
        ...


class ObstacleIdAssignment[ObstacleStatesForTimeStepT, IdT, HistoryT](Protocol):
    def __call__(
        self, states: ObstacleStatesForTimeStepT, /, *, history: HistoryT, ids: IdT
    ) -> IdT | None:
        """Returns the ID of each obstacle in `states`. `None` means that the obstacle states
        are already in the order of `ids`.

        Args:
            states: The obstacle states at the current time step.
            history: The full history of obstacle states.
            ids: The obstacle IDs corresponding to the historical states.
        """
        ...


class ObstacleStatesRunningHistory[ObstacleStatesForTimeStepT, IdT, HistoryT](Protocol):
    def get(self) -> HistoryT:
        """Returns the running history of obstacle states."""
        ...

    def ids(self) -> IdT:
        """Returns the IDs of the obstacles in the running history."""
        ...

    def append(self, states: ObstacleStatesForTimeStepT, /, *, ids: IdT | None) -> Self:
        """Appends the obstacle states of one time step to the running history. When `ids`
        is given, the obstacle states are reordered to match the IDs and then appended.
        """
        ...


class ObstacleStateEstimator[HistoryT, StatesT, InputsT, CovarianceT = None](Protocol):
    def estimate_from(
        self, history: HistoryT
    ) -> EstimatedObstacleStates[StatesT, InputsT, CovarianceT]:
        """Estimates the current states and inputs of obstacles from the history of obstacle
        states."""
        ...


class InputAssumptionProvider[InputsT](Protocol):
    def __call__(self, inputs: InputsT, /) -> InputsT:
        """Returns the inputs of the obstacles, changed by the assumptions of the provider."""
        ...


class ObstacleModel[HistoryT, StatesT, InputsT, CovariancesT, StateSequencesT](
    Protocol
):
    def forward(
        self,
        *,
        states: StatesT,
        inputs: InputsT,
        covariances: CovariancesT | None,
        horizon: int,
    ) -> StateSequencesT:
        """Simulates the obstacles forward in time.

        Args:
            states: The current states of the obstacles.
            inputs: The assumed control inputs of the obstacles.
            covariances: The covariances of the current states and inputs, or `None` when the
                covariances are unknown.
            horizon: The number of time steps to simulate.
        """
        ...


class PredictionCreator[StateSequencesT, PredictionT](Protocol):
    def __call__(self, *, states: StateSequencesT) -> PredictionT:
        """Creates a prediction from the given state sequences."""
        ...

    def empty(self, *, horizon: int) -> PredictionT:
        """Creates a prediction for zero obstacles over `horizon` time steps."""
        ...


class ObstacleMotionPredictor[HistoryT, PredictionT](Protocol):
    def predict(self, *, history: HistoryT) -> PredictionT:
        """Predicts the future states of obstacles from the history of obstacle states."""
        ...
