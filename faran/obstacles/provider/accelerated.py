from dataclasses import dataclass

from faran.types import (
    ObstacleStatesForTimeStep,
    ObstacleStateProvider,
    ObstacleMotionPredictor,
    ObstacleStatesRunningHistory,
    ObstacleIdAssignment,
    pytree,
)
from faran.obstacles.provider.common import DefaultIdAssignment


@dataclass
class CurrentHistory[ObstacleStatesForTimeStepT, IdT, HistoryT]:
    value: ObstacleStatesRunningHistory[ObstacleStatesForTimeStepT, IdT, HistoryT]


@dataclass(frozen=True, kw_only=True)
class JaxPredictingObstacleStateProvider[
    ObstacleStatesForTimeStepT,
    IdT,
    HistoryT,
    PredictionT,
](ObstacleStateProvider[PredictionT]):
    """The predicting obstacle state provider keeps a running history of the observed
    obstacle states. When called, the provider returns the prediction of a motion
    predictor for the history. Inside compiled planner steps, the prediction uses the
    history as of the last observation.
    """

    predictor: ObstacleMotionPredictor[HistoryT, PredictionT]
    id_assignment: ObstacleIdAssignment[ObstacleStatesForTimeStepT, IdT, HistoryT]
    # NOTE: The running history is updated outside of compiled planner steps, so the
    # history is not traced. The provider reads the states of the history from `states`
    # instead.
    history: CurrentHistory[ObstacleStatesForTimeStepT, IdT, HistoryT] = (
        pytree.static_field()
    )
    states: pytree.Variable[HistoryT]

    @staticmethod
    def create[O: ObstacleStatesForTimeStep, I, H, P](
        *,
        predictor: ObstacleMotionPredictor[H, P],
        history: ObstacleStatesRunningHistory[O, I, H],
        id_assignment: ObstacleIdAssignment[O, I, H] | None = None,
    ) -> "JaxPredictingObstacleStateProvider[O, I, H, P]":
        """Creates a provider that predicts the obstacle states from a running history.

        Args:
            predictor: Predicts the obstacle states from the history.
            history: Running history that the observed states are appended to.
            id_assignment: Assigns the IDs of the obstacles in each observation. Without
                an ID assignment, the obstacles must be in the same order in every
                observation.
        """
        return JaxPredictingObstacleStateProvider(
            predictor=predictor,
            id_assignment=id_assignment
            if id_assignment is not None
            else DefaultIdAssignment(),
            history=CurrentHistory(history),
            states=pytree.variable(history.get()),
        )

    def __call__(self) -> PredictionT:
        return self.predictor.predict(history=self.states.get())

    def observe(self, states: ObstacleStatesForTimeStepT) -> None:
        """Appends `states` to the running history, with the IDs that the ID assignment
        gives the obstacles."""
        history = self.history.value
        self.history.value = history.append(
            states,
            ids=self.id_assignment(states, history=history.get(), ids=history.ids()),
        )
        self.states.set(self.history.value.get())
