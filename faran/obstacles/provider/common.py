from typing import Any
from dataclasses import dataclass

from faran.types import (
    ObstacleStatesForTimeStep,
    ObstacleStateProvider,
    ObstacleMotionPredictor,
    ObstacleStatesRunningHistory,
    ObstacleIdAssignment,
)


class DefaultIdAssignment(ObstacleIdAssignment[Any, Any, Any]):
    def __call__(self, states: Any, /, *, history: Any, ids: Any) -> None:
        return None


@dataclass(kw_only=True)
class PredictingObstacleStateProvider[
    ObstacleStatesForTimeStepT,
    IdT,
    HistoryT,
    PredictionT,
](ObstacleStateProvider[PredictionT]):
    """The predicting obstacle state provider keeps a running history of the observed
    obstacle states. When called, the provider returns the prediction of a motion
    predictor for the history."""

    predictor: ObstacleMotionPredictor[HistoryT, PredictionT]
    history: ObstacleStatesRunningHistory[ObstacleStatesForTimeStepT, IdT, HistoryT]
    id_assignment: ObstacleIdAssignment[ObstacleStatesForTimeStepT, IdT, HistoryT]

    @staticmethod
    def create[O: ObstacleStatesForTimeStep, I, H, P](
        *,
        predictor: ObstacleMotionPredictor[H, P],
        history: ObstacleStatesRunningHistory[O, I, H],
        id_assignment: ObstacleIdAssignment[O, I, H] | None = None,
    ) -> "PredictingObstacleStateProvider[O, I, H, P]":
        """Creates a provider that predicts the obstacle states from a running history.

        Args:
            predictor: Predicts the obstacle states from the history.
            history: Running history that the observed states are appended to.
            id_assignment: Assigns the IDs of the obstacles in each observation. Without
                an ID assignment, the obstacles must be in the same order in every
                observation.
        """
        return PredictingObstacleStateProvider(
            predictor=predictor,
            history=history,
            id_assignment=id_assignment
            if id_assignment is not None
            else DefaultIdAssignment(),
        )

    def __call__(self) -> PredictionT:
        return self.predictor.predict(history=self.history.get())

    def observe(self, states: ObstacleStatesForTimeStepT) -> None:
        """Appends `states` to the running history, with the IDs that the ID assignment
        gives the obstacles."""
        self.history = self.history.append(
            states,
            ids=self.id_assignment(
                states, history=self.history.get(), ids=self.history.ids()
            ),
        )
