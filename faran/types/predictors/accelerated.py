from typing import Protocol

from faran.types.predictors.common import ObstacleStatesHistory

from jaxtyping import Float, Array as JaxArray


class JaxObstacleStatesHistory[ObstacleStatesForTimeStepT](
    ObstacleStatesHistory[ObstacleStatesForTimeStepT], Protocol
):
    @property
    def array(self) -> Float[JaxArray, "T D_o K"]:
        """Returns the history of obstacle states as a JAX array."""
        ...
