from typing import Final

from faran import extract, types
from faran.optional import loaded_on_access

import tests.dsl.mppi as data


class NumPyIntegratorPredictionCreator:
    def __call__(
        self, *, states: types.numpy.integrator.ObstacleStateSequences
    ) -> types.numpy.PlanarObstaclePoses:
        return data.numpy.planar_obstacle_poses(
            x=states.array[:, 0, :],
            y=states.array[:, 1, :],
            heading=states.array[:, 2, :],
            covariance=states.covariance()[:, :3, :3],
        )

    def empty(self, *, horizon: int) -> types.numpy.PlanarObstaclePoses:
        return types.numpy.planar_obstacle_poses.empty(horizon=horizon)


class JaxIntegratorPredictionCreator:
    def __call__(
        self, *, states: "types.jax.integrator.ObstacleStateSequences"
    ) -> "types.jax.PlanarObstaclePoses":
        return data.jax.planar_obstacle_poses(
            x=states.array[:, 0, :],
            y=states.array[:, 1, :],
            heading=states.array[:, 2, :],
            covariance=states.covariance_array[:, :3, :3],
        )

    def empty(self, *, horizon: int) -> "types.jax.PlanarObstaclePoses":
        return types.jax.planar_obstacle_poses.empty(horizon=horizon)


class prediction_creator:
    class numpy:
        integrator: Final = NumPyIntegratorPredictionCreator
        planar: Final = extract.numpy.planar.obstacle_prediction

    class jax:
        integrator: Final = JaxIntegratorPredictionCreator
        planar = loaded_on_access(
            module="faran.states", name="JaxPlanarObstaclePredictionCreator"
        )
