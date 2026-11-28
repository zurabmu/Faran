from typing import Final

from faran import types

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


class NumPyBicyclePredictionCreator:
    def __call__(
        self, *, states: types.numpy.bicycle.ObstacleStateSequences
    ) -> types.numpy.PlanarObstaclePoses:
        return states.pose()

    def empty(self, *, horizon: int) -> types.numpy.PlanarObstaclePoses:
        return types.numpy.planar_obstacle_poses.empty(horizon=horizon)


class NumPyUnicyclePredictionCreator:
    def __call__(
        self, *, states: types.numpy.unicycle.ObstacleStateSequences
    ) -> types.numpy.PlanarObstaclePoses:
        return states.pose()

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


class JaxBicyclePredictionCreator:
    def __call__(
        self, *, states: "types.jax.bicycle.ObstacleStateSequences"
    ) -> "types.jax.PlanarObstaclePoses":
        return states.pose()

    def empty(self, *, horizon: int) -> "types.jax.PlanarObstaclePoses":
        return types.jax.planar_obstacle_poses.empty(horizon=horizon)


class JaxUnicyclePredictionCreator:
    def __call__(
        self, *, states: "types.jax.unicycle.ObstacleStateSequences"
    ) -> "types.jax.PlanarObstaclePoses":
        return states.pose()

    def empty(self, *, horizon: int) -> "types.jax.PlanarObstaclePoses":
        return types.jax.planar_obstacle_poses.empty(horizon=horizon)


class prediction_creator:
    class numpy:
        integrator: Final = NumPyIntegratorPredictionCreator
        bicycle: Final = NumPyBicyclePredictionCreator
        unicycle: Final = NumPyUnicyclePredictionCreator

    class jax:
        integrator: Final = JaxIntegratorPredictionCreator
        bicycle: Final = JaxBicyclePredictionCreator
        unicycle: Final = JaxUnicyclePredictionCreator
