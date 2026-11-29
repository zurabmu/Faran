from typing import Final

from faran.models.integrator import (
    NumPyIntegratorModel,
    NumPyIntegratorObstacleModel,
    NumPyFiniteDifferenceIntegratorStateEstimator,
    NumPyKfIntegratorStateEstimator,
)
from faran.models.bicycle import (
    NumPyBicycleModel,
    NumPyBicycleObstacleModel,
    NumPyBicycleObstaclePredictionCreator,
    NumPyFiniteDifferenceBicycleStateEstimator,
    NumPyKfBicycleStateEstimator,
)
from faran.models.unicycle import (
    NumPyUnicycleModel,
    NumPyUnicycleObstacleModel,
    NumPyUnicycleObstaclePredictionCreator,
    NumPyFiniteDifferenceUnicycleStateEstimator,
    NumPyKfUnicycleStateEstimator,
)


class model:
    class integrator:
        dynamical: Final = NumPyIntegratorModel.create
        obstacle: Final = NumPyIntegratorObstacleModel.create

        class estimator:
            finite_difference: Final = (
                NumPyFiniteDifferenceIntegratorStateEstimator.create
            )
            kf: Final = NumPyKfIntegratorStateEstimator.create

    class bicycle:
        dynamical: Final = NumPyBicycleModel.create
        obstacle: Final = NumPyBicycleObstacleModel.unscented
        obstacle_prediction: Final = NumPyBicycleObstaclePredictionCreator

        class estimator:
            finite_difference: Final = NumPyFiniteDifferenceBicycleStateEstimator.create
            ekf: Final = NumPyKfBicycleStateEstimator.ekf
            ukf: Final = NumPyKfBicycleStateEstimator.ukf

    class unicycle:
        dynamical: Final = NumPyUnicycleModel.create
        obstacle: Final = NumPyUnicycleObstacleModel.unscented
        obstacle_prediction: Final = NumPyUnicycleObstaclePredictionCreator

        class estimator:
            finite_difference: Final = (
                NumPyFiniteDifferenceUnicycleStateEstimator.create
            )
            ekf: Final = NumPyKfUnicycleStateEstimator.ekf
            ukf: Final = NumPyKfUnicycleStateEstimator.ukf
