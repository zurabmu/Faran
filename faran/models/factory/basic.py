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
from faran.models.serial import (
    NumPySerialExternalTipWrench,
    NumPySerialExternalMountMotion,
    NumPySerialFollowingMountMotion,
    NumPySerialFixedMount,
    NumPySerialMovingMount,
    NumPySerialNoTipWrench,
    NumPySerialProvidedTipWrench,
    NumPySerialModel,
    NumPySerialSemiImplicitEuler,
    NumPySerialSplitDescription,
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

    class serial:
        dynamical: Final = NumPySerialModel.create

        class mount:
            fixed: Final = NumPySerialFixedMount.create
            moving: Final = NumPySerialMovingMount.create

            class motion:
                external: Final = NumPySerialExternalMountMotion.create
                following: Final = NumPySerialFollowingMountMotion.create

        class tip:
            none: Final = NumPySerialNoTipWrench
            provided: Final = NumPySerialProvidedTipWrench.create

            class wrench:
                external: Final = NumPySerialExternalTipWrench.create

        class split:
            at: Final = NumPySerialSplitDescription.create

        class integration_scheme:
            semi_implicit_euler: Final = NumPySerialSemiImplicitEuler.create
