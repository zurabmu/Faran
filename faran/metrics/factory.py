from typing import Final

from faran.metrics.registry import MetricRegistry
from faran.metrics.namespaced import NamespacedMetric
from faran.metrics.collision import CollisionMetric
from faran.metrics.error import MpccErrorMetric, PlanarPoseTrackingErrorMetric
from faran.metrics.task import TaskCompletionMetric
from faran.metrics.constraint import ConstraintViolationMetric
from faran.metrics.comfort import ComfortMetric
from faran.metrics.energy import EnergyMetric
from faran.metrics.momentum import MomentumMetric


class metrics:
    """Factory namespace for creating simulation evaluation metrics."""

    registry: Final = MetricRegistry.of
    namespaced: Final = NamespacedMetric.create
    collision: Final = CollisionMetric.create
    mpcc_error: Final = MpccErrorMetric.create
    planar_pose_tracking_error: Final = PlanarPoseTrackingErrorMetric.create
    task_completion: Final = TaskCompletionMetric.create
    constraint_violation: Final = ConstraintViolationMetric.create
    comfort: Final = ComfortMetric.create
    energy: Final = EnergyMetric.create
    momentum: Final = MomentumMetric.create
