from typing import Callable, Iterable, Protocol, Sequence
from dataclasses import dataclass
from itertools import accumulate, pairwise

from faran.types import (
    PlanarPoint,
    SerialPointQuantity,
    SerialChainQuantity,
    PlanarPose,
    PlanarVelocity,
    PlanarWrench,
    PlanarMomentum,
    PlanarPoseCoordinates,
    Energy,
    EnergySequence,
    PlanarMomentumSequence,
    SerialWrenchSequence,
)


def joint_ranges_split_at(
    joints: Sequence[int], *, link_count: int
) -> list[tuple[int, int]]:
    return list(pairwise((0, *joints, link_count)))


def joint_ranges_of(link_counts: Iterable[int]) -> list[tuple[int, int]]:
    return list(pairwise(accumulate(link_counts, initial=0)))


class PointMeasurement[StateBatchT, BatchT](Protocol):
    def __call__(self, states: StateBatchT, *, link: int, point: PlanarPoint) -> BatchT:
        """Returns the quantity of a point on a link after each time step of each
        rollout."""
        ...


@dataclass(kw_only=True, frozen=True)
class PointQuantity[StateT, StateSequenceT, StateBatchT, ValueT, SequenceT, BatchT](
    SerialPointQuantity[StateT, StateSequenceT, StateBatchT, ValueT, SequenceT, BatchT]
):
    measure: PointMeasurement[StateBatchT, BatchT]
    of_states: Callable[[Sequence[StateT]], StateSequenceT]
    batched: Callable[[StateSequenceT], StateBatchT]
    sequence_from: Callable[[BatchT], SequenceT]
    value_from: Callable[[SequenceT], ValueT]

    def __call__(
        self,
        states: StateBatchT,
        *,
        link: int,
        point: PlanarPoint = PlanarPoint.origin(),
    ) -> BatchT:
        return self.measure(states, link=link, point=point)

    def sequence(
        self,
        states: StateSequenceT,
        *,
        link: int,
        point: PlanarPoint = PlanarPoint.origin(),
    ) -> SequenceT:
        return self.sequence_from(self(self.batched(states), link=link, point=point))

    def state(
        self,
        state: StateT,
        *,
        link: int,
        point: PlanarPoint = PlanarPoint.origin(),
    ) -> ValueT:
        return self.value_from(
            self.sequence(self.of_states([state]), link=link, point=point)
        )


@dataclass(kw_only=True, frozen=True)
class ChainQuantity[StateT, StateSequenceT, StateBatchT, ValueT, SequenceT, BatchT](
    SerialChainQuantity[StateT, StateSequenceT, StateBatchT, ValueT, SequenceT, BatchT]
):
    measure: Callable[[StateBatchT], BatchT]
    of_states: Callable[[Sequence[StateT]], StateSequenceT]
    batched: Callable[[StateSequenceT], StateBatchT]
    sequence_from: Callable[[BatchT], SequenceT]
    value_from: Callable[[SequenceT], ValueT]

    def __call__(self, states: StateBatchT) -> BatchT:
        return self.measure(states)

    def sequence(self, states: StateSequenceT) -> SequenceT:
        return self.sequence_from(self(self.batched(states)))

    def state(self, state: StateT) -> ValueT:
        return self.value_from(self.sequence(self.of_states([state])))


def pose_from(poses: PlanarPoseCoordinates) -> PlanarPose:
    return PlanarPose(
        x=float(poses.x()[0]), y=float(poses.y()[0]), angle=float(poses.angle()[0])
    )


def velocity_from(velocities: PlanarPoseCoordinates) -> PlanarVelocity:
    return PlanarVelocity(
        x=float(velocities.x()[0]),
        y=float(velocities.y()[0]),
        angular=float(velocities.angle()[0]),
    )


def wrench_from(wrenches: SerialWrenchSequence) -> PlanarWrench:
    return PlanarWrench(
        force_x=float(wrenches.force_x()[0]),
        force_y=float(wrenches.force_y()[0]),
        moment=float(wrenches.moment()[0]),
    )


def energy_from(energy: EnergySequence) -> Energy:
    return Energy(
        kinetic=float(energy.kinetic()[0]), potential=float(energy.potential()[0])
    )


def momentum_from(momentum: PlanarMomentumSequence) -> PlanarMomentum:
    return PlanarMomentum(x=float(momentum.x()[0]), y=float(momentum.y()[0]))
