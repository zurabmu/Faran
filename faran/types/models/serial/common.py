from typing import Callable, NamedTuple, Protocol

from faran.types.array import Array, DataType
from faran.types.mppi import DynamicalModel
from faran.types.planar import (
    PlanarPoint,
    PlanarPose,
    PlanarVelocity,
    PlanarWrench,
    PlanarMomentum,
)
from faran.types.trajectories import PlanarPoseCoordinates

from jaxtyping import Float


class SerialState(Protocol):
    def __array__(self, dtype: DataType | None = None) -> Float[Array, " D_x"]:
        """Returns the state as a NumPy array."""
        ...

    def positions(self) -> Float[Array, " D"]:
        """Returns the joint positions: rad for revolute joints, m for prismatic
        joints."""
        ...

    def velocities(self) -> Float[Array, " D"]:
        """Returns the joint velocities: rad/s for revolute joints, m/s for
        prismatic joints."""
        ...

    @property
    def dimension(self) -> int:
        """State dimension."""
        ...


class SerialStateSequence(Protocol):
    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T D_x"]:
        """Returns the state sequence as a NumPy array."""
        ...

    def positions(self) -> Float[Array, "T D"]:
        """Returns the joint positions: rad for revolute joints, m for prismatic
        joints."""
        ...

    def velocities(self) -> Float[Array, "T D"]:
        """Returns the joint velocities: rad/s for revolute joints, m/s for
        prismatic joints."""
        ...

    @property
    def horizon(self) -> int:
        """Time horizon of the state sequence."""
        ...

    @property
    def dimension(self) -> int:
        """State dimension."""
        ...


class SerialStateBatch(Protocol):
    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T D_x M"]:
        """Returns the states as a NumPy array."""
        ...

    def positions(self) -> Float[Array, "T D M"]:
        """Returns the joint positions: rad for revolute joints, m for prismatic
        joints."""
        ...

    def velocities(self) -> Float[Array, "T D M"]:
        """Returns the joint velocities: rad/s for revolute joints, m/s for
        prismatic joints."""
        ...

    def rollout(self, index: int) -> SerialStateSequence:
        """Returns the rollout at `index` as a state sequence."""
        ...

    @property
    def horizon(self) -> int:
        """Time horizon of the state batch."""
        ...

    @property
    def dimension(self) -> int:
        """State dimension."""
        ...

    @property
    def rollout_count(self) -> int:
        """Number of rollouts in the batch."""
        ...


class SerialControlInputSequence(Protocol):
    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T D_u"]:
        """Returns the control input sequence as a NumPy array."""
        ...

    def efforts(self) -> Float[Array, "T D_u"]:
        """Returns the joint efforts: N m for revolute joints, N for prismatic
        joints."""
        ...

    @property
    def horizon(self) -> int:
        """Time horizon of the control input sequence."""
        ...

    @property
    def dimension(self) -> int:
        """Control input dimension."""
        ...


class SerialWrenchSequence(Protocol):
    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T 3"]:
        """Returns the wrenches [force x, force y, moment] as a NumPy array."""
        ...

    def force_x(self) -> Float[Array, " T"]:
        """Returns the x elements of the force, in N."""
        ...

    def force_y(self) -> Float[Array, " T"]:
        """Returns the y elements of the force, in N."""
        ...

    def moment(self) -> Float[Array, " T"]:
        """Returns the moments, counterclockwise, in N m."""
        ...

    @property
    def horizon(self) -> int:
        """Time horizon of the wrench sequence."""
        ...


class SerialTipWrenchProvider[WrenchSequenceT](Protocol):
    def __call__(self) -> WrenchSequenceT:
        """Returns the wrench applied to the last link of a serial chain, for each time
        step of the planning horizon."""
        ...


class SerialMountMotionProvider[MotionT](Protocol):
    def __call__(self) -> MotionT:
        """Returns the mount motion over the planning horizon."""
        ...


class SerialExternalTipWrench[WrenchSequenceT](
    SerialTipWrenchProvider[WrenchSequenceT], Protocol
):
    def replace(self, sequence: WrenchSequenceT) -> None:
        """Replaces the wrench sequence that later calls of the provider return."""
        ...


class SerialExternalMountMotion[MotionT](SerialMountMotionProvider[MotionT], Protocol):
    def replace(self, motion: MotionT) -> None:
        """Replaces the mount motion that later calls of the provider return."""
        ...


class SerialFollowingMountMotion[MotionT](SerialMountMotionProvider[MotionT], Protocol):
    """Provides a mount motion that follows a trajectory over a horizon."""

    def start_at(self, *, step: int) -> None:
        """Starts the horizon of the provided mount motion at step `step`."""
        ...


class SerialPoses(Protocol):
    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T 3 M"]:
        """Returns the poses [x, y, angle] as a NumPy array."""
        ...

    def x(self) -> Float[Array, "T M"]:
        """Returns the x positions, in m."""
        ...

    def y(self) -> Float[Array, "T M"]:
        """Returns the y positions, in m."""
        ...

    def angle(self) -> Float[Array, "T M"]:
        """Returns the angles, counterclockwise from the x axis, in rad."""
        ...

    def positions(self) -> Float[Array, "T 2 M"]:
        """Returns the positions [x, y], in m."""
        ...

    @property
    def horizon(self) -> int:
        """Time horizon of the poses."""
        ...

    @property
    def rollout_count(self) -> int:
        """Number of rollouts of the poses."""
        ...


class SerialVelocities(Protocol):
    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T 3 M"]:
        """Returns the velocities [x, y, angular] as a NumPy array."""
        ...

    def x(self) -> Float[Array, "T M"]:
        """Returns the x velocities, in m/s."""
        ...

    def y(self) -> Float[Array, "T M"]:
        """Returns the y velocities, in m/s."""
        ...

    def angular(self) -> Float[Array, "T M"]:
        """Returns the angular velocities, counterclockwise, in rad/s."""
        ...

    @property
    def horizon(self) -> int:
        """Time horizon of the velocities."""
        ...

    @property
    def rollout_count(self) -> int:
        """Number of rollouts of the velocities."""
        ...


class EnergyBatch(Protocol):
    def kinetic(self) -> Float[Array, "T M"]:
        """Returns the kinetic energy per time step and rollout, in J."""
        ...

    def potential(self) -> Float[Array, "T M"]:
        """Returns the potential energy per time step and rollout, in J."""
        ...

    def total(self) -> Float[Array, "T M"]:
        """Returns the total energy per time step and rollout, in J."""
        ...


class PlanarMomentumBatch(Protocol):
    def x(self) -> Float[Array, "T M"]:
        """Returns the x elements of the linear momentum per time step and rollout, in
        kg m/s."""
        ...

    def y(self) -> Float[Array, "T M"]:
        """Returns the y elements of the linear momentum per time step and rollout, in
        kg m/s."""
        ...


class EnergySequence(Protocol):
    def kinetic(self) -> Float[Array, " T"]:
        """Returns the kinetic energy per time step, in J."""
        ...

    def potential(self) -> Float[Array, " T"]:
        """Returns the potential energy per time step, in J."""
        ...

    def total(self) -> Float[Array, " T"]:
        """Returns the total energy per time step, in J."""
        ...


class PlanarMomentumSequence(Protocol):
    def x(self) -> Float[Array, " T"]:
        """Returns the x elements of the linear momentum per time step, in kg m/s."""
        ...

    def y(self) -> Float[Array, " T"]:
        """Returns the y elements of the linear momentum per time step, in kg m/s."""
        ...


class Energy(NamedTuple):
    """Kinetic and potential energy in the world frame, in J. Potential energy is zero
    at y = 0."""

    kinetic: float
    potential: float

    @property
    def total(self) -> float:
        """The sum of the kinetic and potential energy, in J."""
        return self.kinetic + self.potential


class SerialPointQuantity[
    StateT,
    StateSequenceT,
    StateBatchT,
    ValueT,
    SequenceT,
    BatchT,
](Protocol):
    """A quantity of a point on a link of a serial chain, such as the pose of the
    point. Link 0 is the mount and link k is the k-th link from the mount. The point
    is given in the frame of the link, in m."""

    def __call__(
        self,
        states: StateBatchT,
        *,
        link: int,
        point: PlanarPoint = PlanarPoint.origin(),
    ) -> BatchT:
        """Returns the quantity after each time step of each rollout."""
        ...

    def sequence(
        self,
        states: StateSequenceT,
        *,
        link: int,
        point: PlanarPoint = PlanarPoint.origin(),
    ) -> SequenceT:
        """Returns the quantity after each time step."""
        ...

    def state(
        self,
        state: StateT,
        *,
        link: int,
        point: PlanarPoint = PlanarPoint.origin(),
    ) -> ValueT:
        """Returns the quantity when the chain is in the given state. A moving mount is
        at the pose that the mount has after the first time step."""
        ...


class SerialChainQuantity[
    StateT,
    StateSequenceT,
    StateBatchT,
    ValueT,
    SequenceT,
    BatchT,
](Protocol):
    """A quantity of a whole serial chain in the world frame, such as the energy of
    the chain."""

    def __call__(self, states: StateBatchT) -> BatchT:
        """Returns the quantity after each time step of each rollout."""
        ...

    def sequence(self, states: StateSequenceT) -> SequenceT:
        """Returns the quantity after each time step."""
        ...

    def state(self, state: StateT) -> ValueT:
        """Returns the quantity when the chain is in the given state. A moving mount is
        at the pose that the mount has after the first time step."""
        ...


class EnergyModel[StateBatchT](Protocol):
    @property
    def energy(self) -> Callable[[StateBatchT], EnergyBatch]:
        """The energy of each state in a batch."""
        ...


class MomentumModel[StateBatchT](Protocol):
    @property
    def momentum(self) -> Callable[[StateBatchT], PlanarMomentumBatch]:
        """The linear momentum of each state in a batch."""
        ...


class SerialModel[
    StateT,
    StateSequenceT,
    StateBatchT,
    InputSequenceT,
    InputBatchT,
    MotionT,
    WrenchSequenceT,
](
    DynamicalModel[StateT, StateSequenceT, StateBatchT, InputSequenceT, InputBatchT],
    EnergyModel[StateBatchT],
    MomentumModel[StateBatchT],
    Protocol,
):
    @property
    def pose(
        self,
    ) -> SerialPointQuantity[
        StateT,
        StateSequenceT,
        StateBatchT,
        PlanarPose,
        PlanarPoseCoordinates,
        SerialPoses,
    ]:
        """The pose of a point on a link, in the world frame."""
        ...

    @property
    def velocity(
        self,
    ) -> SerialPointQuantity[
        StateT,
        StateSequenceT,
        StateBatchT,
        PlanarVelocity,
        PlanarPoseCoordinates,
        SerialVelocities,
    ]:
        """The velocity of a point on a link, in the world frame."""
        ...

    @property
    def energy(
        self,
    ) -> SerialChainQuantity[
        StateT,
        StateSequenceT,
        StateBatchT,
        Energy,
        EnergySequence,
        EnergyBatch,
    ]:
        """The kinetic and potential energy of the chain."""
        ...

    @property
    def momentum(
        self,
    ) -> SerialChainQuantity[
        StateT,
        StateSequenceT,
        StateBatchT,
        PlanarMomentum,
        PlanarMomentumSequence,
        PlanarMomentumBatch,
    ]:
        """The linear momentum of the chain."""
        ...

    def motion(
        self, inputs: InputSequenceT, initial_state: StateT, *, link: int
    ) -> MotionT:
        """Returns the motion of the origin of the frame of a link while `inputs` are
        simulated from `initial_state`. Link 0 is the mount and link k is the k-th link
        from the mount. The acceleration of each time step is the mean over the
        substeps of the time step."""
        ...

    def joint_wrenches(
        self, inputs: InputSequenceT, initial_state: StateT, *, joint: int
    ) -> WrenchSequenceT:
        """Returns the wrench that link k + 1 exerts on link k at joint k, where k is
        `joint`, while `inputs` are simulated from `initial_state`. Link 0 is the mount.
        The force is given in the world frame. The moment is about the origin of joint
        k. The wrench of each time step is the mean over the substeps of the time step.
        """
        ...

    def joint_wrench(
        self, inputs: InputSequenceT, initial_state: StateT, *, joint: int
    ) -> PlanarWrench:
        """Returns the wrench that link k + 1 exerts on link k at joint k, where k is
        `joint`, while the first input of `inputs` is simulated from `initial_state`.
        Link 0 is the mount. The force is given in the world frame. The moment is about
        the origin of joint k. The wrench is the mean over the substeps of the first
        time step."""
        ...

    def equilibrium_inputs(self, state: StateT, *, horizon: int) -> InputSequenceT:
        """Returns the joint efforts that hold the joints at rest at the positions of
        the state, in each time step of the horizon."""
        ...
