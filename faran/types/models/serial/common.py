from typing import Any, Protocol

from faran.types.array import Array, DataType
from faran.types.mppi import DynamicalModel

from jaxtyping import Float


class SerialState(Protocol):
    def __array__(self, dtype: DataType | None = None) -> Float[Array, " D_x"]:
        """Returns the state as a NumPy array."""
        ...

    def positions(self) -> Float[Array, " D"]:
        """Returns the joint positions: radians for revolute joints, meters for
        prismatic ones."""
        ...

    def velocities(self) -> Float[Array, " D"]:
        """Returns the joint velocities: rad/s for revolute joints, m/s for
        prismatic ones."""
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
        """Returns the joint positions: radians for revolute joints, meters for
        prismatic ones."""
        ...

    def velocities(self) -> Float[Array, "T D"]:
        """Returns the joint velocities: rad/s for revolute joints, m/s for
        prismatic ones."""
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
        """Returns the joint positions: radians for revolute joints, meters for
        prismatic ones."""
        ...

    def velocities(self) -> Float[Array, "T D M"]:
        """Returns the joint velocities: rad/s for revolute joints, m/s for
        prismatic ones."""
        ...

    def rollout(self, index: int) -> SerialStateSequence:
        """Returns a single rollout from the batch as a state sequence."""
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
        ones."""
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
        """Returns the x components of the force, in N."""
        ...

    def force_y(self) -> Float[Array, " T"]:
        """Returns the y components of the force, in N."""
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
        """Returns the wrench applied to a serial chain's last link, for each time step
        of the planning horizon."""
        ...


class SerialMotionProvider[MotionT](Protocol):
    def __call__(self) -> MotionT:
        """Returns the motion of the mount or a link over the planning horizon, starting
        from its current pose and velocity."""
        ...


class SerialStoredTipWrench[WrenchSequenceT](
    SerialTipWrenchProvider[WrenchSequenceT], Protocol
):
    def replace(self, sequence: WrenchSequenceT) -> None:
        """Stores the wrench sequence that later calls provide."""
        ...


class SerialStoredMotion[MotionT](SerialMotionProvider[MotionT], Protocol):
    def replace(self, motion: MotionT) -> None:
        """Stores the motion that later calls provide."""
        ...


class SerialPoses(Protocol):
    def __array__(self, dtype: DataType | None = None) -> Float[Array, "T 3 M"]:
        """Returns the poses [x, y, heading] as a NumPy array."""
        ...

    def x(self) -> Float[Array, "T M"]:
        """Returns the x positions, in meters."""
        ...

    def y(self) -> Float[Array, "T M"]:
        """Returns the y positions, in meters."""
        ...

    def heading(self) -> Float[Array, "T M"]:
        """Returns the headings, counterclockwise from the x axis, in radians."""
        ...

    @property
    def horizon(self) -> int:
        """Time horizon of the poses."""
        ...

    @property
    def rollout_count(self) -> int:
        """Number of rollouts of the poses."""
        ...


class SerialEnergy(Protocol):
    @property
    def kinetic(self) -> Any:
        """Kinetic energy per time step and rollout, in J, as a NumPy or JAX array."""
        ...

    @property
    def potential(self) -> Any:
        """Potential energy per time step and rollout, in J, as a NumPy or JAX array."""
        ...

    def total(self) -> Any:
        """Total energy per time step and rollout, in J, as a NumPy or JAX array."""
        ...


class SerialMomentum(Protocol):
    @property
    def horizontal(self) -> Any:
        """Horizontal linear momentum per time step and rollout, in kg m/s, as a NumPy
        or JAX array."""
        ...

    @property
    def vertical(self) -> Any:
        """Vertical linear momentum per time step and rollout, in kg m/s, as a NumPy or
        JAX array."""
        ...


class EnergyModel[StateBatchT](Protocol):
    def energy(self, states: StateBatchT) -> SerialEnergy:
        """Returns the energy of each state in the batch."""
        ...


class MomentumModel[StateBatchT](Protocol):
    def momentum(self, states: StateBatchT) -> SerialMomentum:
        """Returns the linear momentum of each state in the batch."""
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
    def pose(self, states: StateBatchT, *, link: int) -> SerialPoses:
        """Returns the pose of the mount or a link after each time step. Link 0 is the
        mount and link k is the k-th link from the mount."""
        ...

    def motion(
        self, inputs: InputSequenceT, initial_state: StateT, *, link: int
    ) -> MotionT:
        """Returns the motion of the mount or a link over the simulated inputs. Link 0
        is the mount and link k is the k-th link from the mount."""
        ...

    def joint_wrenches(
        self, inputs: InputSequenceT, initial_state: StateT, *, joint: int
    ) -> WrenchSequenceT:
        """Returns the wrench that the parent exerts on the child link at a joint, over
        the simulated inputs. The moment is about the child link's origin at joint
        position zero, which is fixed relative to the parent. Joint 0 attaches the first
        link to the mount."""
        ...
