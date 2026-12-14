from typing import Protocol, Sequence, Mapping, Literal, Type, Any, overload
from dataclasses import dataclass

from faran.types.array import Array

from jaxtyping import Int

type NotRequired = Literal[False]
type Required = Literal[True]
type IsRequired = NotRequired | Required


@dataclass(frozen=True)
class SimulationDataAccessor[T, RequiredT: IsRequired]:
    key: str
    required: RequiredT
    _type: Type[T]

    @staticmethod
    def create[T_](
        default_type: Type[T_], *, key: str
    ) -> "SimulationDataAccessor[T_, NotRequired]":
        return SimulationDataAccessor(key=key, required=False, _type=default_type)

    def require(self) -> "SimulationDataAccessor[T, Required]":
        return SimulationDataAccessor(key=self.key, required=True, _type=self._type)

    def assume[T_](self, new_type: Type[T_]) -> "SimulationDataAccessor[T_, RequiredT]":
        return SimulationDataAccessor(
            key=self.key, required=self.required, _type=new_type
        )


@dataclass(kw_only=True, frozen=True)
class SimulationData:
    """Data that collectors collected during a simulation.

    Attributes:
        steps: Step of each item in the data of each collector.
    """

    data: Mapping[str, Any]
    steps: Int[Array, " T"]

    @staticmethod
    def create(data: Mapping[str, Any], *, steps: Int[Array, " T"]) -> "SimulationData":
        return SimulationData(data=data, steps=steps)

    @overload
    def __call__[T](self, accessor: SimulationDataAccessor[T, Required]) -> T:
        """Returns the data of `accessor`. The data must be present."""
        ...

    @overload
    def __call__[T](self, accessor: SimulationDataAccessor[T, NotRequired]) -> T | None:
        """Returns the data of `accessor`, or `None` when the data is missing."""
        ...

    def __call__(self, accessor: SimulationDataAccessor) -> Any | None:
        assert accessor.key in self.data or not accessor.required, (
            f"Required simulation data '{accessor.key}' is missing."
        )

        return self.data.get(accessor.key)


class StateSequenceCreator[StateT, StateSequenceT](Protocol):
    def __call__(self, states: Sequence[StateT]) -> StateSequenceT:
        """Creates a state sequence from `states`."""
        ...


class ObstacleStateSequencesCreator[
    ObstacleStatesForTimeStepT,
    ObstacleStateSequencesT,
](Protocol):
    def __call__(
        self, obstacle_states: Sequence[ObstacleStatesForTimeStepT]
    ) -> ObstacleStateSequencesT:
        """Creates obstacle state sequences from the obstacle states of consecutive time steps."""
        ...


class ObstacleStateObserver[ObstacleStatesForTimeStepT](Protocol):
    def observe(self, states: ObstacleStatesForTimeStepT) -> None:
        """Observes the obstacle states of one time step."""
        ...
