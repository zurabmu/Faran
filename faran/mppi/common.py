from dataclasses import dataclass

from faran.types import UpdateFunction, FilterFunction, TemperatureProvider


class NoUpdate(UpdateFunction):
    """Returns the nominal input unchanged."""

    def __call__[InputSequenceT](
        self, *, nominal_input: InputSequenceT, optimal_input: InputSequenceT
    ) -> InputSequenceT:
        return nominal_input


class UseOptimalControlUpdate(UpdateFunction):
    """Sets the nominal input to the optimal input."""

    def __call__[InputSequenceT](
        self, *, nominal_input: InputSequenceT, optimal_input: InputSequenceT
    ) -> InputSequenceT:
        return optimal_input


class NoFilter(FilterFunction):
    """Returns the optimal input unchanged."""

    def __call__[InputSequenceT](
        self, *, optimal_input: InputSequenceT
    ) -> InputSequenceT:
        return optimal_input


@dataclass(frozen=True)
class ConstantTemperature(TemperatureProvider):
    """Provides the same temperature for every planner step."""

    _temperature: float

    @staticmethod
    def create(temperature: float) -> "ConstantTemperature":
        """Creates a provider of `temperature`. The temperature must be positive."""
        assert temperature > 0.0, (
            f"The temperature must be positive, found {temperature}."
        )

        return ConstantTemperature(temperature)

    def __call__(self) -> float:
        return self._temperature
