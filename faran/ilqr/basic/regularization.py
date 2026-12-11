from dataclasses import dataclass, replace

from faran.types import NumPyIlqrRegularization
from faran.ilqr.common import assert_valid_regularization_schedule


@dataclass(frozen=True)
class NumPyAdaptiveRegularization(NumPyIlqrRegularization):
    """The regularization schedule of Tassa, Erez and Todorov (2012). μ starts at
    zero. Consecutive increases multiply μ by growing factors, and consecutive
    decreases divide μ by growing factors."""

    _value: float
    _change: float
    minimum: float
    maximum: float
    factor: float

    @staticmethod
    def create(
        *, minimum: float = 1e-6, maximum: float = 1e10, factor: float = 2.0
    ) -> "NumPyAdaptiveRegularization":
        """Creates the regularization schedule.

        Args:
            minimum: The value of μ after an increase from zero. A decrease below the
                minimum sets μ to zero.
            maximum: The upper bound of μ.
            factor: The smallest factor by which an increase or a decrease changes μ.
                The factor must be greater than 1.
        """
        assert_valid_regularization_schedule(
            minimum=minimum, maximum=maximum, factor=factor
        )

        return NumPyAdaptiveRegularization(
            _value=0.0, _change=1.0, minimum=minimum, maximum=maximum, factor=factor
        )

    def increased(self) -> "NumPyAdaptiveRegularization":
        change = max(self.factor, self._change * self.factor)

        return replace(
            self, _value=max(self.minimum, self._value * change), _change=change
        )

    def after_line_search(
        self, *, accepted: bool, actual_reduction: float, expected_reduction: float
    ) -> "NumPyAdaptiveRegularization":
        return self._decreased() if accepted else self.increased()

    def _decreased(self) -> "NumPyAdaptiveRegularization":
        change = min(1.0 / self.factor, self._change / self.factor)
        value = self._value * change

        return replace(
            self, _value=value if value > self.minimum else 0.0, _change=change
        )

    @property
    def value(self) -> float:
        return self._value

    @property
    def exceeded(self) -> bool:
        return self._value > self.maximum
