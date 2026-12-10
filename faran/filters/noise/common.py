from typing import Any, NamedTuple


class IdentityNoiseModel(NamedTuple):
    @property
    def state(self) -> None:
        return None

    def __call__[NoiseT](
        self, *, noise: NoiseT, prediction: Any, observation: Any, state: None = None
    ) -> tuple[NoiseT, None]:
        return noise, state


class IdentityNoiseModelProvider(NamedTuple):
    """A noise model provider whose noise models leave the noise covariances unchanged."""

    def __call__(
        self, *, obstacle_count: int, observation_matrix: Any, noise: Any
    ) -> IdentityNoiseModel:
        return IdentityNoiseModel()
