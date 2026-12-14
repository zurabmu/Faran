from typing import Final, Sequence

import numpy as np

DEFAULT_STEP_SIZES: Final = tuple(np.logspace(0.0, -3.0, 11).tolist())


def assert_valid_step_sizes(step_sizes: Sequence[float]) -> None:
    sizes = np.asarray(step_sizes)

    assert sizes.size > 0, "The line search needs at least one step size, found none."
    assert np.all(sizes > 0.0), f"The step sizes must be positive, found {sizes}."


def assert_valid_regularization_schedule(
    *, initial: float, minimum: float, maximum: float, factor: float
) -> None:
    assert 0.0 < minimum < maximum, (
        f"The minimum must be positive and below the maximum, found the minimum "
        f"{minimum} and the maximum {maximum}."
    )
    assert factor > 1.0, f"The factor must be greater than 1, found {factor}."
    assert 0.0 <= initial <= maximum, (
        f"The initial value must be between zero and the maximum {maximum}, found "
        f"{initial}."
    )
