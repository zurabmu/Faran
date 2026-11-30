from typing import Final, NamedTuple


class SerialPose(NamedTuple):
    """A planar pose, in meters and radians. The heading is counterclockwise from the x
    axis."""

    x: float = 0.0
    y: float = 0.0
    heading: float = 0.0


class SerialPoint(NamedTuple):
    """A planar point, in meters."""

    x: float = 0.0
    y: float = 0.0


class SerialVelocity(NamedTuple):
    """A planar velocity, in m/s and rad/s. The angular velocity is counterclockwise."""

    x: float = 0.0
    y: float = 0.0
    angular: float = 0.0


NO_LIMITS: Final = (float("-inf"), float("inf"))


def assert_coordinate_count(*, expected: int, found: int, name: str) -> None:
    assert expected == found, (
        f"The {name} must have one value per joint of the chain. Expected {expected}, "
        f"found {found}."
    )


def assert_is_link(*, link_count: int, link: int) -> None:
    assert 0 <= link <= link_count, (
        f"The link must be the mount or one of the chain's links. Expected 0 to "
        f"{link_count}, found {link}."
    )


def assert_is_joint(*, link_count: int, joint: int) -> None:
    assert 0 <= joint < link_count, (
        f"The joint must be one of the chain's joints. Expected 0 to "
        f"{link_count - 1}, found {joint}."
    )


def assert_covers_horizon(*, name: str, length: int, horizon: int) -> None:
    assert length >= horizon, (
        f"The {name} must cover the simulated horizon. Expected at least {horizon} "
        f"time steps, found {length}."
    )
