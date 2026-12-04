from dataclasses import dataclass


@dataclass(frozen=True)
class FittedRegion:
    """The smallest region that holds every rendering, with some space around it."""


@dataclass(kw_only=True, frozen=True)
class FixedRegion:
    """A fixed region of the x-y plane, shown without space around it."""

    left: float
    bottom: float
    right: float
    top: float


type Region = FittedRegion | FixedRegion
"""The region of the x-y plane that a renderer shows."""


class region:
    @staticmethod
    def fitted() -> Region:
        """Shows every rendering of the visualization."""
        return FittedRegion()

    @staticmethod
    def fixed(*, left: float, bottom: float, right: float, top: float) -> Region:
        """Shows exactly the region between `left` and `right` on the x-axis and
        between `bottom` and `top` on the y-axis. The bounds are in the same units as
        the points of the renderings."""
        return FixedRegion(left=left, bottom=bottom, right=right, top=top)
