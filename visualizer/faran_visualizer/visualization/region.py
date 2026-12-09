from dataclasses import dataclass


@dataclass(frozen=True)
class FittedRegion:
    """The smallest region that contains every rendering, with a margin around the
    renderings."""


@dataclass(kw_only=True, frozen=True)
class FixedRegion:
    """A fixed region of the x-y plane, shown without a margin."""

    left: float
    bottom: float
    right: float
    top: float


type Region = FittedRegion | FixedRegion
"""The region of the x-y plane that a renderer shows."""


class region:
    @staticmethod
    def fitted() -> Region:
        """Returns the smallest region that contains every rendering of the visualization,
        with a margin around the renderings."""
        return FittedRegion()

    @staticmethod
    def fixed(*, left: float, bottom: float, right: float, top: float) -> Region:
        """Returns the region between `left` and `right` on the x-axis and between
        `bottom` and `top` on the y-axis. The region is shown without a margin, and the
        bounds are in the same units as the points of the renderings."""
        return FixedRegion(left=left, bottom=bottom, right=right, top=top)
