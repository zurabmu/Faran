from typing import NamedTuple

from faran.types import PlanarPoseCoordinateWeights, PlanarPositionErrorWeights


class PositionWeights(NamedTuple):
    along: float
    across: float

    @staticmethod
    def of(weights: PlanarPositionErrorWeights) -> "PositionWeights":
        return PositionWeights(
            along=weights.get("along", 0.0), across=weights.get("across", 0.0)
        )


class CoordinateWeights(NamedTuple):
    x: float
    y: float
    angle: float

    @staticmethod
    def of(weights: PlanarPoseCoordinateWeights) -> "CoordinateWeights":
        return CoordinateWeights(
            x=weights.get("x", 0.0),
            y=weights.get("y", 0.0),
            angle=weights.get("angle", 0.0),
        )
