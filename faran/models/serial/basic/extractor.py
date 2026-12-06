from dataclasses import dataclass

from faran.types import NumPyPlanarFrameExtractor, PlanarPoint
from faran.models.serial.basic.model import NumPySerialModel
from faran.models.serial.basic.pose import NumPySerialPoses
from faran.models.serial.basic.velocity import NumPySerialVelocities
from faran.models.serial.basic.states import NumPySerialStateBatch


@dataclass(kw_only=True, frozen=True)
class NumPySerialFrameExtractor(NumPyPlanarFrameExtractor[NumPySerialStateBatch]):
    """Extracts the pose and velocity of a point on a link of a serial chain."""

    model: NumPySerialModel
    link: int
    point: PlanarPoint

    @staticmethod
    def create(
        model: NumPySerialModel,
        *,
        link: int,
        point: PlanarPoint = PlanarPoint.origin(),
    ) -> "NumPySerialFrameExtractor":
        """Creates an extractor of a point on a link.

        Args:
            model: The chain the states belong to.
            link: The link that the point is on. Link 0 is the mount and link k is
                the k-th link from the mount.
            point: The point in the frame of the link, in m.
        """
        return NumPySerialFrameExtractor(model=model, link=link, point=point)

    def poses(self, states: NumPySerialStateBatch, /) -> NumPySerialPoses:
        return self.model.pose(states, link=self.link, point=self.point)

    def velocities(self, states: NumPySerialStateBatch, /) -> NumPySerialVelocities:
        return self.model.velocity(states, link=self.link, point=self.point)
