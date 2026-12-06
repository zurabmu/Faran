from dataclasses import dataclass

from faran.types import JaxPlanarFrameExtractor, PlanarPoint
from faran.models.serial.accelerated.model import JaxSerialModel
from faran.models.serial.accelerated.pose import JaxSerialPoses
from faran.models.serial.accelerated.velocity import JaxSerialVelocities
from faran.models.serial.accelerated.states import JaxSerialStateBatch


@dataclass(kw_only=True, frozen=True)
class JaxSerialFrameExtractor(JaxPlanarFrameExtractor[JaxSerialStateBatch]):
    """Extracts the pose and velocity of a point on a link of a serial chain."""

    model: JaxSerialModel
    link: int
    point: PlanarPoint

    @staticmethod
    def create(
        model: JaxSerialModel,
        *,
        link: int,
        point: PlanarPoint = PlanarPoint.origin(),
    ) -> "JaxSerialFrameExtractor":
        """Creates an extractor of a point on a link.

        Args:
            model: The chain the states belong to.
            link: The link that the point is on. Link 0 is the mount and link k is
                the k-th link from the mount.
            point: The point in the frame of the link, in m.
        """
        return JaxSerialFrameExtractor(model=model, link=link, point=point)

    def poses(self, states: JaxSerialStateBatch, /) -> JaxSerialPoses:
        return self.model.pose(states, link=self.link, point=self.point)

    def velocities(self, states: JaxSerialStateBatch, /) -> JaxSerialVelocities:
        return self.model.velocity(states, link=self.link, point=self.point)
