from dataclasses import dataclass

from faran.types import JaxPlanarFrameExtractor, PlanarPoint
from faran.models.serial.accelerated.model import JaxSerialModel
from faran.models.serial.accelerated.states import JaxSerialStateBatch

from jaxtyping import Array as JaxArray, Float


@dataclass(kw_only=True, frozen=True)
class JaxSerialFrameExtractor(JaxPlanarFrameExtractor[JaxSerialStateBatch]):
    """Extracts the pose and velocity of a point on the mount or a link of a serial
    chain."""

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
        """Creates an extractor of a point on the mount or a link.

        Args:
            model: The chain the states belong to.
            link: Link 0 is the mount and link k is the k-th link from the mount.
            point: The point in the frame of the link, in m.
        """
        return JaxSerialFrameExtractor(model=model, link=link, point=point)

    def poses(self, states: JaxSerialStateBatch, /) -> Float[JaxArray, "T 3 M"]:
        return self.model.pose(states, link=self.link, point=self.point).array

    def velocities(self, states: JaxSerialStateBatch, /) -> Float[JaxArray, "T 3 M"]:
        return self.model.velocity(states, link=self.link, point=self.point).array
