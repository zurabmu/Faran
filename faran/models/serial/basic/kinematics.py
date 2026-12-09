from typing import Sequence

from faran.models.serial.basic.chain import NumPySerialChain
from faran.models.serial.basic.frames import (
    offset_by,
    placed_at,
    Frame,
    LinkFrames,
    MovingBody,
    RolloutValues,
)
from faran.models.serial.basic.joints import NumPySerialLink

import numpy as np


def mount_and_link_frames(
    *,
    chain: NumPySerialChain,
    mount: Frame,
    positions: Sequence[RolloutValues],
    velocities: Sequence[RolloutValues],
    accelerations: Sequence[RolloutValues],
) -> list[Frame]:
    frames = link_frames(
        links=chain.links,
        mount=mount,
        positions=positions,
        velocities=velocities,
        accelerations=accelerations,
    )

    return [mount, *(frame.link for frame in frames)]


def moving_bodies(
    *,
    chain: NumPySerialChain,
    mount: Frame,
    positions: Sequence[RolloutValues],
    velocities: Sequence[RolloutValues],
) -> list[MovingBody]:
    zeros = [np.zeros_like(position) for position in positions]
    frames = link_frames(
        links=chain.links,
        mount=mount,
        positions=positions,
        velocities=velocities,
        accelerations=zeros,
    )

    return [
        MovingBody(
            mass=link.mass,
            inertia=link.inertia,
            center=offset_by(frame.link, offset=link.center_of_mass),
        )
        for link, frame in zip(chain.links, frames, strict=True)
    ]


def link_frames(
    *,
    links: Sequence[NumPySerialLink],
    mount: Frame,
    positions: Sequence[RolloutValues],
    velocities: Sequence[RolloutValues],
    accelerations: Sequence[RolloutValues],
) -> list[LinkFrames]:
    previous = mount
    frames = []

    for link, position, velocity, acceleration in zip(
        links, positions, velocities, accelerations, strict=True
    ):
        joint = placed_at(previous, origin=link.joint.origin)
        frame = LinkFrames(
            joint=joint,
            link=link.joint.moved(
                joint,
                position=position,
                velocity=velocity,
                acceleration=acceleration,
            ),
        )
        frames.append(frame)
        previous = frame.link

    return frames
