from typing import Sequence

from faran.models.serial.accelerated.chain import JaxSerialChain
from faran.models.serial.accelerated.frames import (
    DirectedLinkFrames,
    directed,
    offset_by,
    placed_at,
    Frame,
    MovingBody,
    Values,
)
from faran.models.serial.accelerated.joints import JaxSerialLink


import jax.numpy as jnp


def mount_and_link_frames(
    *,
    chain: JaxSerialChain,
    mount: Frame,
    positions: Sequence[Values],
    velocities: Sequence[Values],
    accelerations: Sequence[Values],
) -> list[Frame]:
    frames = link_frames(
        links=chain.links,
        mount=mount,
        positions=positions,
        velocities=velocities,
        accelerations=accelerations,
    )

    return [mount, *(link.link.frame for link in frames)]


def moving_bodies(
    *,
    chain: JaxSerialChain,
    mount: Frame,
    positions: Sequence[Values],
    velocities: Sequence[Values],
) -> list[MovingBody]:
    zeros = [jnp.zeros_like(position) for position in positions]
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
    links: Sequence[JaxSerialLink],
    mount: Frame,
    positions: Sequence[Values],
    velocities: Sequence[Values],
    accelerations: Sequence[Values],
) -> list[DirectedLinkFrames]:
    parent = directed(mount)
    frames = []

    for link, position, velocity, acceleration in zip(
        links, positions, velocities, accelerations, strict=True
    ):
        joint = placed_at(parent, origin=link.origin)
        frame = DirectedLinkFrames(
            joint=joint,
            link=link.joint.moved(
                joint,
                position=position,
                velocity=velocity,
                acceleration=acceleration,
            ),
        )
        frames.append(frame)
        parent = frame.link

    return frames
