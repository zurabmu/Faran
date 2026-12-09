from typing import Literal

from faran.types.array import Array

from jaxtyping import Array as JaxArray

import jax
import jax.numpy as jnp

type Device = Literal["cpu", "default"]


def place(array: Array | JaxArray, *, device: Device) -> JaxArray:
    """Places an array on a JAX device.

    Args:
        device: The device for the array. `default` is the default device of JAX.
    """
    match device:
        case "cpu":
            return jnp.asarray(array, device=jax.devices("cpu")[0])
        case "default":
            return jnp.asarray(array)
        case _:
            raise ValueError(f"Unsupported device: {device}")
