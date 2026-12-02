from typing import TYPE_CHECKING

from faran.optional import loaded_on_access
from faran.paths.factory.basic import path as numpy_path

if TYPE_CHECKING:
    from faran.paths.factory.accelerated import path as jax_path


class path:
    """Factory namespace for creating reference paths."""

    numpy = numpy_path

    if TYPE_CHECKING:
        jax = jax_path
    else:
        jax = loaded_on_access(module="faran.paths.factory.accelerated", name="path")
