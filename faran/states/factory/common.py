from typing import TYPE_CHECKING

from faran.optional import loaded_on_access
from faran.states.augmented import extract as augmented_extract
from faran.states.factory.basic import extract as numpy_extract

if TYPE_CHECKING:
    from faran.states.factory.accelerated import extract as jax_extract


class extract(augmented_extract):
    """Helpers to extract data from states, for each backend."""

    numpy = numpy_extract

    if TYPE_CHECKING:
        jax = jax_extract
    else:
        jax = loaded_on_access(
            module="faran.states.factory.accelerated", name="extract"
        )
