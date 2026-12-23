from typing import TYPE_CHECKING

from faran.optional import loaded_on_access
from faran.factory.basic import (
    mppi as numpy_mppi,
    ilqr as numpy_ilqr,
    update as numpy_update,
    padding as numpy_padding,
    filters as numpy_filters,
    temperature as numpy_temperature,
)

if TYPE_CHECKING:
    from faran.factory.accelerated import (
        mppi as jax_mppi,
        ilqr as jax_ilqr,
        update as jax_update,
        padding as jax_padding,
        filters as jax_filters,
        temperature as jax_temperature,
    )


class mppi:
    """Factory namespace for creating MPPI planners."""

    numpy = numpy_mppi

    if TYPE_CHECKING:
        jax = jax_mppi
    else:
        jax = loaded_on_access(module="faran.factory.accelerated", name="mppi")


class ilqr:
    """Factory namespace for creating iLQR planners."""

    numpy = numpy_ilqr

    if TYPE_CHECKING:
        jax = jax_ilqr
    else:
        jax = loaded_on_access(module="faran.factory.accelerated", name="ilqr")


class update:
    """Factory namespace for the functions that update the nominal control input
    sequence of an MPPI planner."""

    numpy = numpy_update

    if TYPE_CHECKING:
        jax = jax_update
    else:
        jax = loaded_on_access(module="faran.factory.accelerated", name="update")


class padding:
    """Factory namespace for the functions that pad the shifted nominal control input
    sequence of an MPPI planner."""

    numpy = numpy_padding

    if TYPE_CHECKING:
        jax = jax_padding
    else:
        jax = loaded_on_access(module="faran.factory.accelerated", name="padding")


class filters:
    """Factory namespace for the filters of the optimal control input sequence of an
    MPPI planner."""

    numpy = numpy_filters

    if TYPE_CHECKING:
        jax = jax_filters
    else:
        jax = loaded_on_access(module="faran.factory.accelerated", name="filters")


class temperature:
    """Factory namespace for the temperature providers of an MPPI planner."""

    numpy = numpy_temperature

    if TYPE_CHECKING:
        jax = jax_temperature
    else:
        jax = loaded_on_access(module="faran.factory.accelerated", name="temperature")
