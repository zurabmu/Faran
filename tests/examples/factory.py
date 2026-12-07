from typing import Final

from tests.examples.mppc import basic, accelerated
from tests.examples.arm import (
    basic as arm_basic,
    accelerated as arm_accelerated,
)


class reference:
    numpy: Final = basic.reference
    jax: Final = accelerated.reference


class obstacles:
    numpy: Final = basic.obstacles
    jax: Final = accelerated.obstacles


class sampling:
    numpy: Final = basic.NumPySamplingOptions
    jax: Final = accelerated.JaxSamplingOptions


class weights:
    numpy: Final = basic.NumPyMpccPlannerWeights
    jax: Final = accelerated.JaxMpccPlannerWeights


class mpcc:
    numpy: Final = basic.configure
    jax: Final = accelerated.configure


class arm:
    numpy: Final = arm_basic.configure
    jax: Final = arm_accelerated.configure
