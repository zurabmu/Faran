from typing import Final

from faran.samplers.clipped import NumPyClippedSampler
from faran.samplers.gaussian import NumPyGaussianSampler
from faran.samplers.halton import NumPyHaltonSplineSampler


class sampler:
    gaussian: Final = NumPyGaussianSampler.create
    halton: Final = NumPyHaltonSplineSampler.create
    clipped: Final = NumPyClippedSampler.decorating
