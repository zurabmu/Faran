from typing import Final

from faran.mppi import (
    JaxMppi,
    JaxZeroPadding,
    NoUpdate,
    UseOptimalControlUpdate,
    NoFilter,
    JaxSavGolFilter,
    JaxConstantTemperature,
)
from faran.states import JaxAugmentedMppi
from faran.ilqr import (
    JaxIlqr,
    JaxAutomaticDifferentiation,
    JaxAdaptiveRegularization,
    JaxParallelLineSearch,
)
from faran.mpcc import JaxMpccMppi


class mppi:
    base: Final = JaxMppi.create
    augmented: Final = JaxAugmentedMppi.create
    mpcc: Final = JaxMpccMppi.create


class ilqr:
    base: Final = JaxIlqr.create

    class derivatives:
        automatic: Final = JaxAutomaticDifferentiation.create

    class regularization:
        adaptive: Final = JaxAdaptiveRegularization.create

    class line_search:
        parallel: Final = JaxParallelLineSearch.create


class update:
    none: Final = NoUpdate
    use_optimal_control: Final = UseOptimalControlUpdate


class padding:
    zero: Final = JaxZeroPadding


class filters:
    none: Final = NoFilter
    savgol: Final = JaxSavGolFilter.create


class temperature:
    constant: Final = JaxConstantTemperature.create
