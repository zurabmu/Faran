from typing import Final

from faran.mppi import (
    NumPyMppi,
    NumPyZeroPadding,
    NoUpdate,
    UseOptimalControlUpdate,
    NoFilter,
    NumPySavGolFilter,
    NumPyConstantTemperature,
)
from faran.states import NumPyAugmentedMppi
from faran.ilqr import (
    NumPyIlqr,
    NumPyCentralDifferences,
    NumPyAdaptiveRegularization,
    NumPyParallelLineSearch,
)
from faran.mpcc import NumPyMpccMppi


class mppi:
    base: Final = NumPyMppi.create
    augmented: Final = NumPyAugmentedMppi.create
    mpcc: Final = NumPyMpccMppi.create


class ilqr:
    base: Final = NumPyIlqr.create

    class derivatives:
        central_differences: Final = NumPyCentralDifferences.create

    class regularization:
        adaptive: Final = NumPyAdaptiveRegularization.create

    class line_search:
        parallel: Final = NumPyParallelLineSearch.create


class update:
    none: Final = NoUpdate
    use_optimal_control: Final = UseOptimalControlUpdate


class padding:
    zero: Final = NumPyZeroPadding


class filters:
    none: Final = NoFilter
    savgol: Final = NumPySavGolFilter.create


class temperature:
    constant: Final = NumPyConstantTemperature.create
