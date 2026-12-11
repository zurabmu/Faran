from faran.types.pytrees import pytree
from faran.types.ilqr.common import IlqrControl, IlqrDebugData


def register_shared_types_as_pytrees() -> None:
    pytree(IlqrControl)
    pytree(IlqrDebugData)
