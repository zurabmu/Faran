from dataclasses import dataclass

import gc
import weakref


@dataclass(frozen=True)
class WeakReference[T]:
    _reference: weakref.ref[T]

    def is_released(self) -> bool:
        """Collects garbage and returns true when the referenced value was released."""
        gc.collect()
        return self._reference() is None


def weak_reference[T](value: T) -> WeakReference[T]:
    """Returns a reference to `value` that does not keep `value` in memory."""
    return WeakReference(weakref.ref(value))
