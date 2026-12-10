import lazy_loader as lazy

# NOTE: `access` is also the name of a submodule. Importing a submodule for the first time replaces
# the package attribute of the same name, so the submodule is imported before the name is bound.
from . import access as _access  # noqa: F401
from .access import access as access

__getattr__, __dir__, __all__ = lazy.attach_stub(__name__, __file__)
