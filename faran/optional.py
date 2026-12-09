from importlib import import_module
from typing import Any


class loaded_on_access:
    def __init__(self, *, module: str, name: str) -> None:
        self.module = module
        self.name = name

    def __get__(self, instance: object, owner: type) -> Any:
        return getattr(import_module(self.module), self.name)
