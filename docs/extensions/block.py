import types
import typing
from collections.abc import Callable
from typing import ClassVar, Final, cast

import msgspec
from pymdownx.blocks.block import Block, type_boolean, type_string

type OptionValue = str | bool
type OptionParser = Callable[[OptionValue], OptionValue]

OPTION_PARSERS: Final[dict[type[str] | type[bool], OptionParser]] = {
    str: type_string,
    bool: type_boolean,
}


class NoOptions(msgspec.Struct, frozen=True):
    pass


class TypedBlock[O: msgspec.Struct = NoOptions](Block):
    ARGUMENT = True
    # pymdownx stores the argument without a type. The argument is text, because
    # pymdownx rejects a block without an argument when ARGUMENT is True.
    argument: str
    options_type: ClassVar[type[msgspec.Struct]] = NoOptions

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        # The options are declared by the type argument of the base class, as in
        # `class LiveBlock(TypedBlock[LiveOptions])`.
        for base in types.get_original_bases(cls):
            if typing.get_origin(base) is TypedBlock:
                (cls.options_type,) = typing.get_args(base)
        cls.OPTIONS = {
            field.name: (field.default, OPTION_PARSERS[field.type])
            for field in msgspec.structs.fields(cls.options_type)
        }

    @property
    def typed_options(self) -> O:
        # options_type is the type argument O of the base class.
        return cast(O, msgspec.convert(self.options, type=self.options_type))
