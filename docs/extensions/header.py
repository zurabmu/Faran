from collections.abc import Callable
from typing import Final, cast

import msgspec
from pymdownx.blocks.block import Block, type_boolean, type_string

type OptionValue = str | bool
type OptionParser = Callable[[OptionValue], OptionValue]

PARSERS: Final[dict[type[str] | type[bool], OptionParser]] = {
    str: type_string,
    bool: type_boolean,
}


class header:
    @staticmethod
    def declared_options(
        options: type[msgspec.Struct],
    ) -> dict[str, tuple[OptionValue, OptionParser]]:
        return {
            field.name: (field.default, PARSERS[field.type])
            for field in msgspec.structs.fields(options)
        }

    @staticmethod
    def argument_of(block: Block) -> str:
        # pymdownx stores the argument of a block without a type.
        return cast(str, block.argument)

    @staticmethod
    def options_of[T: msgspec.Struct](block: Block, options: type[T]) -> T:
        return msgspec.convert(block.options, type=options)
