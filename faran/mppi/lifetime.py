from typing import Protocol

import weakref

import jax


class ValueOfOwner[OwnerT, ValueT](Protocol):
    def __call__(self, owner: OwnerT, /) -> ValueT:
        """Returns the value that belongs to `owner`."""
        ...


class FunctionWithStaticArgument[StaticT, **P, R](Protocol):
    def __call__(
        self, static_argument: StaticT, /, *args: P.args, **kwargs: P.kwargs
    ) -> R:
        """Returns the result of the function for `static_argument` and the other
        arguments.
        """
        ...


def cached_per_object[OwnerT, ValueT](
    create: ValueOfOwner[OwnerT, ValueT],
) -> ValueOfOwner[OwnerT, ValueT]:
    values_by_owner: dict[int, ValueT] = {}

    def cached(owner: OwnerT) -> ValueT:
        key = id(owner)

        if key not in values_by_owner:
            values_by_owner[key] = create(owner)
            weakref.finalize(owner, values_by_owner.pop, key)

        return values_by_owner[key]

    return cached


def jit_with_local_static_argument[StaticT, **P, R](
    function: FunctionWithStaticArgument[StaticT, P, R],
) -> FunctionWithStaticArgument[StaticT, P, R]:
    static_arguments: list[StaticT] = []

    # JAX keeps static arguments in global caches, so `run` takes the number of a
    # static argument instead. The static argument is then released together with the
    # returned function.
    @jax.jit(static_argnums=0)
    def run(number: int, *args: P.args, **kwargs: P.kwargs) -> R:
        return function(static_arguments[number], *args, **kwargs)

    def call(static_argument: StaticT, *args: P.args, **kwargs: P.kwargs) -> R:
        if static_argument not in static_arguments:
            static_arguments.append(static_argument)

        return run(static_arguments.index(static_argument), *args, **kwargs)

    return call
