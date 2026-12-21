from docs.extensions.backends import BackendsError, BackendsReader

from pytest import raises
from tests.test_docsite.dsl import docsite


def test_that_the_parts_belong_to_numpy_and_jax_in_order() -> None:
    parts = BackendsReader(backends=("NumPy", "JAX")).parts(
        list(docsite.content("NumPy class.\n\nJAX class."))
    )

    assert [part.backend for part in parts] == ["NumPy", "JAX"]
    assert docsite.texts_of([part.contents for part in parts]) == [
        "NumPy class.",
        "JAX class.",
    ]


def test_that_reading_fails_when_a_backend_has_no_part() -> None:
    with raises(BackendsError, match="contains 1 parts"):
        BackendsReader(backends=("NumPy", "JAX")).parts(
            list(docsite.content("NumPy class."))
        )
