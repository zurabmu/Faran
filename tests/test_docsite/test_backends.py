from docs.extensions import BackendsError, BackendsReader

from pytest import raises
from tests.test_docsite.dsl import docsite


def test_that_the_classes_belong_to_the_backends_in_order() -> None:
    numpy_class, jax_class = docsite.content("NumPy class.\n\nJAX class.")

    classes = BackendsReader(backends=("NumPy", "JAX")).classes(
        [numpy_class, jax_class]
    )

    assert [(each.backend, each.documentation) for each in classes] == [
        ("NumPy", numpy_class),
        ("JAX", jax_class),
    ]


def test_that_reading_fails_when_a_backend_has_no_class() -> None:
    with raises(BackendsError, match="the number of classes in the block is 1"):
        BackendsReader(backends=("NumPy", "JAX")).classes(
            list(docsite.content("NumPy class."))
        )
