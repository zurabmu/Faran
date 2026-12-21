from docs.extensions.backends import BackendsError, BackendsReader

from pytest import raises
from tests.test_docsite.dsl import docsite


def test_that_the_classes_belong_to_the_backends_in_order() -> None:
    classes = BackendsReader(backends=("NumPy", "JAX")).classes(
        list(docsite.content("NumPy class.\n\nJAX class."))
    )

    assert [backend_class.backend for backend_class in classes] == ["NumPy", "JAX"]
    assert docsite.texts_of(
        [backend_class.documentation for backend_class in classes]
    ) == ["NumPy class.", "JAX class."]


def test_that_reading_fails_when_a_backend_has_no_class() -> None:
    with raises(BackendsError, match="contains 1 classes"):
        BackendsReader(backends=("NumPy", "JAX")).classes(
            list(docsite.content("NumPy class."))
        )
