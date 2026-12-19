from xml.etree.ElementTree import Element

from docs.extensions.backends import Part, generate

from tests.test_docsite.dsl import docsite


def test_that_the_backends_are_in_a_backends_element() -> None:
    assert (
        docsite.rendered(generate.backends().build())
        == "<faran-backends></faran-backends>"
    )


def test_that_a_part_is_in_the_slot_of_its_backend() -> None:
    part = Part(backend="JAX", contents=Element("div"))

    assert (
        docsite.rendered(generate.part(part).build())
        == '<div slot="JAX"><div></div></div>'
    )
