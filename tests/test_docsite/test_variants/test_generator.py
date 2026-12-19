from docs.extensions.variants import generate

from tests.test_docsite.dsl import docsite


def test_that_variants_have_their_label() -> None:
    assert docsite.rendered(generate.variants(label="Backend").build()) == (
        '<faran-variants label="Backend"></faran-variants>'
    )


def test_that_a_variant_is_in_the_slot_of_its_index_with_its_name_and_note() -> None:
    variant = generate.variant(index=1, name="JAX", note="Fast")

    assert docsite.rendered(variant.build()) == (
        '<div data-name="JAX" data-note="Fast" slot="variant-1"></div>'
    )
