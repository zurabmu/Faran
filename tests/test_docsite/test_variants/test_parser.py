from xml.etree.ElementTree import Element

from docs.extensions.variants import VariantsError, generate, parse

from pytest import raises


def test_that_a_variant_inside_a_variants_block_is_valid() -> None:
    variants = generate.variants(label="Backend").build()

    parse.verify_inside_variants(variants, variant="NumPy")


def test_that_parsing_fails_when_a_variant_is_outside_a_variants_block() -> None:
    with raises(VariantsError, match="inside <div>"):
        parse.verify_inside_variants(Element("div"), variant="NumPy")


def test_that_parsing_fails_when_a_variants_block_has_no_variant() -> None:
    variants = generate.variants(label="Backend").build()

    with raises(VariantsError, match="contains none"):
        parse.verify_has_variants(variants, label="Backend")


def test_that_the_variants_of_a_variants_block_are_counted() -> None:
    variants = generate.variants(label="Backend").build()
    variants.extend(
        generate.variant(index=index, name=name, note="").build()
        for index, name in enumerate(["NumPy", "JAX"])
    )

    assert parse.variant_count(variants) == 2
