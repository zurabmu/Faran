from xml.etree.ElementTree import Element

from docs.extensions.variants import VariantsConfig, VariantsError, VariantsReader

from pytest import fixture, raises


@fixture
def config() -> VariantsConfig:
    return VariantsConfig(tag="test-variants")


@fixture
def read(config: VariantsConfig) -> VariantsReader:
    return VariantsReader(config)


def test_that_the_index_of_a_variant_is_the_number_of_variants_before_the_variant(
    config: VariantsConfig, read: VariantsReader
) -> None:
    variants = Element(config.tag)
    variants.extend([Element("div"), Element("div")])

    assert read.variant(variants, name="JAX", note="").index == 2


def test_that_reading_fails_when_a_variant_is_outside_a_variants_block(
    read: VariantsReader,
) -> None:
    with raises(VariantsError, match="inside <div>"):
        read.variant(Element("div"), name="NumPy", note="")


def test_that_reading_fails_when_a_variants_block_has_no_variant(
    config: VariantsConfig, read: VariantsReader
) -> None:
    with raises(VariantsError, match="contains none"):
        read.verify_has_variants(Element(config.tag), label="Backend")
