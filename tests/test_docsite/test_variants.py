from xml.etree.ElementTree import Element

from docs.extensions.variants import VariantsConfig, VariantsError, VariantsParser

from pytest import fixture, raises


@fixture
def config() -> VariantsConfig:
    return VariantsConfig(tag="test-variants")


@fixture
def parse(config: VariantsConfig) -> VariantsParser:
    return VariantsParser(config)


def test_that_parsing_fails_when_a_variant_is_outside_a_variants_block(
    parse: VariantsParser,
) -> None:
    with raises(VariantsError, match="inside <div>"):
        parse.verify_inside_variants(Element("div"), variant="NumPy")


def test_that_parsing_fails_when_a_variants_block_has_no_variant(
    config: VariantsConfig, parse: VariantsParser
) -> None:
    with raises(VariantsError, match="contains none"):
        parse.verify_has_variants(Element(config.tag), label="Backend")
