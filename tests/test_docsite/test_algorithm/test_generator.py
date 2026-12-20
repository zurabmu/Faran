import re
from xml.etree.ElementTree import Element

from docs.extensions.algorithm import AlgorithmConfig, AlgorithmGenerator, Line

from pytest import fixture


@fixture
def config() -> AlgorithmConfig:
    return AlgorithmConfig(
        tag="test-algorithm",
        algorithm_prefix="algorithm-",
        line_prefix="line-",
        input_paragraph="Input",
        output_paragraph="Output",
        line_id=re.compile(r"\s*\{#(?P<id>[^\s{}]*)\}\s*$"),
    )


@fixture
def generate(config: AlgorithmConfig) -> AlgorithmGenerator:
    return AlgorithmGenerator(config)


def test_that_a_line_has_its_number_and_its_id(generate: AlgorithmGenerator) -> None:
    line = Line(item=Element("li"), number=2, id="line-a")

    assert generate.line(line) == {"number": "2", "id": "line-a"}


def test_that_a_line_without_an_id_has_only_its_number(
    generate: AlgorithmGenerator,
) -> None:
    line = Line(item=Element("li"), number=2, id="")

    assert generate.line(line) == {"number": "2"}
