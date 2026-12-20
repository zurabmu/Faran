from xml.etree.ElementTree import Element

from docs.extensions.replay import (
    Replay,
    ReplayConfig,
    ReplayError,
    ReplayGenerator,
    ReplayParser,
)

from pytest import fixture, mark, raises
from tests.test_docsite.dsl import docsite


@fixture
def config() -> ReplayConfig:
    return ReplayConfig(source_slot="code")


@fixture
def parse(config: ReplayConfig) -> ReplayParser:
    return ReplayParser(config)


@fixture
def generate(config: ReplayConfig) -> ReplayGenerator:
    return ReplayGenerator(config)


def test_that_the_caption_and_the_options_of_a_replay_are_read(
    parse: ReplayParser,
) -> None:
    replay = parse.replay("Obstacles", recording="doc-obstacles", notebook="03_avoid")

    assert replay == Replay(
        caption="Obstacles", recording="doc-obstacles", notebook="03_avoid"
    )


@mark.parametrize(
    ["recording", "notebook", "problem"],
    [
        (
            recording := "",
            notebook := "03_avoid",
            problem := "the option 'recording'",
        ),
        (
            recording := "doc-obstacles",
            notebook := "",
            problem := "the option 'notebook'",
        ),
    ],
)
def test_that_parsing_fails_when_an_option_is_missing(
    parse: ReplayParser, recording: str, notebook: str, problem: str
) -> None:
    with raises(ReplayError, match=problem):
        parse.replay("Obstacles", recording=recording, notebook=notebook)


def test_that_a_source_with_a_code_block_is_valid(parse: ReplayParser) -> None:
    parse.verify_source(docsite.content("```python\nplan()\n```"), replay="Obstacles")


def test_that_parsing_fails_when_the_source_is_empty(parse: ReplayParser) -> None:
    with raises(ReplayError, match="the replay is empty"):
        parse.verify_source(Element("div"), replay="Obstacles")


def test_that_the_source_of_a_replay_is_the_element_in_the_source_slot(
    generate: ReplayGenerator, parse: ReplayParser
) -> None:
    replay = generate.replay(
        Replay(caption="Obstacles", recording="doc-obstacles", notebook="03_avoid")
    ).build()

    assert docsite.rendered(parse.source_of(replay)) == '<div slot="code"></div>'
