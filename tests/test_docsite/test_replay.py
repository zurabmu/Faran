from xml.etree.ElementTree import Element

from docs.extensions.replay import ReplayConfig, ReplayError, ReplayParser

from pytest import fixture, mark, raises


@fixture
def parse() -> ReplayParser:
    return ReplayParser(ReplayConfig(source_slot="code"))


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


def test_that_parsing_fails_when_the_source_is_empty(parse: ReplayParser) -> None:
    with raises(ReplayError, match="the replay is empty"):
        parse.verify_source(Element("div"), replay="Obstacles")
