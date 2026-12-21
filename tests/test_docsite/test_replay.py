from xml.etree.ElementTree import Element

from docs.extensions.replay import ReplayConfig, ReplayError, ReplayReader

from pytest import fixture, mark, raises


@fixture
def read() -> ReplayReader:
    return ReplayReader(ReplayConfig(source_slot="code"))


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
def test_that_reading_fails_when_an_option_is_missing(
    read: ReplayReader, recording: str, notebook: str, problem: str
) -> None:
    with raises(ReplayError, match=problem):
        read.replay("Obstacles", recording=recording, notebook=notebook)


def test_that_reading_fails_when_the_source_is_empty(read: ReplayReader) -> None:
    with raises(ReplayError, match="the replay is empty"):
        read.verify_source(Element("div"), replay="Obstacles")
