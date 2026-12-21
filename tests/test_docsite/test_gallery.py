from docs.extensions.gallery import GalleryError, GalleryParser

from pytest import raises
from tests.test_docsite.dsl import docsite


def test_that_each_heading_starts_a_section() -> None:
    sections = GalleryParser(heading_levels=(3,)).sections(
        list(
            docsite.content(
                "### Composable\n\nFirst.\n\n### Tested\n\nSecond.\n\nMore."
            )
        )
    )

    assert [docsite.texts_of(section) for section in sections] == [
        ["Composable", "First."],
        ["Tested", "Second.", "More."],
    ]


def test_that_parsing_fails_when_the_gallery_does_not_start_with_a_heading() -> None:
    with raises(GalleryError, match="to start with a heading"):
        GalleryParser(heading_levels=(3,)).sections(
            list(docsite.content("Text.\n\n### Composable"))
        )
