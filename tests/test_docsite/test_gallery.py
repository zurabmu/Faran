from docs.extensions import GalleryError, GalleryReader

from pytest import raises
from tests.test_docsite.dsl import docsite


def test_that_each_heading_starts_a_section() -> None:
    children = list(
        docsite.content("### Composable\n\nFirst.\n\n### Tested\n\nSecond.\n\nMore.")
    )

    sections = GalleryReader(heading_levels=(3,)).sections(children)

    assert sections == [children[0:2], children[2:5]]


def test_that_reading_fails_when_the_gallery_does_not_start_with_a_heading() -> None:
    with raises(GalleryError, match="to start with a heading"):
        GalleryReader(heading_levels=(3,)).sections(
            list(docsite.content("Text.\n\n### Composable"))
        )
