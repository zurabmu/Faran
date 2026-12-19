from docs.extensions.hero import generate

from tests.test_docsite.dsl import docsite


def test_that_the_hero_contains_the_animated_mark() -> None:
    assert docsite.rendered(generate.hero().build()) == (
        '<section class="faran-hero" data-water-strength="1">'
        '<faran-mark animate="" class="faran-hero__mark"></faran-mark></section>'
    )
