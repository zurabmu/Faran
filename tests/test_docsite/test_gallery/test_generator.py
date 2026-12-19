from xml.etree.ElementTree import Element

from docs.extensions.gallery import generate

from tests.test_docsite.dsl import docsite


def test_that_the_water_ignores_presses_on_the_gallery() -> None:
    assert docsite.rendered(generate.gallery().build()) == (
        '<faran-gallery data-water-ignores-presses=""></faran-gallery>'
    )


def test_that_each_section_is_in_the_slot_of_its_panel() -> None:
    sections = [[Element("h3")], [Element("h3"), Element("p")]]

    assert [
        docsite.rendered(section.build()) for section in generate.sections(sections)
    ] == [
        '<section slot="panel-0"><h3></h3></section>',
        '<section slot="panel-1"><h3></h3><p></p></section>',
    ]
