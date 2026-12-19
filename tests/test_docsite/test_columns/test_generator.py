from xml.etree.ElementTree import Element

from docs.extensions.columns import Columns, generate

from tests.test_docsite.dsl import docsite


def test_that_the_columns_are_in_one_container() -> None:
    assert (
        docsite.rendered(generate.columns().build())
        == '<div class="faran-columns"></div>'
    )


def test_that_each_column_contains_its_contents() -> None:
    columns = Columns(left=(Element("p"),), right=(Element("pre"),))

    assert [docsite.rendered(part.build()) for part in generate.parts(columns)] == [
        '<div class="faran-columns__left"><p></p></div>',
        '<div class="faran-columns__right"><pre></pre></div>',
    ]
