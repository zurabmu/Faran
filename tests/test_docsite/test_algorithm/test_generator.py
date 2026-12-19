from xml.etree.ElementTree import Element

from docs.extensions.algorithm import Algorithm, Content, Line, generate

from tests.test_docsite.dsl import docsite


def test_that_an_algorithm_has_its_id_and_its_name() -> None:
    algorithm = Algorithm(id="algorithm-a", name="A step")

    assert (
        docsite.rendered(generate.algorithm(algorithm).build())
        == '<faran-algorithm id="algorithm-a" name="A step"></faran-algorithm>'
    )


def test_that_the_lists_of_an_algorithm_are_put_in_slots() -> None:
    content = Content(
        line_list=Element("ol"),
        input_list=Element("ul"),
        output_list=Element("ul"),
        lines=(),
        stages=(),
    )

    assert [docsite.rendered(part.build()) for part in generate.parts(content)] == [
        '<ol slot="lines"></ol>',
        '<ul slot="inputs"></ul>',
        '<ul slot="outputs"></ul>',
    ]


def test_that_a_line_has_its_number_and_its_id() -> None:
    line = Line(item=Element("li"), number=2, id="line-a")

    assert generate.line(line) == {"number": "2", "id": "line-a"}


def test_that_a_line_without_an_id_has_only_its_number() -> None:
    line = Line(item=Element("li"), number=2, id="")

    assert generate.line(line) == {"number": "2"}


def test_that_a_stage_is_marked_as_a_stage() -> None:
    assert generate.stage() == {"stage": True}


def test_that_a_numbered_algorithm_has_its_number() -> None:
    assert generate.numbered(3) == {"number": "3"}
