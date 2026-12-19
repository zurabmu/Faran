from xml.etree.ElementTree import Element

from docs.extensions.algorithm import Line, generate


def test_that_a_line_has_its_number_and_its_id() -> None:
    line = Line(item=Element("li"), number=2, id="line-a")

    assert generate.line(line) == {"number": "2", "id": "line-a"}


def test_that_a_line_without_an_id_has_only_its_number() -> None:
    line = Line(item=Element("li"), number=2, id="")

    assert generate.line(line) == {"number": "2"}
