import re
from dataclasses import dataclass


@dataclass(frozen=True)
class AlgorithmConfig:
    """Syntax and HTML names of algorithm blocks.

    Attributes:
        tag: Tag of the HTML element of an algorithm block.
        algorithm_prefix: Start of the ID of every algorithm.
        line_prefix: Start of the ID of every line.
        input_paragraph: Text of the paragraph before the list of inputs.
        output_paragraph: Text of the paragraph before the list of outputs.
        line_marks: Pattern of the marks at the end of a line, with the backend of the line
            in the group `backend` and the ID of the line in the group `id`.
        backends: Backends with which a line can be marked.
    """

    tag: str
    algorithm_prefix: str
    line_prefix: str
    input_paragraph: str
    output_paragraph: str
    line_marks: re.Pattern[str]
    backends: tuple[str, ...]
