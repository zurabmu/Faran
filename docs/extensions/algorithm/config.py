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
        line_id: Pattern of the ID at the end of a line, with the ID in the group `id`.
    """

    tag: str
    algorithm_prefix: str
    line_prefix: str
    input_paragraph: str
    output_paragraph: str
    line_id: re.Pattern[str]
