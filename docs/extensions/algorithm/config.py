import re
from dataclasses import dataclass


@dataclass(frozen=True)
class AlgorithmConfig:
    """The names in the Markdown and the HTML of algorithm blocks. `tag` is the tag of
    the element of an algorithm block. The lists of inputs and outputs follow the
    paragraphs with the texts `input_paragraph` and `output_paragraph`. `line_id`
    matches the ID at the end of a line, in the group `id`."""

    tag: str
    algorithm_prefix: str
    line_prefix: str
    input_paragraph: str
    output_paragraph: str
    line_id: re.Pattern[str]
