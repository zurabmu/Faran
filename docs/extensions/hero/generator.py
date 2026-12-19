from docs.extensions.html import NewElement


class generate:
    """Functions that return descriptions of the HTML of the hero block."""

    @staticmethod
    def hero() -> NewElement:
        mark = NewElement(
            "faran-mark", attributes={"class": "faran-hero__mark", "animate": True}
        )
        return NewElement(
            "section",
            attributes={"class": "faran-hero", "data-water-strength": "1"},
            children=[mark],
        )
