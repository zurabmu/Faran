from docs.extensions.html import NewElement


class HeroGenerator:
    def hero(self) -> NewElement:
        mark = NewElement(
            "faran-mark", attributes={"class": "faran-hero__mark", "animate": True}
        )
        return NewElement(
            "section",
            attributes={"class": "faran-hero", "data-water-strength": "1"},
            children=[mark],
        )
