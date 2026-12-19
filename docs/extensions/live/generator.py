from docs.extensions.html import NewElement


class generate:
    """Functions that return descriptions of the HTML of live blocks."""

    @staticmethod
    def live(*, caption: str, still: bool) -> NewElement:
        return NewElement("faran-live", attributes={"caption": caption, "still": still})
