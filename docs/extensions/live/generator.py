from docs.extensions.html import NewElement


class LiveGenerator:
    """Returns descriptions of the HTML of live blocks."""

    def live(self, *, caption: str, still: bool) -> NewElement:
        return NewElement("faran-live", attributes={"caption": caption, "still": still})
