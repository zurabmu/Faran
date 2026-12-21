from docs.extensions.html import NewElement


class LiveGenerator:
    def live(self, *, caption: str, still: bool) -> NewElement:
        return NewElement("faran-live", attributes={"caption": caption, "still": still})
