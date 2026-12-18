from xml.etree.ElementTree import Element


class legend:
    @staticmethod
    def starts_with_symbol(item: Element) -> bool:
        first = item[0] if len(item) > 0 else None
        return (
            (item.text or "").strip() == ""
            and first is not None
            and "arithmatex" in first.get("class", "")
        )
