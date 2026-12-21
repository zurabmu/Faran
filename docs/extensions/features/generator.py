from docs.extensions.features.reader import (
    FeatureArea,
    Feature,
    FeatureLink,
    FeatureStatus,
)
from docs.extensions.html import NewElement


class FeaturesGenerator:
    def features(self, areas: list[FeatureArea]) -> NewElement:
        return NewElement(
            "div",
            attributes={"class": "faran-features"},
            children=[area_of(area) for area in areas],
        )


def area_of(area: FeatureArea) -> NewElement:
    lane = NewElement(
        "ol",
        attributes={"class": "faran-features__lane"},
        children=[feature_of(feature) for feature in area.features],
    )
    return NewElement(
        "section",
        attributes={"class": "faran-features__area"},
        children=[NewElement("h2", text=area.name), lane],
    )


def feature_of(feature: Feature) -> NewElement:
    return NewElement(
        "li",
        attributes={"class": f"faran-feature faran-feature--{feature.status}"},
        children=[name_of(feature), description_of(feature), *links_of(feature.links)],
    )


def name_of(feature: Feature) -> NewElement:
    is_planned = feature.status is FeatureStatus.PLANNED
    status = NewElement(
        "span", attributes={"class": "faran-feature__status"}, text="Planned"
    )
    return NewElement(
        "p",
        attributes={"class": "faran-feature__name"},
        text=feature.name,
        children=[status] if is_planned else [],
    )


def description_of(feature: Feature) -> NewElement:
    return NewElement(
        "p",
        attributes={"class": "faran-feature__description"},
        text=feature.description,
    )


def links_of(links: list[FeatureLink]) -> list[NewElement]:
    if not links:
        return []
    anchors = [
        NewElement("a", attributes={"href": link.href}, text=link.text)
        for link in links
    ]
    return [
        NewElement("p", attributes={"class": "faran-feature__links"}, children=anchors)
    ]
