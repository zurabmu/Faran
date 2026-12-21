from enum import StrEnum
from pathlib import Path

import msgspec


class FeatureStatus(StrEnum):
    AVAILABLE = "available"
    PLANNED = "planned"


class FeatureLink(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    text: str
    href: str


class Feature(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    name: str
    status: FeatureStatus
    description: str
    links: list[FeatureLink] = []


class FeatureArea(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    name: str
    features: list[Feature]


class FeaturesFile(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    areas: list[FeatureArea]


class FeaturesError(Exception):
    pass


class FeaturesReader:
    def areas(self, path: Path) -> list[FeatureArea]:
        return [in_status_order(area) for area in areas_in(path)]


def areas_in(path: Path) -> list[FeatureArea]:
    try:
        return msgspec.yaml.decode(path.read_bytes(), type=FeaturesFile).areas
    except msgspec.ValidationError as error:
        raise FeaturesError(
            f"Expected the features file '{path}' to match the features structure, "
            f"but found: {error}."
        ) from error


def in_status_order(area: FeatureArea) -> FeatureArea:
    features = sorted(
        area.features, key=lambda feature: list(FeatureStatus).index(feature.status)
    )
    return msgspec.structs.replace(area, features=features)
