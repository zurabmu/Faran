from enum import StrEnum
from pathlib import Path

import msgspec


class Status(StrEnum):
    AVAILABLE = "available"
    PLANNED = "planned"


class FeatureLink(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    text: str
    href: str


class Feature(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    name: str
    status: Status
    description: str
    links: list[FeatureLink] = []


class Area(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    name: str
    features: list[Feature]


class FeaturesFile(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    areas: list[Area]


class FeaturesError(Exception):
    pass


class FeaturesParser:
    def areas(self, path: Path) -> list[Area]:
        try:
            return msgspec.yaml.decode(path.read_bytes(), type=FeaturesFile).areas
        except msgspec.ValidationError as error:
            raise FeaturesError(
                f"Expected the features file '{path}' to match the features structure, "
                f"but found: {error}."
            ) from error
