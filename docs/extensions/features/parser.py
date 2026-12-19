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
    """Raised when the features file does not match the expected structure."""


class parse:
    """Functions that read the features file."""

    @staticmethod
    def areas(path: Path) -> list[Area]:
        """Raises `FeaturesError` when the file at `path` does not match the structure
        of the features file."""
        try:
            return msgspec.yaml.decode(path.read_bytes(), type=FeaturesFile).areas
        except msgspec.ValidationError as error:
            raise FeaturesError(
                f"Expected the features file '{path}' to match the features structure, "
                f"but found: {error}."
            ) from error
