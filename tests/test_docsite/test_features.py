from pathlib import Path

from docs.extensions import (
    FeatureArea,
    Feature,
    FeaturesError,
    FeaturesReader,
    FeatureStatus,
)

from pytest import raises


def test_that_the_areas_are_read_from_the_features_file(tmp_path: Path) -> None:
    _ = (features_file := tmp_path / "features.yaml").write_text(
        "areas:\n"
        "  - name: Planning\n"
        "    features:\n"
        "      - name: MPPI\n"
        "        status: available\n"
        "        description: Sampling-based planner.\n"
    )

    assert FeaturesReader().areas(features_file) == [
        FeatureArea(
            name="Planning",
            features=[
                Feature(
                    name="MPPI",
                    status=FeatureStatus.AVAILABLE,
                    description="Sampling-based planner.",
                )
            ],
        )
    ]


def test_that_available_features_come_before_planned_features(tmp_path: Path) -> None:
    _ = (features_file := tmp_path / "features.yaml").write_text(
        "areas:\n"
        "  - name: Planning\n"
        "    features:\n"
        "      - name: iLQR\n"
        "        status: planned\n"
        "        description: Gradient-based planner.\n"
        "      - name: MPPI\n"
        "        status: available\n"
        "        description: Sampling-based planner.\n"
    )

    (area,) = FeaturesReader().areas(features_file)
    assert [feature.name for feature in area.features] == ["MPPI", "iLQR"]


def test_that_reading_fails_when_a_feature_has_an_unknown_status(
    tmp_path: Path,
) -> None:
    _ = (features_file := tmp_path / "features.yaml").write_text(
        "areas:\n"
        "  - name: Planning\n"
        "    features:\n"
        "      - name: MPPI\n"
        "        status: someday\n"
        "        description: Sampling-based planner.\n"
    )

    with raises(FeaturesError, match="to match the features structure"):
        FeaturesReader().areas(features_file)
