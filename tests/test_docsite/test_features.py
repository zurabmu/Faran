from pathlib import Path

from docs.extensions.features import (
    Area,
    Feature,
    FeaturesError,
    FeaturesParser,
    Status,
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

    assert FeaturesParser().areas(features_file) == [
        Area(
            name="Planning",
            features=[
                Feature(
                    name="MPPI",
                    status=Status.AVAILABLE,
                    description="Sampling-based planner.",
                )
            ],
        )
    ]


def test_that_parsing_fails_when_a_feature_has_an_unknown_status(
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
        FeaturesParser().areas(features_file)
