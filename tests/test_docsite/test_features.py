from pathlib import Path

from docs.extensions import FeaturesReader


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
