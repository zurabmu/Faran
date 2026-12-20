from docs.extensions.features import (
    Area,
    Feature,
    FeatureLink,
    FeaturesGenerator,
    Status,
)

from tests.test_docsite.dsl import docsite


def test_that_available_features_come_before_planned_features() -> None:
    area = Area(
        name="Planning",
        features=[
            Feature(name="iLQR", status=Status.PLANNED, description="Gradient-based."),
            Feature(name="MPPI", status=Status.AVAILABLE, description="Sampling."),
        ],
    )

    features = FeaturesGenerator().features([area]).build()

    assert [item.get("class") for item in features.iter("li")] == [
        "faran-feature faran-feature--available",
        "faran-feature faran-feature--planned",
    ]


def test_that_a_planned_feature_is_marked_as_planned() -> None:
    feature = Feature(name="iLQR", status=Status.PLANNED, description="Gradient.")

    assert (
        '<p class="faran-feature__name">iLQR'
        '<span class="faran-feature__status">Planned</span></p>'
    ) in docsite.rendered(
        FeaturesGenerator()
        .features([Area(name="Planning", features=[feature])])
        .build()
    )


def test_that_the_links_of_a_feature_follow_the_description() -> None:
    feature = Feature(
        name="MPPI",
        status=Status.AVAILABLE,
        description="Sampling.",
        links=[FeatureLink(text="Guide", href="guide.md")],
    )

    assert (
        '<p class="faran-feature__description">Sampling.</p>'
        '<p class="faran-feature__links"><a href="guide.md">Guide</a></p>'
    ) in docsite.rendered(
        FeaturesGenerator()
        .features([Area(name="Planning", features=[feature])])
        .build()
    )
