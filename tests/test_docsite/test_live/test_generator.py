from docs.extensions.live import LiveGenerator

from pytest import mark
from tests.test_docsite.dsl import docsite


@mark.parametrize(
    ["still", "expected"],
    [
        (
            still := True,
            expected := '<faran-live caption="Rollouts" still=""></faran-live>',
        ),
        (
            still := False,
            expected := '<faran-live caption="Rollouts"></faran-live>',
        ),
    ],
)
def test_that_a_live_snippet_is_still_only_when_still_is_true(
    still: bool, expected: str
) -> None:
    assert (
        docsite.rendered(LiveGenerator().live(caption="Rollouts", still=still).build())
        == expected
    )
