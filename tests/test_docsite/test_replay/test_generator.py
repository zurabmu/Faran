from docs.extensions.replay import Replay, generate

from tests.test_docsite.dsl import docsite


def test_that_a_replay_has_its_options_and_a_slot_for_the_source() -> None:
    replay = Replay(caption="Obstacles", recording="doc-obstacles", notebook="03_avoid")

    assert docsite.rendered(generate.replay(replay).build()) == (
        '<faran-replay caption="Obstacles" notebook="03_avoid" '
        'recording="doc-obstacles"><div slot="source"></div></faran-replay>'
    )
