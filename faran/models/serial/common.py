from typing import Iterable, Sequence
from itertools import accumulate, pairwise


def assert_are_split_joints(joints: Sequence[int], *, link_count: int) -> None:
    increasing = all(earlier < later for earlier, later in pairwise(joints))
    inside_chain = all(0 < joint < link_count for joint in joints)

    assert increasing and inside_chain, (
        f"The split joints must increase, and joint 0 cannot be a split joint. "
        f"Expected joints from 1 to {link_count - 1}, found {list(joints)}."
    )


def joint_ranges_split_at(
    joints: Sequence[int], *, link_count: int
) -> list[tuple[int, int]]:
    return list(pairwise((0, *joints, link_count)))


def joint_ranges_of(link_counts: Iterable[int]) -> list[tuple[int, int]]:
    return list(pairwise(accumulate(link_counts, initial=0)))
