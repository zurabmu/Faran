from typing import Iterable, Sequence
from itertools import accumulate, pairwise


def assert_are_split_joints(ordered_joints: Sequence[int], *, link_count: int) -> None:
    distinct = all(earlier < later for earlier, later in pairwise(ordered_joints))
    inside_chain = all(0 < joint < link_count for joint in ordered_joints)

    assert distinct and inside_chain, (
        f"Each joint can be split once, and joint 0 cannot be split. Expected distinct "
        f"joints from 1 to {link_count - 1}, found {list(ordered_joints)}."
    )


def joint_ranges_split_at(
    joints: Sequence[int], *, link_count: int
) -> list[tuple[int, int]]:
    return list(pairwise((0, *joints, link_count)))


def joint_ranges_of(link_counts: Iterable[int]) -> list[tuple[int, int]]:
    return list(pairwise(accumulate(link_counts, initial=0)))
