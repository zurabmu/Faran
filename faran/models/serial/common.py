from typing import Iterable, Sequence
from itertools import accumulate, pairwise


def joint_ranges_split_at(
    joints: Sequence[int], *, link_count: int
) -> list[tuple[int, int]]:
    return list(pairwise((0, *joints, link_count)))


def joint_ranges_of(link_counts: Iterable[int]) -> list[tuple[int, int]]:
    return list(pairwise(accumulate(link_counts, initial=0)))
