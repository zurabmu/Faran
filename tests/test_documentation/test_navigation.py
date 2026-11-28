from collections.abc import Callable

import anyio
import msgspec
import numpy as np

from docs.lab import Navigation

from pytest import fixture, mark


class SentRendering(msgspec.Struct):
    name: str
    positions: list[tuple[float, float]] = []


class SentFrame(msgspec.Struct):
    renderings: list[SentRendering]


class sent:
    @staticmethod
    def robot_position(line: str) -> np.ndarray:
        frame = msgspec.json.decode(line, type=SentFrame)
        robot = next(it for it in frame.renderings if it.name == "unicycle")
        return np.array(robot.positions[0])

    @staticmethod
    def rendering_names(line: str) -> list[str]:
        return [it.name for it in msgspec.json.decode(line, type=SentFrame).renderings]


async def lines_sent(
    navigation: Navigation, *, then: Callable[[], None], count: int
) -> list[str]:
    lines: list[str] = []
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(navigation.run, lines.append)
        with anyio.fail_after(60):
            await until(lambda: len(lines) >= 2)
            then()
            await until(lambda: len(lines) >= count)
        tasks.cancel_scope.cancel()
    return lines


async def until(condition: Callable[[], bool]) -> None:
    while not condition():
        await anyio.sleep(0.01)


@fixture
def navigation() -> Navigation:
    return Navigation.from_layout(
        msgspec.json.encode(
            {
                "places": [[8.0, 0.0], [0.0, 0.0]],
                "obstacles": [{"center": [4.0, 3.0], "radius": 1.0}],
                "start": {"x": 0.0, "y": 0.0, "heading": 0.0},
            }
        ).decode()
    )


@mark.asyncio
async def test_that_robot_moves_towards_the_place_it_is_aimed_at(
    navigation: Navigation,
) -> None:
    _, resting, *driving = await lines_sent(
        navigation, then=lambda: navigation.aim(0), count=12
    )

    start, end = sent.robot_position(resting), sent.robot_position(driving[-1])
    assert end[0] > start[0] + 0.1


@mark.asyncio
async def test_that_every_step_renders_the_same_names(
    navigation: Navigation,
) -> None:
    _, resting, *driving = await lines_sent(
        navigation, then=lambda: navigation.aim(0), count=6
    )

    assert all(
        sent.rendering_names(it) == sent.rendering_names(resting) for it in driving
    )


@mark.asyncio
async def test_that_robot_is_at_the_place_after_arriving_instantly(
    navigation: Navigation,
) -> None:
    *_, arrived = await lines_sent(
        navigation, then=lambda: navigation.arrive_instantly(0), count=3
    )

    assert np.linalg.norm(sent.robot_position(arrived) - [8.0, 0.0]) < 0.3
