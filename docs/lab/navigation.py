import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from tempfile import mkdtemp
from time import perf_counter
from typing import Final, Protocol

import anyio
import msgspec

import numpy as np

from faran import DynamicalModel, RolloutCollector
from faran.numpy import collectors, costs, extract, model, mppi, sampler, types
from faran_visualizer import (
    FrameStream,
    Info,
    Rendering,
    SimulationVisualizer,
    VisualizationDescription,
    frames,
    render,
    retention,
)

from .config import NAVIGATION_CONFIG
from .arrays import Position, Positions, Radii
from .forwarding import ForwardingRenderer
from .theme import dusk
from .threads import threadless
from .trail import Trail

type Frame = VisualizationDescription.Frame
type State = types.unicycle.State
type Inputs = types.unicycle.ControlInputSequence
type Unicycle = DynamicalModel[
    State,
    types.unicycle.StateSequence,
    types.unicycle.StateBatch,
    Inputs,
    types.unicycle.ControlInputBatch,
]

CIRCLE_POINT_COUNT: Final = 49


class LayoutStart(msgspec.Struct, frozen=True):
    x: float
    y: float
    heading: float


class LayoutObstacle(msgspec.Struct, frozen=True):
    center: tuple[float, float]
    radius: float


class Layout(msgspec.Struct, frozen=True):
    places: list[tuple[float, float]]
    obstacles: list[LayoutObstacle]
    start: LayoutStart


@dataclass(frozen=True)
class Circles:
    centers: Positions
    radii: Radii


@dataclass(frozen=True)
class ObstacleCost:
    """Squared intrusion of each state into a margin around circular obstacles."""

    obstacles: Circles

    def __call__(
        self,
        *,
        inputs: types.unicycle.ControlInputBatch,
        states: types.unicycle.StateBatch,
    ) -> types.simple.Costs:
        positions = states.positions.array
        offsets = positions[:, :, None, :] - self.obstacles.centers.T[None, :, :, None]
        distances = np.sqrt(np.sum(offsets**2, axis=1))
        intrusion = np.maximum(
            0.0,
            self.obstacles.radii[None, :, None]
            + NAVIGATION_CONFIG.obstacle_margin
            - distances,
        )
        return types.simple.costs(
            NAVIGATION_CONFIG.obstacle_weight * np.sum(intrusion**2, axis=1)
        )


@dataclass(frozen=True)
class Planning:
    """The rollouts that a planner step sampled and the plan it chose, as paths."""

    rollouts: Sequence[Positions] = ()
    plan: Sequence[Positions] = ()


class Motion(Protocol):
    @property
    def moving(self) -> bool:
        """Whether `step` changes the state."""
        ...

    def step(self, state: State) -> tuple[State, Planning]:
        """Returns the next state and the planning that led to it."""
        ...


class Resting:
    """The unicycle stays where it is."""

    @property
    def moving(self) -> bool:
        return False

    def step(self, state: State) -> tuple[State, Planning]:
        return state, Planning()


@dataclass
class Moving:
    """The unicycle moves towards a goal, replanning with MPPI at every step."""

    goal: Position
    dynamics: Unicycle
    planner: RolloutCollector[
        State,
        State,
        types.unicycle.StateBatch,
        types.unicycle.ControlInputBatch,
        Inputs,
    ]
    nominal: Inputs
    steps: int = 0
    arrived: bool = False

    @staticmethod
    def towards(goal: Position, *, obstacles: Circles) -> "Moving":
        dynamics = unicycle()
        samples = collectors.samples.decorating(
            sampler.gaussian(
                standard_deviation=list(NAVIGATION_CONFIG.noise),
                rollout_count=NAVIGATION_CONFIG.rollout_count,
                to_batch=types.unicycle.control_input_batch.create,
                seed=0,
            )
        )
        return Moving(
            goal=goal,
            dynamics=dynamics,
            planner=collectors.rollouts.decorating(
                mppi.base(
                    model=dynamics,
                    cost_function=costs.combined(
                        costs.goal(
                            goal=(float(goal[0]), float(goal[1])),
                            position_extractor=extract.planar.positions(),
                            weight=NAVIGATION_CONFIG.goal_weight,
                            terminal_weight=NAVIGATION_CONFIG.terminal_weight,
                        ),
                        ObstacleCost(obstacles=obstacles),
                        costs.comfort.control_effort(
                            weights=np.array([NAVIGATION_CONFIG.speed_weight, 0.0])
                        ),
                    ),
                    sampler=samples,
                ),
                model=dynamics,
                samples=samples,
            ),
            nominal=types.unicycle.control_input_sequence.zeroes(
                horizon=NAVIGATION_CONFIG.horizon
            ),
        )

    @property
    def moving(self) -> bool:
        return not self.arrived and self.steps < NAVIGATION_CONFIG.step_limit

    def step(self, state: State) -> tuple[State, Planning]:
        control = self.planner.step(
            temperature=NAVIGATION_CONFIG.temperature,
            nominal_input=self.nominal,
            initial_state=state,
        )
        next_state = self.dynamics.step(control.optimal, state)
        self.record_step(nominal=control.nominal, reached=next_state)
        return next_state, Planning(
            rollouts=self.rollout_paths(state),
            plan=[path_from(state, self.dynamics.forward(control.optimal, state))],
        )

    def record_step(self, *, nominal: Inputs, reached: State) -> None:
        self.nominal = nominal
        self.steps += 1
        self.arrived = distance(reached, self.goal) < NAVIGATION_CONFIG.arrival_distance

    def rollout_paths(self, state: State) -> list[Positions]:
        rollouts = self.planner.collected(take=self.planner.count)[-1]
        return [
            path_from(state, rollouts.rollout(index))
            for index in range(NAVIGATION_CONFIG.rollouts_drawn)
        ]


@dataclass
class Navigation:
    """Drives a unicycle across the docs map with Faran's MPPI planner and visualizes
    each planner step as it runs."""

    places: Positions
    obstacles: Circles
    state: State
    motion: Motion = field(default_factory=Resting)
    trail: Trail = field(default_factory=Trail)
    planning: Planning = field(default_factory=Planning)
    planning_time: Info = field(
        default_factory=lambda: Info(label="Planning time", unit="ms")
    )
    stream: FrameStream[Frame] = field(default_factory=lambda: frame_stream())
    aimed: asyncio.Event = field(default_factory=asyncio.Event)
    step_index: int = 0

    @staticmethod
    def from_layout(layout_json: str) -> "Navigation":
        """Creates the navigation for the docs map layout, given as JSON with the
        `places`, `obstacles` and `start` of the map in field units."""
        layout = msgspec.json.decode(layout_json, type=Layout)
        start = layout.start
        return Navigation(
            places=np.array(layout.places, dtype=float),
            obstacles=Circles(
                centers=np.array([it.center for it in layout.obstacles], dtype=float),
                radii=np.array([it.radius for it in layout.obstacles], dtype=float),
            ),
            state=types.unicycle.state.create(
                x=start.x, y=start.y, heading=start.heading
            ),
        )

    async def run(self, send: Callable[[str], None]) -> None:
        """Visualizes the unicycle until cancelled, sending the JSON lines of the canvas
        renderer to `send`: first the obstacles, then one line per planner step."""
        visualizer = SimulationVisualizer.create(
            output_directory=mkdtemp(prefix="docs-map-"),
            theme=dusk,
            renderer=ForwardingRenderer(send=send),
            view=True,
        )
        with threadless():
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(
                    partial(visualizer, self.description(), key="docs-map")
                )
                await self.write_steps()

    def aim(self, place: int) -> None:
        """Starts moving towards the place with the given index, one step at a time."""
        self.motion = Moving.towards(self.places[place], obstacles=self.obstacles)
        self.aimed.set()

    def arrive_instantly(self, place: int) -> None:
        """Moves the unicycle to the place with the given index at once, planning every
        step on the way without showing it, and clears the trail."""
        self.aim(place)
        while self.motion.moving:
            _ = self.move()
        self.trail = Trail()
        self.stream.write(self.frame(planning_time=0.0))

    def description(self) -> VisualizationDescription:
        return VisualizationDescription(
            time_step_size=NAVIGATION_CONFIG.time_step_size,
            frames=self.stream,
            background=[obstacle_lines(self.obstacles)],
            info=[self.planning_time],
            retention=retention.last(steps=1),
        )

    async def write_steps(self) -> None:
        self.stream.write(self.frame(planning_time=0.0))
        while True:
            await self.wait_until_changing()
            started = perf_counter()
            self.stream.write(self.advance())
            await anyio.sleep(remaining_step_time(since=started))

    async def wait_until_changing(self) -> None:
        while not (self.motion.moving or self.trail.fading):
            self.aimed.clear()
            await self.aimed.wait()

    def advance(self) -> Frame:
        planning_time = self.move() if self.motion.moving else self.rest()
        self.trail.forget_faded(now=self.step_index)
        return self.frame(planning_time=planning_time)

    def move(self) -> float:
        """Runs one planner step and returns how long it took, in milliseconds."""
        self.step_index += 1
        start = position_of(self.state)
        started = perf_counter()
        self.state, self.planning = self.motion.step(self.state)
        planning_time = (perf_counter() - started) * 1000
        self.trail.extend(
            start=start, end=position_of(self.state), step=self.step_index
        )
        return planning_time

    def rest(self) -> float:
        """Lets one step pass without planning, and returns the planning time of zero."""
        self.step_index += 1
        return 0.0

    def frame(self, *, planning_time: float) -> Frame:
        planning = self.planning if self.motion.moving else Planning()
        return VisualizationDescription.Frame(
            renderings=[
                *planning_renderings(planning),
                *self.trail.renderings(now=self.step_index),
                unicycle_dot(position_of(self.state)),
            ],
            info={self.planning_time: planning_time},
        )


def unicycle() -> Unicycle:
    return model.unicycle.dynamical(
        time_step_size=NAVIGATION_CONFIG.time_step_size,
        speed_limits=NAVIGATION_CONFIG.speed_limits,
        angular_velocity_limits=NAVIGATION_CONFIG.turn_rate_limits,
    )


def frame_stream() -> FrameStream[Frame]:
    return frames.stream()


def remaining_step_time(*, since: float) -> float:
    return max(0.0, NAVIGATION_CONFIG.step_interval - (perf_counter() - since))


def obstacle_lines(obstacles: Circles) -> Rendering:
    angles = np.linspace(0.0, 2.0 * np.pi, CIRCLE_POINT_COUNT)
    return render.lines(
        name="obstacles",
        label="Obstacles",
        strips=[
            np.column_stack([x + r * np.cos(angles), y + r * np.sin(angles)])
            for (x, y), r in zip(obstacles.centers, obstacles.radii)
        ],
        color=NAVIGATION_CONFIG.obstacle_color,
        width=1.0,
        pattern="dashed",
    )


def planning_renderings(planning: Planning) -> list[Rendering]:
    return [
        render.lines(
            name="rollouts",
            label="Rollouts",
            strips=planning.rollouts,
            color=NAVIGATION_CONFIG.rollout_color,
            width=1.0,
        ),
        render.lines(
            name="plan",
            label="Optimal plan",
            strips=planning.plan,
            color=NAVIGATION_CONFIG.plan_color,
            width=1.5,
            pattern="dashed",
        ),
    ]


def unicycle_dot(position: Position) -> Rendering:
    return render.dots(
        name="unicycle",
        label="Robot",
        positions=position[None, :],
        color=NAVIGATION_CONFIG.taken_color,
        size=8.0,
    )


def distance(state: State, goal: Position) -> float:
    return float(np.linalg.norm(position_of(state) - goal))


def position_of(state: State) -> Position:
    return np.array([state.x, state.y])


def path_from(state: State, states: types.unicycle.StateSequence) -> Positions:
    return np.vstack([position_of(state), np.column_stack([states.x(), states.y()])])
