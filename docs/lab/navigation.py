from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Final, NamedTuple, Protocol

import msgspec

import numpy as np

from faran import DynamicalModel, PlanarPoint, RolloutCollector
from faran.numpy import (
    collectors,
    costs,
    extract,
    model,
    mppi,
    sampler,
    temperature,
    types,
)
from faran_visualizer import (
    FrameProvider,
    Region,
    Rendering,
    VisualizationDescription,
    region,
    render,
    retention,
)

from .config import NAVIGATION_CONFIG
from .arrays import Position, Positions, Radii
from .timing import timed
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
    width: float
    height: float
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
    """The rollouts sampled in a planner step and the plan chosen from them, as paths."""

    rollouts: Sequence[Positions] = ()
    plan: Sequence[Positions] = ()


class MotionStep(NamedTuple):
    state: State
    planning: Planning


class NavigationStep(NamedTuple):
    frame: Frame
    planning_milliseconds: float

    @property
    def planned(self) -> bool:
        return self.planning_milliseconds > 0


class Motion(Protocol):
    @property
    def moving(self) -> bool:
        """Whether `step` changes the state."""
        ...

    def step(self, state: State) -> MotionStep:
        """Returns the next state and the rollouts and plan it was computed with."""
        ...


class Resting:
    """The unicycle stays where it is."""

    @property
    def moving(self) -> bool:
        return False

    def step(self, state: State) -> MotionStep:
        return MotionStep(state=state, planning=Planning())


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
                            goal=PlanarPoint.of(goal),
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
                    temperature=temperature.constant(NAVIGATION_CONFIG.temperature),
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

    def step(self, state: State) -> MotionStep:
        control = self.planner.step(
            nominal_input=self.nominal,
            initial_state=state,
        )
        next_state = self.dynamics.step(control.optimal, state)
        self.record_step(nominal=control.nominal, reached=next_state)
        return MotionStep(
            state=next_state,
            planning=Planning(
                rollouts=self.rollout_paths(state),
                plan=[path_from(state, self.dynamics.forward(control.optimal, state))],
            ),
        )

    def record_step(self, *, nominal: Inputs, reached: State) -> None:
        self.nominal = nominal
        self.steps += 1
        self.arrived = distance(reached, self.goal) < NAVIGATION_CONFIG.arrival_distance

    def rollout_paths(self, state: State) -> list[Positions]:
        rollouts = self.planner.latest()
        return [
            path_from(state, rollouts.rollout(index))
            for index in range(NAVIGATION_CONFIG.rollouts_drawn)
        ]


@dataclass
class Navigation:
    """Drives a unicycle across the docs map with Faran's MPPI planner."""

    places: Positions
    obstacles: Circles
    state: State
    region: Region
    motion: Motion = field(default_factory=Resting)
    trail: Trail = field(default_factory=Trail)
    planning: Planning = field(default_factory=Planning)
    step_index: int = 0

    @staticmethod
    def from_layout(layout_json: str) -> "Navigation":
        """Creates the navigation for a docs map layout, given as the JSON of a `Layout`
        in field units."""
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
            region=region.fixed(
                left=0.0, bottom=0.0, right=layout.width, top=layout.height
            ),
        )

    def aim(self, place: int) -> None:
        self.motion = Moving.towards(self.places[place], obstacles=self.obstacles)

    def arrive_instantly(self, place: int) -> Frame:
        """Moves the unicycle to the place with the given index at once, without a
        trail, and returns the frame of the arrival."""
        self.aim(place)
        while self.motion.moving:
            _ = self.move()
        self.trail = Trail()
        return self.frame()

    @property
    def is_changing(self) -> bool:
        return self.motion.moving or self.trail.fading

    def description(self, *, frames: FrameProvider[Frame]) -> VisualizationDescription:
        return VisualizationDescription(
            time=NAVIGATION_CONFIG.time,
            frames=frames,
            background=[obstacle_lines(self.obstacles)],
            region=self.region,
            retention=retention.last(steps=1),
        )

    def advance(self) -> NavigationStep:
        planning_milliseconds = self.move() if self.motion.moving else self.rest()
        self.trail.forget_faded(now=self.step_index)
        return NavigationStep(
            frame=self.frame(), planning_milliseconds=planning_milliseconds
        )

    def move(self) -> float:
        """Runs one planner step and returns how long it took, in milliseconds."""
        self.step_index += 1
        start = position_of(self.state)
        with timed() as planning:
            self.state, self.planning = self.motion.step(self.state)
        self.trail.extend(
            start=start, end=position_of(self.state), step=self.step_index
        )
        return planning.milliseconds

    def rest(self) -> float:
        """Lets one step pass without planning, and returns the planning time of zero."""
        self.step_index += 1
        return 0.0

    def frame(self) -> Frame:
        planning = self.planning if self.motion.moving else Planning()
        return VisualizationDescription.Frame(
            renderings=[
                *planning_renderings(planning),
                *self.trail.renderings(now=self.step_index),
                unicycle_dot(position_of(self.state)),
            ]
        )


def unicycle() -> Unicycle:
    return model.unicycle.dynamical(
        time=NAVIGATION_CONFIG.time,
        speed_limits=NAVIGATION_CONFIG.speed_limits,
        angular_velocity_limits=NAVIGATION_CONFIG.turn_rate_limits,
    )


def obstacle_lines(obstacles: Circles) -> Rendering:
    return render.lines(
        name="obstacles",
        label="Obstacles",
        strips=[
            circle(center, radius=radius)
            for center, radius in zip(obstacles.centers, obstacles.radii)
        ],
        color=NAVIGATION_CONFIG.obstacle_color,
        width=1.0,
        pattern="dashed",
    )


def circle(center: Position, *, radius: float) -> Positions:
    angles = np.linspace(0.0, 2.0 * np.pi, CIRCLE_POINT_COUNT)
    return center + radius * np.column_stack([np.cos(angles), np.sin(angles)])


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
