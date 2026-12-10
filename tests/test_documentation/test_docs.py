from typing import Sequence, Protocol, get_protocol_members, runtime_checkable
from types import ModuleType
from importlib import import_module
from pkgutil import iter_modules

from faran import MpccErrorMetricResult
from faran_visualizer import (
    MpccVisualizationDescription,
    MpccVisualizer,
    RerunRenderer,
    visualizer,
)

from docs import examples
from docs.lab import dusk
from tests.utilities import VisualizationData, doc_example, project_root
from pytest import mark


class ExampleResult(Protocol):
    @property
    def reached_goal(self) -> bool:
        """Whether the vehicle reached the goal progress of the example."""
        ...

    @property
    def progress(self) -> float:
        """Path parameter of the vehicle at the end of the simulation."""
        ...

    @property
    def visualization(self) -> MpccVisualizationDescription:
        """Visualization of the simulation."""
        ...

    @property
    def tracking_errors(self) -> MpccErrorMetricResult:
        """Contouring and lag errors of the simulation."""
        ...

    @property
    def collision_detected(self) -> bool:
        """Whether the vehicle collided with an obstacle."""
        ...


@runtime_checkable
class ExampleModule(Protocol):
    @property
    def SEED(self) -> str:
        """Key that the visualization of the example is saved under."""
        ...

    @property
    def GOAL_PROGRESS(self) -> float:
        """Path parameter that the vehicle must reach."""
        ...

    @property
    def MAX_CONTOURING_ERROR(self) -> float:
        """Upper bound on the contouring error in meters, exclusive."""
        ...

    @property
    def MAX_LAG_ERROR(self) -> float:
        """Upper bound on the lag error in meters, exclusive."""
        ...

    def create(self) -> Sequence[object]:
        """Builds the components that `run` takes, in the order it takes them."""
        ...

    def run(self, *components: object) -> ExampleResult:
        """Runs the simulation with the components from `create`."""
        ...


def example_names() -> Sequence[str]:
    return sorted(
        module.name
        for module in iter_modules(examples.__path__)
        if module.name[0].isdigit()
    )


def missing_members(module: ModuleType) -> Sequence[str]:
    return sorted(
        member
        for member in get_protocol_members(ExampleModule)
        if not hasattr(module, member)
    )


def load(name: str) -> ExampleModule:
    module = import_module(f"{examples.__name__}.{name}")

    assert isinstance(module, ExampleModule), (
        f"Module {module.__name__} does not define the members of ExampleModule. "
        f"Missing: {', '.join(missing_members(module))}"
    )

    return module


def site_visualizer() -> MpccVisualizer:
    return visualizer.mpcc(
        output_directory=project_root() / "docs" / "content" / "visualizations",
        theme=dusk,
        renderer=RerunRenderer(),
    )


@mark.parametrize(["name"], [doc_example(name) for name in example_names()])
@mark.visualize.with_args(site_visualizer, lambda seed: seed)
@mark.filterwarnings("ignore:.*'obstacle_states'.*not.*data.*")
def test_that_documentation_example_produces_valid_plan(
    visualization: VisualizationData[MpccVisualizationDescription], name: str
) -> None:
    example = load(name)

    components = example.create()
    result = example.run(*components)

    visualization.data_is(result.visualization).seed_is(example.SEED)

    assert result.reached_goal, (
        f"Vehicle did not make sufficient progress along the path. "
        f"Final progress: {result.progress:.1f}, "
        f"expected >= {example.GOAL_PROGRESS:.1f}"
    )

    assert result.tracking_errors.max_contouring < example.MAX_CONTOURING_ERROR, (
        f"Max contouring error {result.tracking_errors.max_contouring:.2f} m "
        f"exceeds threshold {example.MAX_CONTOURING_ERROR:.2f} m"
    )

    assert result.tracking_errors.max_lag < example.MAX_LAG_ERROR, (
        f"Max lag error {result.tracking_errors.max_lag:.2f} m "
        f"exceeds threshold {example.MAX_LAG_ERROR:.2f} m"
    )

    assert not result.collision_detected, (
        "Vehicle collided with an obstacle during the simulation."
    )
