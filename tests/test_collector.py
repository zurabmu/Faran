from typing import Any, Protocol, Sequence, Callable

from faran import (
    CollectorRegistry,
    DynamicalModel,
    Mppi,
    ObstacleStateObserver,
    StateSequence,
    NoCollectedDataWarning,
    collectors,
    access,
    types,
    model,
    obstacles,
    mppi as create_mppi,
    temperature,
)
from faran.collectors import Collector, Retention

from numtypes import array

import numpy as np

from tests.dsl import stubs, costs, planners, memory, mppi as data
from pytest import MarkDecorator, mark, warns
from pytest_subtests import SubTests
from tests.dsl import backends


class RetentionFactory(Protocol):
    def every_step(self) -> Retention:
        """Returns the retention that retains the item of every step."""
        ...

    def last(self, *, steps: int) -> Retention:
        """Returns the retention that retains the items of the last `steps` steps."""
        ...


class test_that_collector_registry_discards_incomplete_data_for_time_step:
    @staticmethod
    def cases(data, types, collectors) -> Sequence[tuple]:
        states = data.state_batch(
            np.random.rand(T := 4, D_x := 5, M := 1),
        )
        obstacle_states = data.planar_obstacle_poses(
            x=(x_data := np.random.rand(T, K := 3)),
            y=(y_data := np.random.rand(T, K)),
            heading=(heading_data := np.random.rand(T, K)),
        )

        return [
            (
                registry := collectors.registry(
                    mppi := collectors.states.planner.decorating(
                        stubs.Mppi.create(),
                        transformer=types.simple.state_sequence.of_states,
                    ),
                    # Can also be collected without a transformer
                    observer := collectors.obstacle_states.decorating(
                        stubs.ObstacleStateObserver.create()
                    ),
                ),
                mppi,
                observer,
                horizon := 4,
                nominal_input := data.control_input_sequence(
                    np.random.rand(T, D_u := 2)
                ),
                state_at := lambda t: states.at(time_step=t, rollout=0),
                obstacle_states_at := lambda t: obstacle_states.at(time_step=t),
                expected_states := lambda missing: [
                    states.at(time_step=t, rollout=0) for t in range(T - missing)
                ],
                expected_obstacle_states := lambda missing: [
                    obstacle_states.at(time_step=t) for t in range(T - missing)
                ],
            ),
        ]

    @backends.parametrize(
        [
            "registry",
            "mppi",
            "observer",
            "horizon",
            "nominal_input",
            "state_at",
            "obstacle_states_at",
            "expected_states",
            "expected_obstacle_states",
        ],
        numpy=cases(data=data.numpy, types=types.numpy, collectors=collectors.numpy),
        jax=lambda cases=cases: cases(
            data=data.jax, types=types.jax, collectors=collectors.jax
        ),
    )
    @mark.filterwarnings("error")
    def test[StateT, InputSequenceT, ObstacleStatesForTimeStepT](
        self,
        registry: CollectorRegistry,
        mppi: Mppi[StateT, InputSequenceT],
        observer: ObstacleStateObserver[ObstacleStatesForTimeStepT],
        horizon: int,
        nominal_input: InputSequenceT,
        state_at: Callable[[int], StateT],
        obstacle_states_at: Callable[[int], ObstacleStatesForTimeStepT],
        expected_states: Callable[[int], StateSequence],
        expected_obstacle_states: Callable[[int], Sequence[ObstacleStatesForTimeStepT]],
        subtests: SubTests,
    ) -> None:
        def mppi_step(step: int) -> None:
            mppi.step(
                nominal_input=nominal_input,
                initial_state=state_at(step),
            )

        def observe(step: int) -> None:
            observer.observe(obstacle_states_at(step))

        for step in range(horizon - 2):
            mppi_step(step)
            observe(step)

        with subtests.test("missing obstacle state"):
            mppi_step(horizon - 2)

            assert np.allclose(registry.data(access.states), expected_states(missing=2))
            assert np.allclose(
                registry.data(access.obstacle_states),
                expected_obstacle_states(missing=2),
            )

        with subtests.test("equal number of collected states and obstacle states"):
            observe(horizon - 2)

            assert np.allclose(registry.data(access.states), expected_states(missing=1))
            assert np.allclose(
                registry.data(access.obstacle_states),
                expected_obstacle_states(missing=1),
            )

        with subtests.test("missing state"):
            observe(horizon - 1)

            assert np.allclose(registry.data(access.states), expected_states(missing=1))
            assert np.allclose(
                registry.data(access.obstacle_states),
                expected_obstacle_states(missing=1),
            )

        with subtests.test("complete data"):
            mppi_step(horizon - 1)

            assert np.allclose(registry.data(access.states), expected_states(missing=0))
            assert np.allclose(
                registry.data(access.obstacle_states),
                expected_obstacle_states(missing=0),
            )


class test_that_collector_registry_returns_only_steps_that_every_collector_retained:
    @staticmethod
    def cases(data, collectors) -> Sequence[tuple]:
        return [
            (
                registry := collectors.registry(
                    observer := collectors.obstacle_states.decorating(
                        stubs.ObstacleStateObserver.create(),
                        retention=collectors.retention.last(steps=2),
                    ),
                    mppi := collectors.states.planner.decorating(
                        stubs.Mppi.create(),
                        retention=collectors.retention.last(steps=2),
                    ),
                ),
                mppi,
                observer,
                nominal_input := data.control_input_sequence(
                    np.zeros((T := 3, D_u := 1))
                ),
                states := [
                    data.state(array([position], shape=(D_x := 1,)))
                    for position in [1.0, 2.0, 3.0]
                ],
                obstacle_states := [
                    data.planar_obstacle_poses_for_time_step(
                        x=np.random.rand(K := 2), y=np.random.rand(K)
                    )
                    for _ in range(2)
                ],
                expected_states := [states[1]],
                expected_obstacle_states := [obstacle_states[1]],
            ),
        ]

    @backends.parametrize(
        [
            "registry",
            "mppi",
            "observer",
            "nominal_input",
            "states",
            "obstacle_states",
            "expected_states",
            "expected_obstacle_states",
        ],
        numpy=cases(data=data.numpy, collectors=collectors.numpy),
        jax=lambda cases=cases: cases(data=data.jax, collectors=collectors.jax),
    )
    def test[StateT, InputSequenceT, ObstacleStatesForTimeStepT](
        self,
        registry: CollectorRegistry,
        mppi: Mppi[StateT, InputSequenceT],
        observer: ObstacleStateObserver[ObstacleStatesForTimeStepT],
        nominal_input: InputSequenceT,
        states: Sequence[StateT],
        obstacle_states: Sequence[ObstacleStatesForTimeStepT],
        expected_states: Sequence[StateT],
        expected_obstacle_states: Sequence[ObstacleStatesForTimeStepT],
    ) -> None:
        for state in states:
            mppi.step(nominal_input=nominal_input, initial_state=state)

        for obstacle_states_for_step in obstacle_states:
            observer.observe(obstacle_states_for_step)

        assert np.allclose(registry.data(access.states.require()), expected_states)
        assert np.allclose(
            registry.data(access.obstacle_states.require()), expected_obstacle_states
        )


class test_that_collector_registry_emits_warnings_when_collectors_do_not_collect_data:
    @staticmethod
    def cases(data, collectors) -> Sequence[tuple]:
        states = data.state_batch(
            np.random.rand(T := 4, D_x := 5, M := 1),
        )

        return [
            (
                registry := collectors.registry(
                    mppi := collectors.states.planner.decorating(stubs.Mppi.create()),
                    # This collector is registered, but it never collects any data.
                    # In such cases, the registry ignores this collector and only issues a warning.
                    collectors.controls.decorating(mppi),
                ),
                mppi,
                horizon := 4,
                nominal_input := data.control_input_sequence(
                    np.random.rand(T, D_u := 2)
                ),
                state_at := lambda t: states.at(time_step=t, rollout=0),
            ),
        ]

    @backends.parametrize(
        ["registry", "mppi", "horizon", "nominal_input", "state_at"],
        numpy=cases(data=data.numpy, collectors=collectors.numpy),
        jax=lambda cases=cases: cases(data=data.jax, collectors=collectors.jax),
    )
    def test[StateT, InputSequenceT, ObstacleStatesForTimeStepT](
        self,
        registry: CollectorRegistry,
        mppi: Mppi[StateT, InputSequenceT],
        horizon: int,
        nominal_input: InputSequenceT,
        state_at: Callable[[int], StateT],
    ) -> None:
        for step in range(horizon):
            mppi.step(
                nominal_input=nominal_input,
                initial_state=state_at(step),
            )

        with warns(NoCollectedDataWarning):
            registry.data(access.states)


class test_that_obstacle_state_collector_works_when_number_of_obstacles_varies:
    @staticmethod
    def cases(data, types, collectors) -> Sequence[tuple]:
        obstacle_states = [
            data.planar_obstacle_poses_for_time_step(
                x=array([0.0, 1.0], shape=(K_0 := 2,)),
                y=array([1.0, 2.0], shape=(K_0,)),
                heading=array([0.0, 3.0], shape=(K_0,)),
            ),
            data.planar_obstacle_poses_for_time_step(
                x=array([0.0, 1.0, 2.0], shape=(K_1 := 3,)),
                y=array([1.0, 2.0, 3.0], shape=(K_1,)),
                heading=array([0.0, 3.0, 6.0], shape=(K_1,)),
            ),
            data.planar_obstacle_poses_for_time_step(
                x=array([0.0], shape=(K_2 := 1,)),
                y=array([1.0], shape=(K_2,)),
                heading=array([0.0], shape=(K_2,)),
            ),
            data.planar_obstacle_poses_for_time_step(
                x=array([], shape=(K_3 := 0,)),
                y=array([], shape=(K_3,)),
                heading=array([], shape=(K_3,)),
            ),
        ]

        return [
            (
                registry := collectors.registry(
                    observer := collectors.obstacle_states.decorating(
                        stubs.ObstacleStateObserver.create(),
                        transformer=types.planar_obstacle_poses.of_states,
                    ),
                ),
                observer,
                horizon := (T := 4),
                obstacle_states_at := lambda t: obstacle_states[t],
                expected_obstacle_states := array(
                    [
                        [[0.0, 1.0, np.nan], [1.0, 2.0, np.nan], [0.0, 3.0, np.nan]],
                        [[0.0, 1.0, 2.0], [1.0, 2.0, 3.0], [0.0, 3.0, 6.0]],
                        [
                            [0.0, np.nan, np.nan],
                            [1.0, np.nan, np.nan],
                            [0.0, np.nan, np.nan],
                        ],
                        [
                            [np.nan, np.nan, np.nan],
                            [np.nan, np.nan, np.nan],
                            [np.nan, np.nan, np.nan],
                        ],
                    ],
                    shape=(T, D_o := 3, K := 3),
                ),
            ),
        ]

    @backends.parametrize(
        [
            "registry",
            "observer",
            "horizon",
            "obstacle_states_at",
            "expected_obstacle_states",
        ],
        numpy=cases(data=data.numpy, types=types.numpy, collectors=collectors.numpy),
        jax=lambda cases=cases: cases(
            data=data.jax, types=types.jax, collectors=collectors.jax
        ),
    )
    def test[ObstacleStatesForTimeStepT](
        self,
        registry: CollectorRegistry,
        observer: ObstacleStateObserver[ObstacleStatesForTimeStepT],
        horizon: int,
        obstacle_states_at: Callable[[int], ObstacleStatesForTimeStepT],
        expected_obstacle_states: Sequence[ObstacleStatesForTimeStepT],
    ) -> None:
        for step in range(horizon):
            observer.observe(obstacle_states_at(step))

        assert np.allclose(
            registry.data(access.obstacle_states),
            expected_obstacle_states,
            equal_nan=True,
        )


class test_that_collectors_collect_data:
    @staticmethod
    def cases(
        data,
        model,
        types,
        obstacles,
        planners,
        costs,
        collectors,
        create_mppi,
        retention,
        temperature,
    ) -> Sequence[tuple]:
        def states() -> tuple:
            mppi = collectors.states.planner.decorating(
                stubs.Mppi.create(), retention=retention
            )
            nominal_input = data.control_input_sequence(np.zeros((T := 3, D_u := 1)))
            positions = [1.0, 2.0, 3.0, 4.0]

            return (
                registry := collectors.registry(mppi),
                items_in := lambda registry: registry.data(access.states.require()),
                collector := mppi,
                collect := lambda step: mppi.step(
                    nominal_input=nominal_input,
                    initial_state=data.state(
                        array([positions[step]], shape=(D_x := 1,))
                    ),
                ),
                read := lambda items: items,
                expected := [[1.0], [2.0], [3.0], [4.0]],
            )

        def model_states() -> tuple:
            integrator = collectors.states.model.decorating(
                model.integrator.dynamical(time=types.time(step_size=0.1)),
                retention=retention,
            )
            inputs = data.control_input_sequence(np.ones((T := 3, D_u := 1)))
            positions = [1.0, 2.0, 3.0, 4.0]

            return (
                registry := collectors.registry(integrator),
                items_in := lambda registry: registry.data(access.states.require()),
                collector := integrator,
                collect := lambda step: integrator.step(
                    inputs, data.state(array([positions[step]], shape=(D_x := 1,)))
                ),
                read := lambda items: items,
                expected := [[1.0], [2.0], [3.0], [4.0]],
            )

        def controls() -> tuple:
            mppi = collectors.controls.decorating(
                stubs.Mppi.create(), retention=retention
            )
            state = data.state(array([0.0], shape=(D_x := 1,)))
            inputs = [
                data.control_input_sequence(np.random.rand(T := 3, D_u := 2))
                for _ in range(4)
            ]

            return (
                registry := collectors.registry(mppi),
                items_in := lambda registry: registry.data(access.controls.require()),
                collector := mppi,
                collect := lambda step: mppi.step(
                    nominal_input=inputs[step], initial_state=state
                ),
                read := lambda controls: [it.optimal for it in controls],
                expected := inputs,
            )

        def trajectories() -> tuple:
            mppi = collectors.trajectories.decorating(
                stubs.Mppi.create(),
                model=model.integrator.dynamical(time=types.time(step_size=0.1)),
                retention=retention,
            )
            no_input = data.control_input_sequence(np.zeros((T := 3, D_u := 1)))
            initial_states = [1.0, 2.0, 3.0, 4.0]

            return (
                registry := collectors.registry(mppi),
                items_in := lambda registry: registry.data(
                    access.trajectories.require()
                ),
                collector := mppi,
                collect := lambda step: mppi.step(
                    nominal_input=no_input,
                    initial_state=data.state(
                        array([initial_states[step]], shape=(D_x := 1,))
                    ),
                ),
                read := lambda trajectories: [
                    (it.optimal, it.nominal) for it in trajectories
                ],
                expected := [
                    (np.full((T, 1), state), np.full((T, 1), state))
                    for state in initial_states
                ],
            )

        def rollouts_in_planner() -> tuple:
            sampler = collectors.samples.decorating(
                stubs.Sampler.returns(
                    data.control_input_batch(np.ones((T := 3, D_u := 1, M := 2))),
                    when_nominal_input_is=(
                        nominal_input := data.control_input_sequence(np.zeros((T, D_u)))
                    ),
                )
            )
            integrator = model.integrator.dynamical(
                time=types.time(step_size=(dt := 0.1))
            )
            planner = collectors.rollouts.decorating(
                create_mppi.base(
                    model=integrator,
                    cost_function=costs.energy(),
                    sampler=sampler,
                    temperature=temperature.constant(1.0),
                ),
                model=integrator,
                samples=sampler,
                retention=retention,
            )
            initial_states = [
                data.state(array([x_1 := 1.0], shape=(D_x := 1,))),
                data.state(array([x_2 := 2.0], shape=(D_x,))),
                data.state(array([x_3 := 3.0], shape=(D_x,))),
                data.state(array([x_4 := 4.0], shape=(D_x,))),
            ]

            return (
                registry := collectors.registry(planner),
                items_in := lambda registry: registry.data(access.rollouts.require()),
                collector := planner,
                collect := lambda step: planner.step(
                    nominal_input=nominal_input,
                    initial_state=initial_states[step],
                ),
                read := lambda items: items,
                expected := [
                    np.full((T, D_x, M), [[[x + dt]], [[x + 2 * dt]], [[x + 3 * dt]]])
                    for x in [x_1, x_2, x_3, x_4]
                ],
            )

        def risks() -> tuple:
            metric = collectors.risk.decorating(
                stubs.RiskMetric.returns(risk := np.random.rand(T := 3, M := 4)),
                retention=retention,
            )
            states = data.state_batch(np.random.rand(T, D_x := 3, M))
            obstacle_states = data.planar_obstacle_poses(
                x=np.random.rand(T, K := 2), y=np.random.rand(T, K)
            )
            sampler = stubs.ObstacleStateSampler.returns(
                data.planar_obstacle_pose_samples(
                    x=np.random.rand(T, K, N := 1), y=np.random.rand(T, K, N)
                ),
                when_obstacle_states_are=obstacle_states,
                and_sample_count_is=N,
            )

            def cost_function(*, states, samples):
                return np.zeros((T, M, N))

            return (
                registry := collectors.registry(metric),
                items_in := lambda registry: registry.data(access.risks.require()),
                collector := metric,
                collect := lambda step: metric.compute(
                    cost_function,
                    states=states,
                    obstacle_states=obstacle_states,
                    sampler=sampler,
                ),
                read := lambda items: items,
                expected := [risk, risk, risk, risk],
            )

        def obstacle_states() -> tuple:
            observer = collectors.obstacle_states.decorating(
                stubs.ObstacleStateObserver.create(), retention=retention
            )
            x, y = np.random.rand(T := 4, K := 2), np.random.rand(T, K)

            return (
                registry := collectors.registry(observer),
                items_in := lambda registry: registry.data(
                    access.obstacle_states.require()
                ),
                collector := observer,
                collect := lambda step: observer.observe(
                    data.planar_obstacle_poses_for_time_step(x=x[step], y=y[step])
                ),
                read := lambda items: items,
                expected := [
                    data.planar_obstacle_poses_for_time_step(x=x[step], y=y[step])
                    for step in range(T)
                ],
            )

        def obstacle_observations() -> tuple:
            observer = collectors.obstacle_observations.decorating(
                stubs.ObstacleStateObserver.create(), retention=retention
            )
            x, y = np.random.rand(T := 4, K := 2), np.random.rand(T, K)

            return (
                registry := collectors.registry(observer),
                items_in := lambda registry: registry.data(
                    access.obstacle_observations.require()
                ),
                collector := observer,
                collect := lambda step: observer.observe(
                    data.planar_obstacle_poses_for_time_step(x=x[step], y=y[step])
                ),
                read := lambda items: items,
                expected := [
                    data.planar_obstacle_poses_for_time_step(x=x[step], y=y[step])
                    for step in range(T)
                ],
            )

        def obstacle_forecasts() -> tuple:
            provider = collectors.obstacle_forecasts.decorating(
                stubs.ObstacleStateProvider.returns(
                    forecast := data.planar_obstacle_poses(
                        x=np.random.rand(T := 3, K := 2), y=np.random.rand(T, K)
                    )
                ),
                retention=retention,
            )

            return (
                registry := collectors.registry(provider),
                items_in := lambda registry: registry.data(
                    access.obstacle_forecasts.require()
                ),
                collector := provider,
                collect := lambda step: provider(),
                read := lambda items: items,
                expected := [forecast, forecast, forecast, forecast],
            )

        def risks_in_planner() -> tuple:
            metric = collectors.risk.decorating(
                stubs.RiskMetric.returns(risk := np.random.rand(T := 3, M := 2)),
                retention=retention,
            )
            step_planner = planners.stepping_with(
                stubs.RiskComputingCostFunction.wrapping(
                    costs.energy(), computing_risk_with=metric
                )
            )

            return (
                registry := collectors.registry(metric),
                items_in := lambda registry: registry.data(access.risks.require()),
                collector := metric,
                collect := lambda step: step_planner(),
                read := lambda items: items,
                expected := [risk, risk, risk, risk],
            )

        def obstacle_forecasts_in_planner() -> tuple:
            provider = obstacles.provider.predicting(
                predictor=stubs.EchoingObstacleMotionPredictor.create(),
                history=types.obstacle_states_running_history.empty(
                    creator=types.planar_obstacle_poses,
                    horizon=1,
                    obstacle_count=(K := 2),
                ),
            )
            forecasts = collectors.obstacle_forecasts.decorating(
                provider, retention=retention
            )
            step_planner = planners.stepping_with(
                stubs.ObstacleStatesReadingCostFunction.wrapping(
                    costs.energy(), reading_obstacle_states_from=forecasts
                )
            )
            poses = [np.random.rand(D_o := 3, K) for _ in range(4)]
            observations = [
                data.planar_obstacle_poses_for_time_step(x=x, y=y, heading=heading)
                for x, y, heading in poses
            ]

            def observe_and_step(step: int) -> None:
                provider.observe(observations[step])
                step_planner()

            return (
                registry := collectors.registry(forecasts),
                items_in := lambda registry: registry.data(
                    access.obstacle_forecasts.require()
                ),
                collector := forecasts,
                collect := observe_and_step,
                read := lambda items: items,
                expected := [
                    data.planar_obstacle_poses(
                        x=x[np.newaxis], y=y[np.newaxis], heading=heading[np.newaxis]
                    )
                    for x, y, heading in poses
                ],
            )

        def samples_in_planner() -> tuple:
            planner = planners.stepping_with_sampler(
                costs.energy(),
                decorate=lambda sampler: collectors.samples.decorating(
                    sampler, retention=retention
                ),
            )

            return (
                registry := collectors.registry(planner.sampler),
                items_in := lambda registry: registry.data(access.samples.require()),
                collector := planner.sampler,
                collect := lambda step: planner.step(),
                read := lambda items: items,
                expected := [
                    planner.samples,
                    planner.samples,
                    planner.samples,
                    planner.samples,
                ],
            )

        return [
            states(),
            model_states(),
            controls(),
            trajectories(),
            rollouts_in_planner(),
            risks(),
            obstacle_states(),
            obstacle_observations(),
            obstacle_forecasts(),
            risks_in_planner(),
            obstacle_forecasts_in_planner(),
            samples_in_planner(),
        ]

    @staticmethod
    def every_backend(
        *, retention: Callable[[RetentionFactory], Retention], cases=cases
    ) -> MarkDecorator:
        return backends.parametrize(
            ["registry", "items_in", "collector", "collect", "read", "expected"],
            numpy=cases(
                data=data.numpy,
                model=model.numpy,
                types=types.numpy,
                obstacles=obstacles.numpy,
                planners=planners.numpy,
                costs=costs.numpy,
                collectors=collectors.numpy,
                create_mppi=create_mppi.numpy,
                retention=retention(collectors.numpy.retention),
                temperature=temperature.numpy,
            ),
            jax=lambda: cases(
                data=data.jax,
                model=model.jax,
                types=types.jax,
                obstacles=obstacles.jax,
                planners=planners.jax,
                costs=costs.jax,
                collectors=collectors.jax,
                create_mppi=create_mppi.jax,
                retention=retention(collectors.jax.retention),
                temperature=temperature.jax,
            ),
        )

    @every_backend(retention=lambda retention: retention.every_step())
    def test_that_data_from_every_step_is_collected[ItemT, ValueT](
        self,
        registry: CollectorRegistry,
        items_in: Callable[[CollectorRegistry], Sequence[ItemT]],
        collector: Collector[ItemT],
        collect: Callable[[int], Any],
        read: Callable[[Sequence[ItemT]], Sequence[ValueT]],
        expected: Sequence[ValueT],
    ) -> None:
        for step in range(len(expected)):
            collect(step)

        assert np.allclose(read(items_in(registry)), expected)

    @every_backend(retention=lambda retention: retention.every_step())
    def test_that_new_data_is_collected_in_registry_when_registry_data_was_previously_read[
        ItemT,
        ValueT,
    ](
        self,
        registry: CollectorRegistry,
        items_in: Callable[[CollectorRegistry], Sequence[ItemT]],
        collector: Collector[ItemT],
        collect: Callable[[int], Any],
        read: Callable[[Sequence[ItemT]], Sequence[ValueT]],
        expected: Sequence[ValueT],
    ) -> None:
        for step in range(len(expected)):
            collect(step)
            read(items_in(registry))

        assert np.allclose(read(items_in(registry)), expected)

    @every_backend(retention=lambda retention: retention.last(steps=2))
    def test_that_only_data_from_the_last_steps_is_retained[ItemT, ValueT](
        self,
        registry: CollectorRegistry,
        items_in: Callable[[CollectorRegistry], Sequence[ItemT]],
        collector: Collector[ItemT],
        collect: Callable[[int], Any],
        read: Callable[[Sequence[ItemT]], Sequence[ValueT]],
        expected: Sequence[ValueT],
    ) -> None:
        for step in range(len(expected)):
            collect(step)

        assert np.allclose(read(items_in(registry)), expected[-2:])

    @every_backend(retention=lambda retention: retention.last(steps=3))
    def test_that_head_returns_the_items_of_the_first_retained_steps[ItemT, ValueT](
        self,
        registry: CollectorRegistry,
        items_in: Callable[[CollectorRegistry], Sequence[ItemT]],
        collector: Collector[ItemT],
        collect: Callable[[int], Any],
        read: Callable[[Sequence[ItemT]], Sequence[ValueT]],
        expected: Sequence[ValueT],
    ) -> None:
        for step in range(len(expected)):
            collect(step)

        assert np.allclose(read(collector.head(steps=2)), expected[-3:][:2])

    @every_backend(retention=lambda retention: retention.last(steps=3))
    def test_that_tail_returns_the_items_of_the_last_retained_steps[ItemT, ValueT](
        self,
        registry: CollectorRegistry,
        items_in: Callable[[CollectorRegistry], Sequence[ItemT]],
        collector: Collector[ItemT],
        collect: Callable[[int], Any],
        read: Callable[[Sequence[ItemT]], Sequence[ValueT]],
        expected: Sequence[ValueT],
    ) -> None:
        for step in range(len(expected)):
            collect(step)

        assert np.allclose(read(collector.tail(steps=2)), expected[-2:])

    @every_backend(retention=lambda retention: retention.last(steps=2))
    def test_that_latest_returns_the_item_of_the_last_step[ItemT, ValueT](
        self,
        registry: CollectorRegistry,
        items_in: Callable[[CollectorRegistry], Sequence[ItemT]],
        collector: Collector[ItemT],
        collect: Callable[[int], Any],
        read: Callable[[Sequence[ItemT]], Sequence[ValueT]],
        expected: Sequence[ValueT],
    ) -> None:
        for step in range(len(expected)):
            collect(step)

        assert np.allclose(read([collector.latest()]), expected[-1:])

    @every_backend(retention=lambda retention: retention.last(steps=2))
    def test_that_count_includes_discarded_steps[ItemT, ValueT](
        self,
        registry: CollectorRegistry,
        items_in: Callable[[CollectorRegistry], Sequence[ItemT]],
        collector: Collector[ItemT],
        collect: Callable[[int], Any],
        read: Callable[[Sequence[ItemT]], Sequence[ValueT]],
        expected: Sequence[ValueT],
    ) -> None:
        for step in range(len(expected)):
            collect(step)

        assert collector.count == len(expected)

    @every_backend(retention=lambda retention: retention.last(steps=1))
    def test_that_the_item_of_a_discarded_step_is_released[ItemT, ValueT](
        self,
        registry: CollectorRegistry,
        items_in: Callable[[CollectorRegistry], Sequence[ItemT]],
        collector: Collector[ItemT],
        collect: Callable[[int], Any],
        read: Callable[[Sequence[ItemT]], Sequence[ValueT]],
        expected: Sequence[ValueT],
    ) -> None:
        collect(0)
        item = memory.weak_reference(collector.latest())

        collect(1)

        assert item.is_released()


class test_that_collected_samples_are_released_when_the_planner_is_no_longer_used:
    @staticmethod
    def cases(planners, costs, collectors) -> Sequence[tuple]:
        return [
            (
                create := lambda: planners.stepping_with_sampler(
                    costs.energy(), decorate=collectors.samples.decorating
                ),
            )
        ]

    @backends.parametrize(
        ["create"],
        numpy=cases(
            planners=planners.numpy, costs=costs.numpy, collectors=collectors.numpy
        ),
        jax=lambda cases=cases: cases(
            planners=planners.jax, costs=costs.jax, collectors=collectors.jax
        ),
    )
    def test(self, create: Callable[[], Any]) -> None:
        planner = create()
        planner.step()
        samples = memory.weak_reference(planner.sampler.latest())

        del planner

        assert samples.is_released()


class test_that_model_state_collector_collects_the_state_at_the_start_of_each_time_step:
    @staticmethod
    def cases(data, model, types, collectors) -> Sequence[tuple]:
        return [
            (
                integrator := collectors.states.model.decorating(
                    model.integrator.dynamical(time=types.time(step_size=0.5)),
                    retention=collectors.retention.every_step(),
                ),
                registry := collectors.registry(integrator),
                initial_state := data.state(array([x_0 := 1.0], shape=(D_x := 1,))),
                inputs := data.control_input_sequence(np.ones((T := 1, D_u := 1))),
                step_count := 3,
                # The state grows by 0.5 in each step, and the state after the last
                # step is not collected.
                expected_states := [[x_0], [x_0 + 0.5], [x_0 + 1.0]],
            ),
        ]

    @backends.parametrize(
        [
            "integrator",
            "registry",
            "initial_state",
            "inputs",
            "step_count",
            "expected_states",
        ],
        numpy=cases(
            data=data.numpy,
            model=model.numpy,
            types=types.numpy,
            collectors=collectors.numpy,
        ),
        jax=lambda cases=cases: cases(
            data=data.jax, model=model.jax, types=types.jax, collectors=collectors.jax
        ),
    )
    def test[StateT, InputSequenceT](
        self,
        integrator: DynamicalModel[StateT, Any, Any, InputSequenceT, Any],
        registry: CollectorRegistry,
        initial_state: StateT,
        inputs: InputSequenceT,
        step_count: int,
        expected_states: Sequence[Sequence[float]],
    ) -> None:
        state = initial_state

        for _ in range(step_count):
            state = integrator.step(inputs, state)

        assert np.allclose(registry.data(access.states.require()), expected_states)
