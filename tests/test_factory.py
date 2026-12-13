from typing import Sequence, Callable

from faran import (
    MpccMppiSetup,
    mppi,
    temperature,
    model,
    sampler,
    path,
    types,
    extract,
)

from numtypes import array

from tests.dsl import backends


class test_that_mpcc_factory_creates_mpcc_planner:
    @staticmethod
    def cases(mppi, temperature, model, sampler, path, types) -> Sequence[tuple]:
        reference = path.waypoints(
            points=array([[0, 0], [10, 0], [20, 5], [30, 5]], shape=(4, 2)),
            path_length=35.0,
        )
        time = types.time(step_size=0.1)

        return [
            (
                lambda: mppi.mpcc(
                    time=time,
                    model=model.bicycle.dynamical(
                        time=time,
                        wheelbase=2.5,
                        speed_limits=(0.0, 15.0),
                        steering_limits=(-0.5, 0.5),
                        acceleration_limits=(-3.0, 3.0),
                    ),
                    sampler=sampler.gaussian(
                        standard_deviation=array([0.5, 0.2], shape=(2,)),
                        rollout_count=256,
                        to_batch=types.bicycle.control_input_batch.create,
                        seed=42,
                    ),
                    temperature=temperature.constant(50.0),
                    reference=reference,
                    position_extractor=extract.from_physical(
                        lambda states: states.positions
                    ),
                    config={
                        "weights": {
                            "contouring": 50.0,
                            "lag": 100.0,
                            "progress": 1000.0,
                        },
                        "virtual": {"velocity_limits": (0.0, 15.0)},
                    },
                ),
            )
        ]

    @backends.parametrize(
        ["factory"],
        numpy=cases(
            mppi=mppi.numpy,
            temperature=temperature.numpy,
            model=model.numpy,
            sampler=sampler.numpy,
            path=path.numpy,
            types=types.numpy,
        ),
        jax=lambda cases=cases: cases(
            mppi=mppi.jax,
            temperature=temperature.jax,
            model=model.jax,
            sampler=sampler.jax,
            path=path.jax,
            types=types.jax,
        ),
    )
    def test(self, factory: Callable[[], MpccMppiSetup]) -> None:
        setup = factory()

        assert setup.mppi is not None
        assert setup.model is not None
        assert setup.contouring_cost is not None
        assert setup.lag_cost is not None
