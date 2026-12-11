from typing import Sequence

from faran import (
    PlanarAmplitude,
    PlanarPoint,
    PlanarPose,
    PlanarPoseReference,
    PlanarPoseTrajectory,
    trajectory,
)

from numtypes import Array, BoolArray

import numpy as np

from tests.dsl import backends


class test_that_velocities_and_accelerations_match_finite_differences_of_poses:
    @staticmethod
    def cases(trajectory) -> Sequence[tuple]:
        return [
            (
                trajectory.planar.pose.circle(
                    center=PlanarPoint.of(x=1.0, y=2.0),
                    radius=0.5,
                    period=3.0,
                    phase=0.4,
                    angle=0.2,
                ),
            ),
            (
                trajectory.planar.pose.minimum_jerk(
                    start=PlanarPose.of(x=0.0, y=1.0, angle=-0.5),
                    end=PlanarPose.of(x=2.0, y=0.5, angle=1.0),
                    duration=3.0,
                ),
            ),
            (
                trajectory.planar.pose.sinusoid(
                    center=PlanarPose.of(x=1.0, y=0.0, angle=0.5),
                    amplitude=PlanarAmplitude.of(x=0.2, y=0.1, angle=0.3),
                    period=1.5,
                    phase=0.7,
                ),
            ),
            (
                trajectory.planar.pose.sum(
                    [
                        trajectory.planar.pose.circle(
                            center=PlanarPoint.of(x=0.0, y=0.0), radius=0.3, period=2.0
                        ),
                        trajectory.planar.pose.minimum_jerk(
                            start=PlanarPose.of(x=0.0, y=0.0, angle=0.0),
                            end=PlanarPose.of(x=1.0, y=0.0, angle=0.0),
                            duration=3.0,
                        ),
                    ]
                ),
            ),
        ]

    @backends.parametrize(
        ["trajectory"],
        numpy=cases(trajectory=trajectory.numpy),
        jax=lambda cases=cases: cases(trajectory=trajectory.jax),
    )
    def test(self, trajectory: PlanarPoseTrajectory[PlanarPoseReference]) -> None:
        times = np.linspace(0.0, 3.0, 601)

        reference = trajectory.query(times)

        assert np.allclose(
            reference.velocities(),
            np.gradient(np.asarray(reference.poses()), times, axis=0, edge_order=2),
            atol=1e-3,
        )
        assert np.allclose(
            reference.accelerations(),
            np.gradient(
                np.asarray(reference.velocities()), times, axis=0, edge_order=2
            ),
            atol=1e-3,
        )


class test_that_constant_trajectory_stays_at_its_pose:
    @staticmethod
    def cases(trajectory) -> Sequence[tuple]:
        return [
            (
                trajectory.planar.pose.constant(
                    PlanarPose.of(x=1.0, y=-2.0, angle=0.3)
                ),
                times := np.array([0.0, 1.0, 5.0]),
            ),
        ]

    @backends.parametrize(
        ["trajectory", "times"],
        numpy=cases(trajectory=trajectory.numpy),
        jax=lambda cases=cases: cases(trajectory=trajectory.jax),
    )
    def test(
        self, trajectory: PlanarPoseTrajectory[PlanarPoseReference], times: Array
    ) -> None:
        reference = trajectory.query(times)

        assert np.allclose(reference.poses().x(), 1.0, atol=1e-6)
        assert np.allclose(reference.poses().y(), -2.0, atol=1e-6)
        assert np.allclose(reference.poses().angle(), 0.3, atol=1e-6)
        assert np.allclose(reference.velocities(), 0.0, atol=1e-6)
        assert np.allclose(reference.accelerations(), 0.0, atol=1e-6)


class test_that_circular_trajectory_passes_through_quarter_points_of_circle:
    @staticmethod
    def cases(trajectory) -> Sequence[tuple]:
        return [
            (
                trajectory.planar.pose.circle(
                    center=PlanarPoint.of(x=1.0, y=2.0),
                    radius=0.5,
                    period=4.0,
                    phase=0.0,
                    angle=0.3,
                ),
                times := np.array([0.0, 1.0, 2.0, 3.0]),
                expected_poses := np.array(
                    [[1.5, 2.0, 0.3], [1.0, 2.5, 0.3], [0.5, 2.0, 0.3], [1.0, 1.5, 0.3]]
                ),
            ),
            (
                trajectory.planar.pose.circle(
                    center=PlanarPoint.of(x=0.0, y=0.0),
                    radius=2.0,
                    period=8.0,
                    phase=np.pi / 2,
                ),
                times := np.array([0.0, 2.0]),
                expected_poses := np.array([[0.0, 2.0, 0.0], [-2.0, 0.0, 0.0]]),
            ),
        ]

    @backends.parametrize(
        ["trajectory", "times", "expected_poses"],
        numpy=cases(trajectory=trajectory.numpy),
        jax=lambda cases=cases: cases(trajectory=trajectory.jax),
    )
    def test(
        self,
        trajectory: PlanarPoseTrajectory[PlanarPoseReference],
        times: Array,
        expected_poses: Array,
    ) -> None:
        assert np.allclose(trajectory.query(times).poses(), expected_poses, atol=1e-6)


class test_that_minimum_jerk_trajectory_rests_at_its_start_and_end_poses:
    @staticmethod
    def cases(trajectory) -> Sequence[tuple]:
        return [
            (
                trajectory.planar.pose.minimum_jerk(
                    start=PlanarPose.of(x=0.0, y=1.0, angle=0.0),
                    end=PlanarPose.of(x=2.0, y=0.0, angle=1.0),
                    start_time=1.0,
                    duration=2.0,
                ),
                times := np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
                expected_poses := np.array(
                    [
                        [0.0, 1.0, 0.0],
                        [0.0, 1.0, 0.0],
                        # The minimum-jerk profile is point symmetric about its
                        # midpoint, so the pose is halfway at half the duration.
                        [1.0, 0.5, 0.5],
                        [2.0, 0.0, 1.0],
                        [2.0, 0.0, 1.0],
                    ]
                ),
                at_rest := np.array([True, True, False, True, True]),
            ),
        ]

    @backends.parametrize(
        ["trajectory", "times", "expected_poses", "at_rest"],
        numpy=cases(trajectory=trajectory.numpy),
        jax=lambda cases=cases: cases(trajectory=trajectory.jax),
    )
    def test(
        self,
        trajectory: PlanarPoseTrajectory[PlanarPoseReference],
        times: Array,
        expected_poses: Array,
        at_rest: BoolArray,
    ) -> None:
        reference = trajectory.query(times)

        assert np.allclose(reference.poses(), expected_poses, atol=1e-6)
        assert np.allclose(np.asarray(reference.velocities())[at_rest], 0.0, atol=1e-6)
        assert np.allclose(
            np.asarray(reference.accelerations())[at_rest], 0.0, atol=1e-6
        )


class test_that_sinusoidal_trajectory_reaches_its_amplitude_at_quarter_periods:
    @staticmethod
    def cases(trajectory) -> Sequence[tuple]:
        return [
            (
                trajectory.planar.pose.sinusoid(
                    center=PlanarPose.of(x=1.0, y=0.0, angle=0.5),
                    amplitude=PlanarAmplitude.of(x=0.2, y=0.1, angle=0.3),
                    period=2.0,
                    phase=0.0,
                ),
                times := np.array([0.0, 0.5, 1.0, 1.5]),
                expected_poses := np.array(
                    [
                        [1.0, 0.0, 0.5],
                        [1.2, 0.1, 0.8],
                        [1.0, 0.0, 0.5],
                        [0.8, -0.1, 0.2],
                    ]
                ),
            ),
        ]

    @backends.parametrize(
        ["trajectory", "times", "expected_poses"],
        numpy=cases(trajectory=trajectory.numpy),
        jax=lambda cases=cases: cases(trajectory=trajectory.jax),
    )
    def test(
        self,
        trajectory: PlanarPoseTrajectory[PlanarPoseReference],
        times: Array,
        expected_poses: Array,
    ) -> None:
        assert np.allclose(trajectory.query(times).poses(), expected_poses, atol=1e-6)


class test_that_summed_trajectory_adds_poses_velocities_and_accelerations:
    @staticmethod
    def cases(trajectory) -> Sequence[tuple]:
        return [
            (
                trajectory.planar.pose.sum(
                    [
                        trajectory.planar.pose.constant(
                            PlanarPose.of(x=1.0, y=2.0, angle=0.3)
                        ),
                        trajectory.planar.pose.circle(
                            center=PlanarPoint.of(x=0.0, y=0.0),
                            radius=1.0,
                            period=2 * np.pi,
                            phase=0.0,
                        ),
                    ]
                ),
                # A quarter of the period of the circle, which moves at 1 m/s
                times := np.array([np.pi / 2]),
                expected_poses := np.array([[1.0, 3.0, 0.3]]),
                expected_velocities := np.array([[-1.0, 0.0, 0.0]]),
                expected_accelerations := np.array([[0.0, -1.0, 0.0]]),
            ),
        ]

    @backends.parametrize(
        [
            "trajectory",
            "times",
            "expected_poses",
            "expected_velocities",
            "expected_accelerations",
        ],
        numpy=cases(trajectory=trajectory.numpy),
        jax=lambda cases=cases: cases(trajectory=trajectory.jax),
    )
    def test(
        self,
        trajectory: PlanarPoseTrajectory[PlanarPoseReference],
        times: Array,
        expected_poses: Array,
        expected_velocities: Array,
        expected_accelerations: Array,
    ) -> None:
        reference = trajectory.query(times)

        assert np.allclose(reference.poses(), expected_poses, atol=1e-6)
        assert np.allclose(reference.velocities(), expected_velocities, atol=1e-6)
        assert np.allclose(reference.accelerations(), expected_accelerations, atol=1e-6)


class test_that_positions_of_poses_are_their_x_and_y_coordinates:
    @staticmethod
    def cases(trajectory) -> Sequence[tuple]:
        return [
            (
                trajectory.planar.pose.circle(
                    center=PlanarPoint.of(x=1.0, y=2.0),
                    radius=0.5,
                    period=4.0,
                    phase=0.0,
                    angle=0.3,
                ),
                times := np.array([0.0, 1.0, 2.0]),
                expected_positions := np.array([[1.5, 2.0], [1.0, 2.5], [0.5, 2.0]]),
            ),
        ]

    @backends.parametrize(
        ["trajectory", "times", "expected_positions"],
        numpy=cases(trajectory=trajectory.numpy),
        jax=lambda cases=cases: cases(trajectory=trajectory.jax),
    )
    def test(
        self,
        trajectory: PlanarPoseTrajectory[PlanarPoseReference],
        times: Array,
        expected_positions: Array,
    ) -> None:
        positions = trajectory.query(times).poses().positions()

        assert np.allclose(positions, expected_positions, atol=1e-6)
