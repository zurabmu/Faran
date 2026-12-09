from typing import NamedTuple, Sequence
from dataclasses import dataclass

from faran.types import (
    jaxtyped,
    record,
    Array,
    D_R,
    Path,
    NumPyPathParameters,
    JaxPathParameters,
    JaxReferencePoints,
    JaxPositions,
    JaxLateralPositions,
    JaxLongitudinalPositions,
    JaxNormals,
)
from faran.paths.waypoints.basic import NumPyWaypointsPath

from scipy.interpolate import CubicSpline
from jaxtyping import Array as JaxArray, Bool, Float, Scalar, Int as JaxInt

import jax
import jax.numpy as jnp
import numpy as np

type BoolScalar = Bool[JaxArray, ""]

type PointArray = Float[Array, "N 2"]
type JaxPointArray = Float[JaxArray, "N 2"]
type Int = JaxInt[JaxArray, ""]
type PointsDescription = PointArray | JaxPointArray | Sequence[tuple[float, float]]


class GuessSamples(NamedTuple):
    x: Float[JaxArray, " K"]
    y: Float[JaxArray, " K"]
    arc_lengths: Float[JaxArray, " K"]


@dataclass(kw_only=True, frozen=True)
class JaxWaypointsPath(
    Path[
        JaxPathParameters | NumPyPathParameters,
        JaxReferencePoints,
        JaxPositions,
        JaxLateralPositions,
        JaxLongitudinalPositions,
    ]
):
    """A reference path that interpolates waypoints with cubic splines."""

    reference_points: Float[JaxArray, " N"]
    coefficients_x: Float[JaxArray, "N-1 4"]
    coefficients_y: Float[JaxArray, "N-1 4"]

    guess_samples: GuessSamples
    refining_iterations: int

    _path_length: Scalar
    _inner: NumPyWaypointsPath

    @staticmethod
    def create(
        *,
        points: PointsDescription,
        path_length: float | None = None,
        coarse_search_samples: int = 200,
        refining_iterations: int = 3,
    ) -> "JaxWaypointsPath":
        """Creates a cubic spline path through the waypoints `points`.

        Args:
            points: The x and y coordinates of each waypoint, in the order in which the path
                passes through the waypoints.
            path_length: The length of the path. When omitted, the length of the path is the
                sum of the distances between consecutive waypoints.
            coarse_search_samples: The number of points sampled along the path, among which
                the point closest to a position is found first.
            refining_iterations: The number of iterations of Newton's method that refine the
                closest point after the first search.
        """
        path = NumPyWaypointsPath.create(
            points=np.asarray(points), path_length=path_length
        )

        return JaxWaypointsPath(
            reference_points=jnp.asarray(path.reference_points),
            coefficients_x=coefficients_from(path.spline_x),
            coefficients_y=coefficients_from(path.spline_y),
            guess_samples=compute_guess_samples(
                path=path, sample_count=coarse_search_samples
            ),
            refining_iterations=refining_iterations,
            _path_length=jnp.asarray(path.path_length),
            _inner=path,
        )

    def query(
        self, parameters: JaxPathParameters | NumPyPathParameters
    ) -> JaxReferencePoints:
        parameters_array = jnp.asarray(parameters.array)

        record(
            InvalidPathParameterWarning(),
            (
                path_parameters_are_valid(
                    parameters_array, path_length=self._path_length
                ),
                parameters_array,
            ),
        )

        return JaxReferencePoints(
            query(
                parameters=parameters_array,
                reference_points=self.reference_points,
                coefficients_x=self.coefficients_x,
                coefficients_y=self.coefficients_y,
            )
        )

    def lateral(self, positions: JaxPositions) -> JaxLateralPositions:
        return JaxLateralPositions(
            compute_lateral(
                x=positions.x_array,
                y=positions.y_array,
                arc_lengths=closest_arc_lengths(
                    x=positions.x_array,
                    y=positions.y_array,
                    reference_points=self.reference_points,
                    coefficients_x=self.coefficients_x,
                    coefficients_y=self.coefficients_y,
                    guess=self.guess_samples,
                    path_length=self._path_length,
                    refining_iterations=self.refining_iterations,
                ),
                reference_points=self.reference_points,
                coefficients_x=self.coefficients_x,
                coefficients_y=self.coefficients_y,
            )
        )

    def longitudinal(self, positions: JaxPositions) -> JaxLongitudinalPositions:
        return JaxLongitudinalPositions(
            closest_arc_lengths(
                x=positions.x_array,
                y=positions.y_array,
                reference_points=self.reference_points,
                coefficients_x=self.coefficients_x,
                coefficients_y=self.coefficients_y,
                guess=self.guess_samples,
                path_length=self._path_length,
                refining_iterations=self.refining_iterations,
            )
        )

    def normal(self, parameters: JaxPathParameters | NumPyPathParameters) -> JaxNormals:
        x, y = compute_normal(
            parameters=jnp.asarray(parameters.array),
            reference_points=self.reference_points,
            coefficients_x=self.coefficients_x,
            coefficients_y=self.coefficients_y,
        )

        return JaxNormals.create(x=x, y=y)

    @property
    def end(self) -> tuple[float, float]:
        return self._inner.end

    @property
    def path_length(self) -> float:
        return self._inner.path_length

    @property
    def natural_length(self) -> float:
        return self._inner.natural_length


class InvalidPathParameterWarning:
    def receive(self, validity: tuple[BoolScalar, Float[JaxArray, "T M"]], /) -> None:
        jax.debug.callback(report_invalid_parameters, *validity)


def report_invalid_parameters(valid: bool, parameters: Float[JaxArray, "T M"]) -> None:
    if not valid:
        print(f"Path parameters out of bounds. Got: {parameters}")


def coefficients_from(spline: CubicSpline) -> Float[JaxArray, "S 4"]:
    # NOTE: SciPy stores the coefficients of each segment in descending powers, and
    # `evaluate` expects the coefficients in ascending powers.
    return jnp.asarray(spline.c.T[:, ::-1])


def compute_guess_samples(
    path: NumPyWaypointsPath, *, sample_count: int
) -> GuessSamples:
    sample_s = np.linspace(0, path.path_length, sample_count)
    sample_x = path.spline_x(sample_s)
    sample_y = path.spline_y(sample_s)

    return GuessSamples(
        x=jnp.asarray(sample_x),
        y=jnp.asarray(sample_y),
        arc_lengths=jnp.asarray(sample_s),
    )


@jax.jit
@jaxtyped
def path_parameters_are_valid(
    path_parameters: Float[JaxArray, "T M"], *, path_length: Scalar
) -> BoolScalar:
    return jnp.all((0.0 <= path_parameters) & (path_parameters <= path_length))


@jax.jit
@jaxtyped
def query(
    parameters: Float[JaxArray, "T M"],
    *,
    reference_points: Float[JaxArray, " N"],
    coefficients_x: Float[JaxArray, "S 4"],
    coefficients_y: Float[JaxArray, "S 4"],
) -> Float[JaxArray, f"T {D_R} M"]:
    x = evaluate(parameters, reference_points, coefficients_x)
    y = evaluate(parameters, reference_points, coefficients_y)

    dx_ds = evaluate_derivative(parameters, reference_points, coefficients_x)
    dy_ds = evaluate_derivative(parameters, reference_points, coefficients_y)
    heading = jnp.arctan2(dy_ds, dx_ds)

    return jnp.stack([x, y, heading], axis=1)


@jax.jit
@jaxtyped
def evaluate(
    parameters: Float[JaxArray, "T M"],
    reference_points: Float[JaxArray, " N"],
    coefficients: Float[JaxArray, "S 4"],
) -> Float[JaxArray, "T M"]:
    num_segments = len(coefficients)
    segment_indices = jnp.clip(
        jnp.searchsorted(reference_points[1:], parameters, side="right"),
        0,
        num_segments - 1,
    )
    segment_starts = reference_points[segment_indices]
    t = parameters - segment_starts

    segment_coefficients = coefficients[segment_indices]
    a, b, c, d = (
        segment_coefficients[..., 0],
        segment_coefficients[..., 1],
        segment_coefficients[..., 2],
        segment_coefficients[..., 3],
    )

    return a + b * t + c * t**2 + d * t**3


@jax.jit
@jaxtyped
def evaluate_derivative(
    parameters: Float[JaxArray, "T M"],
    reference_points: Float[JaxArray, " N"],
    coefficients: Float[JaxArray, "S 4"],
) -> Float[JaxArray, "T M"]:
    num_segments = len(coefficients)
    segment_indices = jnp.clip(
        jnp.searchsorted(reference_points[1:], parameters, side="right"),
        0,
        num_segments - 1,
    )
    segment_starts = reference_points[segment_indices]
    t = parameters - segment_starts

    segment_coefficients = coefficients[segment_indices]
    b = segment_coefficients[..., 1]
    c = segment_coefficients[..., 2]
    d = segment_coefficients[..., 3]

    return b + 2 * c * t + 3 * d * t**2


@jax.jit
@jaxtyped
def evaluate_second_derivative(
    parameters: Float[JaxArray, "T M"],
    reference_points: Float[JaxArray, " N"],
    coefficients: Float[JaxArray, "S 4"],
) -> Float[JaxArray, "T M"]:
    num_segments = len(coefficients)
    segment_indices = jnp.clip(
        jnp.searchsorted(reference_points[1:], parameters, side="right"),
        0,
        num_segments - 1,
    )
    segment_starts = reference_points[segment_indices]
    t = parameters - segment_starts

    segment_coefficients = coefficients[segment_indices]
    c = segment_coefficients[..., 2]
    d = segment_coefficients[..., 3]

    return 2 * c + 6 * d * t


@jax.jit(static_argnames=("refining_iterations",))
@jaxtyped
def closest_arc_lengths(
    *,
    x: Float[JaxArray, "T M"],
    y: Float[JaxArray, "T M"],
    reference_points: Float[JaxArray, " N"],
    coefficients_x: Float[JaxArray, "S 4"],
    coefficients_y: Float[JaxArray, "S 4"],
    guess: GuessSamples,
    path_length: Scalar,
    refining_iterations: int,
) -> Float[JaxArray, "T M"]:
    return refine_newton(
        arc_lengths=nearest_sample(x=x, y=y, guess=guess),
        x=x,
        y=y,
        reference_points=reference_points,
        coefficients_x=coefficients_x,
        coefficients_y=coefficients_y,
        path_length=path_length,
        iterations=refining_iterations,
    )


@jax.jit
@jaxtyped
def nearest_sample(
    *,
    x: Float[JaxArray, "T M"],
    y: Float[JaxArray, "T M"],
    guess: GuessSamples,
) -> Float[JaxArray, "T M"]:
    diff_x = guess.x[:, None, None] - x[None, :, :]
    diff_y = guess.y[:, None, None] - y[None, :, :]
    distances_sq = diff_x**2 + diff_y**2

    nearest_idx = jnp.argmin(distances_sq, axis=0)
    return guess.arc_lengths[nearest_idx]


@jax.jit(static_argnames=("iterations",))
@jaxtyped
def refine_newton(
    *,
    arc_lengths: Float[JaxArray, "T M"],
    x: Float[JaxArray, "T M"],
    y: Float[JaxArray, "T M"],
    reference_points: Float[JaxArray, " N"],
    coefficients_x: Float[JaxArray, "S 4"],
    coefficients_y: Float[JaxArray, "S 4"],
    path_length: Scalar,
    iterations: int,
) -> Float[JaxArray, "T M"]:
    def newton_step(
        s: Float[JaxArray, "T M"], _: None
    ) -> tuple[Float[JaxArray, "T M"], None]:
        cx = evaluate(s, reference_points, coefficients_x)
        cy = evaluate(s, reference_points, coefficients_y)

        dx = evaluate_derivative(s, reference_points, coefficients_x)
        dy = evaluate_derivative(s, reference_points, coefficients_y)

        ddx = evaluate_second_derivative(s, reference_points, coefficients_x)
        ddy = evaluate_second_derivative(s, reference_points, coefficients_y)

        # f(s) = (p - c(s)) · c'(s) = 0  (orthogonality condition)
        f = (x - cx) * dx + (y - cy) * dy

        # f'(s) = -|c'(s)|² + (p - c(s)) · c''(s)
        f_prime = -(dx**2 + dy**2) + (x - cx) * ddx + (y - cy) * ddy

        s_new = s - f / f_prime
        s_new = jnp.clip(s_new, 0.0, path_length)

        return s_new, None

    refined, _ = jax.lax.scan(newton_step, arc_lengths, None, length=iterations)
    return refined


@jax.jit
@jaxtyped
def compute_lateral(
    *,
    x: Float[JaxArray, "T M"],
    y: Float[JaxArray, "T M"],
    arc_lengths: Float[JaxArray, "T M"],
    reference_points: Float[JaxArray, " N"],
    coefficients_x: Float[JaxArray, "S 4"],
    coefficients_y: Float[JaxArray, "S 4"],
) -> Float[JaxArray, "T M"]:
    closest_x = evaluate(arc_lengths, reference_points, coefficients_x)
    closest_y = evaluate(arc_lengths, reference_points, coefficients_y)

    dx_ds = evaluate_derivative(arc_lengths, reference_points, coefficients_x)
    dy_ds = evaluate_derivative(arc_lengths, reference_points, coefficients_y)
    tangent_norm = jnp.sqrt(dx_ds**2 + dy_ds**2)

    diff_x = x - closest_x
    diff_y = y - closest_y

    # NOTE: The cross product with the tangent is positive for positions to the right of
    # the path and negative for positions to the left.
    lateral = (diff_x * dy_ds - diff_y * dx_ds) / tangent_norm

    return lateral


@jax.jit
@jaxtyped
def compute_normal(
    parameters: Float[JaxArray, "T M"],
    *,
    reference_points: Float[JaxArray, " N"],
    coefficients_x: Float[JaxArray, "S 4"],
    coefficients_y: Float[JaxArray, "S 4"],
) -> tuple[Float[JaxArray, "T M"], Float[JaxArray, "T M"]]:
    dx_ds = evaluate_derivative(parameters, reference_points, coefficients_x)
    dy_ds = evaluate_derivative(parameters, reference_points, coefficients_y)
    norm = jnp.sqrt(dx_ds**2 + dy_ds**2)

    normal_x = dy_ds / norm
    normal_y = -dx_ds / norm

    return normal_x, normal_y
