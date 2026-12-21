---
status: draft
---

# Waypoints Path

The cumulative arc length at each waypoint is computed first. Natural cubic splines[@deBoor1978] through the waypoints then describe $x(\phi)$ and $y(\phi)$ as functions of the arc length $\phi$, and equation [](#equation-waypoints-heading) shows the heading from the tangent of the splines.

/// equation | equation-waypoints-heading

$$
\theta(\phi) = \operatorname{atan2}\!\bigl(y'(\phi),\; x'(\phi)\bigr)
$$

- $\theta(\phi)$ is the heading at arc length $\phi$.
- $x'(\phi)$ and $y'(\phi)$ are the derivatives of the spline interpolants.

///

The closest point on the path is first guessed from a coarse set of samples, which are searched with a KD-tree[@Bentley1975] in the NumPy backend. Newton's method[@Nocedal2006] then refines the guess, as algorithm [](#algorithm-closest-point) shows.

/// algorithm | algorithm-closest-point
    name: Closest point on a waypoints path

1. $\phi \gets$ the arc length of the sample closest to $\mathbf{p}$, among $S$ evenly spaced samples of the path

1. **for** $i = 1, \dots, I$

    1. $g \gets (\mathbf{p} - \mathbf{c}(\phi)) \cdot \mathbf{c}'(\phi)$

        $\mathbf{c}'(\phi)$ is the tangent of the path. The closest point is where $g$ is zero, because the vector from the closest point to $\mathbf{p}$ is orthogonal to the tangent.

    1. $g' \gets -\lVert \mathbf{c}'(\phi) \rVert^2 + (\mathbf{p} - \mathbf{c}(\phi)) \cdot \mathbf{c}''(\phi)$

        $g'$ is the derivative of $g$ with respect to $\phi$, and $\mathbf{c}''(\phi)$ is the second derivative of the path.

    1. $\phi \gets \phi - g / g'$ {NumPy}

        The arc lengths of all positions are refined together. An arc length at which $g'$ is zero stays the same.

    1. **if** $\lvert g / g' \rvert$ is below the tolerance of SciPy for every position {NumPy}

        1. **break**

    1. $\phi \gets \operatorname{clip}(\phi - g / g', 0, L)$ {JAX}

1. $\phi \gets \operatorname{clip}(\phi, 0, L)$ {NumPy}

1. **return** $\phi$

Input

- $\mathbf{p}$ is the position.
- $\mathbf{c}(\phi)$ is the position of the path at the arc length $\phi$.
- $L$ is the path length.
- $S$ is the number of samples, `coarse_search_samples`.
- $I$ is the number of iterations of Newton's method, `refining_iterations`.

Output

- $\phi$ is the arc length of the closest point.

///

## Usage

/// live | Waypoints path
    still: true

```python
--8<-- "docs/snippets/waypoints.py"
```

///

/// backends

::: faran.paths.waypoints.basic.NumPyWaypointsPath
    options:
      show_root_heading: true
      heading_level: 2
      members:
        - create
        - query

::: faran.paths.waypoints.accelerated.JaxWaypointsPath
    options:
      show_root_heading: true
      heading_level: 2
      members:
        - create
        - query

///

\bibliography
