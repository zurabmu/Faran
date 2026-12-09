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

The closest point on the path is first guessed from a coarse set of samples, which are searched with a KD-tree[@Bentley1975] in the NumPy backend. Newton's method[@Nocedal2006] then refines the guess.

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
