---
reading_time: true
---

# Trajectory Planning

Motion planning, trajectory planning, trajectory optimization, path planning and optimal control are terms for similar but slightly different problems. Why is Faran called a trajectory planning library?

- **Motion planning** is a broad term for any method that generates motion for a system[@LaValle2006]. Motion planning includes methods that are not based on optimization, such as graph search algorithms (for example A*[@Hart1968]) and sampling-based planners (for example RRT[@LaValle2001]). At the moment, Faran has only planners based on optimization, and among optimization-based planners only variants of one algorithm, MPPI. Calling Faran a motion planning library would claim more than the library contains.
- **Path planning** usually means finding a geometric path from a start state to a goal state, often without considering dynamics or time. Path planning is also the first problem that a hierarchical motion planning pipeline solves, followed by trajectory planning and then trajectory tracking (low-level control)[@Paden2016]. Faran has no path planning algorithms at the moment, so "path planning library" would not be accurate either.
- **Optimal control** and **trajectory optimization** describe the same problem with a slightly different emphasis. Both terms assume a system that evolves according to some dynamics, an objective function to optimize, and possibly some constraints. Optimal control solves for the control sequence that optimizes the objective, whereas the solution of trajectory optimization is the desired sequence of states[@Betts1998]. Other libraries already solve these problems at a lower level of abstraction than Faran (for example <a href="https://github.com/casadi/casadi" target="_blank">CasADi</a>).

Strictly, **optimal control** and **trajectory optimization** describe the problem that the planners of Faran solve. Faran is not general mathematics for any domain, though. Faran has few general-purpose optimization algorithms, and instead contains the components needed to solve a real **trajectory planning** problem from start to finish, such as the navigation of a mobile robot or automated driving. Some of these components, such as motion prediction and state estimation, are not part of the optimization. The term *trajectory planning* therefore describes what Faran can be used for more accurately than the other terms, without claiming as much as *motion planning* would.

\bibliography
