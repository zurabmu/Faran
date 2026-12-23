# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `extract.planar` in `faran.numpy` and `faran.jax`, with extractors for states and obstacles with planar poses: `positions`, `headings`, `obstacle_positions`, `sampled_obstacle_positions` and `sampled_obstacle_headings`. They replace the position extractors that had to be written for obstacle avoidance.
- `model.bicycle.obstacle_prediction` and `model.unicycle.obstacle_prediction`, which create planar pose predictions from the obstacle states that the model predicts. They replace the prediction creators that had to be written for obstacle avoidance.
- `costs.goal`, a cost on the squared distance to a goal position given as `PlanarPoint.of(x=..., y=...)`, with an extra weight at the last time step.
- `collectors.samples`, which collects the control input batch that a sampler draws in each planner step. It also works inside the compiled JAX planner step.
- `collectors.rollouts`, which collects the rollouts of each planner step. It simulates them from the samples that `collectors.samples` collected when they are read.
- Real-time visualization in `faran-visualizer`. A visualization is a stream of frames that may never end: `frames.of` provides the frames of a finished run, `frames.empty()` provides frames that show only the background, and a running simulation writes its frames to `frames.stream()`, and the stream closes when the `with` block of the stream ends. `view=True` in `configure`, `SimulationVisualizer.create` or `MpccVisualizer.create` opens the renderer's viewer, which shows every frame as it is provided.
- `step(index)` on simple and augmented state sequences, which returns the state at a time step, as on bicycle and unicycle state sequences.
- `CanvasRenderer(browser=..., connection=...)` opens its viewers through a `Browser` and a `Connection`. The default connection, `connection.served(server=..., buffered_frames=...)`, serves the live viewer through a `Server`. By default, the server runs on the computer that runs the renderer. A browser that connects late receives at most the latest `buffered_frames` frames.
- `connection.forwarding(send=...)` passes a visualization to `send` while the simulation runs, and `CanvasRenderer.live()` returns a viewer of the forwarded frames, for example for a website that runs a simulation in Pyodide. With `smoothing=True`, the renderings in the viewer move smoothly from one frame to the next, and with `legend=False`, the viewer shows no legend.
- `CanvasRenderer.data(visualization)` returns the visualization data of a saved canvas visualization, and `CanvasRenderer.data_from_parts(parts)` returns the visualization data of the parts that a forwarding connection sends. Renderings are returned without labels, since labels are not encoded.
- `VisualizationDescription(region=region.fixed(...))` shows a fixed region of the scene instead of every rendering, in every renderer.
- `CanvasRenderer.page(visualization)` returns an HTML page that plays a canvas visualization, and `faran-visualizer export` exports each visualization file as such a page. By default the canvas engine is included in each page. A page made with `engine=engine.linked(url=...)`, or exported with `--engine-url`, loads the engine from that URL. `CanvasRenderer.save_engine(directory)` and `faran-visualizer engine` save the engine file.
- `CanvasRenderer.page(visualization, controls=False)` and `faran-visualizer export --no-controls` export a page without player controls. A website that shows an exported page in a frame can control the playback of the page with messages, which the visualizer guide describes.
- `trajectory.planar.pose` in `faran.numpy` and `faran.jax`, with trajectories of planar poses over time: `constant`, `circle`, `minimum_jerk`, `sinusoid` and `sum`. The factories take poses as `PlanarPose.of(x=..., y=..., angle=...)`. The circle takes its center as `PlanarPoint.of(x=..., y=...)`, and the sinusoid takes its amplitudes as `PlanarAmplitude.of(x=..., y=..., angle=...)`. `PlanarPoint.of` also takes an array of x and y, and `PlanarPose.origin()` and `PlanarPoint.origin()` are at the origin. Querying a pose trajectory at given times returns a `PlanarPoseReference`. The poses, velocities and accelerations of a reference each have `x()`, `y()` and `angle()` coordinates.
- `costs.tracking.planar_pose`, which penalizes the deviation of a planar frame from a reference pose, velocity and acceleration, with a tolerance on the position. The weights are given as dictionaries, such as `position_weights={"along": ..., "across": ...}` and `velocity_weights={"x": ..., "y": ..., "angle": ...}`, and a weight left out is zero. `costs.tracking.reference.external` holds a reference that the caller can replace between planner steps, also for the compiled JAX planner step. `types.planar_pose_reference` creates a reference from `types.planar_pose_coordinates`, and the pose trajectories return references.
- `extract.serial.frame`, which extracts the pose and velocity of a point on a link of a serial chain for the planar pose tracking cost.
- `metrics.planar_pose_tracking_error`, which measures the distance between a tracked planar frame and the trajectory that the frame tracks at each time step, and returns the pose of the trajectory at each time step. The frame can be any `PlanarFramePoseExtractor`, such as one from `extract.serial.frame`.
- `velocity(states, link=...)` on serial chain models, and a `point` on the link, as a `PlanarPoint`, for `pose` and `velocity`.
- `split(*descriptions)` on serial chain models, which splits a chain into subchains. `model.serial.split.at(joint=..., tip_wrench=..., mount_motion=...)` describes one split, with the tip wrench of the subchain that ends at the joint and the motion of the mount of the subchain that starts at the joint. For joint k, the mount is link k of the chain. The descriptions can be given in any order. `split` returns a splitter, which holds the subchains and splits states of the chain into states of the subchains, and a combiner, which combines inputs of the subchains into inputs of the chain.
- `retention.last(steps=...)` decides which frames a visualization keeps. The default keeps the last 1000 frames, and the file is written while the run goes on.
- `extract.mpcc.path_parameters` in `faran.numpy` and `faran.jax`, which extracts the path parameters of the states of a planner created with `mppi.mpcc`. `of_state(state)` returns the path parameter of a single state.
- `extract.planar.obstacle_position_covariances` in `faran.numpy` and `faran.jax`, which extracts the covariances of the x and y coordinates of planar obstacle poses.
- `types.serial.wrench_sequence.constant(horizon=..., wrench=...)`, which creates a wrench sequence with the same `PlanarWrench` at every time step. The default wrench is zero.
- `types.serial.motion.at_rest(horizon=..., pose=...)` takes the pose at which the link is at rest. The default pose is the origin.
- `sequence` and `state` on the `pose`, `velocity`, `energy` and `momentum` of serial chain models. `sequence` takes a state sequence, and `state` takes a single state. For example, `model.pose.sequence(states, link=...)` returns `PlanarPoseCoordinates`, and `model.pose.state(state, link=...)` returns a `PlanarPose`. Calls with a state batch, such as `model.pose(states, link=...)`, work as before.
- A page of the API reference for the serial chain model. The metrics pages describe the energy and momentum metrics.
- `equilibrium_inputs(state, horizon=...)` on serial chain models, which returns the joint efforts that hold the chain at rest at the positions of the state.
- A `retention` for every collector, which determines which steps the collector retains. A collector created with `retention=collectors.retention.last(steps=...)` retains only the items of the last steps. By default, a collector retains every step, as with `collectors.retention.every_step()`. Every collector of a registry must have the same retention. A metric registry measures its metrics before a collector discards steps, so the results of the metrics cover every collected step. `metrics.registry` raises `DiscardedStepsError` when a collector already discarded a step. A custom retention implements `Retention`, whose `add` returns a `RetentionUpdate` with the retained and the discarded items.
- `model.serial.mount.moving(motion=..., point=...)` takes the point on the mount at which `motion` provides the motion of the mount. The point is a `PlanarPoint` in the frame of the mount. `model.serial.split.at(..., mount_point=...)` takes the point for the mount of the subchain that starts at the joint. The default point is the origin of the frame of the mount.
- `costs.tracking.reference.following(trajectory, horizon=..., time=...)`, which provides the reference of a pose trajectory at the end of each time step of the planning horizon. `start_at(step=...)` sets the first step of the horizon, also for the compiled JAX planner step. Before the first call, the horizon starts at step 0. The protocol of the provider is `FollowingPoseReference`.
- `model.serial.mount.motion.following(trajectory, horizon=..., time=...)`, which provides a mount motion that follows a pose trajectory, for example for a moving mount. As with the following reference, `start_at(step=...)` sets the first step of the horizon. The velocity at the end of each time step is the velocity of the trajectory. The protocol of the provider is `types.serial.FollowingMountMotion`.
- `PlanarWrench`, a planar wrench in N and N m, created with `PlanarWrench.of(force_x=..., force_y=..., moment=...)` or `PlanarWrench.zero()`. Elements that are not given to `of` are zero.
- `joint_wrench(inputs, initial_state, joint=k)` on serial chain models, which simulates only the first input and returns the wrench that link k + 1 exerts on link k as a `PlanarWrench`.
- `registry.data(start_step=...)` on collector and metric registries, which returns the data of the steps from the given step on, and `CollectorRegistry.count`, the number of steps that every collector collected. `data(start_step=...)` raises `DiscardedStepsError` when a collector already discarded the step.
- `metrics.prefixed(namespace, metric)`, which prefixes the name of a metric with a namespace, so that metrics of the same kind, such as two planar pose tracking error metrics, can be in one registry.
- `collectors.states.model.decorating(model, ...)`, which decorates a dynamical model and collects the state that each step of the model starts from, under the same key as `collectors.states.planner.decorating(planner, ...)`.
- `positions()` on `PlanarPoseCoordinates`, `PlanarFramePoses` and `SerialPoses`, which returns the x and y coordinates of the poses in one array.
- `ilqr.base`, which creates an iLQR planner. Each planner step improves the nominal control input sequence with a fixed number of iLQR iterations. The debug data of the returned `IlqrControl` holds the cost of each time step before the first iteration and after each iteration.
- `ilqr.regularization.adaptive` and `ilqr.line_search.parallel`, which create the default regularization and line search of an iLQR planner, and `ilqr.derivatives.central_differences` in `faran.numpy` and `ilqr.derivatives.automatic` in `faran.jax`, which create the default derivative providers. `ilqr.base` also takes other implementations of the protocols, such as `NumPyIlqrLineSearch` or `JaxIlqrDerivativeProvider`, in place of the defaults.
- `transition(horizon=...)` on the bicycle, unicycle, integrator and serial chain models, which returns the transition function of the model. The transition function simulates a single time step of the horizon.
- The planner state, control and trajectory collectors decorate any `Planner`, including an iLQR planner.

### Changed

- **Breaking:** `collectors.states.decorating(planner, ...)` is now `collectors.states.planner.decorating(planner, ...)`, next to `collectors.states.model.decorating(model, ...)`. `StateCollector` is now `PlannerStateCollector`.
- **Breaking:** `data` on collector and metric registries is a method. The data that `registry.data` returned is now returned by `registry.data()`. Calls with an accessor, such as `registry.data(access.states.require())`, work as before.
- **Breaking:** The first parameter of `decorating` of the planner state, control and trajectory collectors is named `planner` instead of `mppi`. The last type parameter of these collectors is the type of the control that the planner returns instead of the type of the MPPI weights.
- **Breaking:** Reference paths are named paths instead of trajectories, because they are parameterized by arc length and not by time. The `trajectory` factory is now `path`, so `trajectory.line(...)` and `trajectory.waypoints(...)` are now `path.line(...)` and `path.waypoints(...)`. The protocol `Trajectory` is now `Path`, and `NumPyLineTrajectory`, `NumPyWaypointsTrajectory`, `JaxLineTrajectory` and `JaxWaypointsTrajectory` are now `NumPyLinePath`, `NumPyWaypointsPath`, `JaxLinePath` and `JaxWaypointsPath`.
- **Breaking:** The obstacle pose types are named for planar poses instead of 2D poses. For example, `Obstacle2dPoses` is now `PlanarObstaclePoses`, and `types.obstacle_2d_poses` is now `types.planar_obstacle_poses`.
- **Breaking:** `VisualizationDescription` takes `frames` instead of `step_count` and `at_step`. Each `VisualizationDescription.Frame` holds the renderings and samples of one step. `Plot.Line`, `Plot.Band`, `Plot.Bound` and `Info` no longer hold arrays, and `Plot.line` is removed.
- **Breaking:** `MpccVisualizationDescription` replaces `MpccSimulationResult`. It holds what stays the same for the whole run and one `MpccVisualizationDescription.Frame` per step.
- **Breaking:** `MpccVisualizationDescription.plots` chooses the MPCC plots and adds others, instead of `MpccVisualizer.create(plots=...)`. `MpccPlots.default` holds the default plots. The risk plot is no longer shown by default: add `plots.risk` when the frames have a control and a risk.
- **Breaking:** `VisualizationDescription` and `VisualizationData` take the `Time` of the simulation as `time` instead of `time_step`, so that a step always means the index.
- **Breaking:** canvas visualizations are JSON lines: the visualization data without its frames, then one line per frame.
- Canvas pages no longer paint a dark background behind the player. A page in a frame with a transparent theme background shows the website behind the page.
- **Breaking:** `Encoder.encode_frame` takes the visualization data of the frame. The canvas engine exports `decode.data` and `player.mount` instead of `animationFrom` and `mountAnimation`.
- **Breaking:** The serial chain providers whose value is replaced between planner steps are named external instead of stored, like `costs.tracking.reference.external`. `model.serial.provider.stored_tip_wrench` and `stored_motion` are now `external_tip_wrench` and `external_motion`, and `types.serial.StoredTipWrench` and `StoredMotion` are now `ExternalTipWrench` and `ExternalMountMotion`.
- **Breaking:** `MpccVisualizationDescription` takes extractors for the values that depend on the layout of the states, instead of reading them by index. `path_parameter` extracts the path parameter of an ego state, such as `extract.mpcc.path_parameters().of_state`, and is required. `forecast_positions` and `forecast_position_covariances` extract the positions and their covariances from a forecast, such as `extract.planar.obstacle_positions().of_states` and `extract.planar.obstacle_position_covariances()`. The `forecast` of a frame can then be of any type that the extractors accept. `ObstacleStates`, `ObstacleStateValues` and `ObstacleCovariances` are removed from `faran_visualizer`.
- **Breaking:** `joint_wrenches(joint=k)` on serial chain models returns the wrench that link k + 1 exerts on link k, instead of the wrench that link k exerts on link k + 1. At a split joint, the wrench is the tip wrench of the subchain that ends at the joint.
- **Breaking:** Collectors are read with `head(steps=...)`, `tail(steps=...)` and `latest()` instead of `collected(take=...)`. `collected(take=n)` is now `head(steps=n)`, and `collected(take=collector.count)[-1]` is now `latest()`. `faran.collectors` exports the `Collector` protocol. A class that implements the protocol implements `items(steps=...)`, `head(steps=...)`, `tail(steps=...)`, `latest()`, `on_discarding(callback)`, `retained_steps` and `retention` instead of `collected(take=...)`.
- **Breaking:** Components that depend on time take a time configuration as `time` instead of a `time_step_size`. `types.time(step_size=...)` in `faran.numpy` and `faran.jax` creates the time configuration, which is then passed to every component, such as `model.bicycle.dynamical(time=time, ...)`, `costs.tracking.progress(time=time, ...)` and `metrics.task_completion(time=time, ...)`. `mppi.mpcc` takes the `time` of its model. `time.at(steps)` returns the time of each step, as a float for an int step and as a NumPy array for an array of steps. The `JaxTime` of `faran.jax` also has `step_size_scalar`, the step size as a JAX scalar, and its `at` returns a JAX array of the same shape for JAX steps. Dynamical models no longer have a `time_step_size` property, so `AugmentedModel` no longer checks that its models have the same time step size. `with_time_step_size` on obstacle simulators is now `with_time`.
- **Breaking:** The temperature of an MPPI planner is passed when the planner is created, instead of to every call of `step`. `mppi.base`, `mppi.augmented` and `mppi.mpcc` require a `TemperatureProvider` as `temperature`, for example `temperature.constant(50.0)` from `faran.numpy` or `faran.jax`. The JAX planners require a `JaxTemperatureProvider`, which also provides the temperature as a JAX scalar in `temperature_scalar`. `step` takes only `nominal_input` and `initial_state`.
- **Breaking:** The serial chain providers are grouped under the mount and the tip, and `model.serial.provider` is removed. `model.serial.provider.external_motion` is now `model.serial.mount.motion.external`, and `model.serial.provider.external_tip_wrench` is now `model.serial.tip.wrench.external`. `model.serial.tip_wrench.none()` and `model.serial.tip_wrench.provided(...)` are now `model.serial.tip.free()` and `model.serial.tip.loaded(...)`, like `model.serial.mount.fixed()` and `model.serial.mount.moving(...)`, and the `tip_wrench` of `model.serial.dynamical` is now `tip`, like `mount`. `model.serial.tip.loaded` takes the provider as `wrench=`, like the `motion=` of `model.serial.mount.moving`. `NumPySerialNoTipWrench` and `NumPySerialProvidedTipWrench` are now `NumPySerialFreeTip` and `NumPySerialLoadedTip`, and likewise for JAX.
- **Breaking:** A metric implements `measure(data)` and `result(measurements)` instead of `compute(data)`, and the `Metric` protocol takes the type of the measurements and the type of the result. `measure` returns `Measurements` of each step of the data, and `result` builds the result from the measurements of all steps so far. `MetricRegistry.get` measures only the steps collected since the previous call for the metric, so that reading a metric after every step no longer computes the metric again over all collected steps.
- **Breaking:** `SimulationData.create(data, steps=...)` takes the step of each item of the data, which `SimulationData.steps` returns as an array.
- `metrics.registry` raises `DuplicateMetricNameError` when several metrics have the same name. Before, the registry kept only the last of these metrics.

### Fixed

- The Gaussian and Halton sampler factories losing the type of the control input batch they create in type checking.
- The replays on the documentation site failing to load, because the `.rrd` files of the replays were not built for the deployed site.
- The values that the collectors of a JAX planner collected, such as the samples of every step, staying in memory after the planner was no longer used.
- The gradients of the JAX planar pose tracking cost and of the JAX circle distance being NaN where the tracked frame is at its reference position, or where an ego circle and an obstacle circle have the same center.
- `distance.sat` returning the smallest of the gaps between the projections onto the separating axes. The SAT distance is now the largest gap, which is the closest lower bound on the distance between two polygons.

## [0.4.0] — 2026-11-26

### Added

- A preference cost component that can be used to incorporate arbitrary heuristics for trajectory selection.
- Design guidelines for developers to provide more details on the testing philosophy.
- `faran.jax.register` and `faran.pytree` for compiling your own functions that use JAX components using Flax.
- Support for using the NumPy backend without JAX installed, which also makes Faran usable in Pyodide.
- `Scene`, `render` and `Info` for visualizing any simulation, not only vehicles on a road. A scene describes the renderings of each step, the plots and the info table, and `SimulationVisualizer` saves it as a visualization.
- `MpccVisualizer.create(plots=...)` for choosing the plots to include in the visualization of the simulation.
- `Theme` for the colors of a visualization. Pass it to `configure`, or the specific visualizer.
- `CanvasRenderer`, a renderer for `faran-visualizer` that saves visualizations as `<key>.json` and draws them in the browser with a canvas engine. Choose a renderer with `configure(renderer=...)`, `SimulationVisualizer.create(renderer=...)` or `MpccVisualizer.create(renderer=...)`, when generating a visualization. `view` and `show` pick the right renderer automatically.

### Changed

- The step function of the MPPI planner for the JAX backend can be compiled as a single graph. This makes one step of the JAX implementation about 50% faster.
- **Breaking:** JAX, Equinox and Flax are no longer installed by default. Install `faran[jax]` (or `faran[cuda]`) to use the JAX backend.
- **Breaking:** `faran-visualizer` no longer generates standalone HTML files and only generates a JSON file. To view the visualization, use `faran-visualizer view <key>.json`.
- **Breaking:** `faran-visualizer` has a new plots API. Plots are passed as `plots` instead of `additional_plots`, and `Plot` replaces `Plot.Additional`. A `Plot` has any number of lines, bands and bounds, `Plot.line` creates a plot with one line, and `Plot.Chart` renders several plots in one chart with a shared y axis.
- The lag error and risk plots of `MpccVisualizer` take their line and band colors from the theme instead of fixed colors.
- **Breaking:** `SimulationVisualizer` takes a `Scene` instead of a `Visualizable.SimulationResult`. Use `MpccSimulationResult` for MPCC simulations, or describe a `Scene` for anything else. `MpccVisualizer.extract` is renamed to `scene_of` and returns that `Scene`, and `SimulationVisualizer` saves to `simulation/` by default instead of `mpcc-simulation/`.
- The MPCC plan is drawn dashed and the reference path dotted in visualizations.
- The documentation site has a new design, code snippets that run in the browser, and rewritten guide and API reference pages.
- **Breaking:** Collectors are now backend-specific. Import them from `faran.numpy` or `faran.jax` (e.g. `from faran.jax import collectors`) instead of from `faran` directly.

### Fixed

- Overly strict typing for obstacle state covariances.
- Hungarian obstacle assignment unable to handle NaN values in the obstacles states for the current time step.
- `faran-visualizer` failing to import on Python 3.14, because `aiopath` does not support it. The project was switched to `anyio`.
- `MpccSimulationResult` rejecting JAX arrays for tracking errors and obstacle states in type checking.

## [0.3.1] — 2026-03-21

### Changed

- Minor readability improvements in the documentation.

### Fixed

- Fixed reduction on non-aligned axes causing XLA compilation to be very long.

## [0.3.0] — 2026-03-15

### Added

- `py.typed` markers for PEP 561 compliance
- Static factory methods for noise covariance bounds

### Changed

- Refined trajectory and sampler APIs for consistency
- Improved additional plot responsiveness in the visualizer
- Partially reworked documentation structure

## [0.2.10] — 2026-03-13

### Changed

- Improved noise covariance clamping logic; added support for specifying a noise ceiling

## [0.2.9] — 2026-03-13

### Added

- Visualizer support for rendering noisy obstacle observations

## [0.2.8] — 2026-03-12

### Fixed

- Adaptive noise filter crashing when obstacle states are missing

## [0.2.7] — 2026-03-12

### Changed

- Moved `NoisyObstacleStateObserver` construction into the factory namespace

## [0.2.6] — 2026-03-11

### Added

- `rear_axle_distance` parameter to kinematic bicycle model for arbitrary reference points

### Fixed

- Collision cost `weight` is now applied after risk metric evaluation, not inside it

## [0.2.5] — 2026-02-22

### Added

- Heading orientation support in the Hungarian algorithm obstacle ID assignment

## [0.2.4] — 2026-02-22

### Changed

- JAX Kalman filter update step switched to Joseph form for better numerical stability

## [0.2.3] — 2026-02-21

### Changed

- Project renamed to **Faran**

## [0.2.2] — 2026-02-19

### Added

- Test suite for visualizer geometry computations
- Automatic Jupyter notebook generation and upload in CI

## [0.2.1] — 2026-02-18

### Added

- State estimators: Kalman Filter, Extended KF, and Unscented KF for obstacle tracking
- Finite difference state estimators for noise-free scenarios
- Adaptive process and observation noise estimation (Mohamed & Schwarz 1999)

### Changed

- Reworked obstacle motion prediction API; estimator and model are now separate

## [0.2.0] — 2026-02-04

### Added

- Unicycle dynamics model (3-state: x, y, θ) with speed and angular velocity inputs
- Unicycle obstacle model for motion prediction
- Highway scenario integration test

### Changed

- Redesigned obstacle state and pose API for clarity

## [0.1.15] — 2026-01-17

### Added

- SAT (Separating Axis Theorem) based polygon distance extractor
- Halton quasi-random spline sampler for temporally smooth, low-discrepancy perturbations
- Piecewise fixed-width boundary with arc-length breakpoints

## [0.1.14] — 2026-01-14

### Added

- Task completion metric (goal reached, time, stretch ratio, progress fraction)
- Constraint violation metric (boundary and input limit violations)
- Comfort metric (jerk, lateral acceleration, smoothness)

## [0.1.11] — 2026-01-12

### Added

- Fixed-width corridor boundary cost with symmetric and asymmetric half-widths
- Boundary trace in the visualizer

## [0.1.6] — 2026-01-05

### Added

- Control effort cost (input magnitude penalty)
- Additional risk metrics from RisKit: Mean-variance, VaR, CVaR, Entropic risk

## [0.1.0] — 2026-01-03

### Added

- Initial release of Faran
- MPPI planner with NumPy and JAX backends (CPU and GPU)
- MPCC formulation: contouring, lag, and progress costs
- Kinematic bicycle model and single integrator model
- Gaussian perturbation sampler
- Collision cost with circle-to-circle distance
- Waypoint (B-spline) and line reference trajectory types
- Running obstacle history with ID tracking via Hungarian algorithm
- MPCC error and collision evaluation metrics
- Standalone HTML visualizer (`faran-visualizer`) with interactive Plotly plots

[0.4.0]: https://gitlab.com/risk-metrics/faran/-/compare/v0.3.1...v0.4.0
[0.3.1]: https://gitlab.com/risk-metrics/faran/-/compare/v0.3.0...v0.3.1
[0.3.0]: https://gitlab.com/risk-metrics/faran/-/compare/v0.2.10...v0.3.0
[0.2.10]: https://gitlab.com/risk-metrics/faran/-/compare/v0.2.9...v0.2.10
[0.2.9]: https://gitlab.com/risk-metrics/faran/-/compare/v0.2.8...v0.2.9
[0.2.8]: https://gitlab.com/risk-metrics/faran/-/compare/v0.2.7...v0.2.8
[0.2.7]: https://gitlab.com/risk-metrics/faran/-/compare/v0.2.6...v0.2.7
[0.2.6]: https://gitlab.com/risk-metrics/faran/-/compare/v0.2.5...v0.2.6
[0.2.5]: https://gitlab.com/risk-metrics/faran/-/compare/v0.2.4...v0.2.5
[0.2.4]: https://gitlab.com/risk-metrics/faran/-/compare/v0.2.3...v0.2.4
[0.2.3]: https://gitlab.com/risk-metrics/faran/-/compare/v0.2.2...v0.2.3
[0.2.2]: https://gitlab.com/risk-metrics/faran/-/compare/v0.2.1...v0.2.2
[0.2.1]: https://gitlab.com/risk-metrics/faran/-/compare/v0.2.0...v0.2.1
[0.2.0]: https://gitlab.com/risk-metrics/faran/-/compare/v0.1.17...v0.2.0
[0.1.15]: https://gitlab.com/risk-metrics/faran/-/compare/v0.1.11...v0.1.15
[0.1.14]: https://gitlab.com/risk-metrics/faran/-/compare/v0.1.11...v0.1.14
[0.1.11]: https://gitlab.com/risk-metrics/faran/-/compare/v0.1.6...v0.1.11
[0.1.6]: https://gitlab.com/risk-metrics/faran/-/compare/v0.1.0...v0.1.6
[0.1.0]: https://gitlab.com/risk-metrics/faran/-/tags/v0.1.0
