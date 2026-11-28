import numpy as np

from faran import Circles
from faran.numpy import distance, extract, model, obstacles, predictor, types

from .config import CONFIG
from .planner import position_extractor


def obstacle_provider(*, obstacle_count: int):
    """Tracks observed obstacles and predicts their motion over the horizon."""
    return obstacles.provider.predicting(
        predictor=predictor.curvilinear(
            horizon=CONFIG.horizon,
            model=model.bicycle.obstacle(
                time_step_size=CONFIG.time_step_size, wheelbase=CONFIG.wheelbase
            ),
            estimator=model.bicycle.estimator.finite_difference(
                time_step_size=CONFIG.time_step_size, wheelbase=CONFIG.wheelbase
            ),
            prediction=model.bicycle.obstacle_prediction(),
        ),
        history=types.obstacle_states_running_history.empty(
            creator=types.planar_obstacle_poses,
            horizon=2,
            obstacle_count=obstacle_count,
        ),
        id_assignment=obstacles.id_assignment.hungarian(
            position_extractor=extract.planar.obstacle_positions(),
            cutoff=10.0,
        ),
    )


def circle_distance():
    """Distance between the vehicle and the obstacles, each covered by the same circles."""
    circles = Circles(
        origins=np.array([(offset, 0.0) for offset in CONFIG.circle_offsets]),
        radii=np.full(len(CONFIG.circle_offsets), CONFIG.circle_radius),
    )
    return distance.circles(
        ego=circles,
        obstacle=circles,
        position_extractor=position_extractor(),
        heading_extractor=extract.from_physical(extract.planar.headings()),
        obstacle_position_extractor=extract.planar.sampled_obstacle_positions(),
        obstacle_heading_extractor=extract.planar.sampled_obstacle_headings(),
    )
