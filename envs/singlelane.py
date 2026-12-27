"""Single lane change with a final straight in the adjacent lane."""

from .lane_change import LaneChangeEnv, LaneRewardWeights


class SingleLaneChangeStabilityIWDEnv(LaneChangeEnv):
    scene_label = "单移线稳定性"
    road_end_x = 70.
    lane_offset = 3.5
    transitions = ((20., 40., lane_offset),)
    lateral_limit = 2.
    heading_limit = .82
    finish_margin = 3.
    # Emphasize sideslip damping and straightening in the adjacent lane.
    reward_weights = LaneRewardWeights(
        lateral=1.5, heading=0.5, sideslip=0.35, settle_yaw_rate=0.35, settle_steer=0.25,
    )
    start_std = (.003, .002, .003, .05)
    angle_range = (.0003, .0003)
