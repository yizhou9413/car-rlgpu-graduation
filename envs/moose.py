"""Double lane change with a return to the original lane."""

from .lane_change import LaneChangeEnv, LaneRewardWeights


class MooseIWDEnv(LaneChangeEnv):
    scene_label = "麋鹿测试 · 双移线"
    road_end_x = 97.
    lane_offset = 3.2
    transitions = ((22., 40., lane_offset), (51., 67., -lane_offset))
    lateral_limit = 1.9
    heading_limit = .80
    finish_margin = 5.
    # Prioritize lateral accuracy through both reversals.
    reward_weights = LaneRewardWeights(
        lateral=2.0, heading=0.6, sideslip=0.25, settle_yaw_rate=0.20, settle_steer=0.15,
    )
    start_std = (.0003, .0002, .00003, .05)
    angle_range = (.000003, .00003)
    noise_scale = (
        .05, .13, .02, .02, .02, .02, .02, .02, .15, .15, .05, .01, .33,
        .02, .1, .1, .1, .1, .65, .75, .85, .95, .05, 5.85, 5.85, .05, .93, .93, .01, .01, 0., 0.,
    )
