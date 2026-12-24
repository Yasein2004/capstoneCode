"""The per-step reward that every logged and displayed episode reward in this project adds up, and the
percentage of ripe fruit picked (picked_percent).

Convention (DrQ-v2, Yarats et al. 2021, Sec. 4.1 and its train.py; DrM, Xu et al. 2024, and its own
DrM/train_dmc.py and train_mw.py): the episode reward is the undiscounted sum of the environment's
per-step reward over an episode, plotted against environment steps, with the success rate as the
headline metric for manipulation. Those benchmarks' rewards have no shaping added for training.

This project's potential modes add potential-based shaping to every step,

    r_t = task_t + F_t,    F_t = gamma_s * Phi(s_{t+1}) - Phi(s_t),

as r_red, r_alignment and r_in_box (r_shaping in hybrid mode; Phi is rebased when a fruit is
removed). F is a training aid, and summed without a discount it does not cancel: it leaves
(1 - gamma_s) * (-Phi) per step, a bonus for staying far from the fruit (+0.8 * min(d + rho) per
step in potential_v3/v3ve), plus the start and end potentials. Removing only the part that is
potential-based in the agent's discount would keep (gamma_s - gamma) * Phi(s') per step, but an
undiscounted sum weights that ~H * (1 - gamma) times more than the agent does, and in hybrid mode
it ranks waiting above finishing. So, like the papers, the episode reward sums the reward without
its shaping:

    task_reward_t = r_t - F_t

picks, the close bonus, contact / displacement / unripe penalties, action costs and the per-step
cost, with the weights of the run's reward mode. It does not depend on the discount. In modes
without potential shaping (dense, staged) F = 0 and task_reward is the environment reward.

This is only what is logged and shown: the agent still learns from r_t as env.step returns it
(replay stores reward * reward_scale, shaping included), and batch_reward / critic_target_q are
on that scale. The environment reports F_t of each step as info["shaping"] (and the potentials
before and after the step as info["shaping_phi_prev"] / ["shaping_phi_next"]); a missing key
counts as 0.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

# A version token, written into the trainer's evaluation protocol, best.json and summaries, so a
# score summed this way is never compared with one summed differently (before: the raw reward).
EPISODE_REWARD_DEFINITION = "task_reward_sum_v1"


def task_reward(reward: float, info: Mapping) -> float:
    """One step's environment reward without its potential-based shaping (info["shaping"])."""
    return float(reward) - float(info.get("shaping", 0.0))


def picked_percent(picked: float, present: float) -> float:
    """Ripe fruit picked in % of the ripe fruit that the scenes had at their start; nan without any. For several
    scenes, give the sums over all of them: the mean of the scenes' own percentages is another number.

    It stands beside the success, which asks for every ripe fruit of a scene. Harvesting papers call it harvest
    success (Bac et al. 2014, J. Field Robotics 31(6), 888-911)."""
    return 100.0 * picked / present if present else math.nan
