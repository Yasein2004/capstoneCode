from __future__ import annotations
import numpy as np
from dataclasses import dataclass
import mujoco

POTENTIAL_STEM_RULES = ("nearest", "min_d_plus_rho", "min_d_plus_rho_vine_end")


@dataclass
class RewardConfig:
    reward_type: str = "dense"
    disappear_delay_steps: int = 16
    use_potential_rewards: bool = False
    shaping_gamma: float = 0.99
    reward_scales: dict | None = None
    # Which ripe stem the potential-mode alignment potential measures:
    # "nearest" - the stem nearest to the TCP (potential mode, unchanged);
    # "min_d_plus_rho" - the stem with the smallest distance + lateral offset (potential_v2),
    #   so that Phi_red + Phi_align = -min_i(d_i + rho_i) does not jump where the nearest
    #   stem changes.  min_red_dist / radial_dist always keep the nearest stem.
    # "min_d_plus_rho_vine_end" - as min_d_plus_rho, but d and rho are measured to the vine-side end of
    #   each ripe stem capsule (potential_v3ve; see _stem_vine_end): where the stem joins the vine, which
    #   on forked plants lies close to sibling stems.  Only the sum Phi_red + Phi_align moves there:
    #   min_red_dist, radial_dist and closest_red_id (and with them Phi_red, the privileged observation,
    #   r_attempt_close's 3 cm and the target_berry_grace_m test), Phi_inbox and r_green_in_box_penalty
    #   stay on the stem centres, and the pick credit (both fingers on one ripe stem, berry moved
    #   < 5 cm) is unchanged.
    potential_stem_rule: str = "nearest"
    # Contact relief of potential_v3; 0 (the default) leaves r_dist and r_col exactly as before.
    # disp_tol_m: per-fruit displacement (m) that r_dist ignores, so resting creep and a snag the
    #   plant has recovered from cost nothing:
    #   r_dist = -tanh(20 * sum_i max(0, |p_i - p_i0| - disp_tol_m) / n_fruit).
    # target_berry_grace_m: within this distance of the nearest ripe stem, finger contact with
    #   that fruit's own berry alone is not a collision (r_col only; held_fruit_ids is unchanged).
    disp_tol_m: float = 0.0
    target_berry_grace_m: float = 0.0
    # Task records of potential_v3pro (see _task_record_terms); False (the default) leaves the reward
    # and its info keys exactly as before.  Two TASK terms (not shaping), each paid once per gain:
    # r_progress (scale 100 per metre): a new best-so-far of min_i(d_i + rho_i) to the centres of the
    #   ripe stems not yet credited, not paid while empty jaws are closed (the record still moves);
    #   the record restarts at each credit.
    # r_ready (scale 10 per ripe fruit and episode): a new best-so-far, below 3 cm, of the gap between
    #   a ripe stem and the open gripper box, while no unripe stem and no other ripe stem is in the box
    #   and that fruit's berry is within the 5 cm credit gate.
    task_records: bool = False

    def __post_init__(self) -> None:
        if self.potential_stem_rule not in POTENTIAL_STEM_RULES:
            raise ValueError(f"potential_stem_rule must be one of {POTENTIAL_STEM_RULES}")
        if self.potential_stem_rule != "nearest" and not self.use_potential_rewards:
            raise ValueError("potential_stem_rule only applies with use_potential_rewards=True")
        if not isinstance(self.task_records, (bool, np.bool_)):
            raise ValueError("task_records must be True or False")
        if self.task_records and not self.use_potential_rewards:
            raise ValueError("task_records only applies with use_potential_rewards=True")
        for name in ("disp_tol_m", "target_berry_grace_m"):
            value = getattr(self, name)
            if isinstance(value, bool) or not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite number >= 0")
            if value and self.reward_type in ("staged", "hybrid"):
                # staged/hybrid replace r_col and r_dist with their own terms
                raise ValueError(f"{name} has no effect with reward_type={self.reward_type!r}")

    def scales(self) -> dict:
        if self.reward_type in ("staged", "hybrid"):
            # Staged mode: every step costs r_alive per ripe fruit still to pick, and
            # progress towards the nearest one refunds up to 80% of one fruit's cost.
            # A pick therefore always raises the per-step reward, and finishing (value 0)
            # beats any way of waiting.  See _staged_terms.
            # * refund (r_red + r_alignment + r_in_box = 0.2) + worst contact cost
            #   (r_col + r_dist + r_green_in_box_penalty = 0.045) < r_alive = 0.25: a pick
            #   raises the per-step reward even if contact is at its worst afterwards.
            # * worst contact cost / (1 - gamma) = 4.5 < r_grasp: contact cannot cancel a pick.
            # * r_bad_grasp 0.15: clamping an unripe stem scores below doing nothing.
            d = {
                "r_grasp": 25.0,
                "r_red": 0.125,
                "r_alignment": 0.0375,
                "r_in_box": 0.0375,
                "r_green_in_box_penalty": 0.005,
                "r_col": 0.02,
                "r_dist": 0.02,
                "r_attempt_close": 2.0,
                "r_bad_grasp": 0.15,
                "r_energy": 0.01,
                "r_smooth": 0.01,
                "r_gripper": 0.0,
                "r_alive": 0.25,
            }
            if self.reward_type == "hybrid":
                # Hybrid mode: staged plus progress shaping r_shaping = Phi(s') - Phi(s) in
                # metres (see _hybrid_phi).  At 100 per metre one full-speed step towards a
                # stem pays ~0.2-0.3, as in potential mode, against ~0.0006 from staged's
                # reach refund, which was too weak for DrM to ever awaken.
                d["r_shaping"] = 100.0
        elif self.use_potential_rewards:
            # Potential mode (used for training).  r_red / r_alignment / r_in_box are
            # potential-based shaping terms F = gamma * Phi(s') - Phi(s) in metres, so
            # the 100x scale turns one full-speed step towards a stem (~pos_scale =
            # 4.5 mm) into ~+0.45.
            # * r_energy / r_smooth 0.05 (was 0.5): a full-speed action has norm up to
            #   sqrt(3) (ee_dof=3) - sqrt(6), so at 0.5 the action penalty (~0.9-1.2
            #   per step) cancelled the shaping reward for approaching at full speed.
            #   At 0.05 it still discourages jitter but no longer dominates.
            # * r_alive 0.05: small per-step cost (r_alive is -1 per step) that rewards
            #   finishing sooner without swamping the shaping.
            # * r_grasp 10 / r_attempt_close 1: a real pick must be worth much more
            #   than a close attempt; the attempt bonus is now paid once per close
            #   command (see compute_reward), not on every "closing" step.
            d = {
                "r_grasp": 10.0,
                "r_red": 100.0,
                "r_alignment": 100.0,
                "r_in_box": 1.0,
                "r_green_in_box_penalty": 1.0,
                "r_col": 1.0,
                "r_dist": 1.0,
                "r_attempt_close": 1.0,
                "r_bad_grasp": 2.0,
                "r_energy": 0.05,
                "r_smooth": 0.05,
                "r_gripper": 0.0,
                "r_alive": 0.05,
            }
            if self.task_records:
                # 100 = r_red's scale: a new-record step pays what the raw shaping pays for it.
                # 10 = r_grasp 50 / 5: the most an open, clean arrival at one stem can earn, well below
                # the value of closing there.
                d["r_progress"] = 100.0
                d["r_ready"] = 10.0
        else:
            d = {
                "r_grasp": 8.0,
                "r_red": 4.0,
                "r_alignment": 1.0,
                "r_in_box": 1.0,
                "r_green_in_box_penalty": 1.0,
                "r_col": 1.0,
                "r_dist": 1.0,
                "r_attempt_close": 2.0,
                "r_bad_grasp": 2.0,
                "r_energy": 1.0,
                "r_smooth": 1.0,
                "r_gripper": 0.0,
                "r_alive": 0.0,
            }
        if self.reward_scales:
            d.update(self.reward_scales)
        return d


# -----------------------
# Utility: fruit geometry
# -----------------------

def _stem_pos(env, fruit_id: int) -> np.ndarray:
    """World pos of the stem geom for a fruit id (from env.fruit_instances)."""
    inst = env.fruit_instances.get(fruit_id, None)
    if not inst or inst.stem_geom is None:
        return None
    return env.data.geom_xpos[int(inst.stem_geom)].copy()

def _fruit_rep_pos(env, fruit_id: int) -> np.ndarray:
    """Representative world pos of the fruit (use the first fruit geom)."""
    inst = env.fruit_instances.get(fruit_id, None)
    if not inst or not inst.fruit_geoms:
        return None
    gid = int(inst.fruit_geoms[0])
    return env.data.geom_xpos[gid].copy()

_STEM_CAPSULE_TYPES = (int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_CYLINDER))

def _stem_vine_end(env, inst) -> np.ndarray:
    """Stem capsule centre + half-length along its axis, pointing away from the fruit's own berry
    (potential_v3ve).  On the plant assets this is where the stem joins the vine."""
    g = int(inst.stem_geom)
    p = env.data.geom_xpos[g]
    if int(env.model.geom_type[g]) not in _STEM_CAPSULE_TYPES:
        raise ValueError("potential_stem_rule 'min_d_plus_rho_vine_end' needs capsule/cylinder stem geoms")
    if not inst.fruit_geoms:  # no berry to point away from; never silently fall back to the centre
        raise ValueError("potential_stem_rule 'min_d_plus_rho_vine_end' needs the fruit's berry geom")
    u = env.data.geom_xmat[g].reshape(3, 3)[:, 2]
    if np.dot(u, p - env.data.geom_xpos[int(inst.fruit_geoms[0])]) < 0:
        u = -u
    return p + float(env.model.geom_size[g][1]) * u

def _is_point_in_gripper_box(env, point_world: np.ndarray) -> bool:
    # match your original dimensions
    BOX_HEIGHT = 0.041
    BOX_DEPTH = 0.038

    pos_left = env.data.site("left_pinch").xpos
    pos_right = env.data.site("right_pinch").xpos
    box_origin = (pos_left + pos_right) / 2
    box_R = env.data.site("long_pinch").xmat.reshape(3, 3)
    box_width = np.linalg.norm(pos_left - pos_right)

    local = box_R.T @ (point_world - box_origin)
    in_h = (-BOX_HEIGHT/2) <= local[0] <= (BOX_HEIGHT/2)
    in_w = (-box_width/2) <= local[1] <= (box_width/2)
    in_d = (-BOX_DEPTH/2) <= local[2] <= (BOX_DEPTH/2)
    return bool(in_h and in_w and in_d)

def collision_from_contacts(touched_fruit_geoms, held_fruit_ids, fruit_instances) -> bool:
    """True if a finger touches a berry other than the ones being picked.

    touched_fruit_geoms: fruit-side geom ids of finger contacts that are not stems or allowed parts.
    held_fruit_ids: fruit grasped by their stem now, or credited and pending removal.
    """
    exempt = set()
    for fid in held_fruit_ids:
        inst = fruit_instances.get(int(fid))
        if inst is not None and getattr(inst, "fruit_geoms", None):
            exempt.update(int(g) for g in inst.fruit_geoms)
    return any(int(g) not in exempt for g in touched_fruit_geoms)


def _is_allowed_nonstem_contact(name: str) -> bool:
    """
    Returns True if a non-stem geom is allowed to touch finger surfaces.
    You said you've renamed those geoms to always contain 'last'.
    """
    return isinstance(name, str) and ("last" in name)

def _fruit_maps(env):
    """Build fast maps from geom ids to fruit ids and 'rep' geom ids to cache positions."""
    # Which fruits exist
    red_ids = list(getattr(env, "red_blocks", []))
    green_ids = list(getattr(env, "green_blocks", []))

    # Map stem geom id -> fruit id
    stem_to_fruit = {}
    rep_geom = {}  # fruit id -> representative fruit geom id (first fruit geom)
    for fid, inst in getattr(env, "fruit_instances", {}).items():
        if inst.stem_geom is not None:
            stem_to_fruit[int(inst.stem_geom)] = int(fid)
        if inst.fruit_geoms:
            rep_geom[int(fid)] = int(inst.fruit_geoms[0])
    return red_ids, green_ids, stem_to_fruit, rep_geom


def _rep_pos(env, fruit_id: int, rep_geom: dict):
    gid = rep_geom.get(int(fruit_id))
    if gid is None:
        return None
    return env.data.geom_xpos[gid].copy()


# -----------------------
# Privileged info (no sensors)
# -----------------------

def get_privileged_info(env) -> dict:
    """Public accessor for asymmetric RL critics."""
    return _compute_privileged_info(env)

def _compute_privileged_info(env) -> dict:
    _MAX_DIST = 1.0

    # Sites (use ids for robustness)
    pinch_sid      = env.model.site("pinch").id
    long_pinch_sid = env.model.site("long_pinch").id
    left_sid       = env.model.site("left_pinch").id
    right_sid      = env.model.site("right_pinch").id

    tcp_pos  = env.data.site_xpos[long_pinch_sid]
    pinch_R  = env.data.site_xmat[pinch_sid].reshape(3, 3)
    gripper_y = pinch_R[:, 1]

    red_ids, green_ids, stem_to_fruit, rep_geom = _fruit_maps(env)

    info = {
        "min_red_dist": _MAX_DIST,
        "radial_dist": 0.0,
        "good_grasp": False,
        "bad_grasp": False,
        "collision_detected": False,
        "red_stems_in_box_count": 0,
        "green_stems_in_box_count": 0,
        "left_finger_contacts": 0,
        "right_finger_contacts": 0,
        "total_displacement": 0.0,
        "excess_displacement": 0.0,
        "grasped_idx": None,
        "grasped_unripe_idx": None,
        "closest_red_id": None,
    }

    # Nearest red stem (compute from stem geom positions)
    closest = None
    if red_ids:
        dists = {}
        for rid in red_ids:
            inst = env.fruit_instances.get(rid)
            if not inst or inst.stem_geom is None:
                continue
            s = env.data.geom_xpos[int(inst.stem_geom)]
            dists[rid] = np.linalg.norm(s - tcp_pos)
        if dists:
            closest = min(dists, key=dists.get)
            info["min_red_dist"] = float(dists[closest])
            s = env.data.geom_xpos[int(env.fruit_instances[closest].stem_geom)]
            vec = s - tcp_pos
            info["radial_dist"] = abs(np.dot(vec, gripper_y))
    else:
        info["min_red_dist"] = 0.0
        info["radial_dist"] = 0.0
    info["closest_red_id"] = closest

    # Alignment potential of potential_v2 (RewardConfig.potential_stem_rule "min_d_plus_rho"):
    # k = first argmin of d + rho over the same candidates as above, and
    # pot_align = rho_k + (d_k - min_red_dist), so Phi_red + Phi_align = -min_i(d_i + rho_i)
    # while Phi_red stays -min_red_dist.  When k is the nearest stem, pot_align == radial_dist
    # exactly; with no ripe stem left it is 0, so Phi = 0.
    # "min_d_plus_rho_vine_end" (potential_v3ve) measures d_i and rho_i to each stem's vine-side
    # end (_stem_vine_end) instead; min_red_dist stays on the stem centre, so there pot_align is
    # not radial_dist and can be negative, but Phi_red + Phi_align is still -min_i(d_i + rho_i).
    cfg = getattr(env, "reward_cfg", None)
    rule = getattr(cfg, "potential_stem_rule", "nearest")
    if rule in ("min_d_plus_rho", "min_d_plus_rho_vine_end"):
        info["pot_align"] = info["radial_dist"]
        best = None
        for rid in red_ids:
            inst = env.fruit_instances.get(rid)
            if not inst or inst.stem_geom is None:
                continue
            if rule == "min_d_plus_rho_vine_end":
                tgt = _stem_vine_end(env, inst)
            else:
                tgt = env.data.geom_xpos[int(inst.stem_geom)]
            vec = tgt - tcp_pos
            d, rho = float(np.linalg.norm(vec)), float(abs(np.dot(vec, gripper_y)))
            if best is None or d + rho < best[0] + best[1]:
                best = (d, rho)
        if best is not None:
            info["pot_align"] = best[1] + (best[0] - info["min_red_dist"])

    # Red stems inside gripper box
    def _in_box(p):
        BOX_H, BOX_D = 0.041, 0.038
        pos_left  = env.data.site_xpos[left_sid]
        pos_right = env.data.site_xpos[right_sid]
        origin = (pos_left + pos_right) / 2
        R = env.data.site_xmat[long_pinch_sid].reshape(3, 3)
        w = np.linalg.norm(pos_left - pos_right)
        local = R.T @ (p - origin)
        return (-BOX_H/2 <= local[0] <= BOX_H/2) and (-w/2 <= local[1] <= w/2) and (-BOX_D/2 <= local[2] <= BOX_D/2)

    for rid in red_ids:
        inst = env.fruit_instances.get(rid)
        if not inst or inst.stem_geom is None:
            continue
        if _in_box(env.data.geom_xpos[int(inst.stem_geom)]):
            info["red_stems_in_box_count"] += 1

    # Any green stem in the box?
    green_in_box = False
    for gid in green_ids:
        inst = env.fruit_instances.get(gid)
        if not inst or inst.stem_geom is None:
            continue
        if _in_box(env.data.geom_xpos[int(inst.stem_geom)]):
            green_in_box = True
            break
    info["green_stems_in_box_count"] = 1 if green_in_box else 0

    # Contacts (ID-based): detect good/bad grasp + collisions
    left_contacts = right_contacts = 0
    left_red_stem_contacts = set()
    right_red_stem_contacts = set()
    left_green_stem_contacts = set()
    right_green_stem_contacts = set()
    touched_fruit_geoms = []

    for i in range(env.data.ncon):
        c = env.data.contact[i]
        g1 = c.geom1
        g2 = c.geom2
        name1 = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, g1) or ""
        name2 = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, g2) or ""

        # Collision penalty: finger vs non-stem, non-allowed fruit part
        is_finger_contact = "finger" in name1 or "finger" in name2
        is_fruit_contact = "fruit" in name1 or "fruit" in name2
        if is_finger_contact and is_fruit_contact:
            # Check if contact is with an allowed geom or a stem (handled separately)
            g1_ok = _is_allowed_nonstem_contact(name1) or g1 in stem_to_fruit
            g2_ok = _is_allowed_nonstem_contact(name2) or g2 in stem_to_fruit
            if not (g1_ok and g2_ok):
                # the fruit-side geom; decided after the loop, once the held fruit is known
                touched_fruit_geoms.append(int(g2 if "finger" in name1 else g1))

        # Grasp detection: finger vs stem
        # LEFT finger
        if "left_finger_inner" in (name1, name2):
            left_contacts += 1
            other_gid = g1 if name2 == "left_finger_inner" else g2
            if other_gid in stem_to_fruit:
                sidx = stem_to_fruit[other_gid]
                if sidx in red_ids:
                    left_red_stem_contacts.add(sidx)
                elif sidx in green_ids:
                    left_green_stem_contacts.add(sidx)

        # RIGHT finger
        if "right_finger_inner" in (name1, name2):
            right_contacts += 1
            other_gid = g1 if name2 == "right_finger_inner" else g2
            if other_gid in stem_to_fruit:
                sidx = stem_to_fruit[other_gid]
                if sidx in red_ids:
                    right_red_stem_contacts.add(sidx)
                elif sidx in green_ids:
                    right_green_stem_contacts.add(sidx)

    # Analyze contacts to determine grasp type
    common_red_stems = left_red_stem_contacts.intersection(right_red_stem_contacts)
    common_green_stems = left_green_stem_contacts.intersection(right_green_stem_contacts)

    good_grasp = len(common_red_stems) == 1
    bad_grasp = len(common_green_stems) > 0

    # A ripe fruit held by its stem (or credited and waiting for removal) hangs against the
    # fingers; touching *that* berry is part of picking it, not a collision.
    held = set(common_red_stems)
    held.update(getattr(env, "_grasped_pending", None) or ())
    held.update((getattr(env, "_pending_removals", None) or {}).keys())
    collision = collision_from_contacts(touched_fruit_geoms, held, getattr(env, "fruit_instances", {}))

    info["left_finger_contacts"] = left_contacts
    info["right_finger_contacts"] = right_contacts
    info["collision_detected"] = collision
    info["touched_fruit_geoms"] = tuple(touched_fruit_geoms)
    info["held_fruit_ids"] = tuple(sorted(int(f) for f in held))
    info["good_grasp"] = good_grasp
    info["bad_grasp"] = bad_grasp
    if good_grasp:
        info["grasped_idx"] = common_red_stems.pop()
    if bad_grasp:
        info["grasped_unripe_idx"] = common_green_stems.pop()


    # Displacement (using representative fruit geom); excess_displacement is the part beyond
    # RewardConfig.disp_tol_m per fruit (equal to the total when the tolerance is 0)
    tol = float(getattr(cfg, "disp_tol_m", 0.0))
    total = 0.0
    excess = 0.0
    for gid in green_ids:
        cur = _rep_pos(env, gid, rep_geom)
        init = getattr(env, "green_positions", {}).get(gid, cur)
        if cur is not None and init is not None:
            norm = np.linalg.norm(cur - init)
            total += norm
            excess += max(0.0, float(norm) - tol)
    for rid in red_ids:
        cur = _rep_pos(env, rid, rep_geom)
        init = getattr(env, "red_positions", {}).get(rid, cur)
        if cur is not None and init is not None:
            norm = np.linalg.norm(cur - init)
            total += norm
            excess += max(0.0, float(norm) - tol)
    info["total_displacement"] = float(total)
    info["excess_displacement"] = float(excess)
    return info
# -----------------------


def _phi_red(priv: dict) -> float:
    d = priv["min_red_dist"]
    if not np.isfinite(d):
        return 0.0
    return float(-d)

def _phi_align(priv: dict) -> float:
    if not np.isfinite(priv["min_red_dist"]):
        return 0.0
    # pot_align exists only under potential_stem_rule "min_d_plus_rho" (potential_v2/v3/v3b) and
    # "min_d_plus_rho_vine_end" (potential_v3ve)
    return float(-priv.get("pot_align", priv["radial_dist"]))

def _phi_inbox(priv: dict) -> float:
    """1.0 if exactly one red stem is in the box and no green stems are in the box; else 0.0."""
    return 1.0 if (priv["red_stems_in_box_count"] == 1 and priv["green_stems_in_box_count"] == 0) else 0.0


_POTENTIAL_TERMS = (
    ("r_red", _phi_red, "_prev_phi_red"),
    ("r_alignment", _phi_align, "_prev_phi_align"),
    ("r_in_box", _phi_inbox, "_prev_phi_inbox"),
)


def init_potentials(env, priv: dict | None = None) -> None:
    """Set the shaping potentials to those of the current (initial) state.

    Called at the end of a successful reset so that the first step's shaping term is
    gamma * Phi(s1) - Phi(s0) rather than gamma * Phi(s1) - 0.  When no ripe fruit
    remain, min_red_dist and radial_dist are 0 and no stem can be in the box, so
    Phi = 0; together with rebase_potentials_after_removal the episode's shaping
    telescopes to gamma^T * 0 - Phi(s0) at success.
    """
    if priv is None:
        priv = _compute_privileged_info(env)
    for _, phi, attr in _POTENTIAL_TERMS:
        setattr(env, attr, phi(priv))


def rebase_potentials_after_removal(env, info: dict) -> float:
    """Re-evaluate the shaping potentials after fruit were removed in this step.

    compute_reward runs before env.step applies the removals that are due, so the
    shaping it paid and the potentials it stored use Phi of the pre-removal fruit set,
    which the returned state no longer contains.  Replace gamma * Phi_pre(s_t) by
    gamma * Phi(s_t) in the shaping terms of `info` and store Phi(s_t).  When the last
    ripe fruit has been removed Phi(s_t) = 0, so the shaping telescopes to
    gamma^T * 0 - Phi(s_0) at success.  Returns the change of the total reward
    (0 outside potential mode).
    """
    cfg = getattr(env, "reward_cfg", None)
    if cfg is None or not cfg.use_potential_rewards:
        return 0.0
    scales = cfg.scales()
    priv = _compute_privileged_info(env)
    total = 0.0
    for key, phi, attr in _POTENTIAL_TERMS:
        new = phi(priv)
        delta = cfg.shaping_gamma * (new - getattr(env, attr, 0.0)) * scales[key]
        info[key] = info[key] + delta
        total += delta
        setattr(env, attr, new)
    return float(total)


def shaping_terms(cfg: RewardConfig) -> tuple[str, ...]:
    """The reward terms that are potential-based shaping in this configuration (none in dense,
    staged and sparse: staged's r_red / r_alignment / r_in_box are rewards for the state itself)."""
    if cfg.use_potential_rewards:
        return tuple(key for key, _, _ in _POTENTIAL_TERMS)
    if cfg.reward_type == "hybrid":
        return ("r_shaping",)
    return ()


def shaping_potential(env) -> float:
    """Weighted potential of the potential-based shaping inside this env's reward (0 if it has none).

    Potential mode pays sum_k w_k * (shaping_gamma * Phi_k(s') - Phi_k(s)) as r_red, r_alignment and
    r_in_box; hybrid mode pays w * (Phi_h(s') - Phi_h(s)) as r_shaping.  This returns the weighted
    potential of the state the env stored last: the initial state after a reset, the new state
    (after any removal) after a step.  Only reads; the reward is unchanged.
    """
    cfg = getattr(env, "reward_cfg", None)
    if cfg is None:
        return 0.0
    scales = cfg.scales()
    if cfg.use_potential_rewards:
        return float(sum(scales[key] * float(getattr(env, attr, 0.0)) for key, _, attr in _POTENTIAL_TERMS))
    if cfg.reward_type == "hybrid":
        return float(scales["r_shaping"] * float(getattr(env, "_hybrid_prev_phi", 0.0)))
    return 0.0


# -----------------------
# Staged reward
# -----------------------

_STAGED_SOFTMIN_TAU = 0.02      # m, width of the soft nearest-stem weighting
_STAGED_REACH_K = 2.5           # 1/m, keeps a usable slope out to the workspace edge
_STAGED_ALIGN_WIDTH = 0.02      # m, lateral error at which alignment credit falls off
_STAGED_ALIGN_GATE = 0.06       # m, alignment only counts this close to a stem
_STAGED_DISP_TOL = 0.025        # m, per-fruit motion that is free (a clean pick moves ~0.02)
_STAGED_DISP_WIDTH = 0.05       # m, summed excess motion at which the penalty saturates
_STAGED_TARGET_GRACE = 20       # steps of target-berry contact that are free, per target
_STAGED_CREDIT_GATE = 0.05      # m, berry motion past which compute_reward gives no grasp credit
_HYBRID_PICK_M = 0.5            # m of progress credited per pick (more than any stem-to-stem gap)


def reset_staged_state(env) -> None:
    """Clear the per-fruit bookkeeping of the staged and hybrid modes at the start of an episode."""
    env._staged_target_contact_steps = {}
    env._staged_close_paid = set()
    env._hybrid_stem_rest = {}
    env._hybrid_prev_phi = 0.0


def _softmin_weights(dist: np.ndarray) -> np.ndarray:
    """Weights that select the nearest stem but change continuously when the nearest changes."""
    weights = np.exp(-(dist - dist.min()) / _STAGED_SOFTMIN_TAU)
    return weights / weights.sum()


def _active_ripe_ids(env) -> list:
    """Ripe fruit still to be picked: credited fruit awaiting removal no longer count."""
    credited = getattr(env, "_grasped_pending", None) or ()
    return [rid for rid in getattr(env, "red_blocks", []) if rid not in credited]


def _staged_progress(env, priv: dict, active: list) -> tuple[float, float, int | None, int | None]:
    """Reach and alignment towards the softly nearest active stem, the creditable fruit
    in the gripper box (or None), and the nearest active fruit (or None).

    The soft weighting keeps the signal continuous when the nearest stem changes; the
    hard nearest-stem alignment of potential mode jumped by ~0.1 m on those crossings.
    """
    ids, stems = [], []
    for rid in active:
        pos = _stem_pos(env, rid)
        if pos is not None:
            ids.append(rid)
            stems.append(pos)
    if not ids:
        return 0.0, 0.0, None, None

    tcp = env.data.site("long_pinch").xpos
    gripper_y = env.data.site("pinch").xmat.reshape(3, 3)[:, 1]
    vec = np.asarray(stems) - tcp
    dist = np.linalg.norm(vec, axis=1)
    radial = np.abs(vec @ gripper_y)
    weights = _softmin_weights(dist)
    d = float(weights @ dist)
    rho = float(weights @ radial)

    reach = 1.0 - np.tanh(_STAGED_REACH_K * d)
    align = (1.0 - np.tanh(rho / _STAGED_ALIGN_WIDTH)) * (1.0 - np.tanh(d / _STAGED_ALIGN_GATE))

    # In-box credit needs a stem that could actually be credited if the fingers closed now.
    in_box = [rid for rid, s in zip(ids, stems) if _is_point_in_gripper_box(env, s)]
    box_fruit = None
    if len(in_box) == 1 and priv["green_stems_in_box_count"] == 0:
        cur, init = _fruit_rep_pos(env, in_box[0]), env.red_positions.get(in_box[0])
        if cur is not None and init is not None and np.linalg.norm(cur - init) < _STAGED_CREDIT_GATE:
            box_fruit = in_box[0]
    return float(reach), float(align), box_fruit, ids[int(np.argmin(dist))]


def _staged_displacement(env, target) -> float:
    """Bounded penalty for moving fruit other than the target beyond a small tolerance."""
    red_ids, green_ids, _, rep_geom = _fruit_maps(env)
    credited = getattr(env, "_grasped_pending", None) or ()
    others = [(f, env.red_positions) for f in red_ids if f != target and f not in credited]
    others += [(f, env.green_positions) for f in green_ids]
    excess = 0.0
    for fid, reference in others:
        cur, init = _rep_pos(env, fid, rep_geom), reference.get(fid)
        if cur is not None and init is not None:
            excess += max(0.0, float(np.linalg.norm(cur - init)) - _STAGED_DISP_TOL)
    return -float(np.tanh(excess / _STAGED_DISP_WIDTH))


def _staged_terms(env, priv: dict, close_issued: bool) -> dict:
    """Unscaled staged terms for this step, after any grasp credit has been applied."""
    active = _active_ripe_ids(env)
    reach, align, box_fruit, target = _staged_progress(env, priv, active)

    # A few steps of touching the berry being approached are part of reaching its stem.
    r_col = -1.0 if priv["collision_detected"] else 0.0
    if r_col and target is not None:
        held_or_target = set(priv["held_fruit_ids"]) | {target}
        only_target = not collision_from_contacts(
            priv["touched_fruit_geoms"], held_or_target, getattr(env, "fruit_instances", {})
        )
        used = env._staged_target_contact_steps.get(target, 0)
        if only_target and used < _STAGED_TARGET_GRACE:
            env._staged_target_contact_steps[target] = used + 1
            r_col = 0.0

    r_dist = _staged_displacement(env, target)
    r_green = -1.0 if priv["green_stems_in_box_count"] > 0 else 0.0

    # One close bonus per fruit, and only with its stem actually between the fingers.
    r_attempt_close = 0.0
    if close_issued and box_fruit is not None and box_fruit not in env._staged_close_paid:
        env._staged_close_paid.add(box_fruit)
        r_attempt_close = 1.0

    return {
        "r_red": reach,
        "r_alignment": align,
        "r_in_box": float(box_fruit is not None),
        "r_alive": -float(len(active)),
        "r_col": r_col,
        "r_dist": r_dist,
        "r_green_in_box_penalty": r_green,
        "r_attempt_close": r_attempt_close,
    }


def _hybrid_phi(env) -> float:
    """Progress potential in metres: _HYBRID_PICK_M per credited pick, minus the soft-min
    distance from the TCP to the rest positions of the ripe stems still to pick.

    Rest positions are taken at reset, so dragging the plant towards the gripper earns
    nothing.  A pick raises Phi whenever the next stem is closer than _HYBRID_PICK_M to the
    picked one, which holds for stems on one plant.
    """
    rest = getattr(env, "_hybrid_stem_rest", {})
    stems = [rest[rid] for rid in _active_ripe_ids(env) if rid in rest]
    d = 0.0
    if stems:
        dist = np.linalg.norm(np.asarray(stems) - env.data.site("long_pinch").xpos, axis=1)
        d = float(_softmin_weights(dist) @ dist)
    return _HYBRID_PICK_M * getattr(env, "_ripe_fruits_picked", 0) - d


def init_hybrid_state(env) -> None:
    """Record the ripe stems' rest positions and the initial potential, after a reset."""
    env._hybrid_stem_rest = {}
    for rid in getattr(env, "red_blocks", []):
        pos = _stem_pos(env, rid)
        if pos is not None:
            env._hybrid_stem_rest[rid] = pos
    env._hybrid_prev_phi = _hybrid_phi(env)


# -----------------------
# Task records (potential_v3pro, RewardConfig.task_records)
# -----------------------

_READY_START_M = 0.03                # m: r_ready's record starts here (r_attempt_close's 3 cm radius)
_BOX_HALF = np.array([0.0205, 0.0, 0.019])  # half-extents of _in_box (y: half the live jaw distance)
_CREDIT_GATE_M = 0.05                # m: berry motion past which compute_reward gives no grasp credit


def _active_d_plus_rho(env) -> float:
    """min over the ripe stems not yet credited of d + rho, measured to the stem centre exactly as
    potential_v3's shaping (d = |c - p_tcp|, rho = |(c - p_tcp) . y_pinch|); 0 when none is left."""
    tcp = env.data.site("long_pinch").xpos
    gripper_y = env.data.site("pinch").xmat.reshape(3, 3)[:, 1]
    best = None
    for rid in _active_ripe_ids(env):
        pos = _stem_pos(env, rid)
        if pos is None:
            continue
        vec = pos - tcp
        s = float(np.linalg.norm(vec)) + float(abs(np.dot(vec, gripper_y)))
        best = s if best is None else min(best, s)
    return 0.0 if best is None else best


def _box_gaps(env, rids) -> dict:
    """Distance (m) from each stem centre to the gripper box of _in_box; exactly 0 iff _in_box is true."""
    left, right = env.data.site("left_pinch").xpos, env.data.site("right_pinch").xpos
    origin = (left + right) / 2
    R = env.data.site("long_pinch").xmat.reshape(3, 3)
    half = _BOX_HALF.copy()
    half[1] = np.linalg.norm(left - right) / 2
    gaps = {}
    for rid in rids:
        pos = _stem_pos(env, rid)
        if pos is not None:
            gaps[rid] = float(np.linalg.norm(np.maximum(np.abs(R.T @ (pos - origin)) - half, 0.0)))
    return gaps


def init_task_records(env) -> None:
    """Start the records of RewardConfig.task_records from the actual initial state (after a reset)."""
    env._progress_best = _active_d_plus_rho(env)
    env._ready_best = {}


def _task_record_terms(env, priv: dict, credited_now: bool) -> tuple[float, float]:
    """Unscaled (r_progress, r_ready) for this step, after the grasp logic (a fruit credited now is
    no longer active).  Both only ever pay a new best-so-far, so cycling, hovering and retreating and
    coming back earn nothing after the first visit.

    r_progress (m): best - S, S = min_i(d_i + rho_i) over the active ripe stems.  Paid as 0 while the
      jaws read "closed" and no credited fruit awaits removal (travel with empty closed jaws), but the
      record still moves.  At a credit the record restarts at S of the remaining fruit and pays 0, so a
      pick is never taxed when the next fruit is farther away.
    r_ready (fraction of one fruit's budget): with the jaws fully "open" and no unripe stem in the box,
      for each active ripe fruit whose berry is within the credit gate and with no OTHER active ripe stem
      in the box, a new low g of its stem's gap to the box (start 3 cm) pays (best - g) / 3 cm; g = 0 is
      the stem between the open fingers.  At most 1 per fruit per episode.
    """
    s = _active_d_plus_rho(env)
    best = getattr(env, "_progress_best", None)
    if best is None or credited_now:
        env._progress_best = s
        r_progress = 0.0
    else:
        closed = np.array_equal(env.gripper_vec, env.gripper_dict["closed"])
        gate = 0.0 if (closed and not getattr(env, "_pending_removals", None)) else 1.0
        r_progress = max(0.0, best - s) * gate
        env._progress_best = min(best, s)

    r_ready = 0.0
    if np.array_equal(env.gripper_vec, env.gripper_dict["open"]) and priv["green_stems_in_box_count"] == 0:
        gaps = _box_gaps(env, _active_ripe_ids(env))
        records = getattr(env, "_ready_best", None)
        if records is None:
            records = env._ready_best = {}
        for rid, g in gaps.items():
            if any(other == 0.0 for o, other in gaps.items() if o != rid):
                continue
            cur = _fruit_rep_pos(env, rid)
            init = env.red_positions.get(rid, cur)
            if cur is None or init is None or np.linalg.norm(cur - init) >= _CREDIT_GATE_M:
                continue
            m = records.get(rid, _READY_START_M)
            if g < m:
                r_ready += (m - g) / _READY_START_M
                records[rid] = g
    return float(r_progress), float(r_ready)


# -----------------------
# Main reward
# -----------------------

def compute_reward(env, action: np.ndarray) -> tuple[float, dict]:
    cfg: RewardConfig = getattr(env, "reward_cfg", RewardConfig())
    scales = cfg.scales()

    priv = _compute_privileged_info(env)

    if cfg.use_potential_rewards:
        phi_red_now = _phi_red(priv)
        phi_align_now = _phi_align(priv)
        phi_inbox_now = _phi_inbox(priv)
        prev_phi_red = getattr(env, "_prev_phi_red", 0.0)
        prev_phi_align = getattr(env, "_prev_phi_align", 0.0)
        prev_phi_inbox = getattr(env, "_prev_phi_inbox", 0.0)
        r_red = cfg.shaping_gamma * phi_red_now - prev_phi_red
        r_alignment = cfg.shaping_gamma * phi_align_now - prev_phi_align
        r_in_box = cfg.shaping_gamma * phi_inbox_now - prev_phi_inbox
        env._prev_phi_red = phi_red_now
        env._prev_phi_align = phi_align_now
        env._prev_phi_inbox = phi_inbox_now
    elif cfg.reward_type in ("staged", "hybrid"):
        r_red = r_alignment = r_in_box = 0.0  # set by _staged_terms after the grasp logic
    else:
        d = priv["min_red_dist"]
        r_red = -np.tanh(20.0 * d) if np.isfinite(d) else 0.0
        r_alignment = -np.tanh(60.0 * priv["radial_dist"]) if np.isfinite(d) else 0.0
        r_in_box = 0.0 if (priv["red_stems_in_box_count"] == 1 and priv["green_stems_in_box_count"] == 0) else -1.0

    r_green_in_box_penalty = -1.0 if priv["green_stems_in_box_count"] > 0 else 0.0
    r_col = -1.0 if priv["collision_detected"] else 0.0
    # potential_v3: near the nearest ripe stem, touching only that fruit's own berry (besides any
    # held fruit) is part of reaching its stem, not a collision.  Contact with any other berry
    # still costs r_col.
    grace = getattr(cfg, "target_berry_grace_m", 0.0)
    target = priv.get("closest_red_id")
    if r_col and grace > 0 and target is not None and priv["min_red_dist"] < grace:
        if not collision_from_contacts(
            priv.get("touched_fruit_geoms", ()),
            set(priv.get("held_fruit_ids", ())) | {target},
            getattr(env, "fruit_instances", {}),
        ):
            r_col = 0.0
    # Mean displacement of the remaining fruit from their reset snapshot, so the
    # penalty does not grow with the number of fruit in the scene.
    n_fruit = len(getattr(env, "red_blocks", []) or []) + len(getattr(env, "green_blocks", []) or [])
    disp = priv["excess_displacement"] if getattr(cfg, "disp_tol_m", 0.0) > 0 else priv["total_displacement"]
    r_dist = -np.tanh(20.0 * disp / max(1, n_fruit))

    r_energy = -np.linalg.norm(action[:-1])
    r_smooth = -np.linalg.norm(action[:-1] - getattr(env, "prev_action", np.zeros_like(action))[:-1])

    r_gripper = -1.0 if (
        np.array_equal(getattr(env, "gripper_vec"), env.gripper_dict["closing"]) or
        np.array_equal(getattr(env, "gripper_vec"), env.gripper_dict["opening"])
    ) else 0.0

    # Bonus for issuing a close command near a ripe stem.  Paid only on the step the
    # command is issued (gripper_state 0 -> 1; env.step updates prev_gripper_state
    # after compute_reward).  It used to be paid on every step the gripper_vec read
    # "closing" (12 steps per close because of the 0.6 s gripper lock-out), which
    # made open/close cycling near a stem worth more than an actual pick.
    r_attempt_close = 0.0
    close_issued = (
        getattr(env, "gripper_state", 0) == 1
        and getattr(env, "prev_gripper_state", 0) == 0
    )
    if close_issued and priv["min_red_dist"] < 0.03:
        r_attempt_close = 1.0

    # Grasp logic
    r_grasp = 0.0
    r_bad_grasp = -float(priv["bad_grasp"])

    # Successful grasp of a ripe fruit
    gid = priv.get("grasped_idx", None)
    if priv["good_grasp"] and (not priv["bad_grasp"]) and gid is not None:
        cur = _fruit_rep_pos(env, gid)
        init = env.red_positions.get(gid, cur)
        if cur is not None and init is not None and np.linalg.norm(cur - init) < 0.05:
            credited = getattr(env, "_grasped_pending", None)
            if credited is None:
                credited = env._grasped_pending = set()
            if gid not in credited:
                r_grasp = 1.0
                env._ripe_fruits_picked = getattr(env, "_ripe_fruits_picked", 0) + 1
                credited.add(gid)
                pending = getattr(env, "_pending_removals", None)
                if pending is None:
                    pending = env._pending_removals = {}
                pending[gid] = int(cfg.disappear_delay_steps)

    # Log grasp attempt on an unripe fruit
    unripe_gid = priv.get("grasped_unripe_idx", None)
    if priv["bad_grasp"] and unripe_gid is not None:
        if not hasattr(env, "_grasped_unripe_pending"):
            env._grasped_unripe_pending = set()
        if unripe_gid not in env._grasped_unripe_pending:
            env._unripe_fruits_picked = getattr(env, "_unripe_fruits_picked", 0) + 1
            env._grasped_unripe_pending.add(unripe_gid)

    if cfg.task_records:  # potential_v3pro; after the grasp logic, so a fruit credited now is excluded
        r_progress, r_ready = _task_record_terms(env, priv, credited_now=r_grasp > 0)

    r_alive = -1.0

    if cfg.reward_type in ("staged", "hybrid"):
        staged = _staged_terms(env, priv, close_issued)
        r_red = staged["r_red"]
        r_alignment = staged["r_alignment"]
        r_in_box = staged["r_in_box"]
        r_alive = staged["r_alive"]
        r_col = staged["r_col"]
        r_dist = staged["r_dist"]
        r_green_in_box_penalty = staged["r_green_in_box_penalty"]
        r_attempt_close = staged["r_attempt_close"]

    if cfg.reward_type == "hybrid":
        # Moving other fruit out of place forfeits the progress refund (r_dist is the
        # unscaled displacement term in [-1, 0]), so pushing into the plant no longer pays.
        keep = 1.0 + r_dist
        r_red, r_alignment, r_in_box = r_red * keep, r_alignment * keep, r_in_box * keep
        phi = _hybrid_phi(env)
        r_shaping = phi - getattr(env, "_hybrid_prev_phi", phi)
        env._hybrid_prev_phi = phi

    rewards = {
        "r_grasp": r_grasp,
        "r_red": r_red,
        "r_alignment": r_alignment,
        "r_in_box": r_in_box,
        "r_green_in_box_penalty": r_green_in_box_penalty,
        "r_col": r_col,
        "r_dist": r_dist,
        "r_attempt_close": r_attempt_close,
        "r_bad_grasp": r_bad_grasp,
        "r_energy": r_energy,
        "r_smooth": r_smooth,
        "r_gripper": r_gripper,
        "r_alive": r_alive,
    }
    if cfg.reward_type == "hybrid":
        rewards["r_shaping"] = r_shaping
    if cfg.task_records:
        rewards["r_progress"] = r_progress
        rewards["r_ready"] = r_ready
    rewards = {k: v * scales[k] for k, v in rewards.items()}
    reward = float(np.clip(sum(rewards.values()), -1e4, 1e4))
    success = (len(getattr(env, "red_blocks", [])) == 0)

    info = dict(rewards)
    info["ripe_fruits_picked"] = getattr(env, "_ripe_fruits_picked", 0)
    info["unripe_fruits_picked"] = getattr(env, "_unripe_fruits_picked", 0)
    info["success"] = success
    return reward, info
