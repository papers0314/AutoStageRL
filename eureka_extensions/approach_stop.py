"""Approach success at the scaffold squat distance (0.34 m).

Population-mean min_base_obj_dis cannot certify 0.34 m. A converged walk
still includes robots in the walk-in slice of the episode, and that mean
floors near 0.45 m even when every robot that has arrived is standing at
the walk-stop. arrived_base_obj_dis is the mean base_obj_dis among envs
already inside NEAR_GATE_M, so it reads the stop distance itself.
"""

NEAR_GATE_M = 0.55
SENTINEL_M = 2.0


def arrived_base_obj_dis(base_obj_dis, gate=NEAR_GATE_M, sentinel=SENTINEL_M):
    """Mean distance of envs already inside `gate`. Empty set -> sentinel
    (a '<' advance condition must not fire at reset)."""
    if hasattr(base_obj_dis, "detach"):
        near = base_obj_dis < gate
        n = int(near.sum().item())
        if n <= 0:
            return float(sentinel)
        return float(base_obj_dis[near].mean().item())
    vals = [float(x) for x in base_obj_dis if float(x) < float(gate)]
    if not vals:
        return float(sentinel)
    return sum(vals) / float(len(vals))


def evaluate_scaffold_stop(fn, mock_state, total_reward, cfg, params=None):
    """(ok, info). A real share of the return must still be earned between
    premature_dist (the population-mean floor, ~0.50 m) and success_dist
    (the squat stop, 0.34 m).

    A bonus or target at 0.52 m collects that return before the scaffold
    unlocks, so the policy stops around 0.46-0.49 m. A pure linear slope
    also fails: almost all of its improvement is already in the bank by
    0.50 m, which is the same early-stop the rewards learned.
    """
    entry = float(cfg.get("entry_dist", 2.0))
    premature = float(cfg["premature_dist"])
    stop = float(cfg["success_dist"])
    min_frac = float(cfg.get("min_late_fraction", 0.15))

    def reward_at(dist):
        st, clv = mock_state(base_obj_dis=dist, params=params)
        return float(total_reward(fn, st, clv))

    # The scaffold test is strict `< success_dist` (walk commands zero below
    # 0.34). A bonus written the same way is off at exactly 0.34, so the
    # probe sits 1 cm inside the stop, where a stopped robot actually is.
    stop_probe = stop - 0.01
    r_entry = reward_at(entry)
    r_pre = reward_at(premature)
    r_stop = reward_at(stop_probe)
    span = r_stop - r_entry
    late = r_stop - r_pre
    frac = (late / span) if span > 1e-6 else 0.0
    ok = span > 1e-6 and late > 0.0 and frac > min_frac
    return ok, {
        "r_entry": round(r_entry, 3),
        "r_premature": round(r_pre, 3),
        "r_stop": round(r_stop, 3),
        "late_fraction": round(frac, 4),
        "min_late_fraction": min_frac,
        "premature_dist": premature,
        "success_dist": stop,
        "stop_probe": stop_probe,
    }


def _margin(a, b):
    return max(0.01, 0.05 * max(abs(a), abs(b)))


def evaluate_approach_facing(fn, mock_state, total_reward, cfg, params=None):
    """(ok, info). At the park distance, facing the handle must out-pay
    sideways and facing away. A distance-only reward scores the same at
    every heading. A distance-only reward leaves the policy facing away from
    the handle, and arrived_base_obj_dis stays at the empty-set sentinel.
    """
    import math
    import torch

    dist = float(cfg.get("distance", 0.87))

    def reward_at(yaw):
        st, clv = mock_state(base_obj_dis=dist, params=params)
        n = st["base_obj_dis"].shape[0]
        base = torch.zeros(n, 3, dtype=st["robot_base_pos"].dtype)
        base[:, 2] = st["robot_base_pos"][:, 2]
        handle = torch.zeros(n, 3, dtype=base.dtype)
        handle[:, 0] = dist
        handle[:, 2] = 0.70
        st["robot_base_pos"] = base
        st["handle_pos"] = handle
        if "cube_pos" in st:
            st["cube_pos"] = handle.clone()
        q = torch.zeros(n, 4, dtype=base.dtype)
        q[:, 2] = math.sin(yaw * 0.5)
        q[:, 3] = math.cos(yaw * 0.5)
        st["base_yaw_quat"] = q
        return float(total_reward(fn, st, clv))

    r_face = reward_at(0.0)
    r_side = reward_at(math.pi / 2.0)
    r_away = reward_at(math.pi)
    d_side = r_face - r_side
    d_away = r_face - r_away
    ok = d_side > _margin(r_face, r_side) and d_away > _margin(r_face, r_away)
    return ok, {
        "r_facing": round(r_face, 3),
        "r_side": round(r_side, 3),
        "r_away": round(r_away, 3),
        "gain_vs_side": round(d_side, 3),
        "gain_vs_away": round(d_away, 3),
        "distance": dist,
    }
