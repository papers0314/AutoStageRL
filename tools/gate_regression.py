"""Regression suite for the generic gates, anchored to IMMUTABLE fixtures.

Answer key
  eureka_reward_iter2_resp{0..3}.py + params  : archived fixtures; resp0/resp2 have
      documented dead zones (must FAIL progress_gradient at the lift stage);
      resp1/resp3 are shape-clean scale-only defects (must PASS -- scale is
      fitness's jurisdiction).
  grasp_good_cand.py    : correct engagement-shaped grasp reward (must PASS).
  lift_ratchet_winner.py + params : ratchet reward whose trained weights punish
      attempts (must FAIL attempt_vs_hold via slip pricing).
  reference_stage_plan.json : 4-stage plan providing entry-state chaining.

Run this after a gate change.
"""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
FX = os.path.join(ROOT, "tools", "fixtures")

from eureka_extensions import validation as V

def _curi_drawer_facing():
    """curi_drawer only. The pick fixtures need lift floats this signature does not have."""
    from eureka_extensions.auto_stages import validate_stage_plan

    failures = []

    def check(name, cond, detail=""):
        print(f"  [{'OK' if cond else 'REGRESSION'}] {name} {detail}")
        if not cond:
            failures.append(name)

    approach = {
        "name": "approach_cabinet",
        "description": "drive to the cabinet facing the handle",
        "mask_arm": True,
        "progress_variables": ["base_obj_dis", "actions", "base_yaw_quat", "robot_base_pos", "handle_pos"],
        "advance_condition": {"metric": "arrived_base_obj_dis", "op": "<",
                              "threshold": 0.90, "sustain_readings": 5},
    }
    bare = dict(approach)
    bare["progress_variables"] = ["base_obj_dis", "actions"]
    ok_bare, err_bare = validate_stage_plan([bare])
    check("approach plan without heading vars is rejected", not ok_bare)
    check("rejection names the heading variables",
          any("base_yaw_quat" in e and "contain ALL" in e for e in err_bare),
          "; ".join(err_bare)[:240])
    ok_full, err_full = validate_stage_plan([approach])
    check("approach plan with heading vars is accepted", ok_full, "; ".join(err_full)[:240])

    meas = {"base_obj_dis": 1.70, "curr_dist": 0.99, "drawer_open": 0.0,
            "open_success_threshold": 0.10}
    resp1 = (
        "def compute_reward_eureka(base_obj_dis: torch.Tensor, params: Dict[str, float])"
        " -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:\n"
        "    dist_error = torch.clamp(base_obj_dis - 0.85, min=0.0)\n"
        "    total = params['w_approach'] * torch.exp(-params['temp_dist_error'] * dist_error)\n"
        "    return total, {'approach_reward': total}\n")
    resp0 = (
        "def compute_reward_eureka(base_obj_dis: torch.Tensor, actions: torch.Tensor,"
        " params: Dict[str, float]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:\n"
        "    progress_reward = -params['w_dist'] * base_obj_dis\n"
        "    close_reward = params['w_close'] * torch.exp(-params['temp_base_obj_dis'] *"
        " torch.clamp(base_obj_dis - 0.87, min=0.0))\n"
        "    success_bonus = params['w_success'] * (base_obj_dis <= 0.87).float()\n"
        "    backwards_penalty = params['w_backwards'] * torch.clamp(actions[:, 7], max=0.0)\n"
        "    total = progress_reward + close_reward + success_bonus + backwards_penalty\n"
        "    return total, {'r': total}\n")
    facing = (
        "def compute_reward_eureka(base_obj_dis: torch.Tensor, base_yaw_quat: torch.Tensor,"
        " handle_pos: torch.Tensor, robot_base_pos: torch.Tensor)"
        " -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:\n"
        "    q = base_yaw_quat\n"
        "    delta = handle_pos[:, :2] - robot_base_pos[:, :2]\n"
        "    yaw = torch.atan2(2.0 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]),"
        " 1.0 - 2.0 * (q[:, 1] * q[:, 1] + q[:, 2] * q[:, 2]))\n"
        "    c = torch.cos(yaw)\n"
        "    s = torch.sin(yaw)\n"
        "    bearing = torch.atan2(c * delta[:, 1] - s * delta[:, 0], c * delta[:, 0] + s * delta[:, 1])\n"
        "    face = torch.cos(bearing)\n"
        "    dist_err = torch.clamp(base_obj_dis - 0.87, min=0.0)\n"
        "    total = -4.0 * base_obj_dis + 6.0 * torch.exp(-3.0 * dist_err) + 2.0 * face\n"
        "    return total, {'r': total}\n")
    p1 = {"w_approach": 2.0, "temp_dist_error": 2.0}
    p0 = {"w_dist": 10.0, "w_close": 10.0, "temp_base_obj_dis": 10.0,
          "w_success": 10.0, "w_backwards": 5.0}

    def gates(code, params=None):
        rows = V.run_generic_gates(code, approach, meas, V, params=params, plan=[approach], stage_idx=0)
        print("   ", {g: ok for g, ok, info in rows})
        return {g: (ok, info) for g, ok, info in rows}

    g1 = gates(resp1, p1)
    g0 = gates(resp0, p0)
    gf = gates(facing)
    check("distance-only approach fails approach_facing", g1.get("approach_facing", (None,))[0] is False,
          str(g1.get("approach_facing")))
    check("close-weighted approach fails approach_facing", g0.get("approach_facing", (None,))[0] is False,
          str(g0.get("approach_facing")))
    failed = [name for name, (ok, info) in gf.items() if not ok]
    check("distance plus cos(bearing) passes every approach gate", not failed and "approach_facing" in gf,
          str(failed) + " " + str({k: gf[k][1] for k in failed}))
    V.AUTO_STAGE_CONTEXT = {"stage": approach, "initials": meas, "plan": [approach], "stage_idx": 0}
    try:
        pure_ok, pure_fail = V.check_gates(facing)
        names = [n for n, _, _ in V._auto_gate_tuples(V.AUTO_STAGE_CONTEXT)]
    finally:
        V.AUTO_STAGE_CONTEXT = None
    check("check_gates includes approach_facing and stage_purity",
          "approach_facing" in names and "stage_purity" in names, str(names))
    check("distance plus cos(bearing) passes check_gates", pure_ok, str(pure_fail)[:400])
    if failures:
        print(f"\nREGRESSION FAILURES: {failures}")
        sys.exit(1)
    print("\nALL CURI DRAWER FACING CHECKS PASS")


def main():
    if os.environ.get("H2Q_EMBODIMENT") == "curi_drawer":
        _curi_drawer_facing()
        return
    plan = json.load(open(os.path.join(FX, "reference_stage_plan.json")))
    meas = {"base_obj_dis": 2.0, "curr_dist": 1.7, "curr_height": 0.003,
            "lifted_success_threshold": 0.35}
    failures = []

    def check(name, cond, detail=""):
        print(f"  [{'OK' if cond else 'REGRESSION'}] {name} {detail}")
        if not cond:
            failures.append(name)

    print("== archived lift fixtures ==")
    for k, expect_grad in [(0, False), (1, True), (2, False), (3, True)]:
        code = open(os.path.join(FX, f"eureka_reward_iter2_resp{k}.py")).read()
        p = json.load(open(os.path.join(FX, f"eureka_params_resp{k}.json")))
        p = p.get("params", p)
        res = {g: ok for g, ok, _ in V.run_generic_gates(
            code, plan[3], meas, V, params=p, plan=plan, stage_idx=3)}
        check(f"resp{k}.progress_gradient=={expect_grad}",
              res.get("progress_gradient") == expect_grad)

    print("== grasp engagement ==")
    code = open(os.path.join(FX, "grasp_good_cand.py")).read()
    res = {g: ok for g, ok, _ in V.run_generic_gates(
        code, plan[2], meas, V, plan=plan, stage_idx=2)}
    check("grasp_good passes engagement_gradient", res.get("engagement_gradient") is True)

    if not V.jaw_gates_enabled():
        check("jaw gates stay off without a jaw-force signal", "jaw_contact" not in res)
        print("== grasp grouping skipped (no jaw-force signal on this embodiment) ==")
    else:
        # Fixture grasp starts on the cube (prior reach ended at 0.05). The reach-in
        # gate must stay off. Closing without a loaded jaw must now fail.
        check("grasp-alone does not require hand_approach", "hand_approach" not in res)
        check("grasp_good fails jaw_contact", res.get("jaw_contact") is False)

        print("== grasp grouping follows the plan ==")
        _force = "gripper_force" if V.grasp_force_name() == "gripper_force" else "finger_force"
        jaw_reach = (
            f"def compute_reward_eureka(curr_dist: torch.Tensor, {_force}: torch.Tensor, "
            "actions: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:\n"
            f"    total = -curr_dist + {_force}\n"
            "    return total, {'r': total}\n")
        air_close = (
            f"def compute_reward_eureka(curr_dist: torch.Tensor, {_force}: torch.Tensor, "
            "actions: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:\n"
            "    total = -curr_dist * 2.0 + (-actions[:, 6]) * 2.0\n"
            "    return total, {'r': total}\n")
        approach = {"name": "approach", "progress_variables": ["base_obj_dis"],
                    "advance_condition": {"metric": "arrived_base_obj_dis", "op": "<",
                                          "threshold": 0.34, "sustain_readings": 5}}
        reach = {"name": "reach", "progress_variables": ["curr_dist"],
                 "advance_condition": {"metric": "closest_dist", "op": "<",
                                       "threshold": 0.05, "sustain_readings": 5}}
        grasp_far = {"name": "reach_and_grasp", "progress_variables": ["curr_dist", "actions", _force],
                     "advance_condition": {"metric": "grasp_rate", "op": ">",
                                           "threshold": 0.2, "sustain_readings": 5}}
        grasp_near = {"name": "grasp", "progress_variables": ["curr_dist", "actions", _force],
                      "advance_condition": {"metric": "grasp_rate", "op": ">",
                                            "threshold": 0.2, "sustain_readings": 5}}
        lift_fold = {"name": "grasp_and_lift",
                     "progress_variables": ["curr_height", "curr_dist", _force],
                     "advance_condition": {"metric": "lifted_rate", "op": ">",
                                           "threshold": 0.2, "sustain_readings": 5}}

        def gates(code, stage, pl, idx):
            return {g: ok for g, ok, _ in V.run_generic_gates(
                code, stage, meas, V, plan=pl, stage_idx=idx)}

        # Reach and grasp share the iter: entry is the 0.34 m approach stop.
        merged = [approach, grasp_far]
        far_air = gates(air_close, grasp_far, merged, 1)
        far_jaw = gates(jaw_reach, grasp_far, merged, 1)
        check("reach+grasp air-close fails jaw", far_air.get("jaw_contact") is False)
        check("reach+grasp air-close has no engagement_gradient", "engagement_gradient" not in far_air)
        check("reach+grasp jaw reward passes jaw and approach",
              far_jaw.get("jaw_contact") is True and far_jaw.get("hand_approach") is True)
        check("reach+grasp force-only does not pay for closing",
              far_jaw.get("close_when_near") is False)
        check("reach+grasp air-close pays at the far entry",
              far_air.get("no_air_close") is False)

        close_near = (
            "def compute_reward_eureka(curr_dist: torch.Tensor, gripper_force: torch.Tensor, "
            "actions: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:\n"
            "    near = (curr_dist < 0.03).float()\n"
            "    # Tip weight clears stall→jaw tip_floor (~1.0); close only at the jaw.\n"
            "    total = -4.0 * curr_dist + gripper_force + "
            "near * torch.clamp(-actions[:, 6], 0.0, 1.0)\n"
            "    return total, {'r': total}\n")
        far_good = gates(close_near, grasp_far, merged, 1)
        check("reach+grasp close-when-near passes jaw, approach, close, and no air close",
              far_good.get("jaw_contact") is True and far_good.get("hand_approach") is True
              and far_good.get("close_when_near") is True and far_good.get("no_air_close") is True
              and far_good.get("no_early_close") is True)
        check("reach+grasp linear reach passes no_hover_approach",
              far_good.get("no_hover_approach") is True)
        check("reach+grasp distance-only arm step fails arm_aim",
              far_good.get("arm_aim") is False)
        early = close_near.replace("(curr_dist < 0.03)", "(curr_dist < 0.08)")
        far_early = gates(early, grasp_far, merged, 1)
        check("reach+grasp close from 8 cm fails no_early_close",
              far_early.get("no_early_close") is False)
        aim_code = (
            "def compute_reward_eureka(curr_dist: torch.Tensor, gripper_force: torch.Tensor, "
            "actions: torch.Tensor, ee_pos: torch.Tensor, cube_pos: torch.Tensor, "
            "base_yaw_quat: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:\n"
            "    q = base_yaw_quat\n"
            "    v = cube_pos - ee_pos\n"
            "    xyz = q[:, :3]\n"
            "    w = q[:, 3:4]\n"
            "    a = v * (2.0 * w * w - 1.0)\n"
            "    b = torch.cross(xyz, v, dim=-1) * w * 2.0\n"
            "    c = xyz * torch.sum(xyz * v, dim=-1, keepdim=True) * 2.0\n"
            "    rel = a - b + c\n"
            "    ideal = torch.clamp(rel / 0.02, -1.0, 1.0)\n"
            "    aim = -4.0 * torch.norm(actions[:, 0:3] - ideal, dim=-1)\n"
            "    reach = 8.0 * (torch.exp(-5.0 * curr_dist) - 1.0)\n"
            "    grasp = (actions[:, 6] < 0.0).float() * 6.0 * torch.exp(-80.0 * curr_dist)\n"
            "    total = reach + gripper_force + aim + grasp\n"
            "    return total, {'r': total}\n")
        lin_code = aim_code.replace(
            "    ideal = torch.clamp(rel / 0.02, -1.0, 1.0)\n"
            "    aim = -4.0 * torch.norm(actions[:, 0:3] - ideal, dim=-1)\n",
            "    rel = rel / (torch.norm(rel, dim=-1, keepdim=True) + 1e-6)\n"
            "    aim = torch.sum(actions[:, 0:3] * rel, dim=-1)\n")
        far_lin = gates(lin_code, grasp_far, merged, 1)
        check("reach+grasp direction-only arm step fails arm_aim",
              far_lin.get("arm_aim") is False)
        far_aim = gates(aim_code, grasp_far, merged, 1)
        double_yaw = (
            "def compute_reward_eureka(curr_dist: torch.Tensor, gripper_force: torch.Tensor, "
            "actions: torch.Tensor, ee_pos: torch.Tensor, cube_pos: torch.Tensor, "
            "base_yaw_quat: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:\n"
            "    q = base_yaw_quat\n"
            "    v = cube_pos - ee_pos\n"
            "    yaw = torch.atan2(2.0 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]), "
            "1.0 - 2.0 * (q[:, 1] * q[:, 1] + q[:, 2] * q[:, 2]))\n"
            "    theta = 2.0 * yaw\n"
            "    c = torch.cos(-theta)\n"
            "    s = torch.sin(-theta)\n"
            "    rel = torch.stack([v[:, 0] * c - v[:, 1] * s, v[:, 0] * s + v[:, 1] * c, v[:, 2]], dim=-1)\n"
            "    ideal = torch.clamp(rel / 0.02, -1.0, 1.0)\n"
            "    aim = -4.0 * torch.norm(actions[:, 0:3] - ideal, dim=-1)\n"
            "    reach = 8.0 * (torch.exp(-5.0 * curr_dist) - 1.0)\n"
            "    grasp = (actions[:, 6] < 0.0).float() * 6.0 * torch.exp(-80.0 * curr_dist)\n"
            "    total = reach + gripper_force + aim + grasp\n"
            "    return total, {'r': total}\n")
        far_double = gates(double_yaw, grasp_far, merged, 1)
        check("reach+grasp 2x yaw rotation fails arm_aim", far_double.get("arm_aim") is False)
        check("reach+grasp yaw-frame aim passes arm_aim and the grasp gates",
              far_aim.get("arm_aim") is True and far_aim.get("jaw_contact") is True
              and far_aim.get("no_hover_approach") is True
              and far_aim.get("open_hand_progress") is True
              and far_aim.get("grasp_scales") is True
              and far_aim.get("close_when_near") is True
              and far_aim.get("no_early_close") is True
              and far_aim.get("no_air_close") is True
              and far_aim.get("open_side_flat") is True
              and far_aim.get("close_worth") is True
              and far_aim.get("tip_aim") is True
              and far_aim.get("tip_finish") is True)
        weak_close = aim_code.replace(
            "    grasp = (actions[:, 6] < 0.0).float() * 6.0 * torch.exp(-80.0 * curr_dist)\n",
            "    grasp = (actions[:, 6] < 0.0).float() * 1.0 * torch.exp(-40.0 * curr_dist)\n")
        far_weak_close = gates(weak_close, grasp_far, merged, 1)
        check("reach+grasp tiny close vs tip-in fails close_worth",
              far_weak_close.get("close_worth") is False
              and far_weak_close.get("arm_aim") is True
              and far_weak_close.get("close_when_near") is True)
        # One-sided aim: toward pays, but the opposite step scores the same as zero.
        relu_aim = aim_code.replace(
            "    aim = -4.0 * torch.norm(actions[:, 0:3] - ideal, dim=-1)\n",
            "    prog = torch.norm(ideal, dim=-1) - torch.norm(actions[:, 0:3] - ideal, dim=-1)\n"
            "    aim = 2.0 * torch.clamp(prog, min=0.0)\n")
        far_relu = gates(relu_aim, grasp_far, merged, 1)
        check("reach+grasp ReLU aim fails tip_aim",
              far_relu.get("tip_aim") is False
              and far_relu.get("arm_aim") is True)
        tip_flat = aim_code.replace(
            "    reach = 8.0 * (torch.exp(-5.0 * curr_dist) - 1.0)\n",
            "    d = torch.maximum(curr_dist, torch.full_like(curr_dist, 0.12))\n"
            "    reach = 8.0 * (torch.exp(-5.0 * d) - 1.0)\n")
        far_tip_flat = gates(tip_flat, grasp_far, merged, 1)
        check("reach+grasp saturate at 12 cm fails tip_finish",
              far_tip_flat.get("tip_finish") is False
              and far_tip_flat.get("arm_aim") is True)
        open_pen = aim_code.replace(
            "    total = reach + gripper_force + aim + grasp\n",
            "    open_pen = -2.0 * (1.0 - actions[:, 6]) * (curr_dist > 0.03).float()\n"
            "    total = reach + gripper_force + aim + grasp + open_pen\n")
        far_open_pen = gates(open_pen, grasp_far, merged, 1)
        check("reach+grasp open penalty in 1 - actions[:, 6] fails open_side_flat",
              far_open_pen.get("open_side_flat") is False
              and far_open_pen.get("no_early_close") is True)
        far_charge = aim_code.replace(
            "    total = reach + gripper_force + aim + grasp\n",
            "    shut = (actions[:, 6] < 0.0).float() * (curr_dist > 0.03).float()\n"
            "    total = reach + gripper_force + aim + grasp - 1.0 * shut\n")
        far_charged = gates(far_charge, grasp_far, merged, 1)
        check("reach+grasp charge for closing far from the cube fails open_side_flat",
              far_charged.get("open_side_flat") is False)
        near_charge = aim_code.replace(
            "    total = reach + gripper_force + aim + grasp\n",
            "    band = ((curr_dist > 0.03) & (curr_dist < 0.10)).float()\n"
            "    shut = (actions[:, 6] < 0.0).float() * band\n"
            "    total = reach + gripper_force + aim + grasp - 1.0 * shut\n")
        near_charged = gates(near_charge, grasp_far, merged, 1)
        check("reach+grasp charge for closing only 3-10 cm out passes open_side_flat",
              near_charged.get("open_side_flat") is True)
        under7 = aim_code.replace(
            "    grasp = (actions[:, 6] < 0.0).float() * 6.0 * torch.exp(-80.0 * curr_dist)\n",
            "    grasp = (curr_dist < 0.07).float() * torch.clamp(-actions[:, 6], 0.0, 1.0)\n")
        far_under7 = gates(under7, grasp_far, merged, 1)
        check("reach+grasp cutoff just under 7 cm fails no_early_close",
              far_under7.get("no_early_close") is False)
        soft7 = aim_code.replace(
            "    grasp = (actions[:, 6] < 0.0).float() * 6.0 * torch.exp(-80.0 * curr_dist)\n",
            "    grasp = (curr_dist < 0.07).float() * 2.0 * torch.exp(-50.0 * curr_dist) "
            "* (actions[:, 6] < 0.0).float()\n")
        far_soft7 = gates(soft7, grasp_far, merged, 1)
        check("reach+grasp exp(-50) cutoff at 7 cm fails no_early_close",
              far_soft7.get("no_early_close") is False)
        flat_close = aim_code.replace(
            "    grasp = (actions[:, 6] < 0.0).float() * 6.0 * torch.exp(-80.0 * curr_dist)\n",
            "    grasp = (curr_dist < 0.03).float() * torch.clamp(-actions[:, 6], 0.0, 1.0)\n")
        far_flat = gates(flat_close, grasp_far, merged, 1)
        check("reach+grasp flat close inside 3 cm fails grasp_scales",
              far_flat.get("grasp_scales") is False
              and far_flat.get("no_early_close") is True
              and far_flat.get("open_hand_progress") is True)
        shallow = aim_code.replace(
            "    reach = 8.0 * (torch.exp(-5.0 * curr_dist) - 1.0)\n",
            "    reach = 2.0 / (1.0 + 10.0 * curr_dist)\n")
        far_shallow = gates(shallow, grasp_far, merged, 1)
        check("reach+grasp shallow inverse distance fails open_hand_progress",
              far_shallow.get("open_hand_progress") is False
              and far_shallow.get("arm_aim") is True)
        late_only = aim_code.replace(
            "    reach = 8.0 * (torch.exp(-5.0 * curr_dist) - 1.0)\n"
            "    grasp = (actions[:, 6] < 0.0).float() * 6.0 * torch.exp(-80.0 * curr_dist)\n"
            "    total = reach + gripper_force + aim + grasp\n",
            "    close_bonus = torch.clamp(0.10 - curr_dist, min=0.0) / 0.10\n"
            "    grasp = (curr_dist < 0.03).float() * torch.clamp(-actions[:, 6], 0.0, 1.0)\n"
            "    total = gripper_force + aim + 4.0 * close_bonus + grasp\n")
        far_late = gates(late_only, grasp_far, merged, 1)
        check("reach+grasp bonus only inside 10 cm fails open_hand_progress",
              far_late.get("open_hand_progress") is False
              and far_late.get("arm_aim") is True)
        weak_soft = (
            "def compute_reward_eureka(curr_dist: torch.Tensor, gripper_force: torch.Tensor, "
            "actions: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:\n"
            "    near = (curr_dist < 0.06).float()\n"
            "    tip = 2.0 / (1.0 + 20.0 * curr_dist)\n"
            "    total = tip + (1.0 - near) * torch.clamp(actions[:, 6], 0.0, 1.0) "
            "+ near * torch.clamp(-actions[:, 6], 0.0, 1.0) + gripper_force\n"
            "    return total, {'r': total}\n")
        far_weak = gates(weak_soft, grasp_far, merged, 1)
        check("reach+grasp weak soft tip fails no_hover_approach (stall tip < close)",
              far_weak.get("no_hover_approach") is False)
        distance_only = (
            "def compute_reward_eureka(curr_dist: torch.Tensor, gripper_force: torch.Tensor"
            ") -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:\n"
            "    total = torch.exp(-5.0 * curr_dist) + torch.clamp(gripper_force, 0.0, 6.0) / 6.0\n"
            "    return total, {'r': total}\n")
        far_distance = gates(distance_only, grasp_far, merged, 1)
        check("distance plus force fails close_when_near",
              far_distance.get("close_when_near") is False)
        hover_plateau = (
            "def compute_reward_eureka(curr_dist: torch.Tensor, gripper_force: torch.Tensor, "
            "actions: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:\n"
            "    d = torch.maximum(curr_dist, torch.full_like(curr_dist, 0.18))\n"
            "    near = (curr_dist < 0.08).float()\n"
            "    total = 1.0 / (1.0 + 10.0 * d) + gripper_force + near * (-actions[:, 6])\n"
            "    return total, {'r': total}\n")
        far_hover = gates(hover_plateau, grasp_far, merged, 1)
        check("reach+grasp plateau at 0.18 m fails no_hover_approach",
              far_hover.get("no_hover_approach") is False)
        frontload = (
            "def compute_reward_eureka(curr_dist: torch.Tensor, gripper_force: torch.Tensor, "
            "actions: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:\n"
            "    # Most pay 0.34→0.17; only a trickle 0.17→0.05\n"
            "    far = torch.clamp((0.34 - curr_dist) / 0.17, 0.0, 1.0)\n"
            "    near_band = torch.clamp((0.17 - curr_dist) / 0.12, 0.0, 1.0)\n"
            "    reach = 1.0 * far + 0.1 * near_band\n"
            "    near = (curr_dist < 0.08).float()\n"
            "    total = reach + gripper_force + near * (-actions[:, 6])\n"
            "    return total, {'r': total}\n")
        far_front = gates(frontload, grasp_far, merged, 1)
        check("reach+grasp front-loaded reach fails no_hover_approach",
              far_front.get("no_hover_approach") is False)

        # Grasp is its own iter after a reach that ends on the cube.
        alone = [approach, reach, grasp_near]
        near_jaw = gates(jaw_reach, grasp_near, alone, 2)
        check("grasp-alone jaw reward passes jaw", near_jaw.get("jaw_contact") is True)
        check("grasp-alone does not ask the jaw reward to reach in", "hand_approach" not in near_jaw)
        check("grasp-alone does not require open_hand_progress", "open_hand_progress" not in near_jaw)
        check("grasp-alone does not require grasp_scales", "grasp_scales" not in near_jaw)
        check("grasp-alone still has engagement_gradient", near_jaw.get("engagement_gradient") is True)
        check("grasp-alone force-only does not pay for closing",
              near_jaw.get("close_when_near") is False)

        # Grasp folded into the lift, after a reach. Hand is already there.
        folded_near = [approach, reach, lift_fold]
        lift_jaw = (
            "def compute_reward_eureka(curr_dist: torch.Tensor, curr_height: torch.Tensor, "
            f"{_force}: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:\n"
            f"    total = curr_height * 10.0 - curr_dist + {_force}\n"
            "    return total, {'r': total}\n")
        near_lift = gates(lift_jaw, lift_fold, folded_near, 2)
        check("grasp+lift after reach pays the jaw", near_lift.get("jaw_contact") is True)
        check("grasp+lift after reach does not require hand_approach", "hand_approach" not in near_lift)

        # Grasp folded into the lift with no reach stage. Hand is still at 0.34 m.
        folded_far = [approach, lift_fold]
        far_lift = gates(lift_jaw, lift_fold, folded_far, 1)
        check("grasp+lift from 0.34 pays jaw and approach",
              far_lift.get("jaw_contact") is True and far_lift.get("hand_approach") is True)

    print("== ratchet slip pricing ==")
    code = open(os.path.join(FX, "lift_ratchet_winner.py")).read()
    p = json.load(open(os.path.join(FX, "lift_ratchet_params.json")))
    p = p.get("params", p)
    res = {g: ok for g, ok, _ in V.run_generic_gates(
        code, plan[3], meas, V, params=p, plan=plan, stage_idx=3)}
    check("ratchet fails attempt_vs_hold", res.get("attempt_vs_hold") is False)

    print("== approach facing stays off without the manifest key ==")
    app_only = {"name": "approach", "progress_variables": ["base_obj_dis", "actions"],
                "advance_condition": {"metric": "arrived_base_obj_dis", "op": "<",
                                      "threshold": 0.34, "sustain_readings": 5}}
    dist_only = (
        "def compute_reward_eureka(base_obj_dis: torch.Tensor)"
        " -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:\n"
        "    total = -base_obj_dis\n"
        "    return total, {'r': total}\n")
    app_res = {g: ok for g, ok, _ in V.run_generic_gates(
        dist_only, app_only, meas, V, plan=[app_only], stage_idx=0)}
    check("approach_facing is not produced", "approach_facing" not in app_res,
          str(sorted(app_res)))

    print("== entry-state chain ==")
    e2 = V.derive_entry_state(2, plan, meas)
    check("grasp entry at contact", abs(e2["curr_dist"] - 0.05) < 1e-9, f"cd={e2['curr_dist']}")
    e1 = V.derive_entry_state(1, plan, meas)
    check("reach entry at approach threshold", abs(e1["curr_dist"] - 0.75) < 1e-9)

    if failures:
        print(f"\nREGRESSION FAILURES: {failures}"); sys.exit(1)
    print("\nALL REGRESSION CHECKS PASS")

if __name__ == "__main__":
    main()
