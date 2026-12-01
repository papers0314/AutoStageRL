"""VLM task decomposition.

The iter-0 VLM emits a stage_plan; this module validates it, compiles each
stage's advance_condition into an evaluator over logged metrics, and maps the
plan onto the cfg.stages structure the pipeline already consumes.

Design rules:
- The VLM decides the stage list, descriptions, variables, and done-conditions.
- The harness evaluates those conditions from logged metrics. No VLM call at check time.
- Plans of 1 to 5 stages are legal.
- Bad plans are expected input: validation rejects cheaply, the condition
  mechanism catches survivable misjudgments (budget-miss -> reported back).
"""

import json
import logging
import os

logger = logging.getLogger(__name__)

# Metrics the env computes and logs every flush, reward-independent.
# name -> one-line behavioral semantics (rendered into the decomposition
# prompt).
from eureka_extensions.embodiment import load as _load_embodiment
_EMB = _load_embodiment()
METRIC_MANIFEST = _EMB.metrics  # embodiments/<name>/manifest.yaml

# Env variables a stage may nominate for reward design.
# name -> one-line doc. The manifest includes the behavior each variable measures.
VARIABLE_MANIFEST = _EMB.variables  # embodiments/<name>/manifest.yaml

_OPS = {">": lambda a, b: a > b, "<": lambda a, b: a < b,
        ">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b}

def max_stages():
    """Stage cap. A plan may contain 1 to 5 stages on every embodiment."""
    return int(_EMB.raw.get("max_stages", 5))


MIN_SUSTAIN = 3


def validate_stage_plan(plan):
    """Return (ok: bool, errors: list[str]). Errors are written for feedback
    to the VLM (diagnostic retry pattern -- specific, actionable)."""
    errors = []
    if not isinstance(plan, list):
        return False, ["stage_plan must be a JSON list of stage objects"]
    if not (1 <= len(plan) <= max_stages()):
        errors.append(f"stage_plan has {len(plan)} stages; allowed range is 1..{max_stages()}. "
                      "Merge micro-steps that share a progress variable; split only "
                      "where the skill and its progress signal genuinely change.")
    seen_names = set()
    for i, st in enumerate(plan):
        if not isinstance(st, dict):
            errors.append(f"stage[{i}] is not an object"); continue
        for field in ("name", "description", "advance_condition",
                      "progress_variables", "mask_arm"):
            if field not in st:
                errors.append(f"stage[{i}] missing required field '{field}'")
        name = st.get("name", f"stage{i}")
        if name in seen_names:
            errors.append(f"duplicate stage name '{name}'")
        seen_names.add(name)
        for v in st.get("progress_variables", []):
            if v not in VARIABLE_MANIFEST:
                errors.append(f"stage[{i}] '{name}': unknown variable '{v}'. "
                              f"Choose only from the documented environment variables.")
        cond = st.get("advance_condition")
        if isinstance(cond, dict):
            errors.extend(_validate_condition(cond, i, name))
        elif cond is not None:
            errors.append(f"stage[{i}] '{name}': advance_condition must be an object "
                          "{metric, op, threshold, sustain_readings}")
        # Goal-coverage rule: a stage whose variables let its reward drive a
        # coupled skill (e.g. squatting) must end on a metric that cannot be met without that skill;
        # otherwise selection can pick a candidate that skipped it. Rules come from the
        # embodiment manifest (goal_coverage_rules); absent -> no check.
        for _rule in (_EMB.raw.get("goal_coverage_rules") or []):
            _vars = set(_rule.get("variables", []))
            if (_vars & set(st.get("progress_variables", []))) and isinstance(cond, dict) \
                    and cond.get("metric") not in set(_rule.get("verifying_metrics", [])):
                errors.append(f"stage[{i}] '{name}': " + str(_rule.get("message", "a goal is not verified by its advance_condition")))
    for _rule in (_EMB.raw.get("goal_coverage_rules") or []):
        if not _rule.get("required"):
            continue
        _vm, _vars = set(_rule.get("verifying_metrics", [])), set(_rule.get("variables", []))
        _k = next((j for j, s_ in enumerate(plan) if isinstance(s_, dict)
                   and (s_.get("advance_condition") or {}).get("metric") in _vm), None)
        if _k is not None and not any(_vars & set(plan[j].get("progress_variables") or [])
                                      for j in range(_k + 1) if isinstance(plan[j], dict)):
            errors.append(f"no stage up to '{plan[_k].get('name')}' declares any of {sorted(_vars)}, so no "
                          "reward can pay for that skill explicitly; add them to the stage that performs it.")
    # Seam rule: a stage certified by an ENGAGEMENT-class
    # metric (gripper closure at the object) can be dropped by the next stage.
    # An open hand at the cube keeps curr_dist small, so no distance or height
    # variable observes the loss. A grasp certified by grasp_rate, followed by
    # a stage that declares only curr_height and highest_object, rejects any
    # reward that mentions the grip. The composed pay for keeping the grip is
    # then about 0.26 per step, and the skill is gone within a few thousand
    # steps. Distance and height seams need no such rule: dropping them is
    # visible to the next stage's own variables.
    from eureka_extensions.validation import (
        METRIC_TO_STATE, ENGAGEMENT_METRICS, stage_owns_grasp, grasp_force_name, object_text)
    _force_name = grasp_force_name()
    _ms = _EMB.raw["gate_model"]["mock_state"]
    _hold_n = float(_ms.get("engaged_jaw_force", _ms.get("engaged_finger_force", 6.0)))
    for i, st in enumerate(plan):
        if not isinstance(st, dict):
            continue
        if stage_owns_grasp(st, plan, i) and _force_name not in (st.get("progress_variables") or []):
            errors.append(object_text(
                f"stage[{i}] '{st.get('name', f'stage{i}')}': this stage is the one that must put the "
                f"cube between the jaws (no earlier stage certifies grasp_rate). progress_variables must "
                f"include '{_force_name}'. It is 0 until the object is between the jaws and about {_hold_n:g} N for "
                f"a real hold. Closing the gripper in the air does not count. Add it and keep every "
                f"existing entry."))
    # Auto-carry: a stage that advances on carried_ep
    # never sees a hold if the plan skipped grasp. Jaw force stays 0 until the
    # pads meet the bottle, so a reward that cannot name actions never pays for
    # the close command, the hand hovers open, and the base never starts the route.
    if (_EMB.raw.get("gate_model") or {}).get("auto_carry"):
        grasp_at = next((j for j, s_ in enumerate(plan) if isinstance(s_, dict)
                         and (s_.get("advance_condition") or {}).get("metric") == "grasp_rate"), None)
        for i, st in enumerate(plan):
            if not isinstance(st, dict):
                continue
            metric = (st.get("advance_condition") or {}).get("metric")
            name = st.get("name", f"stage{i}")
            if metric == "grasp_rate" and "actions" not in (st.get("progress_variables") or []):
                errors.append(
                    f"stage[{i}] '{name}': a grasp_rate stage must list actions in progress_variables. "
                    f"Jaw force stays 0 until the pads meet the object, so the close command "
                    f"(actions[:, 6] < 0) has to be payable. Add actions and keep every existing entry.")
            if metric == "diag_frac_carried_ep" and (grasp_at is None or grasp_at >= i):
                errors.append(
                    f"stage[{i}] '{name}': diag_frac_carried_ep cannot be the first hold. "
                    f"Add an earlier stage that advances on grasp_rate and lists actions, "
                    f"curr_dist, and gripper_force. The base does not drive the carry route until the object is held.")
        # B1/G1 shape: a closest_dist reach stage learns to
        # park beside the bottle. The next stage then starts with the hand already
        # "near", so the aim gates never run and a close misses the jaws. Reach and
        # grasp share one grasp_rate stage that starts with the hand still far.
        # The stage before it locks the arm, the same way B1 and G1 approach.
        reach_metrics = ("closest_dist", "curr_dist")
        before = plan if grasp_at is None else plan[:grasp_at]
        for i, st in enumerate(before):
            if not isinstance(st, dict) or st.get("mask_arm"):
                continue
            metric = (st.get("advance_condition") or {}).get("metric")
            if metric in reach_metrics:
                errors.append(
                    f"stage[{i}] '{st.get('name', f'stage{i}')}': reach and grasp share one "
                    f"grasp_rate stage, like B1/G1: approach with the arm masked, then grasp "
                    f"from far. Do not advance an arm stage on {metric}.")
        if grasp_at is not None and grasp_at > 0:
            prev = plan[grasp_at - 1]
            if isinstance(prev, dict) and not prev.get("mask_arm"):
                errors.append(
                    f"stage[{grasp_at}] '{plan[grasp_at].get('name', f'stage{grasp_at}')}': "
                    f"the stage before grasp_rate must lock the arm (mask_arm true), or grasp "
                    f"must be the first stage. Reach and grasp share this one stage.")
    # H2Q_SKIP_SEAM_RULE=1 is the one-off switch for the no-seam ablation.
    # It skips this check and the seam guidance in the stage prompts. Every other plan rule still runs.
    if os.environ.get("H2Q_SKIP_SEAM_RULE") != "1":
        for i in range(1, len(plan)):
            if not (isinstance(plan[i-1], dict) and isinstance(plan[i], dict)):
                continue
            prev_cond = plan[i-1].get("advance_condition") or {}
            m = prev_cond.get("metric")
            if m in ENGAGEMENT_METRICS and m in METRIC_TO_STATE:
                # The engagement metric's state variable and the action.
                # Jaw force is not part of this check: the manifest already
                # names the state that metric reads.
                need = {METRIC_TO_STATE[m][0], "actions"}
                have = set(plan[i].get("progress_variables", []))
                missing = sorted(need - have)
                if missing:
                    pname = plan[i-1].get("name", f"stage{i-1}")
                    cname = plan[i].get("name", f"stage{i}")
                    errors.append(
                        f"stage[{i}] '{cname}': previous stage '{pname}' is certified by "
                        f"engagement metric '{m}'. '{cname}'.progress_variables must contain "
                        f"that metric's state variable and the action, {sorted(need)}; "
                        f"it currently has {sorted(have)} and is missing {missing}. "
                        f"ADD the missing ones and KEEP every existing entry, "
                        f"so its rewards can maintain the certified behavior.")
    # Approach facing: arrived_base_obj_dis ignores a
    # robot that is not pointing at the handle. A distance-only reward pays the same
    # after the base turns sideways, the policy does that, and the metric stays at 2.0.
    _af = (_EMB.raw.get("approach_facing_gate") or {})
    if _af:
        _need = list(_af.get("variables") or [])
        _metric = _af.get("metric")
        for i, st in enumerate(plan):
            if not isinstance(st, dict):
                continue
            if (st.get("advance_condition") or {}).get("metric") != _metric:
                continue
            have = list(st.get("progress_variables") or [])
            missing = [v for v in _need if v not in set(have)]
            if missing:
                errors.append(
                    f"stage[{i}] '{st.get('name', f'stage{i}')}': advance_condition metric "
                    f"'{_metric}' counts only robots facing the handle. "
                    f"progress_variables must contain ALL of {_need}; it currently has "
                    f"{sorted(have)} and is missing {missing}. ADD the missing ones and KEEP "
                    f"every existing entry. Yaw from base_yaw_quat [x, y, z, w] is "
                    f"atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z)). "
                    f"delta = handle_pos[:, :2] - robot_base_pos[:, :2]. "
                    f"bearing = atan2(cos(yaw)*delta_y - sin(yaw)*delta_x, "
                    f"cos(yaw)*delta_x + sin(yaw)*delta_y). bearing 0 faces the handle.")
    return (len(errors) == 0), errors


def _validate_condition(cond, i, name):
    errs = []
    m = cond.get("metric")
    if m not in set(METRIC_MANIFEST):
        errs.append(f"stage[{i}] '{name}': condition metric '{m}' is not a logged metric. "
                    f"Choose from: {sorted(METRIC_MANIFEST)}")
    if cond.get("op") not in _OPS:
        errs.append(f"stage[{i}] '{name}': condition op must be one of {list(_OPS)}")
    try:
        float(cond.get("threshold"))
    except (TypeError, ValueError):
        errs.append(f"stage[{i}] '{name}': condition threshold must be numeric")
    else:
        thr = float(cond.get("threshold"))
        # P3: reach-type conditions must use banked minimum, not snapshot mean
        if m == "curr_dist" and cond.get("op") in ("<", "<="):
            errs.append(f"stage[{i}] '{name}': curr_dist is a snapshot mean whose floor is set by "
                        f"the walk-in phase (~0.15), not by skill; a '<' condition on it is "
                        f"unattainable. Use metric 'closest_dist' (banked per-episode minimum) "
                        f"with the same threshold instead.")
        # P2: threshold must lie inside manifest-documented attainable bands
        from eureka_extensions.validation import CONDITION_BANDS
        band = (CONDITION_BANDS or {}).get(m)
        if band:
            lo, hi = band.get("min_threshold"), band.get("max_threshold")
            if lo is not None and cond.get("op") in ("<", "<=") and thr < float(lo):
                errs.append(f"stage[{i}] '{name}': threshold {thr} for '{m}' is below the "
                            f"attainable floor {lo} documented in the embodiment manifest "
                            f"(condition_bands). Choose a threshold >= {lo}.")
            if hi is not None and cond.get("op") in (">", ">=") and thr > float(hi):
                errs.append(f"stage[{i}] '{name}': threshold {thr} for '{m}' exceeds the "
                            f"attainable ceiling {hi} documented in the embodiment manifest "
                            f"(condition_bands). Choose a threshold <= {hi}.")
    try:
        if int(cond.get("sustain_readings", 0)) < MIN_SUSTAIN:
            errs.append(f"stage[{i}] '{name}': sustain_readings must be >= {MIN_SUSTAIN} "
                        "(single snapshots are noise; lifted_rate is a brief-state snapshot)")
    except (TypeError, ValueError):
        errs.append(f"stage[{i}] '{name}': sustain_readings must be an integer")
    return errs


def clip_plan_thresholds(plan):
    """Bring each advance threshold inside the robot's measured limits.

    A '<' threshold below the attainable floor is raised to that floor.
    A '>' threshold above the attainable ceiling is lowered to that ceiling.
    """
    from eureka_extensions.validation import CONDITION_BANDS
    if not isinstance(plan, list):
        return plan
    for st in plan:
        if not isinstance(st, dict):
            continue
        cond = st.get("advance_condition")
        if not isinstance(cond, dict):
            continue
        band = (CONDITION_BANDS or {}).get(cond.get("metric")) or {}
        try:
            thr = float(cond.get("threshold"))
        except (TypeError, ValueError):
            continue
        op = cond.get("op")
        lo, hi = band.get("min_threshold"), band.get("max_threshold")
        if lo is not None and op in ("<", "<=") and thr < float(lo):
            cond["threshold"] = float(lo)
        if hi is not None and op in (">", ">=") and thr > float(hi):
            cond["threshold"] = float(hi)
    return plan


def compile_condition(cond):
    """Compile an advance_condition into fn(epoch_history: dict[str, list]) -> bool.
    True iff the last `sustain_readings` values of `metric` all satisfy op/threshold."""
    metric, op = cond["metric"], _OPS[cond["op"]]
    thr, n = float(cond["threshold"]), int(cond["sustain_readings"])

    def check(epoch_history):
        series = epoch_history.get(metric, [])
        if len(series) < n:
            return False
        return all(op(float(x), thr) for x in series[-n:])
    return check


def plan_to_stages(plan):
    """Map a validated plan onto the cfg.stages-shaped list the pipeline consumes.
    Wiring into eureka.py happens post-run-C; this is the pure transform."""
    stages = []
    for st in plan:
        stages.append({
            "name": st["name"],
            "description": st["description"],
            "mask_arm": bool(st.get("mask_arm", False)),
            "resume_from_prev": True,
            "advance_condition": st.get("advance_condition"),
            "progress_variables": list(st.get("progress_variables", [])),
        })
    if stages:
        stages[0]["resume_from_prev"] = False
    return stages


# ============================================================================
# Stage -> prompt artifacts assembler (replaces hand-written per-stage prompts
# for auto-decomposed curricula). Pure transform; no VLM calls.
# ============================================================================

_STAGE_ADDENDUM_TEMPLATE = (
    "\n\nStage: {name} (additive composition mode, auto-decomposed). "
    "Earlier stages' rewards are already provided as frozen base layers; your "
    "reward is ADDED on top. Your job this stage: {description} "
    "\n\nDO NOT include reward terms for other stages' skills; those are "
    "handled by frozen layers or later stages. That includes PENALTIES on actions "
    "later stages need (for example squatting, moving the arm or closing the gripper): "
    "your reward stays active as a frozen layer during every later stage, so such a "
    "penalty keeps fighting those stages. Use ONLY the variables "
    "documented for this stage. "
    "\n\nThis stage is trained until: {condition_text}. Design the reward so "
    "genuine progress toward that criterion pays from the very first step of "
    "improvement (no dead zones at the starting state)."
)

_STAGE_REFINE_TEMPLATE = (
    "You are refining a {name}-stage reward in an auto-decomposed curriculum. "
    "The stage's goal: {description} Training advances when {condition_text}. "
    "ONLY tune parameters governing this stage's skill; parameters from frozen "
    "earlier layers are not yours to change."
)


def _condition_text(cond):
    if not cond:
        return "(budget exhausted)"
    return (f"{cond['metric']} {cond['op']} {cond['threshold']} for "
            f"{cond['sustain_readings']} consecutive readings")


def assemble_stage_prompts(plan):
    """For each validated stage: build the four per-stage artifacts the
    pipeline needs (system addendum, OBS doc, purity set, refine guidance).
    Returns list of dicts aligned with plan order."""
    out = []
    for _si, st in enumerate(plan):
        cond_text = _condition_text(st.get("advance_condition"))
        prev = plan[_si - 1] if _si > 0 else None
        prev_cond = (prev or {}).get("advance_condition")
        # Seam guidance: a freshly trained skill has no
        # innate persistence -- if the next stage's reward pays nothing for the
        # certified behavior, PPO re-adaptation washes it out (measured:
        # 0.26/step differential, grasp_rate 35% -> 1% in <3000 steps).
        maintain_text = ""
        # Guidance ONLY for engagement-certified predecessors: that is the seam
        # class the validator forces variables into scope for, and the only one
        # needing protection (distance/height seams are visible to the successor's
        # own variables). Firing on ANY predecessor made the VLM write maintenance
        # terms with out-of-scope variables -- purity-rejected every candidate,
        # and every candidate was rejected for naming a variable the stage does not own.
        from eureka_extensions.validation import ENGAGEMENT_METRICS as _ENG
        # H2Q_SKIP_SEAM_RULE=1 also drops this guidance, so the no-seam ablation has neither half.
        if prev_cond and prev_cond.get("metric") in _ENG and os.environ.get("H2Q_SKIP_SEAM_RULE") != "1":
            maintain_text = " ".join([
                chr(10) + "IMPORTANT -- maintain the inherited skill: the previous stage",
                "'" + str(prev.get("name", "?")) + "'",
                "was certified by [" + _condition_text(prev_cond) + "].",
                "That behavior does NOT persist on its own during further training.",
                "Include a weighted term (with a tunable parameter) that keeps paying",
                "for the certified behavior while this stage's new objective is learned;",
                "without it, the inherited skill will degrade and this stage's",
                "objective may become unreachable.",
            ]) + chr(10)
        pvars = list(st.get("progress_variables", []))
        obs_lines = [f"    {v}: {VARIABLE_MANIFEST[v]}"
                     for v in pvars
                     if v in VARIABLE_MANIFEST]
        obs_doc = (f"Environment - STAGE: {st['name']} (auto-decomposed, additive "
                   f"composition).\n{st['description']}\n\n"
                   "Use ONLY these variables in your reward function:\n"
                   + "\n".join(obs_lines) + "\n" + maintain_text)
        out.append({
            "name": st["name"],
            "addendum": _STAGE_ADDENDUM_TEMPLATE.format(
                name=st["name"], description=st["description"],
                condition_text=cond_text),
            "obs_doc": obs_doc,
            "purity_vars": set(pvars) | {"params"},
            "refine_guidance": _STAGE_REFINE_TEMPLATE.format(
                name=st["name"], description=st["description"],
                condition_text=cond_text) + maintain_text,
        })
    return out


# ==========================================================================
# Decomposition prompt fragment -- merged from auto_stages_prompt.py
# ==========================================================================
STAGE_PLAN_INSTRUCTION = """
Additionally, include a third field "stage_plan" in your JSON output.

Watch the demonstration and decompose the task into training stages. Each
stage is trained to convergence before the next begins; earlier stages'
rewards remain active as frozen layers. Decompose only where the skill and
its progress signal genuinely change; merge steps that share a progress
signal. A single stage is acceptable if the task does not benefit from
decomposition. At most {max_stages} stages. Each stage's advance_condition must be impossible to meet without achieving EVERY goal in that stage's description; if one metric cannot guarantee that, move the unverified goal into a stage whose advance_condition requires it.

"stage_plan": [
  {
    "name": "short_identifier",
    "description": "1-3 sentences: what the robot must achieve in this stage",
    "mask_arm": true/false,   // true if the arm should be locked this stage
    "progress_variables": ["..."],  // environment variables (from the documented
                                    // set) that measure this stage's progress;
                                    // this stage's reward may use ONLY these
    "advance_condition": {          // when training advances to the next stage
      "metric": "...",              // one of the LOGGED METRICS listed below
      "op": ">" | "<" | ">=" | "<=",
      "threshold": <number>,
      "sustain_readings": <int >= 3>  // consecutive readings required; single
                                      // snapshots are noisy
    }
  }, ...
]

LOGGED METRICS available for advance_condition (measured by the environment,
independent of any reward function):
{metric_manifest}

Choose conditions that measure the stage's actual skill, not its reward.
The final stage's advance_condition is the task's success criterion.
"""


# Task-agnostic env preamble: states the robot's actual start condition without
# leaking any curriculum. Replaces MANIPULATION_OBS's "has pretrained nav,
# starts near the table" framing, which biased round-1 decomposition into
# omitting locomotion entirely.
ENV_PREAMBLE = _EMB.env_preamble  # embodiments/<name>/manifest.yaml


def render_stage_plan_instruction():
    return (STAGE_PLAN_INSTRUCTION
            .replace("{max_stages}", str(max_stages()))
            .replace("{metric_manifest}",
                     "\n".join(f"    {k}: {v}" for k, v in sorted(METRIC_MANIFEST.items()))))
