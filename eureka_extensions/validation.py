"""Gates, autofix, and retry for generated reward code.

Validates reward code with structural checks and landscape checks (the reward
runs on synthetic states and the shape is checked). On failure, builds a
patch instruction and retries.
"""

import ast
import copy
import importlib.util
import logging
import os
import re
import tempfile
from typing import Dict, List, Optional, Tuple

import torch

# Aliases used by the gate helpers.
import tempfile as _tempfile
import importlib.util as _ilu
import math as _math
import os as _os
import torch as _torch

logger = logging.getLogger(__name__)

# Reward signature helpers (gate-local; see _load_reward_fn and
# _landscape_reach_gradient below). Inlined here because they are
# only used by the gates.

REWARD_HEADER = (
    "from typing import Tuple, Dict\n"
    "import math\n"
    "import torch\n"
    "from torch import Tensor\n"
    "\n"
)

from eureka_extensions.embodiment import load as _load_embodiment_sig
_CANONICAL_SIGNATURE = _load_embodiment_sig().reward_signature_text  # manifest (was a stale 25-arg copy)


def _has_param_knobs(code: str) -> bool:
    """True if the reward reads params, or its hardcoded weights will be lifted into params.

    A literal such as `w_tip = 300.0` is turned into params["w_tip"].
    """
    if "params.get(" in code or "params[" in code:
        return True
    try:
        from eureka import _extract_params_from_hardcoded_reward
        return _extract_params_from_hardcoded_reward(code)[2] > 0
    except Exception:
        return False


def _derive_default_params(code: str) -> Dict[str, float]:
    """Derive a {key: value} mapping for check_gates(..., params=...) calls.

    Resolution order:
    1. Saved schema file: $EUREKA_WORKSPACE_DIR/eureka_params.json (current iter)
       — most accurate; reflects the actual schema Hook 6 wrote.
    2. Extractor on hardcoded code — for raw LLM responses pre-Hook-6 transform.
    3. Heuristic defaults from key-name patterns — fallback when neither above
       applies (e.g. post-extracted code but workspace dir not set).

    Why: gates evaluate the reward by calling the fn. params[k] with k missing
    raises KeyError → TorchScript RuntimeError → reported as landscape gate
    failure → LLM gets phantom feedback. Need real params here.
    """
    # Step 1: extract the keys the CURRENT code references — authoritative for "what's needed"
    needed_keys = set(re.findall(r'''params\[["\'](\w+)["\']\]''', code))

    # Step 2: collect values from saved schema file (covers iter 0 winner's keys)
    saved_values: Dict[str, float] = {}
    workspace_dir = _os.environ.get("EUREKA_WORKSPACE_DIR")
    if workspace_dir:
        schema_path = _os.path.join(workspace_dir, "eureka_params.json")
        if _os.path.exists(schema_path):
            try:
                import json as _json
                with open(schema_path) as f:
                    data = _json.load(f)
                if isinstance(data, dict) and "params" in data:
                    saved_values = {k: float(v) for k, v in data["params"].items()}
            except Exception:
                pass

    # Step 3: Fast path — if every needed key is in saved file, use saved values
    if needed_keys and needed_keys.issubset(set(saved_values.keys())):
        return {k: saved_values[k] for k in needed_keys}

    # Step 4: collect values from extractor on hardcoded code
    extractor_values: Dict[str, float] = {}
    try:
        from eureka import _extract_params_from_hardcoded_reward
        _, schema, n = _extract_params_from_hardcoded_reward(code)
        if n > 0 and isinstance(schema, dict):
            extractor_values = {
                key: float(meta["value"])
                for key, meta in schema.items()
                if isinstance(meta, dict) and "value" in meta
            }
    except Exception:
        pass

    # Step 5: heuristic defaults for any remaining keys
    if not needed_keys:
        # No params usage in code — return whatever we have (extractor + saved)
        out = dict(extractor_values)
        out.update(saved_values)
        return out

    out = {}
    for k in needed_keys:
        if k.startswith("temp_"):
            out[k] = 10.0
        elif "success" in k:
            out[k] = 100.0
        elif "lift" in k:
            out[k] = 50.0
        elif "reach" in k:
            out[k] = 10.0
        elif "nav" in k or "base" in k:
            out[k] = 5.0
        elif k.startswith("w_"):
            out[k] = 5.0
        else:
            out[k] = 1.0

    # Step 6: layer extractor values over heuristics (extractor knows the real coefficients)
    for k, v in extractor_values.items():
        if k in out:
            out[k] = v

    # Step 7: layer saved values over extractor (saved file is authoritative for known keys)
    for k, v in saved_values.items():
        if k in out:
            out[k] = v

    return out


def _has_type_annotations(code_string: str) -> bool:
    import re as _re
    m = _re.search(r"def\s+compute_reward_eureka\s*\(([^)]*)\)\s*(?:->.*?)?:",
                   code_string, _re.DOTALL)
    if not m:
        return True
    sig_body = m.group(1)
    return (": torch.Tensor" in sig_body or ": Tensor" in sig_body
            or ": float" in sig_body or ": Dict" in sig_body)


def _enforce_type_annotations(code_string: str) -> str:
    import re as _re
    if _has_type_annotations(code_string):
        return code_string
    pattern = _re.compile(
        r"def\s+compute_reward_eureka\s*\(.*?\)\s*(?:->.*?)?:",
        _re.DOTALL,
    )
    m = pattern.search(code_string)
    if not m:
        return code_string
    return code_string[:m.start()] + _CANONICAL_SIGNATURE + code_string[m.end():]



# Regex gates: pattern-match the code text.











# Landscape gate support: env feature stubs, mock state, reward eval.


_LANDSCAPE_FN_CACHE = {}



def _load_reward_fn(code: str):
    """Compile LLM reward code into a callable. Cached by code hash."""
    h = hash(code)
    if h in _LANDSCAPE_FN_CACHE:
        return _LANDSCAPE_FN_CACHE[h]

    # Phase 2.5: enforce type annotations on signature (otherwise JIT
    # defaults `params` to Tensor and `params["key"]` crashes at compile).
    code = _enforce_type_annotations(code)

    NL = chr(10)
    if "@torch.jit.script" not in code:
        code = "@torch.jit.script" + NL + code
    code = code.replace("def compute_reward(", "def compute_reward_eureka(")
    header = ("from typing import Tuple, Dict" + NL
              + "import math" + NL
              + "import torch" + NL
              + "from torch import Tensor" + NL + NL)

    with _tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(header)
        f.write(code)
        path = f.name
    try:
        spec = _ilu.spec_from_file_location("_landscape_probe", path)
        mod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fn = mod.compute_reward_eureka
    finally:
        _os.unlink(path)
    _LANDSCAPE_FN_CACHE[h] = fn
    return fn

def _mock_state(base_obj_dis, curr_dist=1.5, curr_height=0.0,
                gripper_closing=False, cube_moving=False,
                lifted=False, lifted_now=False,
                ee_forward_dot_cube=0.0, ee_palm_dot_down=0.0, cube_z_vel=0.0,
                pelvis_z=None, cmd_height=None, squat_action=None,
                global_step=20000.0, num_envs=1,
                finger_force=None,
                gripper_action=None,
                params=None, **extra):
    n = num_envs
    actions = _torch.zeros(n, int(_G["mock_state"]["actions_dim"]))
    _gi = int(_AL["gripper_index"])
    if gripper_action is not None:
        actions[:, _gi] = float(gripper_action)
    elif gripper_closing:
        actions[:, _gi] = float(_AL["gripper_mock_close_value"])
    if squat_action is not None:
        actions[:, int(_AL["base_cmd"]["height"])] = float(squat_action)
    cube_lin_vel = _torch.zeros(n, 3)
    # Posture: pelvis / commanded height from the manifest (absent -> 0.0 = legacy mock).
    _ms = _G['mock_state']
    _rbp = _torch.zeros(n, 3)
    _rbp[:, 2] = float(pelvis_z) if pelvis_z is not None else float(_ms.get('pelvis_height', 0.0))
    _cmd = _torch.zeros(n, int(_ms['commands_dim']))
    _ch = cmd_height if cmd_height is not None else _ms.get('commanded_height')
    if _ch is not None:
        _cmd[:, int(_ms.get('height_command_index', 3))] = float(_ch)
    if cube_moving:
        cube_lin_vel[:, 0] = 0.1
    state = dict(
        curr_dist=_torch.full((n,), float(curr_dist)),
        curr_height=_torch.full((n,), float(curr_height)),
        base_obj_dis=_torch.full((n,), float(base_obj_dis)),
        lifted_object=_torch.full((n,), 1.0 if lifted else 0.0),
        lifted_now=_torch.full((n,), 1.0 if lifted_now else 0.0),
        highest_object=_torch.zeros(n),
        ee_pos=_torch.zeros(n, 3),
        ee_orn=_torch.tensor([[0., 0., 0., 1.]]).repeat(n, 1),
        base_yaw_quat=_torch.tensor([[0., 0., 0., 1.]]).repeat(n, 1),
        cube_pos=_torch.tensor([_G["mock_state"]["cube_pos"]], dtype=_torch.float).repeat(n, 1),
        robot_base_pos=_rbp,
        robot_base_vel=_torch.zeros(n, 3),
        dof_vel=_torch.zeros(n, int(_G["mock_state"]["dof_vel_dim"])),
        actions=actions,
        last_actions=_torch.zeros(n, int(_G["mock_state"]["last_actions_dim"])),
        commands=_cmd,
        table_heights=_torch.full((n,), float(_G["mock_state"]["table_height"])),
        **{k: float(v) for k, v in _G["mock_state"]["floats"].items()},
        global_step_counter=global_step,
        ee_forward_dot_cube=_torch.full((n,), float(ee_forward_dot_cube)),
        ee_palm_dot_down=_torch.full((n,), float(ee_palm_dot_down)),
        cube_z_vel=_torch.full((n,), float(cube_z_vel)),
        # Best-so-far trackers (default to current values; gates evaluate "fresh episode" state)
        closest_dist=_torch.full((n,), float(curr_dist)),
        # Engaged mock = gripper closed at the object: give it a real-hold contact force (manifest keys;
        # absent -> 0). A zero force here makes a reward pay for closing on empty air.
        # An explicit finger_force overrides that, so a gate can compare a loaded jaw with an empty close
        # at the same distance and the same close command. gripper_force is the same value under the
        # G1 signature name.
        min_base_obj_dis=_torch.full((n,), float(base_obj_dis)),
    )
    _engaged_n = float(_G['mock_state'].get(
        'engaged_jaw_force', _G['mock_state'].get('engaged_finger_force', 0.0)))
    _hold = (_torch.full((n,), float(finger_force)) if finger_force is not None else
             (_torch.full((n,), _engaged_n)
              if (gripper_closing and float(curr_dist) <= float(_G['mock_state'].get('engaged_force_max_dist', 0.0)))
              else _torch.zeros(n)))
    state["finger_force"] = _hold
    state["gripper_force"] = _hold
    _complete_task_state(state, n, extra)
    # Always include params: every saved reward has 25-arg signature requiring it.
    # Use empty dict if caller didn't supply one.
    state["params"] = params if params is not None else {}
    return state, cube_lin_vel


def _complete_task_state(state, n, extra):
    """Task variables outside the pick set, from gate_model: state_defaults (scalars per env),
    object_var (the object position under its signature name), banked (per-episode maxima,
    equal to their source in a fresh mock) and success_flag. Manifests without these keys
    pass no extra state and get the pick mock unchanged."""
    for k, v in (_G.get("state_defaults") or {}).items():
        state.setdefault(k, _torch.full((n,), float(v)))
    for k, v in extra.items():
        state[k] = _torch.full((n,), float(v))
    if OBJECT_VAR != "cube_pos":
        state[OBJECT_VAR] = state["cube_pos"].clone()
    for bank, src in (_G.get("banked") or {}).items():
        if bank not in extra:
            state[bank] = state[src].clone()
    sf = _G.get("success_flag")
    if sf:
        hit = state[sf["source"]] >= float(_G["mock_state"]["floats"][sf["threshold"]])
        if sf.get("needs_hold", True):
            hit = hit & (state["gripper_force"] > 0)
        state[sf["var"]] = hit.float()

def _safe_fn_call(fn, state):
    """Call fn(**state), automatically filtering state to only args the fn accepts.

    Gates evaluate two flavors of reward code: raw LLM responses (24-arg, no
    params) and post-extracted code (25-arg with params). State always contains
    25 keys including params. Without filtering, 24-arg sigs crash with
    'expected at most 24, received 25' — caught generically as RuntimeError,
    reported as gate failure (phantom failure pattern that misled retries today).

    Returns the fn's full output tuple (llm_rew, reward_dict).
    """
    try:
        # TorchScript fns expose schema with named arguments
        schema_args = set(arg.name for arg in fn.schema.arguments)
        filtered = {k: v for k, v in state.items() if k in schema_args}
        return fn(**filtered)
    except (AttributeError, RuntimeError):
        # Fallback: try as-is, strip params if sig-mismatch
        try:
            return fn(**state)
        except RuntimeError as e:
            if "params" in state and ("expected at most" in str(e) or "argument" in str(e).lower()):
                _state_no_params = {k: v for k, v in state.items() if k != "params"}
                return fn(**_state_no_params)
            raise


def _total_reward(fn, state, cube_lin_vel):
    """Mean reward from the generated reward function alone.

    The environment does not add its own reward terms, so the gates see the
    same landscape the policy trains on.
    """
    llm_rew, _ = _safe_fn_call(fn, state)
    return llm_rew.mean().item()


# Landscape gates: execute the reward function and check landscape shape.

def _purity_check(code: str, allowed_vars):
    """AST-check: returns (passed, set_of_violations) tuple.
    
    Walks the FunctionDef body for compute_reward_eureka, collects local
    variable names (assignment targets), then flags any Load-context Name
    that's neither a local nor in allowed_vars/universal_allowed.
    """
    import ast as _ast
    if allowed_vars is None:  # full_task / legacy mode
        return True, set()
    try:
        tree = _ast.parse(code)
    except SyntaxError as _e:
        return False, {f"<SyntaxError: {_e.msg}>"}
    fn = None
    for node in tree.body:
        if isinstance(node, _ast.FunctionDef) and node.name == "compute_reward_eureka":
            fn = node
            break
    if fn is None:
        return False, {"<no compute_reward_eureka function found>"}
    
    # Whitelist: builtins / torch namespace / function-signature args that are
    # universal across stages.
    universal_allowed = {
        "torch", "math", "Tensor", "Tuple", "Dict", "True", "False", "None",
        "int", "float", "bool", "str", "len", "isinstance", "range",
        "abs", "min", "max", "sum",
    }
    universal_allowed |= {a["name"] for a in _EMB.reward_signature if a["type"] == "float"}
    full_allowed = set(allowed_vars) | universal_allowed
    
    # Pass 1: collect all locals (assignment targets within the function body).
    # These are names like nav_reward, reach_reward, etc. defined inside.
    locals_set = set()
    for node in _ast.walk(fn):
        if isinstance(node, _ast.Name) and isinstance(node.ctx, _ast.Store):
            locals_set.add(node.id)
        elif isinstance(node, _ast.For):
            # Loop variables
            if isinstance(node.target, _ast.Name):
                locals_set.add(node.target.id)
        elif isinstance(node, _ast.comprehension):
            # comprehension iter vars
            if isinstance(node.target, _ast.Name):
                locals_set.add(node.target.id)
    # An input reassigned in the body (x = x.view(-1)) is still a read of that input.
    locals_set -= {a.arg for a in fn.args.args}
    
    # Pass 2: walk Load-context Name nodes, check against allowed + locals.
    violations = set()
    for node in _ast.walk(fn):
        if isinstance(node, _ast.Name) and isinstance(node.ctx, _ast.Load):
            name = node.id
            if (name not in full_allowed
                and name not in locals_set
                and not name.startswith("_")):
                violations.add(name)
    
    return (len(violations) == 0), violations


AUTO_STAGE_CONTEXT = None  # {"stage": dict, "initials": dict} | None


def _auto_gate_tuples(ctx):
    import sys
    V = sys.modules[__name__]
    stage, initials = ctx["stage"], ctx["initials"]
    _plan, _sidx = ctx.get("plan"), ctx.get("stage_idx")

    def _mk(gname):
        def _g(code, params=None, _gn=gname):
            for n, ok, info in run_generic_gates(code, stage, initials, V, params=params,
                                                 plan=_plan, stage_idx=_sidx):
                if n == _gn:
                    return ok, info
            return False, {"error": f"gate {_gn} not produced"}
        return _g
    descs = {
        "engagement_gradient": ("Engaging the skill at the stage's entry state "
                                "(e.g. closing the gripper at the object) does not "
                                "out-pay leaving it disengaged."),
        "progress_gradient": ("Reward is flat for the first 5% of progress from the "
                              "measured initial state (see Diagnostic for the exact "
                              "values). Arithmetic: exponential terms exp(-temp*d) "
                              "with temp >= ~3 pay essentially nothing at entry "
                              "distances of 0.5m or more, so all-exponential rewards "
                              "have no usable gradient where training starts. Include "
                              "a LINEAR term in the progress variable (e.g. -w*dist) "
                              "so every step of progress pays immediately; keep the "
                              "exponential for precision near the goal if you like."),
        "success_signal": ("Reward at the stage's success state does not clearly "
                           "exceed the initial state."),
        "zero_floor": ("Do-nothing state pays free reward. Use delta-progress or "
                       "gate intermediate terms on conditions false at rest."),
        "attempt_vs_hold": ("A failed progress attempt returns less than idling; "
                            "pay partial progress immediately."),
        "jaw_contact": ("A closed gripper with the cube between the jaws "
                        f"({grasp_force_name()} about {_engaged_force():g} N, hand at the object) does not "
                        "out-pay the same close on empty air "
                        f"({grasp_force_name()} 0). "
                        f"Pay for {grasp_force_name()}. It is nonzero only while the object "
                        "is between the jaws. Closing the gripper in the air is not a grasp."),
        "hand_approach": ("This stage starts with the hand still away from the object, "
                          "so moving the open hand from the entry distance to the object "
                          "does not pay. Include a term in curr_dist (for example -w*curr_dist). "
                          f"{grasp_force_name()} stays 0 until the cube is between the jaws, so the jaw term "
                          "cannot supply this gradient."),
        "open_hand_progress": ("With the gripper open and actions[:, 0:3] held at zero, "
                               "reward does not keep rising as curr_dist falls from 0.40 m "
                               "through 0.25 m to 0.16 m, or the rise from 0.40 m to 0.16 m "
                               "is under 2. Use a reach term on curr_dist whose open-hand "
                               "value climbs by at least 2 across that band, for example "
                               "w*(exp(-k*curr_dist)-1) with a weight that clears 2. A "
                               "shallow 1/(1+k*curr_dist) leaves the band almost flat. "
                               "The arm-step term cannot supply it, because a zero arm "
                               "action scores the same at each of these distances."),
        "far_reach": ("This stage starts with the hand still beyond 0.70 m, because the "
                      "previous stage locked the arm and only drove the base. With the "
                      "gripper open and actions[:, 0:3] held at zero, the reward must rise "
                      "by at least 2 from that entry distance to 0.40 m, and it must rise "
                      "on both halves of that span. An exponential that stays flat until "
                      "0.40 m fails here. Pay curr_dist across the whole span, for example "
                      "-w*curr_dist, with a weight that also clears the 0.40 m to 0.16 m "
                      "rise. The arm-step term cannot supply it: a zero arm action scores "
                      "the same at every distance beyond 2 cm."),
        "no_hover_approach": ("Open-hand reward does not pull the tip in hard enough: "
                              f"per-meter pay from about {HOVER_DIST:.2f} m to 0.05 m must be at least "
                              f"that from this stage's entry distance to {HOVER_DIST:.2f} m, AND the "
                              "open-hand rise from about 0.50 m to 0.05 m must at least "
                              "match the close-when-near bonus (tip-in before grasp; "
                              "no plateau / no weak soft tip)."),
        "arm_aim": ("With the gripper open and the hand still away from the cube, "
                    "actions[:, 0:3] do not pay more for stepping the gripper target "
                    "toward the cube than for the opposite step or a zero step. "
                    "Those three actions are in the pelvis yaw frame (base_yaw_quat, xyzw). "
                    "ee_pos and cube_pos are world positions. Rotate (cube_pos - ee_pos) "
                    "by the inverse of base_yaw_quat and pay for aligning actions[:, 0:3] "
                    "with that direction while the hand is away. The rotation angle has to "
                    "be that yaw: multiplying the yaw by a constant other than 1 points "
                    "the step the wrong way. Keep the gripper open "
                    "on that approach. actions[:, 0:3] are a 0.02 m step: when the "
                    "remaining gap is smaller than one step, the action that matches "
                    "the gap must out-pay a full step of 1."),
        "no_early_close": (f"Closing the gripper still pays just inside {EARLY_CLOSE * 100:.0f} cm from the cube. "
                           f"A cutoff written as curr_dist < {EARLY_CLOSE:.2f} is silent at exactly "
                           f"{EARLY_CLOSE:.2f} and already paying here. Pay for closing only once "
                           f"curr_dist is about {CLOSE_AT + 0.005:.2f} m. A close that pays from about "
                           f"{EARLY_CLOSE * 100:.0f} cm shuts the jaws before the cube is between them."),
        "grasp_scales": ("The pay for closing does not keep growing as curr_dist "
                         f"falls from {CLOSE_AT * 100:.1f} cm to {GRASP_SCALE_NEAR * 100:.1f} cm. Multiply the close by a "
                         "distance term that is still rising at the jaw, for example "
                         "exp(-k*curr_dist) times (actions[:, 6] < 0). A flat bonus "
                         "once the hand is inside a threshold does not. Keep that "
                         f"close silent at about {EARLY_CLOSE * 100:.0f} cm."),
        "close_when_near": ("At the cube, closing the gripper does not out-pay leaving it open "
                            f"while {grasp_force_name()} is still 0. Pay for closing "
                            "(actions[:, 6] < 0) once the hand is at the cube. "
                            f"{grasp_force_name()} stays 0 until the cube is between the jaws, "
                            "so it cannot teach this close."),
        "no_air_close": ("Closing the gripper still pays at this stage's starting distance. "
                         "That close must pay only when the hand is at the cube. "
                         "A close that pays while the hand is still away fails."),
        "open_side_flat": ("The gripper is open for every actions[:, 6] from 0 to 1, but this "
                           "reward scores those values differently (for example a term in "
                           "actions[:, 6] or in 1 - actions[:, 6]), or it pays or charges for "
                           "the gripper while the hand is still 0.25 m or more from the cube. "
                           "Under sampled actions that keeps pushing the gripper output past 1, "
                           "and the policy then never tries a close at the cube. Read the "
                           "gripper only through (actions[:, 6] < 0) or "
                           "torch.clamp(-actions[:, 6], 0.0, 1.0), and leave it out of the "
                           "reward while the hand is far from the cube."),
        "close_worth": ("Closing at the cube pays too little next to the open-hand tip-in. "
                        f"The close bonus at about {CLOSE_AT * 100:.1f} cm (closed minus open, force still 0) "
                        f"must be at least about 12% of the open-hand reward rise from {HOVER_DIST:.2f} m "
                        f"to {CLOSE_AT * 100:.1f} cm. Otherwise PPO parks the hand above the cube for the reach "
                        "term and never finishes the grasp. Raise the weight on the near-cube "
                        "close (actions[:, 6] < 0, still rising toward the jaw), not only on "
                        "curr_dist."),
        "tip_cost": ("At the hold, bottle_up = 0.6 pays as much as bottle_up = 1.0, or the "
                     "drop is smaller than the close bonus (closed minus open at the close "
                     "distance, force still 0). A tip ends the episode, and a reach-only "
                     "reward keeps driving the hand into the bottle. Pay -w_tip * (1 - bottle_up), "
                     "with w_tip large enough that the drop from 1.0 to 0.6 clears that close bonus."),
        "aim_off_hold": ("With the bottle held (gripper closed, gripper_force about 20 N), a wrong "
                         "arm step still costs more than about 10% of the force pay. Turn the aim "
                         "penalty off once gripper_force is above 0.1, or it pulls the hand off the bottle."),
        "held_beats_hover": ("A held bottle (gripper closed, gripper_force about 20 N, at the hold) "
                             "does not out-pay hovering with the hand open at 0.20 m by more than the "
                             "open-hand reach gain from that hover to the hold. Pay a flat bonus once "
                             "gripper_force is above 0.1, larger than the open-hand reach pay at the hold."),
        "tip_aim": ("In the last tip-in band (~0.10 m above the cube) a wrong arm step must "
                    "cost. With the gripper open, stepping toward the cube (az = -1 when the "
                    "hand is above it) must beat a zero step, AND a zero step must beat the "
                    "opposite step. A one-sided aim such as clamp(progress, min=0) scores the "
                    "wrong step the same as zero, so the policy parks about 10 cm up. Prefer a signed "
                    "match, for example -w*||actions[:, 0:3] - target||, that also punishes "
                    "aiming away."),
        "lift_action": ("The env sums this reward with the frozen earlier-stage rewards. With "
                        "the cube held (gripper closed, curr_dist about 0.017 m, cube still at "
                        "rest, cube_z_vel 0), that sum does not pay for commanding the gripper "
                        "target up: actions[:, 2] = +0.3 must out-pay 0 by at least up_need "
                        "(up_frac x frozen_layers_at_hold), and 0 must out-pay -0.5. PPO "
                        "normalizes advantages over the whole summed reward, so a small up term "
                        "is lost in the frozen rewards' noise and the arm drifts up too slowly "
                        "to ever lift. "
                        "The frozen grasp reward charges about 2 per unit of actions[:, 0:3] "
                        "away from the cube centre, which is below the gripper, so it pays for "
                        "pushing down. Height and velocity terms cannot fix this: the gripper "
                        "target sits on its lower limit and the cube does not move until the "
                        "command turns up. Pay for torch.clamp(actions[:, 2], -1.0, 1.0) while "
                        "the cube is held (curr_dist < 0.06 and actions[:, 6] < 0), with a "
                        "weight such that 0.3 x weight clears up_need plus the frozen charge "
                        "(see Diagnostic)."),
        "lift_action_needs_hold": ("Commanding the gripper target up pays with the gripper "
                                   "still open at the cube. Pay for actions[:, 2] only while "
                                   "the cube is held (curr_dist < 0.06 and actions[:, 6] < 0), "
                                   "or the arm leaves before the jaws close."),
        "lift_worth": ("Raising the held cube the first 5 cm pays too little next to the frozen "
                       "grasp rewards the policy already collects while holding "
                       "(frozen_layers_at_hold in Diagnostic). At the same up command, this "
                       "reward's rise from rest to curr_height + 0.05 m must be at least "
                       "frac x that frozen pay. Raise the weight on a linear curr_height term."),
        "lift_keeps_paying": ("Height pay flattens before the 0.35 m success height. Each band "
                              "from 0.05 m to 0.34 m above rest must keep paying at least half "
                              "the per-meter rate of the first 5 cm. Use a linear term in "
                              "curr_height, not one that saturates."),
        "carry_action": ("Walking toward the goal with the bottle held pays less than standing "
                         "still with it. This reward is summed with the frozen rewards of "
                         "earlier stages, and the frozen walk reward pays for standing still "
                         "near the bottle (frozen_layers_at_hold in Diagnostic), so every step "
                         "of a carry costs reward unless this one pays more for it. Pay for "
                         "pelvis velocity toward the goal table while the bottle is held "
                         "(curr_dist < 0.06 and gripper_force > 0) with a weight such that "
                         "0.3 m/s clears need plus the frozen charge, and pay less than "
                         "standing for walking away from it."),
        "carry_action_needs_hold": ("Walking toward the goal pays with the bottle still on the "
                                    "start table. Pay for velocity or progress toward the goal "
                                    "only while the bottle is held (curr_dist < 0.06 and "
                                    "gripper_force > 0), or the robot leaves without it."),
        "carry_turn": ("The carry starts with the robot facing the start table (yaw about 0) "
                       "and the goal on its right. The base cannot step sideways: a right turn "
                       "is actions[:, 8] < 0. World -y speed does not exist until the turn is "
                       "finished, so a reward on robot_base_vel[:, 1] alone is flat here "
                       "(right_minus_still in Diagnostic). While the bottle is held, pay "
                       "either the right-turn command or the heading toward the goal "
                       "(half_right_minus_table), so that turning right beats facing the "
                       "table, turning left, and walking forward into the table. Once the "
                       "robot faces the goal, walking toward it must pay more than continuing "
                       "to turn (walk_minus_spin), so gate any turn pay on not yet facing the "
                       "goal. Yaw from base_yaw_quat [x, y, z, w] is atan2(2(w z + x y), "
                       "1 - 2(y^2 + z^2)); facing the goal is yaw = -pi/2, and "
                       "toward_goal = clamp(-sin(yaw), 0, 1). For example "
                       "held * (1 - toward_goal) * clamp(-actions[:, 8], 0, 1) for the turn, "
                       "plus held * toward_goal * clamp(-robot_base_vel[:, 1], 0, 0.6) for "
                       "the walk."),
        "carry_worth": ("A whole carry to the goal is worth too little next to holding the "
                        "bottle still at the start table. Diagnostic gives the discounted "
                        "(0.99) return of walking at 0.3 m/s to the success distance and "
                        "holding there, against holding still for the same steps; the gain "
                        "must be at least frac x the hold-still return, because every walking "
                        "step risks dropping the bottle and losing the held pay. Raise the "
                        "pay for a held bottle near the goal (a term that grows as goal_dist "
                        "falls, gated on the hold) so r_hold_at_goal is well above "
                        "r_hold_at_entry."),
        "tip_finish": ("Open-hand reward flattens before the jaw. With the gripper open and "
                       f"actions[:, 0:3] = 0, reward must keep rising from {TIP_FINISH[0]:.2f} m through {TIP_FINISH[1]:.2f} m "
                       f"to {TIP_FINISH[2]:.2f} m, and the {TIP_FINISH[0]:.2f}→{TIP_FINISH[2]:.2f} rise must clear a floor. A reach that "
                       "saturates around 12–15 cm leaves PPO hovering above the close band."),
    }
    if _G.get("auto_carry"):
        _gd = {w[0]: _route_goal_dist(w) for w in CARRY_ROUTE}
        if _G.get("carry_arm_hold"):
            _who = ("the base walks itself and the environment holds the hand still and keeps "
                    "the jaws closed, so the policy cannot move the arm, the gripper or the base "
                    "during the drive. It only has to grasp well enough that the hold lasts the "
                    "10 steps before the drive starts. ")
        else:
            _who = ("the base walks itself (turn right, walk along -y, turn back left, step up "
                    "to the goal table); the policy only keeps the hold. ")
        descs["carry_hold_route"] = (
            "Keeping the bottle in the hand does not pay at every point of the carry. Once the "
            "bottle has been held for 10 steps " + _who +
            "This reward is summed with the frozen rewards of earlier stages, and at each waypoint in "
            "Diagnostic the held bottle must pay more than letting it go at the same place. Pay "
            "for the hold itself (curr_dist < 0.06 and gripper_force > 0) on every step, and do "
            "not charge pelvis speed, turning or commands while the bottle is held: the policy "
            "cannot change them.")
        descs["carry_grip"] = (
            "This reward pays an open hand at the bottle as much as a closed, loaded grip. "
            "During the drive the hand stays where it is, so a term such as (curr_dist < 0.06) "
            "cannot tell holding from hovering: the grip loosens, the bottle slips, and the "
            "drive never starts. At every waypoint in Diagnostic, this reward alone (without the "
            f"frozen layers) must pay more for the gripper closed with {grasp_force_name()} at "
            "the hold force than for the gripper open at the same place. Pay for the grip "
            f"itself, for example a term in {grasp_force_name()} and in "
            "torch.clamp(-actions[:, 6], 0.0, 1.0), on every step of the carry.")
        descs["carry_worth"] = (
            "The whole driven carry is worth less than holding the bottle still at the start "
            "table. Diagnostic gives the discounted (0.99) return of the route (turn, walk, turn "
            "back, then holding at the goal stance) against holding still at entry. The held "
            f"bottle's goal_dist falls from about {_gd['entry']:.2f} at entry to about "
            f"{_gd['goal_stance']:.2f} at the goal stance, and is about {_gd['turning_right']:.2f} "
            "while turning right. Pay a held term that grows as goal_dist "
            "falls so r_held at goal_stance is well above r_held at entry.")
    if _G.get("auto_carry"):
        _sum = ("This reward is summed with the frozen rewards of earlier stages. The frozen "
                "carry reward pays for a held bottle that is lifted (it grows with carry_height "
                "up to about 0.15 m, and a large part of it is paid only while carry_height > "
                "0.02 and curr_dist < 0.08), so lowering and letting go cost reward unless this "
                "one pays more. Diagnostic gives the summed reward (r) and the frozen part at "
                "each state. ")
        descs["place_lower"] = (
            "Lowering the held bottle onto the goal table does not pay. The env stands the robot "
            f"at the goal table with the bottle held about {PLACE_ARRIVE_H:.2f} m above its top. " + _sum +
            "At 0.23, 0.18, 0.13, 0.08 and 0.05 m, and then resting on the table (on_goal = 1, "
            "still held), each lower state must pay more than the one above it. Pay a term that "
            "rises as carry_height falls while the bottle is over the goal table (goal_dist < "
            f"0.35; at the goal stance it is about {_gd['goal_stance']:.2f}), for example linear in (0.25 - "
            "carry_height), with a weight large enough to beat the frozen loss per cm, and pay "
            "on_goal more than the frozen pay lost below 0.02 m.")
        descs["place_lower_needs_goal"] = (
            "Lowering the held bottle pays away from the goal table (at the start table or on the "
            "way). Gate every lowering and touchdown term on goal_dist < 0.35, or the robot puts "
            "the bottle back down where it picked it up.")
        _hg = float(_G.get("place_held_gripper", -1.7))
        _ramp = " to ".join(f"{g:.1f}" for g in (_hg,) + tuple(g for g in PLACE_OPEN_RAMP if g > _hg))
        _sum += (f"A held bottle in these states has actions[:, 6] at {_hg:.1f}, the value the carry "
                 "policy outputs while gripping. ")
        descs["place_release"] = (
            "Letting go of the bottle on the goal table does not pay. " + _sum +
            "With the bottle resting on the table (on_goal = 1), the placed state (gripper open, "
            "curr_dist > 0.08, placed = 1) must pay clearly more than keeping the closed grip, and "
            "the open-but-still-at-the-bottle step in between must not fall far below the held "
            "state. Pay the lowering and touchdown terms on the bottle itself (carry_height, "
            "on_goal), not on the grip, so they keep paying while the gripper opens, and pay "
            "placed with a weight above the frozen held pay shown in Diagnostic.")
        descs["place_worth"] = (
            "The whole place (lower about 11 steps, open, back off, then stand with the bottle "
            "placed) is worth too little next to holding the bottle up at the goal table or "
            "holding it closed on the table for the rest of the episode. Diagnostic gives the "
            "discounted (0.99) returns. Raise the placed pay.")
        descs["place_lower_action"] = (
            "Commanding the hand down does not pay while the bottle is held over the goal table. "
            "The hand target moves 2 cm per step of actions[:, 2], so a height term pays the "
            "step after the command, and in training the robot stood with the bottle 0.12-0.13 "
            "m up for the whole episode. " + _sum +
            "At 0.13 and 0.08 m above the goal top, still held, actions[:, 2] = -1 must pay "
            "clearly more than 0. Pay a signed term on the command itself, "
            "-torch.clamp(actions[:, 2], -1.0, 1.0), gated on the held bottle (curr_dist < 0.06), "
            "on goal_dist < 0.35 and on carry_height > 0.02, with a weight of at least a tenth of "
            "the summed reward shown in Diagnostic.")
        descs["place_lower_action_needs_goal"] = (
            "Commanding the hand down pays away from the goal table. Gate the lowering command "
            "on goal_dist < 0.35, or the policy lowers the bottle during the carry.")
        descs["place_lower_action_no_jitter"] = (
            "Alternating the hand command down and up pays more than holding still, so the "
            "policy can collect the lowering pay while the hand stays where it is. A previous "
            "run paid clamp(-actions[:, 2], 0, 1): the policy flipped actions[:, 2] between -1 "
            "and +1 on every step and the bottle never went lower. At 0.13 and 0.08 m held over "
            "the goal table, actions[:, 2] = +1 must pay clearly less than 0, and the mean of "
            "-1 and +1 must not beat 0. Pay the signed command, -torch.clamp(actions[:, 2], "
            "-1.0, 1.0), not its negative part.")
        descs["place_open_action"] = (
            "Moving the gripper command toward open does not pay with the bottle resting on the "
            f"goal table. The carry policy holds actions[:, 6] at about {_hg:.1f} and the "
            "gripper only opens at >= 0, so a term paid only once it is open (clamp(actions[:, "
            "6], 0, 1)) is never sampled. Rewards see actions[:, 6] clamped to [-3, 1]. With "
            f"on_goal = 1 and the bottle still held, the summed reward must rise from {_ramp}. "
            "Pay a ramp through the closed range gated on on_goal, for example "
            "on_goal * clamp((actions[:, 6] + 2.0) / 2.0, 0, 1), with a weight above the frozen "
            "grip pay shown in Diagnostic.")
        descs["place_open_needs_table"] = (
            "Moving the gripper command toward open pays while the bottle is still in the air. "
            "Gate the opening ramp on on_goal, or the policy drops the bottle before it touches "
            "the table.")
    # Select only the gates this stage type actually produces (
    # static five-gate list auto-failed every non-engagement stage with
    # "gate not produced" -- infinite retry loop).
    _cm = ((stage.get("advance_condition") or {}).get("metric"))
    _entry = derive_entry_state(_sidx, _plan, initials) if (_plan is not None and _sidx is not None) else initials
    _owns = stage_owns_grasp(stage, _plan, _sidx)
    _far = _owns and _hand_outside_jaw(_entry)
    # Grasp duty follows the plan, not the stage name. A grasp_rate stage that
    # still starts outside the jaws (reach and grasp share this iter, or grasp
    # shares the lift iter and no earlier stage put the hand on the cube) must
    # pay for the reach-in as well as the loaded jaw. A grasp iter that already
    # starts on the cube only has to pay for the jaw.
    if _cm == "grasp_rate" and _far:
        _names = ["jaw_contact", "hand_approach", "open_hand_progress", "no_hover_approach", "arm_aim",
                  "tip_aim", "tip_finish",
                  "close_when_near", "grasp_scales", "no_early_close", "no_air_close", "open_side_flat",
                  "close_worth", "zero_floor"]
    elif _cm == "grasp_rate" and jaw_gates_enabled():
        _names = ["engagement_gradient", "jaw_contact", "close_when_near", "zero_floor"]
    elif _cm in ENGAGEMENT_METRICS or _cm == "grasp_rate":
        _names = ["engagement_gradient", "zero_floor"]
    else:
        _names = ["progress_gradient", "success_signal", "zero_floor", "attempt_vs_hold"]
        # The generic mock puts a place stage's entry at the start table (goal_dist 1.22,
        # bottle resting) and steps the binary on_goal by 5%; the place gates probe the
        # goal stance instead.
        if _place_gates_apply(stage):
            _names = ["success_signal", "zero_floor"]
        if _owns:
            _names.append("jaw_contact")
            _names.append("close_when_near")
            if _far:
                _names.append("hand_approach")
                _names.append("open_hand_progress")
                _names.append("no_hover_approach")
                _names.append("arm_aim")
                _names.append("grasp_scales")
                _names.append("no_early_close")
                _names.append("no_air_close")
                _names.append("open_side_flat")
                _names.append("close_worth")
                _names.append("tip_aim")
                _names.append("tip_finish")
        if _lift_gates_apply(stage, _plan, _sidx):
            _names += ["lift_action", "lift_action_needs_hold", "lift_worth", "lift_keeps_paying"]
        if _carry_gates_apply(stage) and _G.get("auto_carry"):
            _names += ["carry_hold_route", "carry_grip", "carry_worth"]
        elif _carry_gates_apply(stage):
            _names += ["carry_action", "carry_action_needs_hold", "carry_turn", "carry_worth"]
        if _place_gates_apply(stage):
            _names += ["place_lower", "place_lower_needs_goal", "place_release", "place_worth",
                       "place_lower_action", "place_lower_action_needs_goal",
                       "place_lower_action_no_jitter",
                       "place_open_action", "place_open_needs_table"]
    _cd_entry = float(_entry.get(_G["contact_var"], 0.0) or 0.0)
    if _cd_entry > FAR_REACH_MIN and "open_hand_progress" in _names:
        _names = [n for pair in (([n, "far_reach"] if n == "open_hand_progress" else [n]) for n in _names) for n in pair]
    _sg = (_EMB.raw.get("scaffold_stop_gate") or {})
    if _sg and _cm == _sg.get("metric"):
        _names.append("scaffold_stop")
        descs["scaffold_stop"] = str(_sg.get(
            "message",
            "The reward saturates before the stop distance."))
    _af = (_EMB.raw.get("approach_facing_gate") or {})
    if _af and _cm == _af.get("metric"):
        _names.append("approach_facing")
        descs["approach_facing"] = str(_af.get(
            "message",
            "At the stop distance, facing the handle must out-pay sideways and facing away."))
    if _G.get("tip_gate") and "close_when_near" in _names:
        _names.extend(["tip_cost", "aim_off_hold", "held_beats_hover"])
    tuples = [(n, _mk(n), object_text(descs[n])) for n in _names]
    _pgc = (_EMB.raw.get("posture_gate") or {})
    if _pgc and (set(_pgc.get("variables", [])) & set(stage.get("progress_variables") or [])):
        def _posture(gn):
            def _g(code, params=None, _gn=gn):
                for n, ok, info in run_posture_gates(code, _pgc, V, params=params):
                    if n == _gn:
                        return ok, info
                return False, {"error": f"gate {_gn} not produced"}
            return _g
        tuples.append(("posture_gradient", _posture("posture_gradient"),
                       str(_pgc.get("gradient_message", "At the stage's arrival state, the target posture does not out-pay the default posture."))))
        tuples.append(("posture_not_early", _posture("posture_not_early"),
                       str(_pgc.get("early_message", "Far from the target, the posture change pays more than the default posture."))))
        tuples.append(("posture_action", _posture("posture_action"),
                       str(_pgc.get("action_message", "At the arrival state, commanding the posture change does not out-pay holding."))))
        tuples.append(("posture_action_not_early", _posture("posture_action_not_early"),
                       str(_pgc.get("action_early_message", "Far from the target, commanding the posture change pays more than holding."))))
    # Purity is the stage's own progress variables. Skill continuity adds
    # the engagement state and the gripper command to that list in the plan;
    # this check does not widen it further.
    pv = list(stage.get("progress_variables") or [])
    if pv:
        allowed = set(pv) | {"params"}
        def _pg(code, params=None, _al=frozenset(allowed)):
            passed, violations = _purity_check(code, set(_al))
            return passed, ({} if passed else {"violations": sorted(violations)[:8]})
        tuples.append(("stage_purity", _pg,
                       "Reward references variables outside this stage's declared "
                       "progress_variables."))
    return tuples


def _get_gates_for_stage(stage_name: Optional[str], additive: bool = False):
    if AUTO_STAGE_CONTEXT is not None:
        return _auto_gate_tuples(AUTO_STAGE_CONTEXT)
    raise RuntimeError("auto-stages branch: name-dispatched gate sets removed; "
                       "AUTO_STAGE_CONTEXT must be set (vlm.use_auto_stages=true)")

def _format_diag(diag: dict) -> str:
    """Format a landscape gate diagnostic dict as a readable string."""
    if not diag:
        return ""
    if "error" in diag:
        return f"\n   Diagnostic: gate raised error: {diag['error']}"
    parts = [f"{k}={v}" for k, v in diag.items()]
    return "\n   Diagnostic: " + ", ".join(parts)

def check_gates(code: str, stage_name: Optional[str] = None,
                params: Optional[Dict[str, float]] = None,
                additive: bool = False) -> Tuple[bool, List[Tuple[str, str]]]:
    """
    Check structural gates on reward candidate code.
    Returns (all_passed, list_of_(failed_name, failed_description_with_diag)).

    Landscape gates return (bool, dict). Regex gates return bool only.
    For landscape gates that fail, the diagnostic dict is appended to the
    description so the LLM can see actual numbers on retry.

    params: optional Dict[str, float] for Phase 2.5 rewards that use
        params["key"] indexing. If provided, threaded into landscape gates.
        Regex gates ignore it.
    """
    gates = _get_gates_for_stage(stage_name, additive=additive)
    failures = []
    for name, check_fn, description in gates:
        # Landscape gates accept params kwarg; regex gates don't.
        # Try with params first, fall back to no-arg.
        try:
            result = check_fn(code, params=params)
        except TypeError:
            result = check_fn(code)
        if isinstance(result, tuple):
            passed, diag = result
            if not passed:
                failures.append((name, description + _format_diag(diag)))
        else:
            if not result:
                failures.append((name, description))
    return (len(failures) == 0), failures

def build_patch_instruction(code: str, failures: List[Tuple[str, str]],
                            params: Optional[Dict[str, float]] = None) -> str:
    """
    Build a targeted patch instruction string for LLM retry.

    Includes BOTH passing and failing gate diagnostics so the LLM sees the
    full reward landscape and avoids the "fix-one-break-another" trade-off
    failure mode (empirically: this raises retry pass rate from 25% to 50%+).

    Args:
        code: previous reward code (used to compute landscape diagnostics)
        failures: List of (gate_name, description_with_diag) tuples
        params: optional Dict[str, float] for Phase 2.5 rewards using
            params["key"] indexing. Required for landscape gates to execute.
    """
    n = len(failures)
    if n == 0:
        return ""

    # Compute full landscape diagnostics (passing + failing gates)
    # so the LLM sees what to PRESERVE while fixing failures.
    landscape_results = {}
    # Legacy landscape preview removed; results stay empty.
    # Format passing gates (preserve these)
    passing_lines = []
    for name, (passed, diag) in landscape_results.items():
        if passed:
            passing_lines.append(
                f"  - {name}: " + ", ".join(f"{k}={v}" for k, v in diag.items())
            )
    passing_block = (
        "PASSING gates (your reward currently satisfies these -- DO NOT WEAKEN them):\n"
        + ("\n".join(passing_lines) if passing_lines else "  (none)")
    )

    # Format failing gates (fix these)
    failing_blocks = []
    for i, (name, desc) in enumerate(failures, 1):
        failing_blocks.append(f"GATE {i}/{n}: {name}\n{desc}")
    failing_block = "FAILING gates ({}, must be fixed):\n\n".format(n) + "\n\n".join(failing_blocks)

    return (
        f"STRUCTURAL CHECK FAILED ({n} gate{'s' if n != 1 else ''}).\n\n"
        "Your previous reward function (shown below in conversation) has both "
        "STRENGTHS and WEAKNESSES. When fixing the failing gates, preserve "
        "the constraints that already pass. A common failure mode is scaling "
        "down intermediate rewards to fix one gate, which inadvertently "
        "weakens reach_gradient or breaks bump_margin.\n\n"
        f"{passing_block}\n\n"
        f"{failing_block}\n\n"
        "Return a COMPLETE corrected reward function. Fix the failing gates "
        "WHILE preserving all passing ones. Do not change the function signature."
    )


# Auto-fix common LLM penalty-pattern mistakes.

logger = logging.getLogger(__name__)

logger = logging.getLogger(__name__)

__all__ = [
    "generate_with_gates_and_retry",
    "check_gates",
    "build_patch_instruction",
    "fix_bad_penalty_patterns",
]

def fix_bad_penalty_patterns(code: str) -> Tuple[str, int]:
    """
    Apply all three bad-penalty fixes to LLM-generated reward code.

    Fixes (applied in order; do not reorder):
      1. -torch.exp(-torch.norm(EXPR)/TEMP)  ->  (-torch.norm(EXPR))
      2. -torch.exp(-(EXPR)/TEMP)            ->  (-(EXPR))
      3. -torch.exp(-VAR/TEMP)               ->  (-VAR)

    Order matters: pattern 1 matches torch.norm calls specifically and must
    run before pattern 3, which would otherwise capture "torch" as the VAR
    in some inputs.

    Args:
        code: LLM-generated reward function code (Python source).

    Returns:
        (fixed_code, num_fixes_applied) where num_fixes_applied is the total
        number of substitutions across all three patterns.
    """
    code, n1 = re.subn(
        r"-torch\.exp\(-torch\.norm\(([^)]+)\)\s*/\s*[\w.]+\)",
        lambda m: "(-torch.norm(" + m.group(1) + "))",
        code,
    )
    code, n2 = re.subn(
        r"-torch\.exp\(-\s*\(([^)]+)\)\s*/\s*[\w.]+\)",
        lambda m: "(-(" + m.group(1) + "))",
        code,
    )
    code, n3 = re.subn(
        r"-torch\.exp\(-(\w+)\s*/\s*[\w.]+\)",
        lambda m: "(-" + m.group(1) + ")",
        code,
    )
    return code, n1 + n2 + n3

# Hook 3 entry point.

def generate_with_gates_and_retry(messages, model, n=1, temperature=1.0,
                                  image_urls=None, max_retries=4,
                                  stage_name=None, additive=False):
    """
    Hook 3 entry point. Drop-in replacement for call_gemini_chat() that adds
    gate validation and patch-retry on failure.

    Args:
        messages:    OpenAI-shaped list of {"role", "content"} dicts.
        model:       Gemini model name (e.g., "google/gemini-3-pro").
        n:           How many candidates to generate per LLM call.
        temperature: LLM sampling temperature.
        image_urls:  Optional iter-0 video frame URLs (passed through).
        max_retries: Max patch-retry attempts (each on top of the initial call).
        stage_name:  Optional "navigation" | "manipulation" | "full_task" to
                     scope which gates apply for the current stage.

    Returns:
        OpenAI-shaped dict {"choices": [...], "usage": ...}, same as call_gemini_chat.
        On exhaustion, each failing choice is replaced by a copy of a passing one;
        if none passed, raises RuntimeError so the caller regenerates.
    """
    from llm_call import call_gemini_chat  # imported here to avoid circular import

    response = call_gemini_chat(messages, model=model, n=n, temperature=temperature,
                                image_urls=image_urls)

    # Validate each candidate; retry the failures
    current_messages = list(messages)
    for attempt in range(max_retries + 1):
        all_passed = True
        passed_idx = []
        for choice_idx, choice in enumerate(response["choices"]):
            content = choice["message"]["content"]

            # Extract code block (regex from upstream eureka.py)
            code_string = _extract_code_from_response(content)
            if not code_string:
                logger.warning(f"[gates] choice {choice_idx} attempt {attempt}: no code block found")
                all_passed = False
                continue

            # Apply autofix first (cheap, no LLM call)
            fixed_code, n_fixes = fix_bad_penalty_patterns(code_string)
            if n_fixes > 0:
                logger.info(f"[gates] choice {choice_idx} attempt {attempt}: autofix patched {n_fixes} pattern(s)")
                # Replace the code in the choice with the fixed version
                choice["message"]["content"] = content.replace(code_string, fixed_code)
                code_string = fixed_code

            # Normalize the signature before the gate check. A trimmed signature
            # makes the positional call raise TypeError, which would be reported
            # as a failed gate. The normalizer in eureka.py runs too late for this.
            try:
                from eureka import _ensure_params_in_signature
                norm_code = _ensure_params_in_signature(code_string)
                if norm_code != code_string:
                    logger.info(f"[gates] choice {choice_idx} attempt {attempt}: signature normalized")
                    choice["message"]["content"] = content.replace(code_string, norm_code)
                    code_string = norm_code
            except Exception as _e:
                logger.warning(f"[gates] choice {choice_idx} attempt {attempt}: signature normalize failed: {_e}")

            # Derive params from extractor output so gates evaluate the reward against
            # the LLM's own coefficient values, not against empty {}.
            _gate_params = _derive_default_params(code_string)
            # Log the params and a hash of the code.
            import hashlib as _hashlib
            _code_hash = _hashlib.md5(code_string.encode()).hexdigest()[:8]
            logger.info(f"[gates DEBUG] choice {choice_idx} attempt {attempt}: code_hash={_code_hash} code_len={len(code_string)} derived_params={_gate_params}")
            # Run gates
            passed, failures = check_gates(code_string, stage_name=stage_name, additive=additive, params=_gate_params)
            # Require tunable params on the first two attempts. Place stages always
            # need them, because those weights are retuned.
            _ctx_stage = (AUTO_STAGE_CONTEXT or {}).get("stage")
            if (attempt < 2 or _place_gates_apply(_ctx_stage)) and not _has_param_knobs(code_string):
                failures = list(failures) + [("params_knobs",
                    'Reward exposes no tunable constants. Read every numeric constant via '
                    'params.get("name", default) as the signature instructions require; '
                    'do not hardcode literals and do not reassign params.')]
                passed = False
            if passed:
                logger.info(f"[gates] choice {choice_idx} attempt {attempt}: PASSED")
                passed_idx.append(choice_idx)
            else:
                gate_names = [f[0] for f in failures]
                # Log each failed gate.
                logger.warning(f"[gates] choice {choice_idx} attempt {attempt}: FAILED gates={gate_names}")
                for _gn, _gd in failures:
                    logger.warning(f"[gates DEBUG] {_gn}: {_gd[:300]}")
                all_passed = False

        if all_passed:
            logger.info(f"[gates] all {n} choices passed gates on attempt {attempt}")
            return response

        if attempt < max_retries:
            # Save the candidate code that failed.
            import os as _os
            _debug_dir = _os.environ.get("EUREKA_WORKSPACE_DIR", "/tmp")
            _debug_dir = _os.path.join(_debug_dir, "gate_debug")
            _os.makedirs(_debug_dir, exist_ok=True)
            for _ci, _choice in enumerate(response["choices"]):
                _c = _choice["message"]["content"]
                _cs = _extract_code_from_response(_c)
                if _cs:
                    _debug_path = _os.path.join(_debug_dir, f"attempt{attempt}_choice{_ci}.py")
                    with open(_debug_path, "w") as _f:
                        _f.write(_cs)
            logger.info(f"[gates DEBUG] saved attempt {attempt} candidates to {_debug_dir}")
            # Each failed candidate gets its own patch. One shared patch collapses
            # the candidates onto the first failure. Candidates that already
            # passed are kept as they are.
            logger.info(f"[gates] retry {attempt+1}/{max_retries}")
            new_choices = []
            new_prompt_tokens = 0
            new_completion_tokens = 0
            for choice_idx, choice in enumerate(response["choices"]):
                content = choice["message"]["content"]
                code_string = _extract_code_from_response(content)
                # Normalize the signature before deciding this candidate already passed.
                if code_string:
                    try:
                        from eureka import _ensure_params_in_signature
                        code_string = _ensure_params_in_signature(code_string)
                    except Exception:
                        pass
                # If the candidate already passed (or has no code), keep it verbatim.
                if code_string:
                    _gate_params = _derive_default_params(code_string)
                    passed, failures = check_gates(code_string, stage_name=stage_name, additive=additive, params=_gate_params)
                    if passed:
                        new_choices.append(choice)
                        continue
                else:
                    failures = [("no_code", "Response contained no extractable code block.")]
                    _gate_params = {}

                # Build per-candidate patch from THIS candidate's specific failures
                patch_instr = build_patch_instruction(code_string or "", failures, params=_gate_params)
                per_messages = list(messages) + [
                    {"role": "assistant", "content": content},
                    {"role": "user",      "content": patch_instr},
                ]
                # Call Gemini with n=1 for this single candidate
                logger.info(f"[gates] retry {attempt+1}/{max_retries}: regenerating choice {choice_idx}")
                per_resp = call_gemini_chat(per_messages, model=model, n=1,
                                            temperature=temperature, image_urls=None)
                if per_resp.get("choices"):
                    new_choices.append(per_resp["choices"][0])
                else:
                    # Defensive: if call returned nothing, keep original choice
                    logger.warning(f"[gates] choice {choice_idx} regen returned no choices; keeping original")
                    new_choices.append(choice)
                # Accumulate usage
                _u = per_resp.get("usage", {})
                new_prompt_tokens += _u.get("prompt_tokens", 0)
                new_completion_tokens += _u.get("completion_tokens", 0)

            # Reassemble the response in the OpenAI-shape the caller expects
            response = {
                "choices": new_choices,
                "usage": {
                    "prompt_tokens":     new_prompt_tokens,
                    "completion_tokens": new_completion_tokens,
                    "total_tokens":      new_prompt_tokens + new_completion_tokens,
                },
            }

    # A reward that fails the checks is not trained. Only the ones that
    # passed are returned; a failed slot is not replaced by a copy.
    if not passed_idx:
        raise RuntimeError(f"[gates] no candidate passed after {max_retries} retries; regenerate")
    response["choices"] = [response["choices"][i] for i in passed_idx]
    logger.info(f"[gates] {len(passed_idx)} of {n} candidates passed; the rest are dropped")
    return response

def _extract_code_from_response(content: str) -> Optional[str]:
    """Extract the Python code block from an LLM response.

    Tries three formats in order:
    1. JSON with `reward_function_code` field (Hook 6's structured output)
    2. ```python ... ``` markdown fence
    3. Bare ``` ... ``` markdown fence
    """
    if not content:
        return None
    # 1. JSON path: Hook 6 instructs Gemini to return structured JSON.
    text = content.strip()
    for fence in ("```json", "```"):
        if text.startswith(fence):
            text = text[len(fence):].lstrip()
        if text.endswith("```"):
            text = text[:-3].rstrip()
    try:
        import json as _json
        data = _json.loads(text)
        if isinstance(data, dict):
            rfc = data.get("reward_function_code")
            if isinstance(rfc, str) and rfc.strip():
                code = rfc.strip()
                for fence in ("```python", "```py", "```"):
                    if code.startswith(fence):
                        code = code[len(fence):].lstrip()
                    if code.endswith("```"):
                        code = code[:-3].rstrip()
                lines = code.split("\n")
                for i, line in enumerate(lines):
                    if line.strip().startswith("def "):
                        return "\n".join(lines[i:])
                return code
    except (ValueError, _json.JSONDecodeError):
        pass

    # 2. Markdown fence path
    patterns = [
        r"```python(.*?)```",
        r"```(.*?)```",
    ]
    for pattern in patterns:
        m = re.search(pattern, content, re.DOTALL)
        if m:
            code = m.group(1).strip()
            lines = code.split("\n")
            for i, line in enumerate(lines):
                if line.strip().startswith("def "):
                    return "\n".join(lines[i:])
            return code
    return None


__all__ = [
    "generate_with_gates_and_retry",
    "check_gates",
    "build_patch_instruction",
    "fix_bad_penalty_patterns",
]


# ==========================================================================
# Generic gate templates -- merged from generic_gates.py
# ==========================================================================

# Env-manifest knowledge: which STATE variable each logged METRIC reflects,
# and which direction is improvement. Part of the documented env interface.
from eureka_extensions.embodiment import load as _load_embodiment
_EMB = _load_embodiment()
_G = _EMB.raw["gate_model"]
_AL = _EMB.action_layout
METRIC_TO_STATE = _EMB.metric_to_state  # embodiments/<name>/manifest.yaml
# Object the gripper must reach and hold, under its reward-signature name, and the word
# gate feedback uses for it (pick: cube_pos / "cube").
OBJECT_VAR = _G.get("object_var", "cube_pos")
OBJECT_NOUN = _G.get("object_noun", "cube")
# Stages that must put the object in the jaws when no earlier grasp_rate stage did, and
# the subset that also gets the lift gates.
GRASP_OWNER_METRICS = tuple(_G.get("grasp_owner_metrics") or ("lifted_rate", "diag_grasp_mean_height"))
LIFT_GATE_METRICS = tuple(_G["lift_gate_metrics"]) if "lift_gate_metrics" in _G else GRASP_OWNER_METRICS
# Per-episode maxima and the variable each banks (pick: highest_object of curr_height).
BANKED = dict(_G.get("banked") or {"highest_object": "curr_height"})


def object_text(s):
    """Gate feedback written for the pick cube, in this task's object words."""
    if OBJECT_VAR == "cube_pos" and OBJECT_NOUN == "cube":
        return s
    return s.replace("cube_pos", OBJECT_VAR).replace("cube", OBJECT_NOUN)

ZERO_FLOOR_MAX = 0.5
# Pad-to-centre gap on a real hold. 0 keeps the G1/B1 probes (a hold there is
# about 2.5 cm). CURI carry sets 0.04 because the pad stops about 6 cm above
# the bottle centre, clear of the cap.
HOLD_OFFSET = float(_G.get("hold_offset", 0.0) or 0.0)
# Open hand parks about 0.15-0.20 m from the cube.
HOVER_DIST = 0.17 + HOLD_OFFSET
# After a squat the hand can park about 0.5 m from the cube.
# Tip-in must out-pay the close bonus across this band or RL never reaches close.
# Not shifted: this is the far park, not the jaw.
STALL_DIST = 0.50
# Hand-to-cube distance where the open gripper still has to be aimed, and the
# two distances that separate a close that grasps from one that shuts early.
AIM_DIST = 0.18 + HOLD_OFFSET
CLOSE_AT = 0.025 + HOLD_OFFSET  # inside a `< 0.03` close; 0.03 itself is not yet "at the jaw"
EARLY_CLOSE = 0.07 + HOLD_OFFSET
# Just inside the early-close line. A cutoff written as `curr_dist < EARLY_CLOSE`
# is silent at exactly that distance and is already paying here.
EARLY_CLOSE_PROBE = 0.065 + HOLD_OFFSET
# Open-hand distances where a bonus that turns on only inside ~0.10 m is still zero.
# The arm action is held at zero, so an action-match term cannot fake the rise.
OPEN_PROGRESS = (0.40, 0.25, 0.16)
# A stage that still starts beyond this has not had the arm brought in. The
# 0.40-0.16 m band can pass while this span stays flat (drawer grasp, entry 0.90 m).
FAR_REACH_MIN = 0.70
# Open-hand rise 0.40→0.16 m. A shallow 2/(1+10 d) gains ~0.4 here and the
# resumed arm command stays at zero. This floor is a few points across that band.
OPEN_HAND_GAIN = 2.0
# Grasp pay must still be rising inside the jaw. 1.5 cm is closer than CLOSE_AT.
GRASP_SCALE_NEAR = 0.015 + HOLD_OFFSET
# The env shuts the gripper only for actions[:, 6] < 0, so these all mean "open".
OPEN_SIDE_ACTIONS = (0.0, 0.5, 1.0)
# Close bonus at CLOSE_AT must clear this fraction of the open-hand tip-in
# HOVER_DIST to CLOSE_AT. A close bonus near 0.08 leaves the hand hovering;
# one near 0.14 finishes the grasp.
CLOSE_WORTH_FRAC = 0.12
# Last tip-in band, about 0.10-0.15 m. Open hand, arm action held at zero.
TIP_FINISH = (0.15 + HOLD_OFFSET, 0.10 + HOLD_OFFSET, 0.05 + HOLD_OFFSET)
# Floor on open-hand rise 0.15→0.05 with arm action held at 0.
TIP_FINISH_GAIN = 1.5
# Pose used by tip_aim (hand above cube in the yaw frame).
TIP_AIM_DIST = 0.10
# Lift after a certified grasp. With the grasp reward frozen, the pad sits
# about 1.7 cm above the cube centre.
LIFT_HOLD_DIST = 0.017
# Gentle up command. Full-speed rises drop the cube; +0.3 keeps 48-65% of holds.
LIFT_AZ = 0.3
# Downward command while holding. The goal sits on its lower limit.
LIFT_DOWN_AZ = -0.5
# actions[:, 0:3] step and policy step (8 x 4 x 0.005 s): cube_z_vel at LIFT_AZ.
LIFT_STEP_M = 0.02
LIFT_POLICY_DT = 0.16
# First rise probed and the bands that must keep paying, below the 0.35 m bar.
LIFT_FIRST_DH = 0.05
LIFT_BANDS = (0.05, 0.15, 0.25, 0.34)
# Candidate pay for the first 5 cm versus the frozen layers' pay while holding.
# Below this fraction the arm drifts down and the lift rate stays at zero.
LIFT_WORTH_FRAC = 0.6
# Composed up-minus-zero at LIFT_AZ vs the frozen pay while holding. Advantages are
# normalized over the whole stack, so the up command must be a large share of it.
LIFT_UP_FRAC = 0.5
# Carry after a certified grasp. Held pose: pad 2.5 cm above the bottle centre,
# pelvis 0.23 m from it, bottle 8 cm above the table.
CARRY_HOLD_DIST = 0.025
CARRY_BASE_DIST = 0.23
CARRY_HEIGHT = 0.08
# Walk speed probed (forward command 0.5 of the 0.6 m/s limit) and steps left after
# the median first hold (~step 15-30 of 150).
CARRY_SPEED = 0.3
CARRY_HORIZON = 120
CARRY_GAMMA = 0.99
# Discounted carry return over holding still. The frozen walk reward charges
# for moving near the bottle, so a carry term below this fraction never walks.
CARRY_WORTH_FRAC = 0.25
# Assisted carry (gate_model.auto_carry): once the bottle is held the env drives the base
# (envs/g1d1_carry._auto_carry_commands). Waypoints in the start-table frame: name, pelvis
# x, y, yaw, forward speed, turn command, policy steps spent there. The held bottle sits
# CARRY_HOLD_OFFSET (forward, left) of the pelvis: at the goal stance had pelvis
# (-0.30, -1.02) and bottle (-0.21, -1.35), so facing -y it is ~0.7 m from the goal centre.
CARRY_HOLD_OFFSET = (0.08, -0.30)
CARRY_ROUTE = (
    ("entry", -0.44, 0.13, 0.0, 0.0, 0.0, 0),
    ("turning_right", -0.45, 0.10, -0.25 * _math.pi, 0.0, -0.6, 23),
    ("walking", -0.47, -0.35, -0.5 * _math.pi, 0.36, 0.0, 8),
    ("at_row", -0.49, -0.75, -0.5 * _math.pi, 0.36, 0.0, 8),
    ("turning_back", -0.45, -0.90, -0.25 * _math.pi, 0.0, 0.6, 23),
    ("goal_stance", -0.30, -0.92, 0.0, 0.0, 0.0, 0),
)
# Other robots give their own route (gate_model.carry_route, same six waypoints in this order).
if _G.get("carry_hold_offset"):
    CARRY_HOLD_OFFSET = tuple(float(v) for v in _G["carry_hold_offset"])
if _G.get("carry_hold_dist"):
    CARRY_HOLD_DIST = float(_G["carry_hold_dist"])
if _G.get("carry_route"):
    CARRY_ROUTE = tuple((str(w[0]),) + tuple(float(v) for v in w[1:6]) + (int(w[6]),) for w in _G["carry_route"])
    assert [w[0] for w in CARRY_ROUTE] == ["entry", "turning_right", "walking", "at_row",
                                           "turning_back", "goal_stance"], CARRY_ROUTE
# Route plus holding at the goal against stalling at entry. The policy can only stall by
# breaking the hold, so the route must not lose reward; a small margin is enough.
CARRY_ASSIST_WORTH_FRAC = 0.05
# autoCarry.episodeLength 200 minus the median first hold (~step 30).
CARRY_ASSIST_HORIZON = int(_G.get("carry_assist_horizon", 170))
# Place at the goal stance. The bottle arrives about 0.23 m above the goal top.
# Lowering has to keep paying once the frozen carry reward is added, or the
# policy holds the bottle in the air.
PLACE_ARRIVE_H = float(_G.get("place_arrive_h", 0.23))
PLACE_LOWER_BANDS = (0.23, 0.18, 0.13, 0.08, 0.05)
PLACE_REST_H = 0.005
PLACE_OPEN_DIST = 0.04
PLACE_CLEAR_DIST = 0.12
PLACE_LOWER_STEPS = 11
PLACE_OPEN_STEPS = 2
PLACE_RETREAT_STEPS = 3
# Place episodes run 300 steps (H2Q_EP_LEN=300); arrival is at step ~95.
PLACE_HORIZON = int(_G.get("place_horizon", 200))
PLACE_WORTH_FRAC = 0.05
# The lower command pays while the bottle is still above the table. Paying only
# the downward half of a sign-flipping action, or only an already-open gripper,
# does not place the bottle. The opening ramp has to pay through the closed range.
PLACE_LOWER_ACT_H = (0.13, 0.08)
PLACE_OPEN_RAMP = (-1.0, -0.2)


def _margin_bar(*rewards):
    """ Shape-not-scale bar: absolute bars calibrated on lift-scale
    candidates (w~10-50) failed correct grasp candidates (w~1-2, margin 0.041).
    Gates test that gradient EXISTS in the right direction; magnitude is
    fitness's jurisdiction. Bar = max(numerical noise floor, 5% of the larger
    reward magnitude). Dead zones (margin exactly 0) fail under any bar."""
    return max(0.01, 0.05 * max((abs(r) for r in rewards), default=0.0))


DISTANCE_METRICS = _EMB.distance_metrics  # embodiments/<name>/manifest.yaml
ENGAGEMENT_METRICS = _EMB.engagement_metrics  # embodiments/<name>/manifest.yaml
CONDITION_BANDS = _EMB.condition_bands  # embodiments/<name>/manifest.yaml


def derive_entry_state(stage_idx, plan, measured_initials):
    """Entry state for stage k = measured episode-start values overridden by
    every earlier stage's advance-condition threshold on its mapped state var.
    Testing every stage from episode-start values fails a correct grasp reward
    for having no gradient at curr_dist=1.7, a state that stage never owns,
    because the previous stage's condition guarantees entry at contact range.
    The plan itself encodes that chain."""
    entry = dict(measured_initials)
    entry["_engaged"] = False
    for st in (plan or [])[:stage_idx]:
        cond = st.get("advance_condition") or {}
        m, thr = cond.get("metric"), cond.get("threshold")
        if m in DISTANCE_METRICS and thr is not None and m in METRIC_TO_STATE:
            entry[METRIC_TO_STATE[m][0]] = float(thr)
        elif m in (_G.get("entry_from_success") or ()) and m in METRIC_TO_STATE:
            # rate metric whose threshold is a fraction, not a state value
            _k = _G["success_from_value"][m]
            entry[METRIC_TO_STATE[m][0]] = float(_G["mock_state"]["floats"][_k])
        if m in ENGAGEMENT_METRICS:
            entry["_engaged"] = True
    # Kinematic inference conditions cannot express: the gripper travels with
    # the base, so curr_dist entry cannot exceed the constrained base distance.
    if entry.get("curr_dist", 1e9) > entry.get("base_obj_dis", 1e9):
        entry["curr_dist"] = entry["base_obj_dis"]
    return entry


def derive_gate_params(stage, initial_values):
    """(state_var, initial, success) for a validated stage.
    success: for threshold-crossing conditions, the threshold itself; the
    state_var value AT success for rate-metrics is approximated by the metric's
    associated state threshold semantics baked into initial/success direction.
    Returns None (ungateable) if the condition metric has no state mapping or
    the initial value was not measured."""
    cond = stage.get("advance_condition") or {}
    m = cond.get("metric")
    if m not in METRIC_TO_STATE:
        return None
    state_var, direction = METRIC_TO_STATE[m]
    if state_var not in initial_values:
        return None
    initial = float(initial_values[state_var])
    # Success value: distance/height-like metrics carry the state threshold
    # directly; rate-metrics (grasp_rate/lifted_rate) do not -- approximate
    # with the env's own success semantics where known, else 10x-progress.
    thr = cond.get("threshold")
    if m in _G["success_from_threshold"]:
        success = float(thr)
    elif m in _G["success_from_value"]:
        _k = _G["success_from_value"][m]
        success = float(initial_values.get(_k, _G["mock_state"]["floats"][_k]))
    else:  # engagement-like: success = contact-range on the state var
        success = float(_G["contact_dist"]) if direction == "decrease" else initial + float(_G["engage_rise"])
    return state_var, initial, success


def _state_at(fraction, state_var, initial, success, mock_state_fn, params,
              engaged):
    """Build a mock state with state_var interpolated initial->success by
    `fraction`; other kwargs express engagement (gripper closed etc.) only via
    the generic knobs _mock_state exposes."""
    val = initial + (success - initial) * fraction
    kw = {state_var: val}
    # Generic engagement: when the progressing variable is not curr_dist,
    # place the gripper at the object so grip-gated terms can fire.
    if state_var != _G["contact_var"]:
        kw[_G["contact_var"]] = float(_G["contact_dist"])
    kw["gripper_closing"] = engaged
    return mock_state_fn(base_obj_dis=kw.pop("base_obj_dis", float(_G["base_entry_dist"])),
                         params=params, **kw)


def grasp_force_name():
    """Reward argument for the force of a cube held between the jaws.

    G1's gripper has two jaws, so the signature calls this gripper_force.
    Embodiments that still document finger_force keep that name.
    """
    variables = getattr(_EMB, "variables", None) or {}
    if "gripper_force" in variables:
        return "gripper_force"
    return "finger_force"


def _engaged_force():
    ms = _G.get("mock_state") or {}
    return float(ms.get("engaged_jaw_force", ms.get("engaged_finger_force", 6.0)) or 6.0)


def jaw_gates_enabled():
    """True only when this embodiment scores a real hold as jaw/gripper force.

    b1z1 has no jaw-force input. Requiring one there would fail every grasp
    reward. g1d1 sets engaged_jaw_force (or legacy engaged_finger_force) and
    engaged_force_max_dist.
    """
    ms = _G.get("mock_state") or {}
    engaged = float(ms.get("engaged_jaw_force", ms.get("engaged_finger_force", 0.0)) or 0.0)
    return (engaged > 0.0
            and float(ms.get("engaged_force_max_dist", 0.0) or 0.0) > 0.0)


def _hand_outside_jaw(entry):
    """True when this stage's entry still has the hand farther than the jaw.

    That is the plan saying grasp shares this iteration with the reach: the
    previous stage did not end with the gripper on the cube. A grasp iteration
    that starts inside engaged_force_max_dist already has the hand there.
    """
    if not isinstance(entry, dict):
        return False
    cd = float(entry.get(_G["contact_var"], float(_G["contact_dist"])))
    return cd > float(_G["mock_state"].get("engaged_force_max_dist", 0.07))


def stage_owns_grasp(stage, plan=None, stage_idx=None):
    """This stage is the one that must put the cube in the jaws.

    grasp_rate always owns it, whether or not reach shares the iteration.
    A lift stage owns it only when no earlier stage certified grasp_rate, which
    is the plan putting grasp together with the lift. An earlier grasp_rate
    means this stage only has to keep a grasp that was already certified.
    """
    if not jaw_gates_enabled() or not isinstance(stage, dict):
        return False
    metric = (stage.get("advance_condition") or {}).get("metric")
    if metric == "grasp_rate":
        return True
    if metric not in GRASP_OWNER_METRICS:
        return False
    if plan is None or stage_idx is None:
        return False
    for prev in (plan or [])[:stage_idx]:
        if isinstance(prev, dict) and (prev.get("advance_condition") or {}).get("metric") == "grasp_rate":
            return False
    return True


def _reward_at(fn, V, entry, params, dist, closing, force=None, gripper_action=None):
    kw = dict(base_obj_dis=entry.get("base_obj_dis", float(_G["base_entry_dist"])),
              curr_dist=float(dist),
              curr_height=entry.get("curr_height", 0.0),
              gripper_closing=closing, params=params)
    if force is not None:
        kw["finger_force"] = force
    if gripper_action is not None:
        kw["gripper_action"] = float(gripper_action)
    st, clv = V._mock_state(**kw)
    return V._total_reward(fn, st, clv)


def _grasp_hold_gates(fn, entry, V, params, include_approach):
    """Loaded jaw must out-pay an empty close at the cube.

    include_approach is the far-entry case: the open hand still has to gain
    reward by moving from this stage's entry distance to the cube. The jaw
    term is zero on both of those states, so it cannot fake the reach.
    """
    probe = float(_G["contact_dist"])
    hold_n = float(_G["mock_state"].get(
        "engaged_jaw_force", _G["mock_state"].get("engaged_finger_force", 6.0)))
    cd = float(entry.get(_G["contact_var"], probe))
    r_loaded = _reward_at(fn, V, entry, params, probe, True, hold_n)
    r_empty = _reward_at(fn, V, entry, params, probe, True, 0.0)
    gates = [("jaw_contact", (r_loaded - r_empty) > _margin_bar(r_loaded, r_empty),
              {"r_loaded_jaw": round(r_loaded, 3), "r_empty_close": round(r_empty, 3),
               "margin": round(r_loaded - r_empty, 3), "probe_dist": probe})]
    if include_approach:
        r_far = _reward_at(fn, V, entry, params, cd, False, 0.0)
        r_near = _reward_at(fn, V, entry, params, probe, False, 0.0)
        gates.append(("hand_approach", (r_near - r_far) > _margin_bar(r_near, r_far),
                      {"r_open_at_entry": round(r_far, 3), "r_open_at_object": round(r_near, 3),
                       "margin": round(r_near - r_far, 3), "entry_dist": round(cd, 3)}))
        # Last 15 cm must keep paying at least as steeply (per meter) as entry→hover.
        r_hover = _reward_at(fn, V, entry, params, HOVER_DIST, False, 0.0)
        near_gain = r_near - r_hover
        far_gain = r_hover - r_far
        near_span = max(HOVER_DIST - probe, 1e-6)
        far_span = max(cd - HOVER_DIST, 1e-6)
        near_slope = near_gain / near_span
        far_slope = far_gain / far_span
        # float32 mock rewards make equal per-meter slopes differ by ~1e-9; tolerate that.
        slope_tol = 1e-6 * max(abs(far_slope), abs(near_slope), 1.0)
        slope_ok = ((near_gain > _margin_bar(r_near, r_hover))
                    and (near_slope + slope_tol >= far_slope))
        # Tip-in must dominate close across the observed ~0.50 m stall band.
        # Probe with forced open (+1): action=0 lets "open sat when near" fake tip gain.
        # Weak soft 1/(1+k d) with small w_dist passes slope checks but stalls in RL.
        _open_act = 1.0
        r_stall = _reward_at(fn, V, entry, params, STALL_DIST, False, 0.0,
                             gripper_action=_open_act)
        r_jaw_open = _reward_at(fn, V, entry, params, probe, False, 0.0,
                                gripper_action=_open_act)
        stall_gain = r_jaw_open - r_stall
        r_shut_probe = _reward_at(fn, V, entry, params, probe, True, 0.0)
        close_bonus = r_shut_probe - r_jaw_open
        # Absolute floor: tip rise 0.50→jaw must clear ~1.0 (beats typical close unit).
        tip_floor = max(1.0, float(close_bonus))
        tip_ok = (stall_gain > _margin_bar(r_jaw_open, r_stall)
                  and stall_gain + 1e-6 >= tip_floor)
        gates.append(("no_hover_approach",
                      slope_ok and tip_ok,
                      {"r_open_at_entry": round(r_far, 3), "r_open_at_hover": round(r_hover, 3),
                       "r_open_at_stall": round(r_stall, 3),
                       "r_open_at_jaw": round(r_jaw_open, 3),
                       "near_gain_17_to_05": round(near_gain, 3),
                       "far_gain_entry_to_17": round(far_gain, 3),
                       "stall_gain_50_to_05": round(stall_gain, 3),
                       "close_bonus_at_jaw": round(close_bonus, 3),
                       "tip_floor": round(tip_floor, 3),
                       "near_slope": round(near_slope, 3), "far_slope": round(far_slope, 3),
                       "slope_ok": bool(slope_ok), "tip_beats_close": bool(tip_ok),
                       "hover_dist": HOVER_DIST, "stall_dist": STALL_DIST, "jaw_dist": probe,
                       "entry_dist": round(cd, 3)}))
    # Closing has to pay at the cube even before the jaws are loaded. gripper_force
    # is 0 on both of these probes, so a force-only reward cannot pass. When the
    # stage still starts away from the cube, that same close must not pay there.
    close_at = float(CLOSE_AT) if include_approach else probe
    r_shut = _reward_at(fn, V, entry, params, close_at, True, 0.0)
    r_open = _reward_at(fn, V, entry, params, close_at, False, 0.0)
    gates.append(("close_when_near", (r_shut - r_open) > _margin_bar(r_shut, r_open),
                  {"r_closed_at_cube": round(r_shut, 3), "r_open_at_cube": round(r_open, 3),
                   "margin": round(r_shut - r_open, 3), "probe_dist": close_at}))
    if include_approach:
        jaw_close = r_shut - r_open
        r_shut_early = _reward_at(fn, V, entry, params, EARLY_CLOSE_PROBE, True, 0.0)
        r_open_early = _reward_at(fn, V, entry, params, EARLY_CLOSE_PROBE, False, 0.0)
        early = r_shut_early - r_open_early
        # Bar is 5% of the close pay at the jaw. 5% of the whole reward let a
        # large reach term hide a close that turns on just under 7 cm.
        early_tol = max(1e-3, 0.05 * abs(jaw_close))
        gates.append(("no_early_close", early <= early_tol,
                      {"r_closed_just_inside_7cm": round(r_shut_early, 3),
                       "r_open_just_inside_7cm": round(r_open_early, 3),
                       "close_bonus": round(early, 3), "tol": round(early_tol, 3),
                       "early_dist": EARLY_CLOSE_PROBE, "close_dist": CLOSE_AT,
                       "jaw_close_bonus": round(jaw_close, 3)}))
        gates.append(_grasp_scales_gate(fn, V, entry, params))
        r_shut_far = _reward_at(fn, V, entry, params, cd, True, 0.0)
        r_open_far = _reward_at(fn, V, entry, params, cd, False, 0.0)
        air = r_shut_far - r_open_far
        tol = max(1e-3, 0.05 * abs(r_open_far))
        gates.append(("no_air_close", air <= tol,
                      {"r_closed_at_entry": round(r_shut_far, 3),
                       "r_open_at_entry": round(r_open_far, 3),
                       "close_bonus": round(air, 3), "tol": round(tol, 3),
                       "entry_dist": round(cd, 3)}))
        gates.append(_open_hand_progress_gate(fn, V, entry, params))
        if cd > FAR_REACH_MIN:
            gates.append(_far_reach_gate(fn, V, entry, params))
        gates.append(_arm_aim_gate(fn, V, entry, params))
        gates.append(_tip_aim_gate(fn, V, entry, params))
        gates.append(_tip_finish_gate(fn, V, entry, params))
        gates.append(_open_side_flat_gate(fn, V, entry, params, jaw_close, cd))
        gates.append(_close_worth_gate(fn, V, entry, params, jaw_close))
    if _G.get("tip_gate"):
        gates.append(_tip_cost_gate(fn, V, entry, params))
        gates.append(_aim_off_hold_gate(fn, V, entry, params))
        gates.append(_held_beats_hover_gate(fn, V, entry, params))
    return gates


def _hold_pose_reward(fn, V, entry, params, bottle_up, force, arm, closed=True):
    """Reward at the hold distance. bottle_up and the arm step are the only knobs."""
    dist = float(_G["contact_dist"])
    st, clv = V._mock_state(
        base_obj_dis=entry.get("base_obj_dis", float(_G["base_entry_dist"])),
        curr_dist=dist, gripper_closing=closed, finger_force=float(force),
        gripper_action=None if closed else 1.0, params=params,
        bottle_up=float(bottle_up))
    act = st["actions"].clone()
    act[:, 0:3] = _torch.tensor(arm, dtype=_torch.float).view(1, 3)
    st["actions"] = act
    return V._total_reward(fn, st, clv)


def _tip_cost_gate(fn, V, entry, params):
    """A tipped bottle at the hold must pay less than an upright one, by at least the close bonus."""
    r_up = _hold_pose_reward(fn, V, entry, params, 1.0, 0.0, (0.0, 0.0, 0.0))
    r_tip = _hold_pose_reward(fn, V, entry, params, 0.6, 0.0, (0.0, 0.0, 0.0))
    drop = r_up - r_tip
    r_shut = _reward_at(fn, V, entry, params, CLOSE_AT, True, 0.0)
    r_open = _reward_at(fn, V, entry, params, CLOSE_AT, False, 0.0)
    close_bonus = r_shut - r_open
    need = max(float(close_bonus), _margin_bar(r_up, r_tip))
    return ("tip_cost", drop > need, {
        "r_upright": round(r_up, 3), "r_tipped": round(r_tip, 3),
        "drop": round(drop, 3), "close_bonus": round(close_bonus, 3),
        "need": round(need, 3), "hold_dist": float(_G["contact_dist"]),
    })


def _held_beats_hover_gate(fn, V, entry, params):
    """A held bottle must out-pay an open hover at 0.20 m by more than the reach gain.

    The bonus is the extra pay for gripper_force at the hold versus the same pose
    with the hand open. It has to exceed the open-hand gain from 0.20 m to the hold,
    so hovering above the cap is not the best the reward can do.
    """
    hold_n = float(_G["mock_state"].get(
        "engaged_jaw_force", _G["mock_state"].get("engaged_finger_force", 20.0)))
    dist = float(_G["contact_dist"])
    r_held = _hold_pose_reward(fn, V, entry, params, 1.0, hold_n, (0.0, 0.0, 0.0))
    r_open = _reward_at(fn, V, entry, params, dist, False, 0.0, gripper_action=1.0)
    r_hover = _reward_at(fn, V, entry, params, 0.20, False, 0.0, gripper_action=1.0)
    bonus = r_held - r_open
    reach = r_open - r_hover
    need = max(float(reach), 0.0)
    return ("held_beats_hover", bonus > need + _margin_bar(r_held, r_open), {
        "r_held": round(r_held, 3), "r_open_at_hold": round(r_open, 3),
        "r_hover_0.20": round(r_hover, 3), "held_bonus": round(bonus, 3),
        "open_reach_gain": round(reach, 3), "need": round(need, 3),
        "hold_force": hold_n, "hold_dist": dist,
    })


def _aim_off_hold_gate(fn, V, entry, params):
    """Once the jaws are loaded, a wrong arm step must not fight the hold."""
    hold_n = float(_G["mock_state"].get(
        "engaged_jaw_force", _G["mock_state"].get("engaged_finger_force", 20.0)))
    r_zero = _hold_pose_reward(fn, V, entry, params, 1.0, hold_n, (0.0, 0.0, 0.0))
    r_wrong = _hold_pose_reward(fn, V, entry, params, 1.0, hold_n, (1.0, 0.0, 0.0))
    r_empty = _hold_pose_reward(fn, V, entry, params, 1.0, 0.0, (0.0, 0.0, 0.0))
    force_pay = r_zero - r_empty
    wrong_cost = r_zero - r_wrong
    tol = 0.10 * max(float(force_pay), 0.0)
    return ("aim_off_hold", wrong_cost <= tol + 1e-6, {
        "r_zero_arm": round(r_zero, 3), "r_wrong_arm": round(r_wrong, 3),
        "wrong_cost": round(wrong_cost, 3), "force_pay": round(force_pay, 3),
        "tol": round(tol, 3), "hold_force": hold_n,
    })


def _tip_finish_gate(fn, V, entry, params):
    """Open-hand reward must keep rising through the last 15→5 cm with arm held at 0.

    A reach that saturates near ~12 cm clears the coarser no_hover_approach checks
    but leaves no tip-in where the hand actually parks. Arm action is zero so an aim term cannot
    fake the rise.
    """
    far, mid, near = TIP_FINISH
    grip = 1.0
    r_far = _reward_at(fn, V, entry, params, far, False, 0.0, gripper_action=grip)
    r_mid = _reward_at(fn, V, entry, params, mid, False, 0.0, gripper_action=grip)
    r_near = _reward_at(fn, V, entry, params, near, False, 0.0, gripper_action=grip)
    far_ok = (r_mid - r_far) > _margin_bar(r_mid, r_far)
    near_ok = (r_near - r_mid) > _margin_bar(r_near, r_mid)
    gain = r_near - r_far
    gain_ok = gain + 1e-6 >= float(TIP_FINISH_GAIN)
    return ("tip_finish", far_ok and near_ok and gain_ok, {
        "r_at_0.15": round(r_far, 3), "r_at_0.10": round(r_mid, 3),
        "r_at_0.05": round(r_near, 3),
        "gain_15_to_10": round(r_mid - r_far, 3),
        "gain_10_to_05": round(r_near - r_mid, 3),
        "gain_15_to_05": round(gain, 3),
        "gain_floor": float(TIP_FINISH_GAIN),
        "far_ok": bool(far_ok), "near_ok": bool(near_ok), "gain_ok": bool(gain_ok),
    })


def _tip_aim_gate(fn, V, entry, params):
    """At ~0.10 m above the cube, a wrong step must cost relative to doing nothing.

    arm_aim already requires toward > away and toward > zero at 0.18 m. It does not
    require zero > away. A one-sided aim (clamp(progress, min=0)) scores the
    opposite step the same as zero, so the policy can park with az ≈ +0.5 overhead.
    """
    d = float(TIP_AIM_DIST)
    down = (0.0, 0.0, -1.0)
    r_down = _aim_reward(fn, V, entry, params, d, down, (0.0, 0.0, -1.0), grip=1.0)
    r_zero = _aim_reward(fn, V, entry, params, d, down, (0.0, 0.0, 0.0), grip=1.0)
    r_up = _aim_reward(fn, V, entry, params, d, down, (0.0, 0.0, 1.0), grip=1.0)
    toward_ok = (r_down - r_zero) > _margin_bar(r_down, r_zero)
    away_costs = (r_zero - r_up) > _margin_bar(r_zero, r_up)
    down_beats_up = (r_down - r_up) > _margin_bar(r_down, r_up)
    return ("tip_aim", toward_ok and away_costs and down_beats_up, {
        "dist": d,
        "r_down": round(r_down, 3), "r_zero": round(r_zero, 3), "r_up": round(r_up, 3),
        "down_minus_zero": round(r_down - r_zero, 3),
        "zero_minus_up": round(r_zero - r_up, 3),
        "toward_ok": bool(toward_ok), "away_costs": bool(away_costs),
        "down_beats_up": bool(down_beats_up),
    })


def _close_worth_gate(fn, V, entry, params, jaw_close):
    """Close pay at the cube must stay large next to the open-hand tip-in.

    A reach-heavy reward can clear every other grasp gate and still leave closing
    as a tip. The policy then parks about 8 cm above the cube: the reach
    term is nearly maxed and the close term is too small to finish. Compare the
    close bonus at CLOSE_AT (force 0) to the open-hand rise from HOVER_DIST.
    """
    at = float(CLOSE_AT)
    hover = float(HOVER_DIST)
    r_open_hover = _reward_at(fn, V, entry, params, hover, False, 0.0)
    r_open_at = _reward_at(fn, V, entry, params, at, False, 0.0)
    tip = r_open_at - r_open_hover
    close_bonus = float(jaw_close)
    need = max(_margin_bar(close_bonus, tip), float(CLOSE_WORTH_FRAC) * max(tip, 0.0))
    ok = close_bonus > need
    return ("close_worth", ok, {
        "close_bonus_at_2.5cm": round(close_bonus, 3),
        "open_tip_17_to_2.5cm": round(tip, 3),
        "need": round(need, 3),
        "frac": float(CLOSE_WORTH_FRAC),
        "r_open_at_hover": round(r_open_hover, 3),
        "r_open_at_2.5cm": round(r_open_at, 3),
    })


def _open_side_flat_gate(fn, V, entry, params, jaw_close, entry_dist):
    """The env opens the gripper for every action from 0 to 1, so the reward must too.

    A term in actions[:, 6] above 0 (for example -(1 - actions[:, 6])) keeps paying
    as the policy mean moves past 1. A trained mean of +2.4 at the cube, with
    std 0.59, so a close was sampled about 2e-5 per step and PPO never learned it.
    Far from the cube the reward must not depend on the gripper at all, because a
    charge for closing there pushes the same shared output open.
    """
    tol = max(1e-3, 0.05 * abs(float(jaw_close)))
    spreads = {}
    for d in (entry_dist, OPEN_PROGRESS[1], OPEN_PROGRESS[2], EARLY_CLOSE_PROBE, CLOSE_AT, GRASP_SCALE_NEAR):
        rs = [_reward_at(fn, V, entry, params, d, False, 0.0, gripper_action=g) for g in OPEN_SIDE_ACTIONS]
        spreads[round(float(d), 3)] = round(max(rs) - min(rs), 4)
    open_ok = all(s <= tol for s in spreads.values())
    far_close = {}
    for d in (entry_dist, OPEN_PROGRESS[1]):
        r_shut = _reward_at(fn, V, entry, params, d, True, 0.0, gripper_action=-1.0)
        r_open = _reward_at(fn, V, entry, params, d, False, 0.0, gripper_action=1.0)
        far_close[round(float(d), 3)] = round(r_shut - r_open, 4)
    far_ok = all(abs(v) <= tol for v in far_close.values())
    return ("open_side_flat", open_ok and far_ok, {
        "open_spread_by_dist": spreads, "open_actions": list(OPEN_SIDE_ACTIONS),
        "far_close_minus_open": far_close, "tol": round(tol, 4),
        "jaw_close_bonus": round(float(jaw_close), 3),
        "open_side_flat": bool(open_ok), "far_gripper_neutral": bool(far_ok),
    })


def _far_reach_gate(fn, V, entry, params):
    """Open-hand reward must rise from a far entry (arm still locked) to 0.40 m.

    open_hand_progress only looks at 0.40-0.16 m. An exponential that is flat
    until 0.40 m clears that gate and leaves the arm where the drive stage parked it.
    """
    cd = float(entry.get(_G["contact_var"], 0.0))
    near = float(OPEN_PROGRESS[0])
    mid = 0.5 * (cd + near)
    grip = 1.0
    r_entry = _reward_at(fn, V, entry, params, cd, False, 0.0, gripper_action=grip)
    r_mid = _reward_at(fn, V, entry, params, mid, False, 0.0, gripper_action=grip)
    r_near = _reward_at(fn, V, entry, params, near, False, 0.0, gripper_action=grip)
    first_ok = (r_mid - r_entry) > _margin_bar(r_mid, r_entry)
    second_ok = (r_near - r_mid) > _margin_bar(r_near, r_mid)
    gain = r_near - r_entry
    gain_ok = gain + 1e-6 >= float(OPEN_HAND_GAIN)
    return ("far_reach", first_ok and second_ok and gain_ok, {
        "entry_dist": round(cd, 3), "mid_dist": round(mid, 3), "near_dist": near,
        "r_at_entry": round(r_entry, 3), "r_at_mid": round(r_mid, 3),
        "r_at_0.40": round(r_near, 3),
        "gain_entry_to_mid": round(r_mid - r_entry, 3),
        "gain_mid_to_0.40": round(r_near - r_mid, 3),
        "gain_entry_to_0.40": round(gain, 3),
        "gain_floor": float(OPEN_HAND_GAIN),
        "first_half_ok": bool(first_ok), "second_half_ok": bool(second_ok),
        "gain_ok": bool(gain_ok),
    })


def _open_hand_progress_gate(fn, V, entry, params):
    """Closer must pay while the arm action is still zero and the gripper is open.

    An action-match term is flat here, and a bonus that turns on only inside
    about 0.10 m is zero at every probe distance.
    """
    far, mid, near = OPEN_PROGRESS
    grip = 1.0
    r_far = _reward_at(fn, V, entry, params, far, False, 0.0, gripper_action=grip)
    r_mid = _reward_at(fn, V, entry, params, mid, False, 0.0, gripper_action=grip)
    r_near = _reward_at(fn, V, entry, params, near, False, 0.0, gripper_action=grip)
    far_ok = (r_mid - r_far) > _margin_bar(r_mid, r_far)
    near_ok = (r_near - r_mid) > _margin_bar(r_near, r_mid)
    gain = r_near - r_far
    gain_ok = gain + 1e-6 >= float(OPEN_HAND_GAIN)
    return ("open_hand_progress", far_ok and near_ok and gain_ok, {
        "r_at_0.40": round(r_far, 3), "r_at_0.25": round(r_mid, 3),
        "r_at_0.16": round(r_near, 3),
        "gain_40_to_25": round(r_mid - r_far, 3),
        "gain_25_to_16": round(r_near - r_mid, 3),
        "gain_40_to_16": round(gain, 3),
        "gain_floor": float(OPEN_HAND_GAIN),
        "far_ok": bool(far_ok), "near_ok": bool(near_ok), "gain_ok": bool(gain_ok),
    })


def _grasp_scales_gate(fn, V, entry, params):
    """Close pay must still be rising between 2.5 cm and 1.5 cm.

    A flat bonus once curr_dist is under a threshold scores the same at both
    distances. A close multiplied by a distance curve that is still climbing
    at the jaw does not.
    """
    near = float(GRASP_SCALE_NEAR)
    at = float(CLOSE_AT)
    bonus_near = (_reward_at(fn, V, entry, params, near, True, 0.0)
                  - _reward_at(fn, V, entry, params, near, False, 0.0))
    bonus_at = (_reward_at(fn, V, entry, params, at, True, 0.0)
                - _reward_at(fn, V, entry, params, at, False, 0.0))
    rise = bonus_near - bonus_at
    ok = rise > _margin_bar(bonus_near, bonus_at)
    return ("grasp_scales", ok, {
        "close_bonus_at_1.5cm": round(bonus_near, 3),
        "close_bonus_at_2.5cm": round(bonus_at, 3),
        "rise": round(rise, 3),
        "near_dist": near, "close_dist": at,
    })


def _yaw_quat(yaw):
    """Yaw about z, xyzw. yaw = +pi/2 makes horizontal world axes and the yaw frame disagree."""
    h = 0.5 * float(yaw)
    return _torch.tensor([[0.0, 0.0, _math.sin(h), _math.cos(h)]])


def _Rz(yaw, v):
    """R_z(yaw) @ v. Matches quat_rotate(_yaw_quat(yaw), v)."""
    c, s = _math.cos(float(yaw)), _math.sin(float(yaw))
    x, y, z = v[0], v[1], v[2]
    return _torch.stack((c * x - s * y, s * x + c * y, z))


def _aim_reward(fn, V, entry, params, dist, v_yaw, action_xyz, grip=1.0, yaw=_math.pi / 2):
    """Hand is `dist` from the cube along v_yaw, expressed in the pelvis yaw frame."""
    st, clv = V._mock_state(
        base_obj_dis=entry.get("base_obj_dis", float(_G["base_entry_dist"])),
        curr_dist=float(dist), gripper_action=float(grip), finger_force=0.0,
        gripper_closing=False, params=params)
    v = _torch.tensor(v_yaw, dtype=_torch.float)
    v = v / (_torch.norm(v) + 1e-9) * float(dist)
    world = _Rz(yaw, v)
    cube = _torch.tensor([2.0, 0.0, 0.50])
    ee = cube - world
    n = st["curr_dist"].shape[0]
    st["base_yaw_quat"] = _yaw_quat(yaw).repeat(n, 1)
    obj = cube.view(1, 3).repeat(n, 1)
    st["cube_pos"] = obj
    st[OBJECT_VAR] = obj
    st["ee_pos"] = ee.view(1, 3).repeat(n, 1)
    st["curr_dist"] = _torch.full((n,), float(dist))
    st["closest_dist"] = st["curr_dist"].clone()
    act = st["actions"].clone()
    act[:, 0:3] = _torch.tensor(action_xyz, dtype=_torch.float).view(1, 3)
    act[:, 6] = float(grip)
    st["actions"] = act
    return V._total_reward(fn, st, clv)


def _arm_aim_gate(fn, V, entry, params):
    """Open-hand arm step toward the cube must beat the opposite step.

    Vertical and lateral poses at AIM_DIST reject a distance-only reward and a
    reward that treats world axes as the action frame. A 1.5 cm pose rejects a
    reward that always takes a full 2 cm step.
    """
    d = float(AIM_DIST)
    down = (0.0, 0.0, -1.0)
    r_down = _aim_reward(fn, V, entry, params, d, down, (0.0, 0.0, -1.0))
    r_up = _aim_reward(fn, V, entry, params, d, down, (0.0, 0.0, 1.0))
    r_down_zero = _aim_reward(fn, V, entry, params, d, down, (0.0, 0.0, 0.0))
    side = (-1.0, 0.0, 0.0)
    r_yaw = _aim_reward(fn, V, entry, params, d, side, (-1.0, 0.0, 0.0))
    r_away = _aim_reward(fn, V, entry, params, d, side, (1.0, 0.0, 0.0))
    r_world = _aim_reward(fn, V, entry, params, d, side, (0.0, -1.0, 0.0))
    r_side_zero = _aim_reward(fn, V, entry, params, d, side, (0.0, 0.0, 0.0))
    vertical_ok = ((r_down - r_up) > _margin_bar(r_down, r_up)
                   and (r_down - r_down_zero) > _margin_bar(r_down, r_down_zero))
    lateral_ok = ((r_yaw - r_away) > _margin_bar(r_yaw, r_away)
                  and (r_yaw - r_side_zero) > _margin_bar(r_yaw, r_side_zero)
                  and (r_yaw - r_world) > _margin_bar(r_yaw, r_world))
    near = 0.015
    sized = -near / 0.02
    r_sized = _aim_reward(fn, V, entry, params, near, down, (0.0, 0.0, sized))
    r_full = _aim_reward(fn, V, entry, params, near, down, (0.0, 0.0, -1.0))
    sized_ok = (r_sized - r_full) > _margin_bar(r_sized, r_full)
    # 0.7 rad is not a multiple of pi/2, so a reward that rotates by k*yaw
    # with k != 1 prefers a different step. The +90 deg case above can still
    # rank the true step first for a rotation hardcoded to that angle.
    yaw_k = 0.7
    v_lat = (-1.0, 0.0, 0.0)
    ck, sk = _math.cos(-yaw_k), _math.sin(-yaw_k)
    doubled = (ck * v_lat[0] - sk * v_lat[1], sk * v_lat[0] + ck * v_lat[1], 0.0)
    r_scale = _aim_reward(fn, V, entry, params, d, v_lat, v_lat, yaw=yaw_k)
    r_doubled = _aim_reward(fn, V, entry, params, d, v_lat, doubled, yaw=yaw_k)
    scale_ok = (r_scale - r_doubled) > _margin_bar(r_scale, r_doubled)
    return ("arm_aim", vertical_ok and lateral_ok and sized_ok and scale_ok, {
        "dist": d,
        "r_down": round(r_down, 3), "r_up": round(r_up, 3),
        "r_down_minus_zero": round(r_down - r_down_zero, 3),
        "r_yaw_toward": round(r_yaw, 3), "r_yaw_away": round(r_away, 3),
        "r_world_axes": round(r_world, 3),
        "r_yaw_minus_zero": round(r_yaw - r_side_zero, 3),
        "vertical_ok": bool(vertical_ok), "lateral_ok": bool(lateral_ok),
        "r_sized_step": round(r_sized, 3), "r_full_step": round(r_full, 3),
        "sized_minus_full": round(r_sized - r_full, 3),
        "sized_ok": bool(sized_ok),
        "yaw_scale": yaw_k,
        "r_true_yaw": round(r_scale, 3), "r_double_yaw": round(r_doubled, 3),
        "scale_ok": bool(scale_ok),
    })


def stage_keeps_grasp(stage, plan=None, stage_idx=None):
    """Lift stage whose grasp an earlier grasp_rate stage already certified."""
    if not jaw_gates_enabled() or not isinstance(stage, dict):
        return False
    metric = (stage.get("advance_condition") or {}).get("metric")
    if metric not in GRASP_OWNER_METRICS:
        return False
    return not stage_owns_grasp(stage, plan, stage_idx) and plan is not None and stage_idx is not None


def _lift_gates_apply(stage, plan=None, stage_idx=None):
    metric = ((stage or {}).get("advance_condition") or {}).get("metric") if isinstance(stage, dict) else None
    return metric in LIFT_GATE_METRICS and stage_keeps_grasp(stage, plan, stage_idx)


def _frozen_layers(stage_idx):
    """Earlier winners the env sums under this stage's candidate (EUREKA_REWARD_PATHS order)."""
    import json as _json
    ws = _os.environ.get("EUREKA_WORKSPACE_DIR")
    if not ws or not stage_idx:
        return []
    layers = []
    for k in range(int(stage_idx)):
        d = _os.path.join(ws, f"winner_iter{k:02d}")
        rp = _os.path.join(d, "eureka_reward.py")
        if not _os.path.exists(rp):
            continue
        with open(rp) as f:
            fn = _load_reward_fn(f.read())
        prm = {}
        pp = _os.path.join(d, "eureka_params.json")
        if _os.path.exists(pp):
            with open(pp) as f:
                schema = (_json.load(f) or {}).get("schema") or {}
            prm = {n: float(e["value"]) for n, e in schema.items()
                   if isinstance(e, dict) and "value" in e}
        layers.append((fn, prm))
    return layers


def _held_reward(fn, V, entry, params, height, az, layers, closed=True, cube_vel=0.0):
    """(candidate, frozen sum) with the cube held at `height` and actions[:, 2] = az.

    Pad sits LIFT_HOLD_DIST above the cube centre, so a frozen aim term points down.
    """
    thr = float(_G["mock_state"]["floats"].get("lifted_success_threshold", 0.35))
    up = height >= thr
    hold_n = float(_G["mock_state"].get(
        "engaged_jaw_force", _G["mock_state"].get("engaged_finger_force", 6.0)))
    st, clv = V._mock_state(
        base_obj_dis=entry.get("base_obj_dis", float(_G["base_entry_dist"])),
        curr_dist=LIFT_HOLD_DIST, curr_height=float(height),
        gripper_closing=closed, finger_force=hold_n if closed else 0.0,
        gripper_action=None if closed else 1.0,
        lifted=up, lifted_now=up, cube_z_vel=float(cube_vel), params=params)
    n = st["curr_dist"].shape[0]
    cube = _torch.tensor(_G["mock_state"]["cube_pos"], dtype=_torch.float).clone()
    cube[2] = float(_G["mock_state"]["table_height"]) + 0.025 + float(height)
    st["cube_pos"] = cube.view(1, 3).repeat(n, 1)
    st["ee_pos"] = (cube + _torch.tensor([0.0, 0.0, LIFT_HOLD_DIST])).view(1, 3).repeat(n, 1)
    st["highest_object"] = _torch.full((n,), float(height))
    act = st["actions"].clone()
    act[:, 2] = float(az)
    st["actions"] = act
    cand = V._total_reward(fn, st, clv)
    frozen = 0.0
    for lfn, lprm in layers:
        st["params"] = lprm
        frozen += V._total_reward(lfn, st, clv)
    st["params"] = params if params is not None else {}
    return cand, frozen


def _lift_gates(fn, V, entry, params, stage_idx):
    """Composed reward (frozen layers + candidate) with the cube already in the jaws.

    Both lift rewards can pass a check of the new layer alone while the frozen
    grasp layer still pays about 30 per step for holding and charges about 2
    per unit of arm step away from the cube centre (down, for a pad above it).
    A lift layer worth 0.14-0.24 per cm then leaves holding still and lifting
    at the same return. The arm command sits at -0.5, and the lift rate stays 0.
    """
    layers = _frozen_layers(stage_idx)
    h0 = max(float(entry.get("curr_height", 0.0)), 0.0)
    vel = LIFT_AZ * LIFT_STEP_M / LIFT_POLICY_DT

    def C(h, az, closed=True, v=0.0):
        c, f = _held_reward(fn, V, entry, params, h, az, layers, closed=closed, cube_vel=v)
        return c + f, c, f

    r_up, _, _ = C(h0, LIFT_AZ)
    r_zero, _, f_zero = C(h0, 0.0)
    r_down, _, _ = C(h0, LIFT_DOWN_AZ)
    up_need = max(_margin_bar(r_up, r_zero), LIFT_UP_FRAC * max(f_zero, 0.0))
    up_ok = (r_up - r_zero) > up_need
    down_ok = (r_zero - r_down) > _margin_bar(r_zero, r_down)
    gates = [("lift_action", up_ok and down_ok, {
        "r_up_0.3": round(r_up, 3), "r_zero": round(r_zero, 3), "r_down_-0.5": round(r_down, 3),
        "up_minus_zero": round(r_up - r_zero, 3), "up_need": round(up_need, 3),
        "up_frac": LIFT_UP_FRAC, "zero_minus_down": round(r_zero - r_down, 3),
        "frozen_layers_at_hold": round(f_zero, 3), "n_frozen_layers": len(layers),
        "hold_dist": LIFT_HOLD_DIST, "curr_height": round(h0, 3)})]

    o_up, _, _ = C(h0, LIFT_AZ, closed=False)
    o_zero, _, _ = C(h0, 0.0, closed=False)
    tol = max(1e-3, 0.05 * abs(r_up - r_zero))
    gates.append(("lift_action_needs_hold", (o_up - o_zero) <= tol, {
        "r_open_up_0.3": round(o_up, 3), "r_open_zero": round(o_zero, 3),
        "open_up_minus_zero": round(o_up - o_zero, 3), "tol": round(tol, 3)}))

    _, c_base, _ = C(h0, LIFT_AZ)
    _, c_first, _ = C(h0 + LIFT_FIRST_DH, LIFT_AZ, v=vel)
    first = c_first - c_base
    need = max(_margin_bar(c_first, c_base), LIFT_WORTH_FRAC * max(f_zero, 0.0))
    gates.append(("lift_worth", first > need, {
        "cand_at_rest": round(c_base, 3), "cand_at_+5cm": round(c_first, 3),
        "cand_gain_first_5cm": round(first, 3), "need": round(need, 3),
        "frozen_layers_at_hold": round(f_zero, 3), "frac": LIFT_WORTH_FRAC}))

    rate0 = first / LIFT_FIRST_DH
    bands, ok = {}, first > 0.0
    for a, b in zip(LIFT_BANDS[:-1], LIFT_BANDS[1:]):
        ra, _, _ = C(h0 + a, LIFT_AZ, v=vel)
        rb, _, _ = C(h0 + b, LIFT_AZ, v=vel)
        bands[f"{a:.2f}-{b:.2f}"] = round(rb - ra, 3)
        if (rb - ra) + 1e-6 < 0.5 * rate0 * (b - a):
            ok = False
    gates.append(("lift_keeps_paying", ok, {
        "gain_by_band": bands, "first_5cm_rate_per_m": round(rate0, 3),
        "band_floor": "0.5 x first-5cm rate"}))
    return gates


def _carry_gates_apply(stage):
    metric = ((stage or {}).get("advance_condition") or {}).get("metric") if isinstance(stage, dict) else None
    return metric in (_G.get("carry_gate_metrics") or ())


def _carry_reward(fn, V, params, layers, goal_dist, speed, held=True, yaw=None, turn=0.0):
    """(candidate, frozen sum) with the bottle held at CARRY_HEIGHT or left on the start table.

    `speed` is body-forward (m/s). The default heading faces the goal (world -y). A spawn
    heading (yaw 0, facing the start table) with `turn` set probes the right turn, which
    has not produced any world velocity yet.
    """
    ms = _G["mock_state"]
    hold_n = float(ms.get("engaged_jaw_force", ms.get("engaged_finger_force", 6.0)))
    start = _torch.tensor(ms["cube_pos"], dtype=_torch.float)
    goal_y = float(start[1]) - float(_G["initial_values"]["goal_dist"])
    if held:
        bottle = start.clone()
        bottle[1] = goal_y + float(goal_dist)
        bottle[2] += CARRY_HEIGHT
        base_d, cd, ch, gd = CARRY_BASE_DIST, CARRY_HOLD_DIST, CARRY_HEIGHT, float(goal_dist)
    else:
        bottle = start.clone()
        base_d, cd, ch, gd = CARRY_BASE_DIST + 0.02, 0.15, 0.0, float(_G["initial_values"]["goal_dist"])
    st, clv = V._mock_state(
        base_obj_dis=base_d, curr_dist=cd, gripper_closing=held,
        finger_force=hold_n if held else 0.0, gripper_action=None if held else 1.0,
        goal_dist=gd, carry_height=ch, params=params)
    n = st["curr_dist"].shape[0]
    if yaw is None:
        yaw = -0.5 * _math.pi
    cy, sy = _math.cos(float(yaw)), _math.sin(float(yaw))
    # Body +x is forward. At the goal heading this is world -y, the old `speed * to_goal`.
    base = bottle - base_d * _torch.tensor([cy, sy, 0.0])
    base[2] = float(ms.get("pelvis_height", 0.74))
    st[OBJECT_VAR] = bottle.view(1, 3).repeat(n, 1)
    st["cube_pos"] = st[OBJECT_VAR].clone()
    st["ee_pos"] = (bottle + _torch.tensor([0.0, 0.0, cd])).view(1, 3).repeat(n, 1)
    st["robot_base_pos"] = base.view(1, 3).repeat(n, 1)
    st["robot_base_vel"] = (float(speed) * _torch.tensor([cy, sy, 0.0])).view(1, 3).repeat(n, 1)
    st["base_yaw_quat"] = _torch.tensor(
        [[0.0, 0.0, _math.sin(float(yaw) / 2), _math.cos(float(yaw) / 2)]]).repeat(n, 1)
    vx_i = int(_AL["base_cmd"]["lin_vel"])
    wz_i = int(_AL["base_cmd"]["ang_vel"])
    act = st["actions"].clone()
    act[:, vx_i] = float(speed) / 0.6
    act[:, wz_i] = float(turn)
    st["actions"] = act
    st["last_actions"] = act.clone()
    cmd = st["commands"].clone()
    cmd[:, 0] = float(speed)
    cmd[:, 2] = 0.6 * float(turn)
    st["commands"] = cmd
    cand = V._total_reward(fn, st, clv)
    frozen = 0.0
    for lfn, lprm in layers:
        st["params"] = lprm
        frozen += V._total_reward(lfn, st, clv)
    st["params"] = params if params is not None else {}
    return cand, frozen


def _carry_gates(fn, V, entry, success, params, stage_idx):
    """Composed reward (frozen layers + candidate) with the bottle already held.

    Carry rewards can pass a check of the new layer alone while the frozen walk
    layer still charges 0.89 per step for walking near the bottle. The carry
    then pays 0.055 for the first 10 cm and a few percent, discounted, for a
    whole trip, and the goal distance stays past 1 m while the policy holds
    the bottle still.
    """
    layers = _frozen_layers(stage_idx)
    d0 = float(entry.get("goal_dist", _G["initial_values"]["goal_dist"]))
    d1 = float(success)
    v = CARRY_SPEED

    def C(gd, speed, held=True):
        c, f = _carry_reward(fn, V, params, layers, gd, speed, held=held)
        return c + f, c, f

    r_walk, _, _ = C(d0, v)
    r_stand, _, f_stand = C(d0, 0.0)
    r_away, _, _ = C(d0, -v)
    walk_ok = (r_walk - r_stand) > _margin_bar(r_walk, r_stand)
    away_ok = (r_stand - r_away) > _margin_bar(r_stand, r_away)
    gates = [("carry_action", walk_ok and away_ok, {
        "r_walk_to_goal_0.3": round(r_walk, 3), "r_stand": round(r_stand, 3),
        "r_walk_away_0.3": round(r_away, 3), "walk_minus_stand": round(r_walk - r_stand, 3),
        "stand_minus_away": round(r_stand - r_away, 3),
        "need": round(_margin_bar(r_walk, r_stand), 3),
        "frozen_layers_at_hold": round(f_stand, 3), "n_frozen_layers": len(layers),
        "goal_dist": round(d0, 3)})]

    o_walk, _, _ = C(d0, v, held=False)
    o_stand, _, _ = C(d0, 0.0, held=False)
    tol = max(1e-3, 0.05 * abs(r_walk - r_stand))
    gates.append(("carry_action_needs_hold", (o_walk - o_stand) <= tol, {
        "r_empty_walk_0.3": round(o_walk, 3), "r_empty_stand": round(o_stand, 3),
        "empty_walk_minus_stand": round(o_walk - o_stand, 3), "tol": round(tol, 3)}))

    trip = max(1, int(_math.ceil((d0 - d1) / (v * LIFT_POLICY_DT))))
    r_goal, _, _ = C(d1, 0.0)
    g = CARRY_GAMMA
    ret_carry = sum(g ** k * C(d0 - (d0 - d1) * (k + 0.5) / trip, v)[0] for k in range(trip))
    ret_carry += sum(g ** k for k in range(trip, CARRY_HORIZON)) * r_goal
    ret_hold = sum(g ** k for k in range(CARRY_HORIZON)) * r_stand
    gain = ret_carry - ret_hold
    need = CARRY_WORTH_FRAC * abs(ret_hold)
    gates.append(("carry_worth", gain > need, {
        "return_carry": round(ret_carry, 1), "return_hold_still": round(ret_hold, 1),
        "gain": round(gain, 1), "need": round(need, 1), "frac": CARRY_WORTH_FRAC,
        "trip_steps": trip, "r_hold_at_goal": round(r_goal, 3), "r_hold_at_entry": round(r_stand, 3),
        "goal_dist_entry": round(d0, 3), "goal_dist_success": round(d1, 3)}))

    # Spawn heading is yaw 0 (facing the start table, goal to the right). World velocity
    # is still 0, so a reward on robot_base_vel[:, 1] cannot see the turn.
    def P(yaw, speed, turn):
        c, f = _carry_reward(fn, V, params, layers, d0, speed, held=True, yaw=yaw, turn=turn)
        return c + f

    y_goal = -0.5 * _math.pi
    r_right, r_face, r_left = P(0.0, 0.0, -0.5), P(0.0, 0.0, 0.0), P(0.0, 0.0, 0.5)
    r_past = P(0.0, v, 0.0)
    turn_need = _margin_bar(r_right, r_face)
    cmd_ok = ((r_right - r_face) > turn_need and (r_right - r_left) > turn_need
              and (r_right - r_past) > turn_need)
    # Pay for the heading itself teaches the same turn: half turned right must beat
    # facing the table and half turned left, standing still in all three.
    r_half_r, r_half_l = P(0.5 * y_goal, 0.0, 0.0), P(-0.5 * y_goal, 0.0, 0.0)
    head_need = _margin_bar(r_half_r, r_face)
    head_ok = ((r_half_r - r_face) > head_need and (r_half_r - r_half_l) > head_need
               and (r_half_r - r_past) > head_need)
    r_going, r_spin = P(y_goal, v, 0.0), P(y_goal, 0.0, -0.5)
    then_need = _margin_bar(r_going, r_spin)
    gates.append(("carry_turn", (cmd_ok or head_ok) and (r_going - r_spin) > then_need, {
        "r_turn_right": round(r_right, 3), "r_face_table": round(r_face, 3),
        "r_turn_left": round(r_left, 3), "r_walk_past_table": round(r_past, 3),
        "right_minus_still": round(r_right - r_face, 3), "right_minus_left": round(r_right - r_left, 3),
        "right_minus_past": round(r_right - r_past, 3), "turn_need": round(turn_need, 3),
        "r_half_turned_right": round(r_half_r, 3), "r_half_turned_left": round(r_half_l, 3),
        "half_right_minus_table": round(r_half_r - r_face, 3), "head_need": round(head_need, 3),
        "r_walk_facing_goal": round(r_going, 3), "r_keep_spinning": round(r_spin, 3),
        "walk_minus_spin": round(r_going - r_spin, 3), "then_need": round(then_need, 3)}))
    return gates


def _route_goal_dist(wp):
    """Held bottle's goal_dist at a CARRY_ROUTE waypoint."""
    _, px, py, yaw = wp[:4]
    cy, sy = _math.cos(yaw), _math.sin(yaw)
    fx, fy = CARRY_HOLD_OFFSET
    gx, gy = (float(v) for v in _G["goal_xy"])
    return _math.hypot(px + cy * fx - sy * fy - gx, py + sy * fx + cy * fy - gy)


def _assisted_carry_reward(fn, V, params, layers, wp, held=True, open_at_hold=False):
    """(candidate, frozen sum) at one CARRY_ROUTE waypoint, bottle in the hand or let go.

    The bottle follows the pelvis pose through CARRY_HOLD_OFFSET, so goal_dist is the real
    one at that pose. Let go: same bottle position, gripper open, pad 0.10 m away, no force.
    open_at_hold: the hand stays at the hold distance but the gripper is open, no force.
    Commands are the env's drive; the policy's base actions stay at 0.
    """
    _, px, py, yaw, speed, wz = wp[:6]
    ms = _G["mock_state"]
    hold_n = float(ms.get("engaged_jaw_force", ms.get("engaged_finger_force", 6.0)))
    cy, sy = _math.cos(yaw), _math.sin(yaw)
    fx, fy = CARRY_HOLD_OFFSET
    bottle = _torch.tensor([px + cy * fx - sy * fy, py + sy * fx + cy * fy,
                            float(ms["cube_pos"][2]) + CARRY_HEIGHT])
    gd = float(_torch.norm(bottle[:2] - _torch.tensor([float(v) for v in _G["goal_xy"]])))
    if open_at_hold:
        held = False
    cd = CARRY_HOLD_DIST if (held or open_at_hold) else 0.10
    st, clv = V._mock_state(
        base_obj_dis=_math.hypot(fx, fy), curr_dist=cd, gripper_closing=held,
        finger_force=hold_n if held else 0.0, gripper_action=None if held else 1.0,
        goal_dist=gd, carry_height=CARRY_HEIGHT, params=params)
    n = st["curr_dist"].shape[0]
    st[OBJECT_VAR] = bottle.view(1, 3).repeat(n, 1)
    st["cube_pos"] = st[OBJECT_VAR].clone()
    st["ee_pos"] = (bottle + _torch.tensor([0.0, 0.0, cd])).view(1, 3).repeat(n, 1)
    st["robot_base_pos"] = _torch.tensor([[px, py, float(ms.get("pelvis_height", 0.74))]]).repeat(n, 1)
    st["robot_base_vel"] = (speed * _torch.tensor([cy, sy, 0.0])).view(1, 3).repeat(n, 1)
    st["base_yaw_quat"] = _torch.tensor([[0.0, 0.0, _math.sin(yaw / 2), _math.cos(yaw / 2)]]).repeat(n, 1)
    cmd = st["commands"].clone()
    cmd[:, 0] = speed
    cmd[:, 2] = wz
    st["commands"] = cmd
    cand = V._total_reward(fn, st, clv)
    frozen = 0.0
    for lfn, lprm in layers:
        st["params"] = lprm
        frozen += V._total_reward(lfn, st, clv)
    st["params"] = params if params is not None else {}
    return cand, frozen, gd


def _assisted_carry_gates(fn, V, entry, success, params, stage_idx):
    """Composed reward along the env-driven carry route (gate_model.auto_carry).

    On CURI the environment also holds the hand and the jaws during the drive
    (gate_model.carry_arm_hold); on B1 and G1 the policy keeps the arm. Either way the
    base turns, walks and turns back by itself. Holding must pay at every waypoint, and
    the route plus holding at the goal must be worth at least holding still at entry.
    """
    if _os.environ.get("H2Q_AUTO_CARRY") != "1":
        raise RuntimeError("gate_model.auto_carry is set but H2Q_AUTO_CARRY != 1: the env would not "
                           "drive the base, so these gates and the prompt would be wrong")
    layers = _frozen_layers(stage_idx)
    rows, held_ok = {}, True
    for wp in CARRY_ROUTE:
        ch, fh, gd = _assisted_carry_reward(fn, V, params, layers, wp, held=True)
        co, fo, _ = _assisted_carry_reward(fn, V, params, layers, wp, held=False)
        need = _margin_bar(ch + fh, co + fo)
        ok = (ch + fh) - (co + fo) > need
        held_ok &= ok
        rows[wp[0]] = {"goal_dist": round(gd, 3), "r_held": round(ch + fh, 3), "r_let_go": round(co + fo, 3),
                       "held_minus_let_go": round((ch + fh) - (co + fo), 3), "need": round(need, 3),
                       "candidate_held": round(ch, 3), "frozen_held": round(fh, 3)}
    gates = [("carry_hold_route", held_ok, {"by_waypoint": rows, "n_frozen_layers": len(layers)})]

    # The candidate alone, not the frozen sum: a carry reward that counts a hand near the
    # bottle as held pays an open hand the same as a loaded grip, the grip loosens, and the
    # 10-step hold that starts the drive is never reached.
    grip_rows, grip_ok = {}, True
    for wp in CARRY_ROUTE:
        ch = _assisted_carry_reward(fn, V, params, layers, wp, held=True)[0]
        co = _assisted_carry_reward(fn, V, params, layers, wp, open_at_hold=True)[0]
        need = _margin_bar(ch, co)
        ok = ch - co > need
        grip_ok &= ok
        grip_rows[wp[0]] = {"candidate_held": round(ch, 3), "candidate_open_at_hold": round(co, 3),
                            "held_minus_open": round(ch - co, 3), "need": round(need, 3)}
    gates.append(("carry_grip", grip_ok, {"by_waypoint": grip_rows}))

    r = {wp[0]: sum(_assisted_carry_reward(fn, V, params, layers, wp, held=True)[:2]) for wp in CARRY_ROUTE}
    g = CARRY_GAMMA
    k, ret_route = 0, 0.0
    for wp in CARRY_ROUTE:
        for _ in range(wp[6]):
            ret_route += g ** k * r[wp[0]]
            k += 1
    trip = k
    ret_route += sum(g ** j for j in range(trip, CARRY_ASSIST_HORIZON)) * r["goal_stance"]
    ret_hold = sum(g ** j for j in range(CARRY_ASSIST_HORIZON)) * r["entry"]
    gain = ret_route - ret_hold
    need = max(CARRY_ASSIST_WORTH_FRAC * abs(ret_hold), _margin_bar(ret_route, ret_hold))
    gates.append(("carry_worth", gain > need, {
        "return_route": round(ret_route, 1), "return_hold_still": round(ret_hold, 1),
        "gain": round(gain, 1), "need": round(need, 1), "frac": CARRY_ASSIST_WORTH_FRAC, "trip_steps": trip,
        "r_held_by_waypoint": {n_: round(v_, 3) for n_, v_ in r.items()}}))
    return gates


def _place_gates_apply(stage):
    metric = ((stage or {}).get("advance_condition") or {}).get("metric") if isinstance(stage, dict) else None
    return bool(_G.get("auto_carry")) and metric in (_G.get("place_gate_metrics") or ())


# The place gates ask for lowering pay on carry_height gated on goal_dist < 0.35, so a
# place stage must be allowed to read both even when the plan did not list them.
PLACE_STAGE_VARS = ("carry_height", "goal_dist")


def place_stage_vars(stage):
    return list(PLACE_STAGE_VARS) if _place_gates_apply(stage) else []


def _place_reward(fn, V, params, layers, wp, height, held=True, cd=None, on_goal=0.0, placed=0.0,
                  az=0.0, grip=None):
    """(candidate, frozen sum) at a CARRY_ROUTE pose, bottle `height` above the table top.

    held: gripper closed on the bottle, pad CARRY_HOLD_DIST above its centre. Let go:
    gripper open, no force, pad `cd` from the bottle, backed off toward the pelvis and up.
    az: arm command actions[:, 2]. grip: actions[:, 6]; held defaults to the carry policy's
    closed command (place_held_gripper), let go to +1.
    """
    _, px, py, yaw = wp[:4]
    ms = _G["mock_state"]
    hold_n = float(ms.get("engaged_jaw_force", ms.get("engaged_finger_force", 6.0)))
    cy, sy = _math.cos(yaw), _math.sin(yaw)
    fx, fy = CARRY_HOLD_OFFSET
    bottle = _torch.tensor([px + cy * fx - sy * fy, py + sy * fx + cy * fy,
                            float(ms["cube_pos"][2]) + float(height)])
    gd = float(_torch.norm(bottle[:2] - _torch.tensor([float(v) for v in _G["goal_xy"]])))
    if cd is None:
        cd = CARRY_HOLD_DIST if held else PLACE_CLEAR_DIST
    st, clv = V._mock_state(
        base_obj_dis=_math.hypot(fx, fy), curr_dist=cd, gripper_closing=held,
        finger_force=hold_n if held else 0.0, gripper_action=None if held else 1.0,
        goal_dist=gd, carry_height=float(height), max_carry_height=max(float(height), PLACE_ARRIVE_H),
        on_goal=float(on_goal), params=params)
    n = st["curr_dist"].shape[0]
    st["placed"] = _torch.full((n,), float(placed))
    st[OBJECT_VAR] = bottle.view(1, 3).repeat(n, 1)
    st["cube_pos"] = st[OBJECT_VAR].clone()
    off = _torch.tensor([0.0, 0.0, cd]) if held else _torch.tensor([-0.8 * cy * cd, -0.8 * sy * cd, 0.6 * cd])
    st["ee_pos"] = (bottle + off).view(1, 3).repeat(n, 1)
    st["robot_base_pos"] = _torch.tensor([[px, py, float(ms.get("pelvis_height", 0.74))]]).repeat(n, 1)
    st["base_yaw_quat"] = _torch.tensor([[0.0, 0.0, _math.sin(yaw / 2), _math.cos(yaw / 2)]]).repeat(n, 1)
    if grip is None:
        grip = float(ms.get("place_held_gripper", _G.get("place_held_gripper", -1.7))) if held else 1.0
    act = st["actions"].clone()
    act[:, 2] = float(az)
    act[:, _AL["gripper_index"]] = float(grip)
    st["actions"] = act
    cand = V._total_reward(fn, st, clv)
    frozen = 0.0
    for lfn, lprm in layers:
        st["params"] = lprm
        frozen += V._total_reward(lfn, st, clv)
    st["params"] = params if params is not None else {}
    return cand, frozen


def _place_action_gates(R, gs, tol_z):
    """Arm and gripper commands at the goal stance, in the summed reward."""
    held_g = float(_G.get("place_held_gripper", -1.7))
    rows, ok, jit, ok_jit = {}, True, {}, True
    for h in PLACE_LOWER_ACT_H:
        r_dn = R(gs, h, az=-1.0)[0]
        r_0 = R(gs, h, az=0.0)[0]
        r_up = R(gs, h, az=1.0)[0]
        need = _margin_bar(r_dn, r_0)
        ok &= (r_dn - r_0) > need
        rows[f"held_{h:.2f}m"] = {"r_arm_down_-1": round(r_dn, 3), "r_arm_still": round(r_0, 3),
                                  "down_minus_still": round(r_dn - r_0, 3), "need": round(need, 3)}
        alt = 0.5 * (r_dn + r_up) - r_0
        tol = max(0.01, 0.1 * max(r_dn - r_0, 0.0))
        ok_jit &= alt <= tol and (r_0 - r_up) > _margin_bar(r_0, r_up)
        jit[f"held_{h:.2f}m"] = {"r_arm_up_+1": round(r_up, 3), "still_minus_up": round(r_0 - r_up, 3),
                                 "alternate_minus_still": round(alt, 3), "tol": round(tol, 3)}
    gain = min(v["down_minus_still"] for v in rows.values())
    away, ok_away = {}, True
    for wp in (CARRY_ROUTE[0], CARRY_ROUTE[3]):
        d = R(wp, CARRY_HEIGHT, az=-1.0)[0] - R(wp, CARRY_HEIGHT, az=0.0)[0]
        tol = max(0.01, 0.1 * max(gain, 0.0))
        ok_away &= d <= tol
        away[wp[0]] = {"down_minus_still": round(d, 3), "tol": round(tol, 3)}
    gates = [("place_lower_action", ok, {"goal_stance": rows}),
             ("place_lower_action_needs_goal", ok_away, away),
             ("place_lower_action_no_jitter", ok_jit, {"goal_stance": jit})]

    steps = (held_g,) + tuple(g for g in PLACE_OPEN_RAMP if g > held_g)
    rs = [R(gs, PLACE_REST_H, on_goal=1.0, grip=g)[0] for g in steps]
    ramp, ok_open = {}, True
    for (g0, r0), (g1, r1) in zip(zip(steps, rs), zip(steps[1:], rs[1:])):
        need = _margin_bar(r0, r1)
        ok_open &= (r1 - r0) > need
        ramp[f"{g0:+.1f}->{g1:+.1f}"] = {"gain": round(r1 - r0, 3), "need": round(need, 3)}
    ramp_gain = rs[-1] - rs[0]
    h_air = PLACE_LOWER_ACT_H[0]
    air = R(gs, h_air, grip=steps[-1])[0] - R(gs, h_air, grip=held_g)[0]
    tol = max(0.01, 0.1 * max(ramp_gain, 0.0))
    gates.append(("place_open_action", ok_open, {
        "held_on_table_by_gripper_command": {f"{g:+.1f}": round(r, 3) for g, r in zip(steps, rs)},
        "steps": ramp}))
    gates.append(("place_open_needs_table", air <= tol, {
        f"held_{h_air:.2f}m_up_open_{steps[-1]:+.1f}_minus_{held_g:+.1f}": round(air, 3), "tol": round(tol, 3)}))
    return gates


def _place_gates(fn, V, params, stage_idx):
    """Composed reward (frozen layers + candidate) for the place after the assisted carry.

    The env stands the robot at the goal stance with the bottle held ~0.23 m above the goal
    top. Lowering, touching down, opening and backing off must each pay in the summed
    reward, and the whole place must beat holding the bottle up or on the table.
    """
    if _os.environ.get("H2Q_AUTO_CARRY") != "1":
        raise RuntimeError("place gates assume the env auto-carry (H2Q_AUTO_CARRY=1)")
    layers = _frozen_layers(stage_idx)
    gs = CARRY_ROUTE[-1]
    tol_z = float(_G.get("place_z_tol", 0.04))
    clear = float(_G.get("place_clear_dist", 0.08))

    def R(wp, h, **kw):
        c, f = _place_reward(fn, V, params, layers, wp, h, **kw)
        return c + f, c, f

    band = PLACE_LOWER_BANDS[0] - PLACE_LOWER_BANDS[1]
    rows, ok_lower, prev, prev_h = {}, True, None, None
    for h in PLACE_LOWER_BANDS:
        r, c, f = R(gs, h)
        row = {"r": round(r, 3), "candidate": round(c, 3), "frozen": round(f, 3)}
        if prev is not None:
            need = _margin_bar(r, prev) * (prev_h - h) / band
            row.update(gain_vs_higher=round(r - prev, 3), need=round(need, 3))
            ok_lower &= (r - prev) > need
        rows[f"held_{h:.2f}m"] = row
        prev, prev_h = r, h
    r_rest, c_rest, f_rest = R(gs, PLACE_REST_H, on_goal=1.0)
    need = _margin_bar(r_rest, prev)
    rows["held_on_table"] = {"r": round(r_rest, 3), "candidate": round(c_rest, 3), "frozen": round(f_rest, 3),
                             "gain_vs_higher": round(r_rest - prev, 3), "need": round(need, 3)}
    ok_lower &= (r_rest - prev) > need
    gates = [("place_lower", ok_lower, {"goal_stance_by_height": rows, "n_frozen_layers": len(layers)})]

    span = abs(R(gs, PLACE_LOWER_BANDS[-1])[0] - R(gs, PLACE_ARRIVE_H)[0])
    away, ok_away = {}, True
    for wp in (CARRY_ROUTE[0], CARRY_ROUTE[3]):
        hi = R(wp, CARRY_HEIGHT)[0]
        lo = R(wp, 0.03)[0]
        tol = max(0.01, 0.1 * span)
        ok_away &= (lo - hi) <= tol
        away[wp[0]] = {"r_held_0.08m": round(hi, 3), "r_held_0.03m": round(lo, 3),
                       "lower_minus_hold": round(lo - hi, 3), "tol": round(tol, 3)}
    gates.append(("place_lower_needs_goal", ok_away, away))

    r_open = R(gs, PLACE_REST_H, held=False, cd=PLACE_OPEN_DIST, on_goal=1.0)[0]
    r_clear, c_clear, f_clear = R(gs, PLACE_REST_H, held=False, cd=PLACE_CLEAR_DIST, on_goal=1.0, placed=1.0)
    gain = r_clear - r_rest
    rel_ok = gain > _margin_bar(r_clear, r_rest) and (r_open - r_rest) > -0.25 * max(gain, 0.0)
    gates.append(("place_release", rel_ok, {
        "r_held_on_table": round(r_rest, 3), "r_open_at_bottle": round(r_open, 3),
        "r_placed_clear": round(r_clear, 3), "placed_minus_held": round(gain, 3),
        "open_minus_held": round(r_open - r_rest, 3), "need": round(_margin_bar(r_clear, r_rest), 3),
        "candidate_placed": round(c_clear, 3), "frozen_placed": round(f_clear, 3),
        "frozen_held_on_table": round(f_rest, 3)}))

    g = CARRY_GAMMA
    seq = []
    for k in range(PLACE_LOWER_STEPS):
        h = PLACE_ARRIVE_H - (PLACE_ARRIVE_H - PLACE_REST_H) * (k + 1) / PLACE_LOWER_STEPS
        seq.append(R(gs, h, on_goal=float(h < tol_z))[0])
    seq += [r_open] * PLACE_OPEN_STEPS
    for k in range(PLACE_RETREAT_STEPS):
        cd = PLACE_OPEN_DIST + (PLACE_CLEAR_DIST - PLACE_OPEN_DIST) * (k + 1) / PLACE_RETREAT_STEPS
        seq.append(R(gs, PLACE_REST_H, held=False, cd=cd, on_goal=1.0, placed=float(cd > clear))[0])
    seq += [r_clear] * (PLACE_HORIZON - len(seq))
    ret_place = sum(g ** k * v for k, v in enumerate(seq))
    r_up = R(gs, PLACE_ARRIVE_H)[0]
    ret_up = sum(g ** k for k in range(PLACE_HORIZON)) * r_up
    ret_hover = sum(g ** k * v for k, v in enumerate(seq[:PLACE_LOWER_STEPS]))
    ret_hover += sum(g ** k for k in range(PLACE_LOWER_STEPS, PLACE_HORIZON)) * r_rest
    need = max(PLACE_WORTH_FRAC * max(abs(ret_up), abs(ret_hover)), _margin_bar(ret_place, ret_up, ret_hover))
    gates.append(("place_worth", (ret_place - ret_up) > need and (ret_place - ret_hover) > need, {
        "return_place": round(ret_place, 1), "return_hold_up": round(ret_up, 1),
        "return_hold_on_table": round(ret_hover, 1), "need": round(need, 1),
        "place_steps": PLACE_LOWER_STEPS + PLACE_OPEN_STEPS + PLACE_RETREAT_STEPS,
        "horizon": PLACE_HORIZON, "r_held_at_arrival": round(r_up, 3)}))
    gates.extend(_place_action_gates(R, gs, tol_z))
    return gates


def run_engagement_gates(code, stage, entry, validation_module, params=None):
    """Gate set for engagement-type stages (grasp-like).

    grasp_rate follows the plan's entry. If the hand is still outside the jaws,
    closing at that far distance must not be enough: the reward has to pay for
    a loaded jaw at the cube and for moving the open hand in. If a previous
    stage already left the hand on the cube, the close-versus-open check stays
    and the loaded jaw still has to beat an empty close. Other engagement
    metrics (diag_frac_gripper_closed) keep the original pair of gates.
    """
    V = validation_module
    try:
        fn = V._load_reward_fn(code)
    except Exception as e:
        return [("load", False, {"error": str(e)[:150]})]
    metric = ((stage.get("advance_condition") or {}).get("metric"))
    cd = float(entry.get(_G["contact_var"], float(_G["contact_dist"])))
    if metric == "grasp_rate" and jaw_gates_enabled() and _hand_outside_jaw(entry):
        gates = _grasp_hold_gates(fn, entry, V, params, include_approach=True)
        r_rest = _reward_at(fn, V, entry, params, cd, False, 0.0)
        gates.append(("zero_floor", r_rest < ZERO_FLOOR_MAX,
                      {"r_trivial": round(r_rest, 3)}))
        return gates
    def r(engaged):
        st, clv = V._mock_state(base_obj_dis=entry.get("base_obj_dis", float(_G["base_entry_dist"])),
                                curr_dist=cd,
                                curr_height=entry.get("curr_height", 0.0),
                                gripper_closing=engaged, params=params)
        return V._total_reward(fn, st, clv)
    r_on, r_off = r(True), r(False)
    out = [("engagement_gradient", (r_on - r_off) > _margin_bar(r_on, r_off),
            {"r_engaged": round(r_on, 3), "r_disengaged": round(r_off, 3),
             "margin": round(r_on - r_off, 3)})]
    if metric == "grasp_rate" and jaw_gates_enabled():
        out.extend(_grasp_hold_gates(fn, entry, V, params, include_approach=False))
    out.append(("zero_floor", r_off < ZERO_FLOOR_MAX,
                {"r_trivial": round(r_off, 3)}))
    return out


def run_posture_gates(code, cfg, validation_module, params=None):
    """Posture gates (manifest posture_gate). A stage that declares posture variables must pay for
    the measured squat once arrived (hand distance held fixed, so hand-distance-only rewards fail),
    and must not pay for it while still walking in.,: 3 of 4 reach rewards
    had no squat term and 1 only penalized early squats; pelvis returned to 0.74 in every candidate."""
    V = validation_module
    try:
        fn = V._load_reward_fn(code)
    except Exception as e:
        return [("load", False, {"error": str(e)[:150]})]
    def r(base, hand, pelvis, cmd, act=None):
        st, clv = V._mock_state(base_obj_dis=base, curr_dist=hand, pelvis_z=pelvis,
                                cmd_height=cmd, squat_action=act, params=params)
        return V._total_reward(fn, st, clv)
    nb, fb = float(cfg["near_base_dist"]), float(cfg["far_base_dist"])
    hn, hf = float(cfg["near_hand_dist"]), float(cfg["far_hand_dist"])
    sp, sc = float(cfg["stand_pelvis"]), float(cfg["stand_command"])
    qp, qc = float(cfg["squat_pelvis"]), float(cfg["squat_command"])
    r_sn, r_qn = r(nb, hn, sp, sc), r(nb, hn, qp, qc)
    r_sf, r_qf = r(fb, hf, sp, sc), r(fb, hf, qp, qc)
    gain, early = r_qn - r_sn, r_qf - r_sf
    return [("posture_gradient", gain > _margin_bar(r_qn, r_sn),
             {"r_stand_at_table": round(r_sn, 3), "r_squat_at_table": round(r_qn, 3), "gain": round(gain, 3)}),
            ("posture_not_early", early <= max(1e-3, 0.05 * abs(r_sf)),
             {"r_stand_far": round(r_sf, 3), "r_squat_far": round(r_qf, 3), "diff": round(early, 3)}),
            *_posture_action(r, cfg, nb, fb, hn, hf, sp, sc)]


def _posture_action(r, cfg, nb, fb, hn, hf, sp, sc):
    """ Squat-ACTION checks: the pelvis moves only height_rate per step
    so height-only rewards give no signal when a squat starts; at the table policies kept the squat
    action pinned above +1 (pushing down 1-10% of the time). Pushing down must pay at the table,
    standing, and must not pay while walking in."""
    a = float(cfg.get("squat_action", -1.0))
    hold_n, push_n = r(nb, hn, sp, sc, 0.0), r(nb, hn, sp, sc, a)
    hold_f, push_f = r(fb, hf, sp, sc, 0.0), r(fb, hf, sp, sc, a)
    return [("posture_action", (push_n - hold_n) > _margin_bar(push_n, hold_n),
             {"r_hold_at_table": round(hold_n, 3), "r_push_down_at_table": round(push_n, 3), "gain": round(push_n - hold_n, 3)}),
            ("posture_action_not_early", (push_f - hold_f) <= max(1e-3, 0.05 * abs(hold_f)),
             {"r_hold_far": round(hold_f, 3), "r_push_down_far": round(push_f, 3), "diff": round(push_f - hold_f, 3)})]


def run_generic_gates(code, stage, initial_values, validation_module, params=None,
                      plan=None, stage_idx=None):
    """Run the four template gates. Returns list of (gate_name, ok, info).
    validation_module: eureka_extensions.validation (reuses _load_reward_fn,
    _mock_state, _total_reward -- single source of mock-state truth)."""
    V = validation_module
    out = []
    if plan is not None and stage_idx is not None:
        initial_values = derive_entry_state(stage_idx, plan, initial_values)
    cond_metric = ((stage.get("advance_condition") or {}).get("metric"))
    if cond_metric in ENGAGEMENT_METRICS:
        return run_engagement_gates(code, stage, initial_values, V, params=params)
    gp = derive_gate_params(stage, initial_values)
    if gp is None:
        return [("gate_params", False,
                 {"error": "condition metric has no state mapping or initial unmeasured"})]
    state_var, initial, success = gp
    try:
        fn = V._load_reward_fn(code)
    except Exception as e:
        return [("load", False, {"error": str(e)[:150]})]

    _entry_engaged = bool(initial_values.get("_engaged", False))
    def r(fraction, engaged=None):
        if engaged is None:
            engaged = True  # progress states assume the skill is being attempted
        st, clv = _state_at(fraction, state_var, initial, success,
                            V._mock_state, params, engaged)
        return V._total_reward(fn, st, clv)

    # Probe at 5% of the initial->success span: the policy lives in the first
    # few percent of progress, and a shallow dead zone (a 0.025 offset
    # against a 0.35 span is 7%) slips under a 10% probe.
    r0 = r(0.0); r5 = r(0.05); r100 = r(1.0)
    grad = r5 - r0
    # bar normalizes by SPAN CHANGE, not entry magnitude. The old
    # _margin_bar(r0, r5) made margin/|r| a weight-invariant constant for
    # linear negative-baseline rewards (-w*d from entry 2.0: ratio 3.1% < 5%
    # at ANY w), so the gate rejected the correct shape it had just taught --
    # 90 minutes of doomed retries. A perfectly linear reward delivers exactly
    # 5% of span change at the 5% probe; require a quarter of that.
    span_change = abs(r100 - r0)
    # Cap at 0.1 absolute: a margin above 0.1/step is real signal regardless of
    # how large the success-state jackpot is (fixture resp3: healthy 0.347 slope,
    # span 36.9 from discrete lift bonuses -- uncapped span bar punished the
    # candidate for paying success generously). Below the cap, span-relative
    # governs so small-scale linear rewards still pass.
    grad_bar = max(0.01, min(0.0125 * span_change, 0.1))
    out.append(("progress_gradient", grad > grad_bar,
                {"r_initial": round(r0, 3), "r_5pct": round(r5, 3),
                 "margin": round(grad, 3), "state_var": state_var}))
    out.append(("success_signal", (r100 - r0) > _margin_bar(r100, r0),
                {"r_success": round(r100, 3), "margin": round(r100 - r0, 3)}))
    r_idle = r(0.0, engaged=False)
    out.append(("zero_floor", r_idle < ZERO_FLOOR_MAX,
                {"r_trivial": round(r_idle, 3)}))
    climb = sum(r(0.01 * t) for t in range(1, 11))
    # ratchet penalties on banked maxima
    # (-w * (highest_object - curr_height)) are invisible to static mocks where
    # banked == current; the cheapest policy under them is to never raise the
    # bank at all -- attempt-punishment in reward-shaped form. Recovery steps
    # now carry the slipped state: progress var back at entry, banked var at
    # the climb peak, so the exposure is priced into the attempt return.
    def r_slipped():
        import torch as _t
        st, clv = _state_at(0.0, state_var, initial, success,
                            V._mock_state, params, True)
        for bank, src in BANKED.items():
            if isinstance(st, dict) and bank in st and state_var == src:
                peak = initial + (success - initial) * 0.10
                st[bank] = _t.full_like(st[bank], float(peak))
        return V._total_reward(fn, st, clv)
    attempt = climb + 6.0 * r_slipped()
    hold = 16.0 * r(0.0)
    out.append(("attempt_vs_hold", attempt > hold,
                {"attempt_return": round(attempt, 3), "hold_return": round(hold, 3),
                 "slip_priced": True}))
    # Grasp folded into this stage (lift, with no earlier grasp_rate). The reach-in
    # check is added only when the hand is still outside the jaws at entry.
    if stage_owns_grasp(stage, plan, stage_idx) and cond_metric != "grasp_rate":
        out.extend(_grasp_hold_gates(fn, initial_values, V, params,
                                    include_approach=_hand_outside_jaw(initial_values)))
    if _lift_gates_apply(stage, plan, stage_idx):
        out.extend(_lift_gates(fn, V, initial_values, params, stage_idx))
    if _carry_gates_apply(stage) and _G.get("auto_carry"):
        out.extend(_assisted_carry_gates(fn, V, initial_values, success, params, stage_idx))
    elif _carry_gates_apply(stage):
        out.extend(_carry_gates(fn, V, initial_values, success, params, stage_idx))
    if _place_gates_apply(stage):
        out.extend(_place_gates(fn, V, params, stage_idx))
    _sg = (_EMB.raw.get("scaffold_stop_gate") or {})
    if _sg and cond_metric == _sg.get("metric"):
        from eureka_extensions.approach_stop import evaluate_scaffold_stop
        _ok_s, _info_s = evaluate_scaffold_stop(fn, V._mock_state, V._total_reward, _sg, params)
        out.append(("scaffold_stop", _ok_s, _info_s))
    _af = (_EMB.raw.get("approach_facing_gate") or {})
    if _af and cond_metric == _af.get("metric"):
        from eureka_extensions.approach_stop import evaluate_approach_facing
        _ok_f, _info_f = evaluate_approach_facing(fn, V._mock_state, V._total_reward, _af, params)
        out.append(("approach_facing", _ok_f, _info_f))
    return out
