"""Demonstration frames, and mid-training weight refinement.

prepare_iter0_video_frames extracts frames from the human demonstration,
uploads them, and returns URLs for the model.

chain_with_refinement trains for a block of steps, captures rollout frames,
asks the model to retune this stage's weights, and resumes. It pauses
num_refine times, including once before training and not after the last block.
"""

import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from typing import List, Optional

# populated by eureka.py from the assembler's per-stage refine_guidance
STAGE_REFINE_GUIDANCE = {}

logger = logging.getLogger(__name__)

# Repo root: this file lives at <REPO_ROOT>/eureka_extensions/micro_iter.py
EUREKA_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Final stage only. Non-final stages stop at the budget, or earlier once
# their advance condition has held for at least a quarter of that budget.
MAX_FINAL_STAGE_EXTENSIONS = 2


def stage_training_chunks(total_timesteps, num_refine=None, sub_iter_steps=None):
    """Split one stage budget into the blocks between retunes.

    There are ``num_refine`` pauses: one before the first block and one
    between blocks, and none after the last block. That is ``num_refine``
    blocks covering the budget. An interval that multiplies to the budget is
    kept; otherwise the budget is split as evenly as that count allows.
    """
    total = int(total_timesteps)
    if total <= 0:
        return []
    pauses = int(num_refine) if num_refine else 0
    step = int(sub_iter_steps) if sub_iter_steps else 0
    if pauses > 1:
        if step > 0 and step * pauses == total:
            return [step] * pauses
        base = total // pauses
        if base <= 0:
            return [total]
        lengths = [base] * pauses
        lengths[-1] += total - base * pauses
        return lengths
    if step <= 0 or step >= total:
        return [total]
    n_full = total // step
    remainder = total - n_full * step
    lengths = [step] * n_full
    if remainder > 0:
        lengths[-1] += remainder
    return lengths


def prepare_iter0_video_frames(video_path: str, n_frames: int,
                                workspace_dir: str) -> List[str]:
    """Extract N frames from demo video, upload to Replicate, return URLs.

    Called from eureka.py Hook 1 when cfg.vlm.use_video=True at iter 0.
    """
    from llm_call import extract_frames, upload_frames_to_replicate

    frames_dir = os.path.join(workspace_dir, "iter0_frames")
    os.makedirs(frames_dir, exist_ok=True)

    logger.info(f"[micro_iter] extracting {n_frames} frames from {video_path}")
    frame_paths = extract_frames(video_path, frames_dir, n_frames=n_frames)
    if not frame_paths:
        raise RuntimeError(f"extract_frames returned 0 frames for {video_path}")

    logger.info(f"[micro_iter] uploading {len(frame_paths)} frames")
    frame_urls = upload_frames_to_replicate(frame_paths)
    if not frame_urls:
        raise RuntimeError("upload_frames_to_replicate returned 0 URLs")

    logger.info(f"[micro_iter] iter-0 video upload complete: {len(frame_urls)} URLs")
    return frame_urls


def _find_latest_checkpoint(checkpoint_dir):
    """Find the highest-numbered agent_<N>.pt in checkpoint_dir."""
    if not os.path.isdir(checkpoint_dir):
        return None
    pt_files = [f for f in os.listdir(checkpoint_dir)
                if f.endswith(".pt") and not f.startswith("best") and f.startswith("agent_")]
    if not pt_files:
        return None
    latest = sorted(pt_files, key=lambda x: int(x.split("_")[-1].split(".")[0]))[-1]
    return os.path.join(checkpoint_dir, latest)


def _build_sub_iter_cmd(base_cmd, sub_iter_steps, resume_checkpoint):
    """
    Take the base full_cmd list, override --timesteps, set --resume + --checkpoint.
    Returns a new cmd list (does not modify base_cmd in place).
    """
    cmd = list(base_cmd)
    if "--timesteps" in cmd:
        idx = cmd.index("--timesteps")
        cmd[idx + 1] = str(sub_iter_steps)
    if "--resume" not in cmd:
        cmd.append("--resume")
    if "--checkpoint" in cmd:
        idx = cmd.index("--checkpoint")
        cmd[idx + 1] = resume_checkpoint
    else:
        cmd += ["--checkpoint", resume_checkpoint]
    return cmd


def _run_video_subprocess(checkpoint, frames_dir, num_frames, args, env, logger):
    """
    Spawn train_video.py subprocess to capture frames from running policy.
    Returns: list of frame paths, or [] on failure.
    """
    os.makedirs(frames_dir, exist_ok=True)
    video_path = os.path.join(frames_dir, "rollout.mp4")
    video_cmd = [
        sys.executable,
        os.path.join(EUREKA_ROOT_DIR, "task-level", "train_video.py"),
        "--checkpoint", checkpoint,
        "--video_path", video_path,
        "--task", args.task,
        "--rl_device", getattr(args, "rl_device", "cuda:0"),
        "--sim_device", getattr(args, "rl_device", "cuda:0"),
        "--graphics_device_id", str(getattr(args, "graphics_device_id", 0)),
        "--fps", "30",
        "--duration", "5.0",
        "--save_frames_dir", frames_dir,
        "--num_frames", str(num_frames),
    ]
    for flag in ("no_feature", "observe_gait_commands", "small_value_set_zero",
                 "rand_control", "stop_pick", "near_goal_stop", "roboinfo",
                 "mask_arm"):
        if getattr(args, flag, False):
            video_cmd.append(f"--{flag}")
    from eureka_extensions.embodiment import filter_train_flags
    video_cmd = filter_train_flags(video_cmd)
    # train_video.py chdirs into task-level/, and the drawer step imports
    # eureka_extensions. The repo root has to be on this process's path.
    env = dict(env or os.environ)
    prev = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = EUREKA_ROOT_DIR if not prev else EUREKA_ROOT_DIR + os.pathsep + prev

    logger.info(f"[micro_iter] video subprocess (ckpt={os.path.basename(checkpoint)})")
    # 150 policy steps. On a shared GPU this can take several minutes.
    _timeout = int(os.environ.get("H2Q_VIDEO_TIMEOUT") or 600)
    try:
        result = subprocess.run(video_cmd, env=env, capture_output=True, text=True, timeout=_timeout, cwd=EUREKA_ROOT_DIR)
    except subprocess.TimeoutExpired:
        logger.warning(f"[micro_iter] video subprocess timed out ({_timeout}s)")
        return []
    
    if result.returncode != 0:
        logger.warning(
            f"[micro_iter] video subprocess failed (code {result.returncode})\n"
            f"  stdout tail: ...{result.stdout[-300:] if result.stdout else '(empty)'}\n"
            f"  stderr tail: ...{result.stderr[-300:] if result.stderr else '(empty)'}"
        )
        return []
    
    frame_paths = sorted([
        os.path.join(frames_dir, f) for f in os.listdir(frames_dir)
        if f.startswith("frame_") and f.endswith(".jpg")
    ])
    if not frame_paths:
        logger.warning(f"[micro_iter] video subprocess succeeded but no frames in {frames_dir}")
    else:
        logger.info(f"[micro_iter] captured {len(frame_paths)} frames")
    return frame_paths


def _build_refinement_history(history_dir, stage_name, current_schema, max_entries=4):
    """Read recent snapshot JSONs from history_dir, filter to stage_name, build
    a compact one-bullet-per-call summary string for the refinement prompt.

    Each snapshot encodes meta.step, meta.stage, meta.reasoning, and the schema
    written at that step. We compare consecutive snapshots' values per key and
    emit only changed keys with old->new and percent delta.

    Returns "" if no usable history. Caller defaults to a sentinel string.
    """
    if not history_dir or not os.path.isdir(history_dir):
        return ""
    try:
        files = sorted(f for f in os.listdir(history_dir) if f.endswith(".json"))
    except Exception:
        return ""
    entries = []
    for fname in files:
        try:
            with open(os.path.join(history_dir, fname)) as fh:
                payload = json.load(fh)
            meta = payload.get("_meta", {}) or {}
            if meta.get("stage") != stage_name:
                continue
            entries.append((
                int(meta.get("step", 0)),
                meta.get("reasoning", "(no reasoning recorded)"),
                payload.get("schema", {}) or {},
            ))
        except Exception:
            continue
    if not entries:
        return ""
    entries.sort(key=lambda x: x[0])
    entries = entries[-max_entries:]
    lines = []
    prev_values = None
    for step, reasoning, schema in entries:
        values = {k: float(v.get("value", 0.0))
                  for k, v in schema.items() if isinstance(v, dict)}
        if prev_values is None:
            lines.append(f"- step {step}: (initial refinement) Reasoning: {reasoning}")
        else:
            diffs = []
            for k, new_v in values.items():
                old_v = prev_values.get(k, new_v)
                if abs(new_v - old_v) < 1e-9:
                    continue
                pct = ((new_v - old_v) / old_v * 100.0) if old_v != 0 else 0.0
                diffs.append(f"{k} {old_v:.3g}->{new_v:.3g} ({pct:+.0f}%)")
            diff_str = "; ".join(diffs) if diffs else "(no parameter changes)"
            lines.append(f"- step {step}: {diff_str}. Reasoning: {reasoning}")
        prev_values = values
    return "\n".join(lines)


def _parse_behavior_stats(log_path, last_n=5):
    """Extract the last N [behavior] lines from a sub-iter training log and
    format them as an episode_stats string for the refinement prompt.

    Returns a placeholder string if the log is missing or has no [behavior]
    lines (refinement still runs, just without numeric ground truth).
    """
    try:
        with open(log_path, encoding="utf-8", errors="ignore") as f:
            lines = [ln for ln in f if "[behavior]" in ln]
    except Exception:
        return "(no behavior stats available)"
    if not lines:
        return "(no behavior stats available)"
    out = []
    for ln in lines[-last_n:]:
        i = ln.find("[behavior]")
        out.append(ln[i + len("[behavior]"):].strip())
    return "Recent training behavior (most recent last):\n" + "\n".join(out)


def _regate_proposed_params(reward_code, current_schema, new_schema,
                            stage_cfg, workspace_dir, logger):
    """Re-run the generic landscape gates with the PROPOSED weights.

    Gates screen a reward at its written weights. A later retune is rejected
    only when it makes a gate flip from pass to fail. Weight magnitude stays free.

    Returns (ok, detail). Skips (returns ok=True) when context is unavailable:
    a check that cannot run must not block training."""
    try:
        import json as _json
        from omegaconf import OmegaConf as _OC
        from eureka_extensions import validation as _V
        if not (workspace_dir and stage_cfg is not None and reward_code):
            return True, "no context; skipped"
        _plan_p = os.path.join(str(workspace_dir), "stage_plan.json")
        _init_p = os.path.join(str(workspace_dir), "initial_values.json")
        if not (os.path.exists(_plan_p) and os.path.exists(_init_p)):
            return True, "no plan/initial_values; skipped"
        plan = _json.load(open(_plan_p))
        initials = _json.load(open(_init_p))
        sc = stage_cfg if isinstance(stage_cfg, dict) else _OC.to_container(stage_cfg, resolve=True)
        idx = next((i for i, st in enumerate(plan)
                    if st.get("name") == sc.get("name")), None)
        if idx is None:
            return True, "stage not found in plan; skipped"

        def _params(schema):
            out = {}
            for k, v in (schema or {}).items():
                try:
                    out[k] = float(v["value"])
                except (KeyError, ValueError, TypeError):
                    pass
            return out

        def _verdicts(params):
            return {g: ok for g, ok, _ in _V.run_generic_gates(
                reward_code, plan[idx], initials, _V, params=params,
                plan=plan, stage_idx=idx)}

        before = _verdicts(_params(current_schema))
        after = _verdicts(_params(new_schema))
        broke = [g for g in before if before.get(g) and not after.get(g, True)]
        # zero_floor stays advisory: blocking it killed a lift stage that was
        # correctly raising w_lift. The other flips are the grasp
        # shape. applied five of them, close_worth first, and the
        # hand never moved off its 6 cm plateau.
        fatal = [g for g in broke if g != "zero_floor"]
        if fatal:
            return False, f"would break {fatal}"
        if broke:
            return True, f"advisory only: {broke}"
        return True, "gates hold"
    except Exception as e:
        return True, f"re-gate error ({type(e).__name__}: {e}); skipped"


def _maybe_refine_params(
    frame_paths, params_path, reward_code, stage_name, iteration,
    training_step, steps_remaining, episode_stats, history_dir, logger,
    stage_cfg=None, workspace_dir=None
):
    """
    Call Gemini refine_params and update params JSON.
    Returns: True if params were updated, False on failure.

    Fix 4: builds a refinement_history string from prior snapshot files in
    history_dir (filtered to current stage_name) so Gemini can see its recent
    moves and avoid oscillating across calls. Captured reasoning is written
    into snapshot meta so the next call can read it back.
    """
    if not frame_paths:
        return False
    
    # refine_params defined at module level in this file; _save_params_to_file below
    
    try:
        with open(params_path, encoding="utf-8") as f:
            payload = json.load(f)
        current_schema = payload.get("schema", {})
    except Exception as e:
        logger.warning(f"[micro_iter] could not read params JSON: {e}")
        return False
    
    if not current_schema:
        logger.warning(f"[micro_iter] params JSON has empty schema")
        return False
    
    refinement_history = _build_refinement_history(
        history_dir, stage_name, current_schema
    )
    try:
        new_schema, reasoning = refine_params(
            stage_name=stage_name,
            iteration=iteration,
            training_step=training_step,
            steps_remaining=steps_remaining,
            reward_code=reward_code,
            current_schema=current_schema,
            episode_stats=episode_stats or "(no stats yet)",
            frame_paths=frame_paths,
            refinement_history=refinement_history,
        )
    except Exception as e:
        logger.warning(f"[micro_iter] refine_params failed: {type(e).__name__}: {e}")
        return False
    
    _ok, _detail = _regate_proposed_params(
        reward_code, current_schema, new_schema, stage_cfg, workspace_dir, logger)
    # zero_floor is advisory (see _regate_proposed_params). A grasp-shape gate
    # that flips pass -> fail is rejected and the current weights stay.
    if not _ok:
        logger.warning(f"[refine_params] re-gate rejected: {_detail}")
        return False
    logger.info(f"[refine_params] re-gate: {_detail}")
    snapshot_meta = {
        "step": training_step,
        "stage": stage_name,
        "iteration": iteration,
        "reasoning": reasoning,
    }
    try:
        _save_params_to_file(new_schema, params_path, meta=snapshot_meta)
    except Exception as e:
        logger.warning(f"[micro_iter] save_params_to_file failed: {e}")
        return False
    if history_dir:
        try:
            os.makedirs(history_dir, exist_ok=True)
            snapshot_path = os.path.join(
                history_dir, f"iter{iteration:02d}_step{training_step:06d}.json"
            )
            _save_params_to_file(new_schema, snapshot_path, meta=snapshot_meta)
        except Exception as e:
            logger.warning(f"[micro_iter] snapshot failed: {e}")
    return True


# ---------------------------------------------------------------------------
# Condition-driven stage length. Stages trained a fixed budget
# regardless of their own advance_condition: approach met its criterion almost
# immediately and burned ~20k steps; reach never met its criterion and got the
# same allotment. The condition is the VLM's own declaration, so meeting it is
# a principled stop.
#
# Patterns verified against real [behavior] output. base_obj_dis is NOT emitted
# in behavior lines, so approach-style stages cannot be checked mid-train and
# fall through to the full budget.
# ---------------------------------------------------------------------------
from eureka_extensions.embodiment import load as _load_embodiment
_EMB = _load_embodiment()
_BEHAVIOR_METRIC_RE = _EMB.behavior_metric_regex  # embodiments/<name>/manifest.yaml


def _metric_history_from_log(log_path, metric):
    """Parse a sub-iter log's [behavior] lines into a value list for `metric`.
    Percent metrics convert to fractions to match epoch_history scale.
    Returns [] for metrics the behavior line does not emit."""
    import re as _re
    entry = _BEHAVIOR_METRIC_RE.get(metric)
    if not entry or not os.path.exists(log_path):
        return []
    pat, is_pct = entry
    out = []
    try:
        with open(log_path, errors="ignore") as f:
            for line in f:
                if "[behavior]" not in line:
                    continue
                m = _re.search(pat, line)
                if m:
                    v = float(m.group(1))
                    out.append(v / 100.0 if is_pct else v)
    except Exception:
        return []
    return out


def _stage_condition_met(stage_cfg, log_path):
    """(met, detail) for the stage's advance_condition over this sub-iter's log."""
    try:
        from omegaconf import OmegaConf as _OC
        from eureka_extensions.auto_stages import compile_condition
        if stage_cfg is None:
            sc = {}
        elif isinstance(stage_cfg, dict):
            sc = stage_cfg
        else:
            sc = _OC.to_container(stage_cfg, resolve=True)
        cond = (sc or {}).get("advance_condition")
        if not cond:
            return False, "no advance_condition"
        hist = _metric_history_from_log(log_path, cond["metric"])
        if not hist:
            return False, f"{cond['metric']} not available in behavior lines"
        met = compile_condition(cond)({cond["metric"]: hist})
        return bool(met), (f"{cond['metric']} last={hist[-1]:.4f} vs "
                           f"{cond['op']} {cond['threshold']} x{cond['sustain_readings']}")
    except Exception as e:
        return False, f"check failed: {type(e).__name__}: {e}"


def _metric_improving(stage_cfg, log_path, window=3, rel_gain=0.05,
                      abs_floor_frac=0.02):
    """(improving, detail): is the stage's criterion metric still moving toward
    its target? Compares the mean of the last `window` readings against the
    `window` before them, direction-aware from the condition's operator.

    stages ran a fixed budget and advanced even while still
    climbing -- 's lift stages ended at 44.8% and 53.8% mid-ascent.
    Extension keeps training while progress continues."""
    try:
        from omegaconf import OmegaConf as _OC
        if stage_cfg is None:
            sc = {}
        elif isinstance(stage_cfg, dict):
            sc = stage_cfg
        else:
            sc = _OC.to_container(stage_cfg, resolve=True)
        cond = (sc or {}).get("advance_condition")
        if not cond:
            return False, "no advance_condition"
        hist = _metric_history_from_log(log_path, cond["metric"])
        if len(hist) < 2 * window:
            return False, f"insufficient history ({len(hist)} readings)"
        prev = sum(hist[-2 * window:-window]) / float(window)
        curr = sum(hist[-window:]) / float(window)
        wants_increase = cond["op"] in (">", ">=")
        delta = (curr - prev) if wants_increase else (prev - curr)
        base = max(abs(prev), 1e-6)
        # relative gain alone extended on numerical dust
        # . Require the
        # movement to also be a meaningful fraction of the stage's own target.
        _target = abs(float(cond["threshold"])) or 1.0
        _abs_ok = delta > (abs_floor_frac * _target)
        improving = ((delta / base) > rel_gain) and _abs_ok
        return improving, (f"{cond['metric']} {prev:.4f} -> {curr:.4f} "
                           f"({100.0 * delta / base:+.1f}% rel, "
                           f"{delta:+.4f} abs vs floor "
                           f"{abs_floor_frac * _target:.4f})")
    except Exception as e:
        return False, f"improvement check failed: {type(e).__name__}: {e}"


def chain_with_refinement(
    cfg=None,
    iter_idx=None,
    stage_cfg=None,
    workspace_dir=None,
    reward_filepath=None,
    prev_ckpt=None,
    eureka_root=None,
    substeps=None,
    num_refine=None,
    # Old-style positional args (kept for backward compat; if used, takes precedence)
    base_full_cmd=None,
    env=None,
    total_timesteps=None,
    sub_iter_steps=None,
    initial_checkpoint=None,
    checkpoint_dir=None,
    params_path=None,
    reward_code=None,
    stage_name=None,
    iteration=None,
    run_dir=None,
    args=None,
    logger=None,
    num_frames=5,
    history_dir=None,
    best_sample_idx=None,
):
    """New-style API: pass cfg + workspace_dir + iter_idx + stage_cfg + reward_filepath
    + prev_ckpt + eureka_root + substeps + num_refine. The function derives all
    old-style params (base_full_cmd etc.) from cfg.

    Old-style API still supported via positional args (legacy callers).
    """
    # === New-style API: derive old-style params from cfg ===
    if cfg is not None:
        # Build the base full-training command, mirroring run_full_training_for_winner
        full_exp = os.path.join(workspace_dir, f"winner_iter{iter_idx:02d}")
        os.makedirs(full_exp, exist_ok=True)
        from stage_curriculum import winner_train_device
        _dev, _gid = winner_train_device(cfg)
        base_full_cmd = [
            sys.executable, "-u"] + ([os.path.join(eureka_root, "train_sample_resilient.py"), "train_full.py"]
                if os.environ.get("H2Q_RESILIENT") == "1" else [os.path.join(eureka_root, "train_full.py")]) + [
            "--task",           cfg.env.task,
            "--timesteps",      str(cfg.full_max_iterations),
            "--reward_path",    reward_filepath,
            "--experiment_dir", full_exp,
            "--rl_device",      _dev,
            "--sim_device",     _dev,
            "--graphics_device_id", _gid,
            "--headless", "--no_feature",
            "--observe_gait_commands", "--small_value_set_zero",
            "--rand_control", "--stop_pick", "--near_goal_stop", "--roboinfo",
            "--stage_name", stage_cfg.name if stage_cfg else "default",
        ]
        from eureka_extensions.embodiment import filter_train_flags
        base_full_cmd = filter_train_flags(base_full_cmd)
        # entropy_loss_scale on the lift stage so a converged grasp policy keeps exploring.
        _entropy = float(getattr(cfg.vlm, "entropy_loss_scale", 0.0))
        _stage_name_chk = stage_cfg.name if stage_cfg else "default"
        if _entropy > 0 and _stage_name_chk == "lift":
            base_full_cmd += ["--entropy_loss_scale", str(_entropy)]
        if stage_cfg and stage_cfg.mask_arm:
            base_full_cmd.append("--mask_arm")
        if prev_ckpt:
            base_full_cmd += ["--resume", "--checkpoint", prev_ckpt]

        env = os.environ.copy()
        env["EUREKA_REWARD_PATH"] = reward_filepath  # legacy
        env["EUREKA_WORKSPACE_DIR"] = str(workspace_dir)
        # Step 3: build cumulative chain for additive composition.
        # Use this candidate's params file, so refinement tunes only the weights
        # in the winner, not the union of every candidate's schema.
        _per_cand_params = None
        if best_sample_idx is not None:
            _per_cand_params = os.path.join(str(workspace_dir),
                                            f"eureka_params_resp{best_sample_idx}.json")
        _shared_params = os.path.join(str(workspace_dir), "eureka_params.json")
        if _per_cand_params and os.path.exists(_per_cand_params):
            # Seed the shared params file with this candidate's initial values,
            # then point the env at the SHARED path so Hook 5's mtime-reload
            # picks up refinement writes (which target the shared path).
            # Previously _curr_params = _per_cand_params, but the env never saw
            # refinement updates because refinement writes _shared_params.
            try:
                import shutil as _sh
                _sh.copy(_per_cand_params, _shared_params)
            except Exception:
                pass
            _curr_params = _shared_params
        elif os.path.exists(_shared_params):
            _curr_params = _shared_params
        else:
            _curr_params = None
        if _curr_params:
            env["EUREKA_PARAMS_PATH"] = _curr_params  # legacy
        _rew_chain_parts = []
        _par_chain_parts = []
        for _k in range(iter_idx):
            _prev_r = os.path.join(str(workspace_dir), f"winner_iter{_k:02d}", "eureka_reward.py")
            _prev_p = os.path.join(str(workspace_dir), f"winner_iter{_k:02d}", "eureka_params.json")
            if os.path.exists(_prev_r):
                _rew_chain_parts.append(_prev_r)
                _par_chain_parts.append(_prev_p if os.path.exists(_prev_p) else "")
        _rew_chain_parts.append(reward_filepath)
        _par_chain_parts.append(_curr_params or "")
        env["EUREKA_REWARD_PATHS"] = ",".join(_rew_chain_parts)
        env["EUREKA_PARAMS_PATHS"] = ",".join(_par_chain_parts)

        # Other old-style params
        total_timesteps = int(cfg.full_max_iterations)
        sub_iter_steps = int(substeps) if substeps else int(cfg.vlm.micro_iter_substeps)
        # num_refine isn't directly used inside; chunking is total // sub_iter
        initial_checkpoint = prev_ckpt
        # train_full.py wraps experiment in winner_<stage_name>/ subdir, then saves
        # checkpoints inside it. So checkpoint_dir nests one level deeper.
        checkpoint_dir = os.path.join(full_exp, f"winner_{stage_cfg.name if stage_cfg else 'default'}", "checkpoints")
        params_path = os.path.join(workspace_dir, "eureka_params.json")
        reward_code = open(reward_filepath).read() if os.path.exists(reward_filepath) else ""
        stage_name = stage_cfg.name if stage_cfg else "default"
        iteration = iter_idx
        run_dir = workspace_dir

        # args needed only for args.task — wrap in a simple namespace
        from types import SimpleNamespace
        args = SimpleNamespace(task=cfg.env.task)
        for flag in ("no_feature", "observe_gait_commands", "small_value_set_zero",
                     "rand_control", "stop_pick", "near_goal_stop", "roboinfo"):
            setattr(args, flag, True)
        # Fix 1C: propagate stage_cfg.mask_arm to args so the video subprocess
        # (Fix 1B) can pass --mask_arm to train_video.py. Without this the
        # rollout video shown to Hook 5 has an unfrozen arm even during nav,
        # making it look like the arm is failing when training was actually
        # correctly frozen by Fix 1.
        setattr(args, "mask_arm", bool(stage_cfg and stage_cfg.mask_arm))
        setattr(args, "rl_device", _dev)
        setattr(args, "graphics_device_id", _gid)

        if logger is None:
            logger = logging.getLogger(__name__)

        # Fix 4: default history_dir to a per-workspace subdir so refinement
        # snapshots actually get written and Hook 5 can read them back across
        # calls. Without this, history_dir defaults to None and oscillation
        # detection has no input.
        if history_dir is None and workspace_dir is not None:
            history_dir = os.path.join(str(workspace_dir), "refinement_history")

    # ============================================================
    # Old-style logic continues below (unchanged)
    # ============================================================
    """
    Phase 2.5 Path B chaining.
    
    Runs training in chunks of sub_iter_steps. Between chunks: video + Gemini refine.
    Skips refine on the last chunk (no point updating params at end).
    
    Returns: (success: bool, last_checkpoint: str or None)
    """
    if sub_iter_steps <= 0 and not num_refine:
        raise ValueError("sub_iter_steps must be positive")
    sub_iter_lengths = stage_training_chunks(
        total_timesteps, num_refine=num_refine, sub_iter_steps=sub_iter_steps)
    if not sub_iter_lengths:
        raise ValueError("total_timesteps must be positive")
    # Extensions add one more block of this length, and only on the final stage.
    sub_iter_steps = sub_iter_lengths[0]
    if len(sub_iter_lengths) == 1:
        # One chunk, no refine. Still save stdout: the stage gate reads
        # full_train_iterNN.log, and a missing file is "0 readings".
        _log_dir = workspace_dir or run_dir
        _iter_n = 0 if iteration is None else int(iteration)
        _full_log = (os.path.join(str(_log_dir), f"full_train_iter{_iter_n:02d}.log")
                     if _log_dir else None)
        logger.info(
            f"[Path B] one block of {total_timesteps} steps; "
            f"no mid-training retune"
            + (f"; log {_full_log}" if _full_log else "")
        )
        try:
            if _full_log:
                with open(_full_log, "w") as _lf:
                    proc = subprocess.Popen(
                        base_full_cmd, env=env, stdout=_lf, stderr=_lf, cwd=EUREKA_ROOT_DIR)
                    proc.wait()
            else:
                proc = subprocess.Popen(
                    base_full_cmd, env=env, stdout=None, stderr=None, cwd=EUREKA_ROOT_DIR)
                proc.wait()
        except Exception as e:
            logger.error(f"[Path B] subprocess failed: {e}")
            return False, None
        if proc.returncode != 0:
            return False, None
        return True, _find_latest_checkpoint(checkpoint_dir)

    logger.info(
        f"[Path B] chaining {len(sub_iter_lengths)} sub-iters "
        f"(lengths={sub_iter_lengths}, total={sum(sub_iter_lengths)})"
    )
    
    current_checkpoint = initial_checkpoint
    if initial_checkpoint:
        try:
            cumulative_steps = int(
                os.path.basename(initial_checkpoint).split("_")[-1].split(".")[0]
            )
        except (ValueError, IndexError):
            cumulative_steps = 0
    else:
        cumulative_steps = 0
    
    # === Step-0 video capture (before any new training) ===
    # Capture the winner's behavior immediately after ranking, send to
    # Gemini for first refinement, so training begins with already-refined
    # params instead of a fresh winner reward.
    _no_refine = os.environ.get("H2Q_NO_REFINE") == "1"
    if _no_refine:
        logger.info("[Path B] H2Q_NO_REFINE=1: training at the written params, no VLM retunes")
    elif current_checkpoint and workspace_dir:
        try:
            videos_root_init = os.path.join(workspace_dir, "videos")
            os.makedirs(videos_root_init, exist_ok=True)
            init_frames_dir = os.path.join(videos_root_init,
                f"iter{iteration:02d}_step{cumulative_steps:06d}_initial")
            os.makedirs(init_frames_dir, exist_ok=True)
            logger.info(f"[Path B] step-0 video capture for winner ckpt "
                        f"at step {cumulative_steps}")
            init_frame_paths = _run_video_subprocess(
                checkpoint=current_checkpoint,
                frames_dir=init_frames_dir,
                num_frames=num_frames,
                args=args,
                env=env,
                logger=logger,
            )
            if init_frame_paths:
                steps_remaining = sum(sub_iter_lengths)
                _maybe_refine_params(
                    frame_paths=init_frame_paths,
                    params_path=params_path,
                    reward_code=reward_code,
                    stage_name=stage_name,
                    iteration=iteration,
                    training_step=cumulative_steps,
                    steps_remaining=steps_remaining,
                    episode_stats="(step-0 capture; before any training)",
                    history_dir=history_dir,
                    logger=logger,
                    stage_cfg=stage_cfg,
                    workspace_dir=workspace_dir,
                )
                logger.info(f"[Path B] step-0 refinement complete; starting training")
            else:
                logger.warning("[Path B] step-0 video capture returned no frames; "
                               "skipping initial refinement")
        except Exception as _e:
            logger.warning(f"[Path B] step-0 capture/refine failed: {_e}; "
                           "continuing with non-refined winner")
    else:
        if not current_checkpoint:
            logger.info("[Path B] no initial_checkpoint; skipping step-0 capture")
        elif not workspace_dir:
            logger.info("[Path B] no workspace_dir; skipping step-0 capture")

    _start_steps = cumulative_steps
    _extensions_used = 0
    _MAX_EXTENSIONS = MAX_FINAL_STAGE_EXTENSIONS
    sub_idx = -1
    while True:
        sub_idx += 1
        if sub_idx >= len(sub_iter_lengths):
            break
        this_sub_steps = sub_iter_lengths[sub_idx]
        is_last = (sub_idx == len(sub_iter_lengths) - 1)
        logger.info(
            f"[Path B] sub-iter {sub_idx+1}/{len(sub_iter_lengths)} "
            f"({cumulative_steps} -> {cumulative_steps + this_sub_steps})"
        )
        
        if current_checkpoint:
            cmd = _build_sub_iter_cmd(base_full_cmd, this_sub_steps, current_checkpoint)
        else:
            cmd = list(base_full_cmd)
            if "--timesteps" in cmd:
                idx = cmd.index("--timesteps")
                cmd[idx + 1] = str(this_sub_steps)
        
        # Capture sub-iter training output to a log so episode_stats can be
        # parsed from its [behavior] lines (mirrors stage_curriculum.py pattern).
        _sub_log = os.path.join(
            workspace_dir if workspace_dir else tempfile.gettempdir(),
            f"subiter_iter{iteration:02d}_{sub_idx+1:02d}.log")
        try:
            with open(_sub_log, "w") as _lf:
                proc = subprocess.Popen(cmd, env=env, stdout=_lf, stderr=_lf, cwd=EUREKA_ROOT_DIR)
                proc.wait()
        except Exception as e:
            logger.error(f"[Path B] sub-iter {sub_idx+1} subprocess failed: {e}")
            return False, current_checkpoint
        
        if proc.returncode != 0:
            logger.error(f"[Path B] sub-iter {sub_idx+1} exited code {proc.returncode}")
            return False, current_checkpoint
        
        new_checkpoint = _find_latest_checkpoint(checkpoint_dir)
        if not new_checkpoint:
            logger.error(f"[Path B] no checkpoint in {checkpoint_dir} after sub-iter {sub_idx+1}")
            return False, current_checkpoint
        
        # Don't fail just because checkpoint name didn't advance — could be from cache
        new_step = None
        try:
            new_step = int(os.path.basename(new_checkpoint).split("_")[-1].split(".")[0])
        except (ValueError, IndexError):
            pass
        
        if new_step is not None and new_step <= cumulative_steps and current_checkpoint != new_checkpoint:
            logger.warning(
                f"[Path B] new checkpoint step ({new_step}) <= prev ({cumulative_steps}); "
                f"may indicate training didn't advance. Continuing anyway."
            )
        
        current_checkpoint = new_checkpoint
        if new_step is not None:
            cumulative_steps = new_step
        else:
            cumulative_steps += this_sub_steps
        
        logger.info(f"[Path B] sub-iter {sub_idx+1} done; ckpt={os.path.basename(new_checkpoint)}")

        # Early stop when the stage's own sustained criterion holds. Floor at
        # 25% of budget so a noisy early crossing cannot cut a stage short.
        _met, _detail = _stage_condition_met(stage_cfg, _sub_log)
        _steps_done = float(cumulative_steps) - float(_start_steps)
        logger.info(f"[Path B] advance_condition: {'MET' if _met else 'not met'} ({_detail})")
        # The advance condition is the bar for starting the next stage. The last
        # stage stops on a plateau or at its budget, and keeps going past the
        # budget while its metric is still improving.
        _is_final_stage = False
        try:
            _n_stages = len(cfg.stages) if getattr(cfg, "stages", None) is not None else 0
            _is_final_stage = (_n_stages > 0 and int(iteration) == _n_stages - 1)
        except Exception:
            _is_final_stage = False
        if _met and _is_final_stage:
            logger.info('[Path B] condition met on FINAL stage; continuing to plateau/budget (no next stage to advance to)')
        if _met and not _is_final_stage and _steps_done >= 0.25 * float(total_timesteps):
            logger.info(f"[Path B] stopping stage early at {int(_steps_done)} steps "
                        f"of {int(total_timesteps)} (condition satisfied)")
            break

        # Only the final stage extends, and only while its metric is still
        # moving toward the threshold. Earlier stages end at the budget.
        if is_last and _is_final_stage and _extensions_used < _MAX_EXTENSIONS:
            _improving, _idetail = _metric_improving(stage_cfg, _sub_log)
            if _improving:
                sub_iter_lengths.append(sub_iter_steps)
                _extensions_used += 1
                is_last = False
                logger.info(f"[Path B] extending stage ({_extensions_used}/"
                            f"{_MAX_EXTENSIONS}): {_idetail}")
            else:
                logger.info(f"[Path B] no extension: {_idetail}")

        if is_last:
            logger.info(f"[Path B] last sub-iter; skipping refine")
            continue
        if _no_refine:
            continue
        
        # Capture frames + refine
        # Save videos to workspace if available (persist with run outputs)
        if workspace_dir:
            videos_root = os.path.join(workspace_dir, "videos")
            os.makedirs(videos_root, exist_ok=True)
            frames_dir = os.path.join(videos_root, f"iter{iteration:02d}_step{cumulative_steps:06d}")
            os.makedirs(frames_dir, exist_ok=True)
        else:
            # Fallback to /tmp for legacy callers
            frames_dir = tempfile.mkdtemp(prefix=f"micro_iter_iter{iteration:02d}_step{cumulative_steps:06d}_")
        try:
            frame_paths = _run_video_subprocess(
                checkpoint=new_checkpoint,
                frames_dir=frames_dir,
                num_frames=num_frames,
                args=args,
                env=env,
                logger=logger,
            )
            
            if frame_paths:
                steps_remaining = sum(sub_iter_lengths[sub_idx+1:])
                refined = _maybe_refine_params(
                    frame_paths=frame_paths,
                    params_path=params_path,
                    reward_code=reward_code,
                    stage_name=stage_name,
                    iteration=iteration,
                    training_step=cumulative_steps,
                    steps_remaining=steps_remaining,
                    episode_stats=_parse_behavior_stats(_sub_log),
                    history_dir=history_dir,
                    logger=logger,
                    stage_cfg=stage_cfg,
                    workspace_dir=workspace_dir,
                )
                if refined:
                    logger.info(f"[Path B] params refined; next sub-iter uses new values")
                else:
                    logger.info(f"[Path B] refine skipped/failed; params unchanged")
            else:
                logger.warning(f"[Path B] no frames; skipping refine")
        finally:
            # Pipeline Fix C: preserve frames + video in workspace; only clean tmp.
            # Symmetric with step-0 capture (which already preserves), so paper-time
            # audit has the actual frames the VLM saw + the rendered rollout.mp4.
            if workspace_dir is None:
                try:
                    shutil.rmtree(frames_dir)
                except OSError:
                    pass
            else:
                logger.info(f"[Path B] preserved frames + video at {frames_dir}")
    
    return True, current_checkpoint


def _save_params_to_file(schema, path, meta=None):
    """Write params schema to JSON file (env-readable: schema + flat params dict)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    flat = {k: float(v["value"]) for k, v in schema.items()
            if isinstance(v, dict) and "value" in v}
    payload = {"_meta": meta or {}, "schema": schema, "params": flat}
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def refine_params(
    stage_name: str,
    iteration: int,
    training_step: int,
    steps_remaining: int,
    reward_code: str,
    current_schema: dict,
    episode_stats: str,
    frame_paths: list,
    refinement_history: str = "",
    max_retries: int = 3,
):
    """
    Phase 2.5 micro-iter call: ask Gemini to refine params based on robot frames.

    Args:
        stage_name: "navigation" | "manipulation" | "full_task"
        iteration: outer iteration number
        training_step: current training step (mid-stage)
        steps_remaining: training steps left in this stage
        reward_code: current reward function source (NOT being changed)
        current_schema: current params schema (this is what we tune)
        episode_stats: text summary of recent training stats
        frame_paths: list of local paths to recent rollout frames
        max_retries: retries on transient failures (default 3)

    Returns:
        New params schema. Same keys as current_schema.
        On all-retries-failed: returns current_schema unchanged.

    Raises:
        ValueError: frame_paths empty
    """
    import json as _json

    if not frame_paths:
        raise ValueError("refine_params requires at least one frame path")

    from llm_call import upload_frames_to_replicate
    frame_urls = upload_frames_to_replicate([str(p) for p in frame_paths])
    logger.info(f"[refine_params] uploaded {len(frame_urls)} frames")

    schema_json = _json.dumps(current_schema, indent=2)
    stage_guidance = STAGE_REFINE_GUIDANCE.get(stage_name, "")
    history_text = refinement_history or "(no previous refinements this stage)"
    prompt = MICRO_ITER_REFINEMENT_PROMPT.format(
        stage_name=stage_name,
        stage_guidance=stage_guidance,
        refinement_history=history_text,
        iteration=iteration,
        training_step=training_step,
        steps_remaining=steps_remaining,
        n_frames=len(frame_urls),
        reward_code=reward_code,
        current_schema=schema_json,
        episode_stats=episode_stats or "(no stats available)",
    )

    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            response_text = _call_gemini_for_refinement(prompt, image_urls=frame_urls)
        except Exception as e:
            last_err = f"API call failed: {type(e).__name__}: {e}"
            logger.warning(f"[refine_params] attempt {attempt}/{max_retries}: {last_err}")
            import time as _t
            _t.sleep(2 ** (attempt - 1))
            continue

        try:
            data = _json.loads(response_text.strip())
        except _json.JSONDecodeError:
            import re as _re
            m = _re.search(r"\{[\s\S]*\}", response_text)
            if m:
                try:
                    data = _json.loads(m.group(0))
                except _json.JSONDecodeError:
                    last_err = f"JSON parse failed: {response_text[:200]!r}"
                    logger.warning(f"[refine_params] attempt {attempt}: {last_err}")
                    continue
            else:
                last_err = f"no JSON in response: {response_text[:200]!r}"
                logger.warning(f"[refine_params] attempt {attempt}: {last_err}")
                continue

        new_schema = data.get("params_schema")
        reasoning = data.get("reasoning", "(no reasoning given)")

        if not isinstance(new_schema, dict):
            last_err = f"params_schema missing or not dict"
            logger.warning(f"[refine_params] attempt {attempt}: {last_err}")
            continue

        if set(new_schema.keys()) != set(current_schema.keys()):
            missing = set(current_schema.keys()) - set(new_schema.keys())
            extra = set(new_schema.keys()) - set(current_schema.keys())
            last_err = f"key mismatch (missing={sorted(missing)}, extra={sorted(extra)})"
            logger.warning(f"[refine_params] attempt {attempt}: {last_err}")
            continue

        # Diagnostic: log what the VLM proposed vs current vs final clamped values
        _curr_vals = {}
        for _k, _v in current_schema.items():
            try:
                _curr_vals[_k] = float(_v.get("value", 0.0))
            except (ValueError, TypeError):
                _curr_vals[_k] = 0.0
        _proposed_vals = {}
        for _k, _v in new_schema.items():
            if isinstance(_v, dict) and "value" in _v:
                try:
                    _proposed_vals[_k] = float(_v["value"])
                except (ValueError, TypeError):
                    pass
        _pvc_parts = []
        for _k in _curr_vals:
            _cv = _curr_vals[_k]
            if _k in _proposed_vals:
                _pv_str = "{:.4f}".format(_proposed_vals[_k])
            else:
                _pv_str = "missing"
            _pvc_parts.append("{}: {:.4f}->{}".format(_k, _cv, _pv_str))
        logger.info("[refine_params] proposed_vs_current: " + ", ".join(_pvc_parts))
        clamped = _clamp_schema_changes(new_schema, current_schema)
        _clamped_parts = []
        for _k, _v in clamped.items():
            try:
                _cv = float(_v["value"])
                _clamped_parts.append("{}={:.4f}".format(_k, _cv))
            except (KeyError, ValueError, TypeError):
                _clamped_parts.append("{}=ERR".format(_k))
        logger.info("[refine_params] final_after_clamp: " + ", ".join(_clamped_parts))
        logger.info(f"[refine_params] attempt {attempt} succeeded. Reasoning: {reasoning}")
        return clamped, reasoning

    logger.error(
        f"[refine_params] all {max_retries} attempts failed. "
        f"Last error: {last_err}. Returning current schema unchanged."
    )
    return current_schema, "(refinement failed)"


def _clamp_schema_changes(new_schema: dict, current_schema: dict) -> dict:
    """
    Phase 2.5: clamp Gemini's proposed changes for safety.

    Rules:
      - Each value clamped to [min, max] of current schema entry
      - Each value clamped to [0.5x, 2x] of CURRENT value (smoothness)
      - min/max/description preserved from current schema
    """
    out = {}
    for k, current_entry in current_schema.items():
        new_entry = new_schema.get(k, {})
        try:
            proposed = float(new_entry.get("value", current_entry["value"]))
        except (ValueError, TypeError):
            logger.warning(f"[clamp] {k!r}: non-numeric proposed value, keeping current")
            proposed = float(current_entry["value"])

        current_value = float(current_entry["value"])
        mn = float(current_entry["min"])
        mx = float(current_entry["max"])

        magnitude_mn = current_value * 0.5
        magnitude_mx = current_value * 2.0
        effective_mn = max(mn, magnitude_mn)
        effective_mx = min(mx, magnitude_mx)
        clamped = max(effective_mn, min(effective_mx, proposed))

        if abs(clamped - proposed) > 1e-9:
            logger.info(
                f"[clamp] {k!r}: proposed={proposed:.4f} -> clamped={clamped:.4f}"
            )

        out[k] = dict(current_entry)
        out[k]["value"] = clamped

    return out


def _call_gemini_for_refinement(prompt: str, image_urls: Optional[list] = None) -> str:
    """Adapter wrapping call_gemini_chat to (prompt, image_urls) -> response_text."""
    from llm_call import call_gemini_chat
    response = call_gemini_chat(
        messages=[{"role": "user", "content": prompt}],
        model="google/gemini-3.1-pro",
        n=1,
        temperature=0.7,
        image_urls=image_urls,
    )
    return response["choices"][0]["message"]["content"]


MICRO_ITER_REFINEMENT_PROMPT = """\
You are tuning reward parameters for a quadruped robot mid-training.

CONTEXT:
- Stage: {stage_name}
- Outer iteration: {iteration}
- Current training step: {training_step}
- Steps remaining in this stage: {steps_remaining}

STAGE GUIDANCE:
{stage_guidance}

PREVIOUS REFINEMENTS THIS STAGE:
{refinement_history}

If any parameter has been adjusted in opposite directions across recent calls,
that is oscillation. Prefer smaller adjustments (closer to 1.0x) and explain in
`reasoning` why this direction is correct given the trajectory of past changes.

You will see {n_frames} frames sampled from a recent episode rollout. The
frames are in temporal order from the start of an episode. Examine them and
identify what behavior the policy is/isn't doing well.

CURRENT REWARD FUNCTION (DO NOT REWRITE — only tune parameters):
```python
{reward_code}
```

CURRENT PARAMETER VALUES (these are what you may change):
```json
{current_schema}
```

EPISODE STATISTICS (numerical signal of training progress):
{episode_stats}

(The episode statistics are aggregated over all parallel training
environments; the frames show one environment.)

YOUR TASK:
Output an updated `params_schema` JSON. Same keys, same min/max/description
fields. Only the `value` field of each entry may change.

CONSTRAINTS:
- DO NOT introduce new keys
- DO NOT remove any keys
- DO NOT change min, max, or description fields
- Each new value MUST be within [min, max] of its current schema entry
- Each new value SHOULD be at most 2x or at least 0.5x the current value
  (per-call magnitude clamping prevents PPO destabilization)

OUTPUT FORMAT:
Return ONLY a JSON object with one field:
{{
  "params_schema": {{
    "key1": {{"value": NEW_VALUE, "min": ..., "max": ..., "description": "..."}},
    ...
  }},
  "reasoning": "1-2 sentence explanation of what you observed and why you changed these values"
}}

No ```json fences. No commentary outside the JSON.
"""


__all__ = [
    "prepare_iter0_video_frames",
    "chain_with_refinement",
    "refine_params",
    "MICRO_ITER_REFINEMENT_PROMPT",
]
