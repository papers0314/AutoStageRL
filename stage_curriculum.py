"""
stage_curriculum.py — per-stage training of the winner and the checkpoint
the next stage resumes from.
"""

import os
import re
import logging
import subprocess

from utils.misc_eureka import block_until_training


def winner_train_device(cfg):
    """cuda device for winner full-training. Samples stay on the num_gpus round-robin."""
    gpu = int(cfg.get("train_gpu", 0) or 0) if cfg is not None else 0
    return f"cuda:{gpu}", str(gpu)


def find_winner_checkpoint(workspace_dir, iter_idx):
    """Locate the latest .pt from the previous iteration's full training."""
    if iter_idx < 0:
        return None
    # Winner training saves under winner_iterNN/winner_<stage>/checkpoints/ (nested); the flat
    # winner_iterNN/checkpoints/ layout is kept for older runs. Before only the flat path
    # was searched, so every stage after start_iter silently started from scratch.
    import glob
    base = os.path.join(workspace_dir, f"winner_iter{iter_idx:02d}")
    pts = glob.glob(os.path.join(base, "checkpoints", "agent_*.pt")) \
        + glob.glob(os.path.join(base, "winner_*", "checkpoints", "agent_*.pt"))
    if not pts:
        logging.error(f"[resume] no winner checkpoint under {base}; stage will start from scratch")
        return None
    pts.sort(key=lambda p: int(os.path.basename(p).split("_")[-1].split(".")[0]))
    return pts[-1]


def run_full_training_for_winner(cfg, iter_idx, stage_cfg, workspace_dir,
                                 reward_filepath, prev_ckpt, eureka_root):
    """Spawn train_full.py for the iteration winner so iter+1 can resume."""
    full_log = os.path.join(workspace_dir, f"full_train_iter{iter_idx:02d}.log")
    full_exp = os.path.join(workspace_dir, f"winner_iter{iter_idx:02d}")
    _resilient = os.environ.get("H2Q_RESILIENT") == "1"
    _dev, _gid = winner_train_device(cfg)
    cmd = [
        "python", "-u"] + ([os.path.join(eureka_root, "train_sample_resilient.py"), "train_full.py"]
                          if _resilient else [os.path.join(eureka_root, "train_full.py")]) + [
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
    cmd = filter_train_flags(cmd)
    if stage_cfg and stage_cfg.mask_arm:
        cmd.append("--mask_arm")
    if prev_ckpt:
        cmd += ["--resume", "--checkpoint", prev_ckpt]

    env = os.environ.copy()
    env["EUREKA_REWARD_PATH"] = reward_filepath  # legacy
    if prev_ckpt and os.path.abspath(prev_ckpt).startswith(os.path.abspath(workspace_dir) + os.sep):
        # continuing this run's own sample checkpoint: the one-shot resume knobs already ran
        env["H2Q_RESUME_STD_MAX"] = ""
        env["H2Q_RESUME_STD_MIN"] = ""
        env["H2Q_RESUME_OBS_STD_MIN"] = ""
    # Step 3: build cumulative chain for additive composition.
    # Locate current params file (Hook 6 wrote it as eureka_params_resp{N}.json,
    # but for winner training we use the shared eureka_params.json that Hook 5 refines).
    _shared_params = os.path.join(workspace_dir, "eureka_params.json")
    _curr_params = _shared_params if os.path.exists(_shared_params) else None
    # Without micro-iter nothing refines the shared file; it is then the union of all
    # candidates' schemas (same-named keys take the last candidate's value), so train
    # the winner on its own written params, as its sample did.
    _m = re.search(r"_iter\d+_resp(\d+)\.py$", os.path.basename(reward_filepath))
    if _m and not getattr(cfg.vlm, "use_micro_iter", False):
        _rid = _m.group(1)
        for _cand in (os.path.join(workspace_dir, f"eureka_params_resp{_rid}.json"),
                      os.path.join(workspace_dir, f"iter{iter_idx}_written_resp{_rid}.json")):
            if os.path.exists(_cand):
                _curr_params = _cand
                break
    logging.info(f"[full_train] iter {iter_idx}: params {_curr_params}, resilient={_resilient}, "
                 f"restart_every={os.environ.get('H2Q_RESTART_EVERY', '0')}")
    if _curr_params:
        env["EUREKA_PARAMS_PATH"] = _curr_params  # legacy
    # Build chain: previous winners' frozen artifacts + current reward
    _rew_chain_parts = []
    _par_chain_parts = []
    # The Eureka scaffold baseline trains each stage on its own reward only.
    _n_prev = 0 if cfg.vlm.get("use_scaffold_stage_text", False) else iter_idx
    for _k in range(_n_prev):
        _prev_r = os.path.join(workspace_dir, f"winner_iter{_k:02d}", "eureka_reward.py")
        _prev_p = os.path.join(workspace_dir, f"winner_iter{_k:02d}", "eureka_params.json")
        if os.path.exists(_prev_r):
            _rew_chain_parts.append(_prev_r)
            _par_chain_parts.append(_prev_p if os.path.exists(_prev_p) else "")
        else:
            logging.warning(f"[step3] expected previous winner artifact missing: {_prev_r}")
    _rew_chain_parts.append(reward_filepath)
    _par_chain_parts.append(_curr_params or "")
    env["EUREKA_REWARD_PATHS"] = ",".join(_rew_chain_parts)
    env["EUREKA_PARAMS_PATHS"] = ",".join(_par_chain_parts)

    with open(full_log, "w") as f:
        proc = subprocess.Popen(cmd, env=env, stdout=f, stderr=f, cwd=eureka_root)
        block_until_training(full_log, log_status=False)
        proc.communicate()
    if proc.returncode != 0:
        logging.warning(f"Winner full training (iter {iter_idx}) exited code {proc.returncode}")
    else:
        logging.info(f"Winner full training (iter {iter_idx}) complete; ckpt at {full_exp}")
