"""
train_sample.py — train one candidate and write stats.json.

Wraps train_multistate.get_trainer() with the reward path and the results path,
and writes the stats.json that load_stats_logs() reads.

Import isaacgym before torch.
"""

import isaacgym  # noqa: F401  must come first
import os
import sys
import json
import argparse
import logging
import traceback
from collections import defaultdict
from datetime import datetime

import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s [train_sample] %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--reward_path",  type=str, required=True)
    p.add_argument("--results_path", type=str, required=True)
    p.add_argument("--response_id", type=int, default=0)
    p.add_argument("--timesteps",    type=int, required=True)
    p.add_argument("--stage_name",   type=str, default="default")
    p.add_argument("--task",         type=str, default="B1Z1PickMulti")
    p.add_argument("--rl_device",    type=str, default="cuda:0")
    p.add_argument("--sim_device",   type=str, default="cuda:0")
    p.add_argument("--graphics_device_id", type=int, default=0)
    p.add_argument("--headless",              action="store_true")
    p.add_argument("--no_feature",            action="store_true")
    p.add_argument("--observe_gait_commands", action="store_true")
    p.add_argument("--small_value_set_zero",  action="store_true")
    p.add_argument("--rand_control",          action="store_true")
    p.add_argument("--stop_pick",             action="store_true")
    p.add_argument("--near_goal_stop",        action="store_true")
    p.add_argument("--roboinfo",              action="store_true")
    p.add_argument("--mask_arm",              action="store_true")
    p.add_argument("--resume",                action="store_true")
    p.add_argument("--checkpoint",            type=str, default=None)
    p.add_argument("--debug",                 action="store_true")
    return p.parse_known_args()[0]


def main():
    args = parse_args()
    os.environ["EUREKA_REWARD_PATH"] = args.reward_path
    logger.info(f"EUREKA_REWARD_PATH set to {args.reward_path}")

    # chdir to repo root so train_multistate's load_cfg resolves "data/cfg/<env>.yaml"
    # task-level/ is the training cwd (data/cfg/ is local and ../wbc/ is the sibling wbc dir)
    EUREKA_ROOT = os.path.dirname(os.path.abspath(__file__))
    TASK_LEVEL_ROOT = os.environ.get("H2Q_TASK_LEVEL_ROOT",
                                     os.path.join(EUREKA_ROOT, "task-level"))
    if not os.path.isdir(os.path.join(TASK_LEVEL_ROOT, "data", "cfg")):
        raise RuntimeError(f"TASK_LEVEL_ROOT={TASK_LEVEL_ROOT} missing data/cfg/")
    os.chdir(TASK_LEVEL_ROOT)
    if TASK_LEVEL_ROOT not in sys.path:
        sys.path.insert(0, TASK_LEVEL_ROOT)
    logger.info(f"chdir to {TASK_LEVEL_ROOT}")

    sys.argv = [sys.argv[0]]
    sys.argv += ["--task",            args.task]
    sys.argv += ["--timesteps",       str(args.timesteps)]
    sys.argv += ["--rl_device",       args.rl_device]
    sys.argv += ["--sim_device",      args.sim_device]
    sys.argv += ["--graphics_device_id", str(args.graphics_device_id)]
    sys.argv += ["--experiment_dir",  os.path.dirname(args.results_path)]
    sys.argv += ["--wandb_name",      f"sample_{args.stage_name}_resp{args.response_id}"]
    if args.headless:              sys.argv.append("--headless")
    if args.no_feature:            sys.argv.append("--no_feature")
    if args.observe_gait_commands: sys.argv.append("--observe_gait_commands")
    if args.small_value_set_zero:  sys.argv.append("--small_value_set_zero")
    if args.rand_control:          sys.argv.append("--rand_control")
    if args.stop_pick:             sys.argv.append("--stop_pick")
    if args.near_goal_stop:        sys.argv.append("--near_goal_stop")
    if args.roboinfo:              sys.argv.append("--roboinfo")
    if args.mask_arm:              sys.argv.append("--mask_arm")
    if args.resume:                sys.argv.append("--resume")
    if args.checkpoint:            sys.argv += ["--checkpoint", args.checkpoint]
    if args.debug:                 sys.argv.append("--debug")

    logger.info(f"Stage: {args.stage_name}")
    print(f"Stats Path: {args.results_path}", flush=True)
    print("fps step: 0 (warmup)", flush=True)

    epoch_history = defaultdict(list)
    try:
        from train_multistate import get_trainer
        trainer = get_trainer(is_eval=False)
        env = _unwrap_env(trainer.env)
        _attach_reward_tracker(env, epoch_history, write_interval=100)
        _attach_advantage_probe(trainer, env)

        trainer.train()
        _flush_reward_tracker(env, epoch_history)

        max_success = 0.0
        try:
            total_succ = float(env.success_counter.sum().item())
            total_ep   = float(env.episode_counter.sum().item())
            max_success = min(total_succ, total_ep) / max(total_ep, 1.0)
        except Exception as e:
            logger.warning(f"Could not read success_counter: {e}")

        if "consecutive_successes" not in epoch_history:
            n_pts = max(1, len(epoch_history.get("gt_reward", [1])))
            epoch_history["consecutive_successes"] = [max_success] * n_pts

        try:
            steps = max(getattr(env, "global_step_counter", 1), 1)
            for name, values in getattr(env, "episode_sums", {}).items():
                if isinstance(values, torch.Tensor):
                    epoch_history[f"component_{name}"] = [float(values.float().mean().item() / steps)]
        except Exception as e:
            logger.warning(f"Could not read episode_sums: {e}")

        sample_ckpt = None
        try:
            _ckpt_dir = os.path.join(os.path.dirname(args.results_path),
                                     f"sample_{args.stage_name}_resp{args.response_id}",
                                     "checkpoints")
            if os.path.isdir(_ckpt_dir):
                _pts = [f for f in os.listdir(_ckpt_dir)
                        if f.endswith(".pt") and not f.startswith("best")]
                if _pts:
                    _pts.sort(key=lambda x: int(x.split("_")[-1].split(".")[0]))
                    sample_ckpt = os.path.abspath(os.path.join(_ckpt_dir, _pts[-1]))
        except Exception as e:
            logger.warning(f"Could not resolve sample checkpoint: {e}")

        out = {"status": "success", "stage_name": args.stage_name, "max_success": max_success,
               "sample_checkpoint": sample_ckpt,
               "epoch_history": dict(epoch_history), "timestamp": datetime.now().isoformat()}
    except Exception:
        tb = traceback.format_exc()
        logger.error(f"Training crashed:\n{tb}")
        out = {"status": "error", "stage_name": args.stage_name, "traceback": tb,
               "epoch_history": dict(epoch_history), "timestamp": datetime.now().isoformat()}

    os.makedirs(os.path.dirname(args.results_path), exist_ok=True)
    with open(args.results_path, "w") as f:
        json.dump(out, f, indent=2)
    logger.info(f"Wrote stats to {args.results_path}")


def _unwrap_env(env):
    seen = set()
    while id(env) not in seen:
        seen.add(id(env))
        for attr in ("_env", "env", "unwrapped"):
            inner = getattr(env, attr, None)
            if inner is not None and inner is not env:
                env = inner
                break
        else:
            break
    return env


def _attach_advantage_probe(trainer, env):
    """Descriptive probe: after each PPO update, report mean advantage among
    envs that succeeded (lifted) / climbed (>5cm) / rest, over the rollout window."""
    agent = trainer.agents
    if not hasattr(agent, "memory") or agent.memory is None or not hasattr(agent, "_update"):
        logger.warning("[adv] no memory/_update; probe disabled"); return
    ring = {"lift": [], "h": []}
    orig_cr = env.compute_reward
    def cr_wrapped():
        orig_cr()
        try:
            ring["lift"].append(env.lifted_object.detach().clone())
            ring["h"].append(env.curr_height.detach().clone())
            ring.setdefault("grip", []).append(((env.curr_dist < 0.08) & (env.actions[:, 6] < -0.3)).detach().clone())
            if len(ring["lift"]) > 64:
                ring["lift"].pop(0); ring["h"].pop(0); ring["grip"].pop(0)
        except Exception: pass
    env.compute_reward = cr_wrapped
    orig_upd = agent._update
    def upd_wrapped(*a, **k):
        r = orig_upd(*a, **k)
        try:
            adv = agent.memory.get_tensor_by_name("advantages").squeeze(-1)  # (mem, envs)
            m = adv.shape[0]
            if len(ring["lift"]) >= m:
                lift = torch.stack(ring["lift"][-m:], 0).float()
                hh = torch.stack(ring["h"][-m:], 0)
                succ = lift.sum(0) > 0
                climb = (hh.max(0).values > 0.05) & (~succ)
                grip = torch.stack(ring["grip"][-m:], 0).float().mean(0) > 0.5
                gripidle = grip & ~(succ | climb)
                rest = ~(succ | climb | gripidle)
                def f(mask):
                    return f"{adv[:, mask].mean().item():+.3f}" if bool(mask.any()) else "n/a"
                logger.info(f"[adv] succ_envs={int(succ.sum())} adv_succ={f(succ)} "
                            f"climb_envs={int(climb.sum())} adv_climb={f(climb)} "
                            f"gripidle_envs={int(gripidle.sum())} adv_gripidle={f(gripidle)} "
                            f"adv_rest={f(rest)} adv_absmax={adv.abs().max().item():.2f}")
        except Exception as e:
            try:
                logger.warning(f"[adv] probe failed: {e}; tensors={agent.memory.get_tensor_names()}")
            except Exception:
                logger.warning(f"[adv] probe failed: {e}")
        return r
    agent._update = upd_wrapped


_DIAG_KEYS = ("diag_grasp_mean_height", "diag_grasp_mean_dist", "diag_frac_cube_offtable", "diag_frac_gripper_closed", "pelvis_height", "arrived_base_obj_dis")


def _attach_reward_tracker(env, epoch_history, write_interval=100):
    if not hasattr(env, "compute_reward"):
        return
    state = {"step": 0, "gt_buf": [], "gpt_buf": [], "base_obj_dis_buf": [], "min_base_obj_dis_buf": [], "curr_dist_buf": [], "closest_dist_buf": [], "grasp_rate_buf": [], "held_rate_buf": [], "lifted_rate_buf": []}
    state["diag_keys"] = _DIAG_KEYS + tuple(getattr(env, "extra_metric_keys", ()))
    env._eureka_tracker_state = state
    original = env.compute_reward

    def wrapped():
        original()
        try:
            gt = float(env.extras.get("gt_reward", 0.0))
            gpt = float(env.extras.get("gpt_reward", 0.0))
            bod = float(env.extras.get("base_obj_dis", 0.0))
            mbod = float(env.extras.get("min_base_obj_dis", 0.0))
            cd = float(env.extras.get("curr_dist", 0.0))
            ccd = float(env.extras.get("closest_dist", 0.0))
            gr = float(env.extras.get("grasp_rate", 0.0))
            hr = float(env.extras.get("held_rate", 0.0))
            lr = float(env.extras.get("lifted_rate", 0.0))
            state["gt_buf"].append(gt)
            state["gpt_buf"].append(gpt)
            state["base_obj_dis_buf"].append(bod)
            state["min_base_obj_dis_buf"].append(mbod)
            state["curr_dist_buf"].append(cd)
            state["closest_dist_buf"].append(ccd)
            state["grasp_rate_buf"].append(gr)
            state["held_rate_buf"].append(hr)
            state["lifted_rate_buf"].append(lr)
            for _dk in state["diag_keys"]:
                state.setdefault(_dk + "_buf", []).append(float(env.extras.get(_dk, 2.0 if _dk == "arrived_base_obj_dis" else 0.0)))
            state["step"] += 1
            if state["step"] % write_interval == 0:
                epoch_history["gt_reward"].append(float(np.mean(state["gt_buf"])))
                epoch_history["gpt_reward"].append(float(np.mean(state["gpt_buf"])))
                epoch_history["base_obj_dis"].append(float(np.mean(state["base_obj_dis_buf"])))
                epoch_history["min_base_obj_dis"].append(float(np.mean(state["min_base_obj_dis_buf"])))
                epoch_history["curr_dist"].append(float(np.mean(state["curr_dist_buf"])))
                epoch_history["closest_dist"].append(float(np.mean(state["closest_dist_buf"])))
                epoch_history["grasp_rate"].append(float(np.mean(state["grasp_rate_buf"])))
                epoch_history["held_rate"].append(float(np.mean(state["held_rate_buf"])))
                epoch_history["lifted_rate"].append(float(np.mean(state["lifted_rate_buf"])))
                for _dk in state["diag_keys"]:
                    _b = state.setdefault(_dk + "_buf", [])
                    epoch_history.setdefault(_dk, []).append(float(np.mean(_b)) if _b else 0.0)
                state["gt_buf"].clear()
                state["gpt_buf"].clear()
                state["base_obj_dis_buf"].clear()
                state["min_base_obj_dis_buf"].clear()
                state["curr_dist_buf"].clear()
                state["closest_dist_buf"].clear()
                state["grasp_rate_buf"].clear()
                state["held_rate_buf"].clear()
                state["lifted_rate_buf"].clear()
                for _dk in state["diag_keys"]:
                    state.setdefault(_dk + "_buf", []).clear()
        except Exception:
            pass
    env.compute_reward = wrapped


def _flush_reward_tracker(env, epoch_history):
    try:
        if hasattr(env, "_eureka_tracker_state"):
            s = env._eureka_tracker_state
            if s["gt_buf"]:
                epoch_history["gt_reward"].append(float(np.mean(s["gt_buf"])))
            if s["gpt_buf"]:
                epoch_history["gpt_reward"].append(float(np.mean(s["gpt_buf"])))
            if s["base_obj_dis_buf"]:
                epoch_history["base_obj_dis"].append(float(np.mean(s["base_obj_dis_buf"])))
            if s["min_base_obj_dis_buf"]:
                epoch_history["min_base_obj_dis"].append(float(np.mean(s["min_base_obj_dis_buf"])))
            if s["curr_dist_buf"]:
                epoch_history["curr_dist"].append(float(np.mean(s["curr_dist_buf"])))
            if s["closest_dist_buf"]:
                epoch_history["closest_dist"].append(float(np.mean(s["closest_dist_buf"])))
            if s["grasp_rate_buf"]:
                epoch_history["grasp_rate"].append(float(np.mean(s["grasp_rate_buf"])))
            if s["held_rate_buf"]:
                epoch_history["held_rate"].append(float(np.mean(s["held_rate_buf"])))
            if s["lifted_rate_buf"]:
                epoch_history["lifted_rate"].append(float(np.mean(s["lifted_rate_buf"])))
                for _dk in s.get("diag_keys", _DIAG_KEYS):
                    _b = s.get(_dk + "_buf", [])
                    if _b:
                        epoch_history.setdefault(_dk, []).append(float(np.mean(_b)))
            s["gt_buf"].clear(); s["gpt_buf"].clear()
            s["base_obj_dis_buf"].clear(); s["min_base_obj_dis_buf"].clear()
            s["curr_dist_buf"].clear(); s["closest_dist_buf"].clear()
            logger.info(f"[tracker] final flush: {len(epoch_history.get('gt_reward', []))} gt, {len(epoch_history.get('gpt_reward', []))} gpt points")
    except Exception as e:
        logger.warning(f"[tracker] flush failed: {e}")


if __name__ == "__main__":
    main()
