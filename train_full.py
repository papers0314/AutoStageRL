"""
train_full.py — Eureka adapter: full training of an iteration's winner.

Same role as train_sample.py but uses cfg.full_max_iterations. Checkpoint
goes to <experiment_dir>/checkpoints/, used as the resume point for the
next iteration's curriculum stage.
"""

import isaacgym  # noqa: F401
import os
import sys
import argparse
import logging
import traceback

logging.basicConfig(level=logging.INFO, format="%(asctime)s [train_full] %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--reward_path",    type=str, required=True)
    p.add_argument("--timesteps",      type=int, required=True)
    p.add_argument("--experiment_dir", type=str, required=True)
    p.add_argument("--stage_name",     type=str, default="default")
    p.add_argument("--task",           type=str, default="B1Z1PickMulti")
    p.add_argument("--rl_device",      type=str, default="cuda:0")
    p.add_argument("--sim_device",     type=str, default="cuda:0")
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
    return p.parse_known_args()[0]


def main():
    args = parse_args()
    os.environ["EUREKA_REWARD_PATH"] = args.reward_path
    EUREKA_ROOT = os.path.dirname(os.path.abspath(__file__))
    TASK_LEVEL_ROOT = os.environ.get("H2Q_TASK_LEVEL_ROOT",
                                     os.path.join(EUREKA_ROOT, "task-level"))
    if not os.path.isdir(os.path.join(TASK_LEVEL_ROOT, "data", "cfg")):
        raise RuntimeError(f"TASK_LEVEL_ROOT={TASK_LEVEL_ROOT} missing data/cfg/")
    os.chdir(TASK_LEVEL_ROOT)
    if TASK_LEVEL_ROOT not in sys.path:
        sys.path.insert(0, TASK_LEVEL_ROOT)

    sys.argv = [sys.argv[0]]
    sys.argv += ["--task",            args.task]
    sys.argv += ["--timesteps",       str(args.timesteps)]
    sys.argv += ["--rl_device",       args.rl_device]
    sys.argv += ["--sim_device",      args.sim_device]
    sys.argv += ["--graphics_device_id", str(args.graphics_device_id)]
    sys.argv += ["--experiment_dir",  args.experiment_dir]
    sys.argv += ["--wandb_name",      f"winner_{args.stage_name}"]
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

    print("fps step: 0 (warmup)", flush=True)
    try:
        from train_multistate import get_trainer
        trainer = get_trainer(is_eval=False)
        trainer.train()
        logger.info("Full training complete.")
    except Exception:
        logger.error(f"Full training crashed:\n{traceback.format_exc()}")
        sys.exit(1)


if __name__ == "__main__":
    main()
