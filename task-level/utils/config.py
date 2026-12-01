import os
import yaml
import argparse
from pathlib import Path

def load_cfg(file_path):
    with open(os.path.join(os.getcwd(), file_path), 'r') as f:
        cfg = yaml.load(f, Loader=yaml.SafeLoader)
    
    return cfg

def copy_cfg(file_path, target_path):
    import subprocess
    Path(target_path).mkdir(parents=True, exist_ok=True)
    subprocess.run(["cp", file_path, target_path])

def get_params():
    parser = argparse.ArgumentParser(
        prog="Z1 training",
    )
    parser.add_argument("--task", type=str, default="")
    parser.add_argument("--entropy_loss_scale", type=float, default=0.0,
                        help="PPO entropy loss scale. Set >0 to force exploration when "
                             "inheriting a converged policy (e.g. 0.01 for iter 2 starting "
                             "from iter 1 winner checkpoint).")
    parser.add_argument("--timesteps", type=int, default=24000)
    parser.add_argument("--control_freq", type=int, default=None) # how frequent low-level request high-level
    parser.add_argument("--rl_device", type=str, default="cuda:0")
    parser.add_argument("--sim_device", type=str, default="cuda:0")
    parser.add_argument("--graphics_device_id", type=int, default=-1)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="isaacgym")
    parser.add_argument("--wandb_name", type=str, default="isaacgym")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--experiment_dir", type=str, default="experiments")
    parser.add_argument("--debugvis", action="store_true")
    parser.add_argument("--save_image", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--wrist_seg", action="store_true")
    parser.add_argument("--front_only", action="store_true")
    parser.add_argument("--seperate", action="store_true")
    parser.add_argument("--rgb", action="store_true", default=False, help="student sees forward+wrist RGB (cameraMode=rgb, sim only)")
    parser.add_argument("--rgb_random", action="store_true", default=False, help="per-reset cube/table color randomization (rgb mode)")
    parser.add_argument("--cube_color", type=str, default=None, help="r,g,b in [0,1]; center of cube color")
    parser.add_argument("--table_color", type=str, default=None, help="r,g,b in [0,1]; center of table color")
    parser.add_argument("--teacher_ckpt_path", type=str, default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--roboinfo", action="store_true")
    parser.add_argument("--observe_gait_commands", action="store_true")
    parser.add_argument("--small_value_set_zero", action="store_true")
    parser.add_argument("--fixed_base", action="store_true")
    parser.add_argument("--use_tanh", action="store_true")
    parser.add_argument("--reach_only", action="store_true")
    parser.add_argument("--record_video", action="store_true")
    parser.add_argument("--last_commands", action="store_true")
    parser.add_argument("--no_feature", action="store_true")
    parser.add_argument("--mask_arm", action="store_true")
    parser.add_argument("--mlp_stu", action="store_true")
    parser.add_argument("--depth_random", action="store_true")
    parser.add_argument("--pitch_control", action="store_true")
    parser.add_argument("--pred_success", action="store_true")
    parser.add_argument("--near_goal_stop", action="store_true")
    parser.add_argument("--obj_move_prob", type=float, default=0.0)
    parser.add_argument("--rand_control", action="store_true")
    parser.add_argument("--arm_delay", action="store_true")
    parser.add_argument("--rand_cmd_scale", action="store_true")
    parser.add_argument("--rand_depth_clip", action="store_true")
    parser.add_argument("--stop_pick", action="store_true")
    parser.add_argument("--arm_kp", type=int, default=40) # only useful when log data
    parser.add_argument("--arm_kd", type=float, default=2) # only useful when log data
    parser.add_argument("--table_height", type=float, default=None) # only useful when log data
    parser.add_argument("--seed", type=int, default=43) # only useful when log data
    # Phase 2.5: micro-iteration args
    parser.add_argument("--micro_iter_interval", type=int, default=0,
                        help="If >0, fire VLM-based param refinement callback every N training steps")
    parser.add_argument("--micro_iter_stage_name", type=str, default="manipulation",
                        help="Stage name passed to micro-iter VLM (navigation|manipulation|full_task)")
    parser.add_argument("--micro_iter_iteration", type=int, default=0,
                        help="Outer iteration number (for logging/snapshots)")
    parser.add_argument("--micro_iter_history_dir", type=str, default=None,
                        help="Optional dir to save params snapshots (iterNN_stepNNNNNN.json)")

    args = parser.parse_known_args()[0]
    
    return args
