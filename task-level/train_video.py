"""
train_video.py
Records a robot behavior video from a checkpoint.
Run as subprocess for clean GPU state.
"""
import os
import sys
import time
import json
import logging
import argparse

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] [video] %(message)s')
logger = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",     type=str, required=True)
    parser.add_argument("--video_path",     type=str, required=True)
    parser.add_argument("--task",           type=str, default="B1Z1PickMulti")
    parser.add_argument("--rl_device",      type=str, default="cuda:0")
    parser.add_argument("--sim_device",     type=str, default="cuda:0")
    parser.add_argument("--headless",       action="store_true", default=True)
    parser.add_argument("--no_feature",     action="store_true", default=True)
    parser.add_argument("--observe_gait_commands", action="store_true")
    parser.add_argument("--small_value_set_zero",  action="store_true")
    parser.add_argument("--rand_control",   action="store_true")
    parser.add_argument("--stop_pick",      action="store_true")
    parser.add_argument("--near_goal_stop", action="store_true")
    parser.add_argument("--roboinfo",       action="store_true")
    parser.add_argument("--wandb_name",     type=str, default="video_record")
    parser.add_argument("--experiment_dir", type=str, default="eureka_runs")
    parser.add_argument("--fps",            type=int, default=30)
    parser.add_argument("--duration",       type=float, default=5.0)
    parser.add_argument("--graphics_device_id", type=int, default=0)
    parser.add_argument("--use_tanh",       action="store_true")
    parser.add_argument("--last_commands",  action="store_true")
    parser.add_argument("--mask_arm",       action="store_true")
    parser.add_argument("--pitch_control",  action="store_true")
    parser.add_argument("--arm_delay",      action="store_true")
    parser.add_argument("--rand_cmd_scale", action="store_true")
    parser.add_argument("--rand_depth_clip",action="store_true")
    parser.add_argument("--debug",          action="store_true", default=False)
    parser.add_argument("--eval",           action="store_true", default=True)
    parser.add_argument("--resume",         action="store_true", default=True)
    parser.add_argument("--stochastic",     action="store_true")
    parser.add_argument("--record_video",   action="store_true", default=True)
    # Phase 2.5: save N evenly-spaced frames as JPEGs alongside the mp4
    parser.add_argument("--save_frames_dir", type=str, default=None,
                        help="If set, also save evenly-spaced JPEG frames to this directory")
    parser.add_argument("--num_frames",      type=int, default=5,
                        help="Number of JPEG frames to save when --save_frames_dir is set")
    return parser.parse_known_args()[0]

def main():
    args = parse_args()
    args.eval = True
    args.resume = True
    args.record_video = True
    args.debug = False

    # train_video.py expects to run from task-level/ so load_cfg's
    # os.path.join(os.getcwd(), "data/cfg/...") resolves correctly.
    # Match the pattern from train_full.py — chdir + sys.path.insert.
    EUREKA_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    TASK_LEVEL_ROOT = os.environ.get("H2Q_TASK_LEVEL_ROOT",
                                     os.path.join(EUREKA_ROOT, "task-level"))
    if os.path.isdir(os.path.join(TASK_LEVEL_ROOT, "data", "cfg")):
        os.chdir(TASK_LEVEL_ROOT)
        if TASK_LEVEL_ROOT not in sys.path:
            sys.path.insert(0, TASK_LEVEL_ROOT)

    os.makedirs(os.path.dirname(args.video_path), exist_ok=True)

    try:
        from train_multistate import get_trainer
        import torch
        import imageio
        import numpy as np
        # Ensure record_video is in sys.argv for get_params() inside get_trainer
        if "--record_video" not in sys.argv:
            sys.argv.append("--record_video")
        logger.info(f"Loading checkpoint: {args.checkpoint}")
        trainer = get_trainer(is_eval=True)
        env = trainer.env._env
        obs = env.reset()
        while isinstance(obs, dict):
            obs = obs.get("obs", list(obs.values())[0])

        target_frames = int(args.fps * args.duration)
        logger.info(f"Recording {target_frames} frames ({args.duration}s at {args.fps}fps) to {args.video_path}")
        mp4_writer = imageio.get_writer(args.video_path, fps=args.fps)

        # Phase 2.5: precompute which frame indices to also save as JPEGs
        if args.save_frames_dir:
            os.makedirs(args.save_frames_dir, exist_ok=True)
            n = max(1, args.num_frames)
            if n == 1:
                _jpeg_target_frames = [target_frames // 2]
            else:
                _jpeg_target_frames = [
                    int(round(i * (target_frames - 1) / (n - 1))) for i in range(n)
                ]
            logger.info(
                f"Will also save {n} JPEG frames to {args.save_frames_dir} "
                f"at indices {_jpeg_target_frames}"
            )
        else:
            _jpeg_target_frames = []

        last_img = None
        frames_written = 0
        step = 0

        while frames_written < target_frames:
            with torch.no_grad():
                actions = trainer.agents.act(
                    obs, timestep=0, timesteps=1000
                )[0]
            result = env.step(actions)
            obs = result[0]
            while isinstance(obs, dict):
                obs = obs.get("obs", list(obs.values())[0])
            imgs = env.render_record(mode="rgb_array")
            if imgs is not None:
                last_img = imgs[0]
            # Write frame every 2 steps (sim ~60fps -> 30fps video)
            if step % 2 == 0 and last_img is not None:
                mp4_writer.append_data(last_img)
                # Phase 2.5: also save selected frames as JPEGs if requested.
                # Selection: indices evenly spaced across target_frames range.
                if args.save_frames_dir and frames_written in _jpeg_target_frames:
                    _save_idx = _jpeg_target_frames.index(frames_written)
                    _jpeg_path = os.path.join(args.save_frames_dir, f"frame_{_save_idx:03d}.jpg")
                    # IsaacGym IMAGE_COLOR returns RGBA; JPEG needs RGB. Drop alpha.
                    _jpeg_img = last_img
                    if hasattr(_jpeg_img, "shape") and _jpeg_img.ndim == 3 and _jpeg_img.shape[-1] == 4:
                        _jpeg_img = _jpeg_img[:, :, :3]
                    # Sanity check shape before save (handles edge cases of empty buffer)
                    if hasattr(_jpeg_img, "size") and _jpeg_img.size > 0:
                        try:
                            imageio.imwrite(_jpeg_path, _jpeg_img)
                        except Exception as _e:
                            logger.warning(f"JPEG save failed for frame {_save_idx}: {_e}")
                frames_written += 1
            step += 1
            # Safety: abort if no frames captured
            if step > target_frames * 20 and last_img is None:
                logger.warning("No frames captured, aborting")
                break
        mp4_writer.close()
        logger.info(f"Video saved: {args.video_path}")

        try:
            env.gym.destroy_sim(env.sim)
        except Exception:
            pass

        print(f"SUCCESS:{args.video_path}")

    except Exception as e:
        logger.error(f"Video recording failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
