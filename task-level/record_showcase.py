"""
record_showcase.py
Records a multi-episode showcase video from a trained Eureka checkpoint.
Shows the full task from start (robot 2m from table) to finish for presentation.

Usage:
    python record_showcase.py \
        checkpoint eureka_runs/eureka_b1z1.../eureka_b1z1/checkpoints/model_XXXXX.pt \
        video_path eureka_runs/eureka_b1z1.../videos/showcase.mp4 \
        --num_episodes 5 \
        --episode_duration 15
"""
import os
import sys
import argparse
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] [showcase] %(message)s')
logger = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",      type=str, required=True)
    parser.add_argument("--video_path",      type=str, required=True)
    parser.add_argument("--task",            type=str, default="B1Z1PickMulti")
    parser.add_argument("--rl_device",       type=str, default="cuda:0")
    parser.add_argument("--sim_device",      type=str, default="cuda:0")
    parser.add_argument("--num_episodes",    type=int, default=5,
                        help="Number of episodes to record and concatenate")
    parser.add_argument("--episode_duration",type=float, default=15.0,
                        help="Max seconds per episode")
    parser.add_argument("--fps",             type=int, default=30)
    parser.add_argument("--film_envs",       type=str, default="0,4,8,12",
                        help="comma-separated env ids to film in the 2x2 grid")
    parser.add_argument("--grid",            type=int, default=2,
                        help="film envs 0..grid*grid-1 in a grid x grid layout (G1 env; 2 keeps --film_envs)")
    parser.add_argument("--fresh_episodes",  action="store_true",
                        help="reset every env at the start of each episode so each window is a clean episode")
    parser.add_argument("--hold_lift",       action="store_true",
                        help="keep lifted envs running instead of the eval success reset, so the video shows the hold")
    parser.add_argument("--success_grid",    type=int, default=0,
                        help="film every env at 640x480, then write an NxN grid of only the envs that "
                             "succeeded before their first reset (per-env clips kept next to the video)")
    parser.add_argument("--horizon",         type=int, default=0,
                        help="also report first-episode successes reached within this many policy steps "
                             "(e.g. the training maxEpisodeLength; eval raises it to 1500)")
    parser.add_argument("--stage_plan",      type=str, default="",
                        help="stage_plan.json; also report, per env, which stages were reached before "
                             "its first reset (stage funnel)")
    parser.add_argument("--obj_offset",      type=str, default="",
                        help="dx,dy (m) added to the object position after every reset (robustness eval)")
    parser.add_argument("--no_render",       action="store_true",
                        help="skip the camera render (stats only; the window still lasts episode_duration*fps steps)")
    parser.add_argument("--table_dz",        type=float, default=0.0,
                        help="metres added to the table and object height after every reset (robustness eval)")

    # Pass-through training flags (must match training config for policy to work)
    parser.add_argument("--no_feature",            action="store_true", default=True)
    parser.add_argument("--observe_gait_commands",action="store_true")
    parser.add_argument("--small_value_set_zero", action="store_true")
    parser.add_argument("--rand_control",         action="store_true")
    parser.add_argument("--stop_pick",            action="store_true")
    parser.add_argument("--near_goal_stop",       action="store_true")
    parser.add_argument("--roboinfo",             action="store_true")

    parser.add_argument("--mask_arm",     action="store_true",
                        help="Lock arm (use for nav-stage showcases only)")

    parser.add_argument("--wandb_name",     type=str, default="showcase")
    parser.add_argument("--experiment_dir", type=str, default="eureka_runs")
    parser.add_argument("--graphics_device_id", type=int, default=0)

    # Required by get_trainer but unused
    parser.add_argument("--eval",       action="store_true", default=True)
    parser.add_argument("--resume",     action="store_true", default=True)
    parser.add_argument("--record_video",action="store_true", default=True)
    parser.add_argument("--use_tanh",   action="store_true")
    parser.add_argument("--last_commands", action="store_true")
    parser.add_argument("--pitch_control", action="store_true")
    parser.add_argument("--arm_delay",  action="store_true")
    parser.add_argument("--rand_cmd_scale", action="store_true")
    parser.add_argument("--rand_depth_clip",action="store_true")
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--headless",   action="store_true", default=True)
    parser.add_argument("--debug",      action="store_true", default=False)

    return parser.parse_known_args()[0]

def main():
    args = parse_args()

    os.makedirs(os.path.dirname(args.video_path), exist_ok=True)

    if "--record_video" not in sys.argv:
        sys.argv.append("--record_video")

    from train_multistate import get_trainer
    import torch
    import imageio
    import numpy as np

    if args.success_grid:
        os.environ["H2Q_RECORD_TILE"] = "640x480"
        os.environ["H2Q_RECORD_ENVS"] = "4096"   # the env caps this at num_envs
    elif args.grid > 2:
        args.film_envs = ",".join(str(i) for i in range(args.grid * args.grid))
        os.environ["H2Q_RECORD_TILE"] = "320x240"
    else:
        os.environ["H2Q_RECORD_TILE"] = "640x480"
    if not args.success_grid:
        # G1 env: one camera per env id up to the highest filmed one
        os.environ["H2Q_RECORD_ENVS"] = str(max(int(x) for x in args.film_envs.split(",")) + 1)

    logger.info(f"Loading checkpoint: {args.checkpoint}")
    trainer = get_trainer(is_eval=True)
    env = trainer.env._env
    if args.hold_lift:
        # _reward_pick_up resets lifted envs only once global_step_counter >= 20000
        env.global_step_counter = 0

    # Drawer and carry envs inherit a cube lifted_object that is not the task success.
    # opened_ep: drawer held open. placed_ep: bottle set down on the goal table.
    if hasattr(env, "placed_ep"):
        succ_attr, succ_name = "placed_ep", "PLACED"
    elif hasattr(env, "opened_ep"):
        succ_attr, succ_name = "opened_ep", "OPENED"
    else:
        succ_attr, succ_name = "lifted_object", "LIFTED"
    logger.info(f"Success flag: env.{succ_attr}")

    # Under eval the env resets a lifted env in the same step (_reward_pick_up once
    # global_step_counter >= 20000), clearing lifted_object before env.step returns.
    lifted_at_reset = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    # first-episode success: lifted before the env's first reset inside the window (no retries)
    first_lift = torch.zeros_like(lifted_at_reset)
    first_done = torch.zeros_like(lifted_at_reset)
    first_step = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
    _reset_idx = env.reset_idx

    # Stage funnel: per env, which plan stages were reached before its first reset.
    stage_names, stage_conds = [], []
    if args.stage_plan:
        import json as _json
        with open(args.stage_plan) as _f:
            _plan = _json.load(_f)
        stage_names = [s.get("name", f"stage{i}") for i, s in enumerate(_plan)]
        stage_conds = [s.get("advance_condition") or {} for s in _plan]
    stage_hit = torch.zeros((len(stage_conds), env.num_envs), dtype=torch.bool, device=env.device)
    # An instantaneous grasp (hand at the object, gripper closed) must hold this many steps.
    GRASP_SUSTAIN = 10
    grip_run = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def _grasp_instant():
        if hasattr(env, "_grasp_mask"):
            return env._grasp_mask().bool()
        return (env.curr_dist < 0.10) & (env.actions[:, 6] < -0.3)

    def _stage_now():
        out = []
        for c in stage_conds:
            m, thr = c.get("metric", ""), float(c.get("threshold", 0.0))
            if m in ("min_base_obj_dis", "arrived_base_obj_dis", "base_obj_dis"):
                d = env._arrived_base_distances() if hasattr(env, "_arrived_base_distances") else env.base_obj_dis
                out.append(d < thr)
            elif m in ("closest_dist", "curr_dist"):
                out.append(env.curr_dist < thr)
            elif m == "grasp_rate":
                out.append(env.held_ep.bool() if hasattr(env, "held_ep") else grip_run >= GRASP_SUSTAIN)
            elif m == "lifted_rate":
                out.append(env.lifted_object.bool())
            elif m == "opened_rate":
                out.append(env.opened_ep.bool())
            elif m == "diag_frac_carried_ep":
                out.append(env.carried_ep.bool())
            elif m in ("placed_rate", "diag_frac_placed_ep"):
                out.append(env.placed_ep.bool())
            else:
                out.append(torch.zeros(env.num_envs, dtype=torch.bool, device=env.device))
        return out

    def _stage_accumulate(mask):
        try:
            now = _stage_now()
        except AttributeError:
            return  # before the first step the env has not built its distance buffers yet
        for k, hit in enumerate(now):
            stage_hit[k] |= hit & mask

    obj_offset = [float(v) for v in args.obj_offset.split(",")] if args.obj_offset else [0.0, 0.0]

    def _perturb(ids):
        if not (any(obj_offset) or args.table_dz):
            return
        tab, obj = env._table_root_states, env._cube_root_states
        obj[ids, 0] += obj_offset[0]
        obj[ids, 1] += obj_offset[1]
        top = (env.table_heights[ids] + args.table_dz).clamp(min=0.0)
        dz = top - env.table_heights[ids]
        tab[ids, 2] += dz
        obj[ids, 2] += dz
        env.table_heights[ids] = top
        # An indexed write can replace the reset's own write in the same step, so resend the robot too.
        if hasattr(env, "_table_actor_ids"):
            rid, tid, cid = env._robot_actor_ids[ids], env._table_actor_ids[ids], env._cube_actor_ids[ids]
        else:
            rid, tid, cid = env.robot_ids[ids], env.table_ids[ids], env.cube_ids[ids]
        aid = torch.cat([rid, tid, cid]).to(torch.int32)
        from isaacgym import gymtorch
        env.gym.set_actor_root_state_tensor_indexed(env.sim, gymtorch.unwrap_tensor(env._root_states),
                                                    gymtorch.unwrap_tensor(aid), len(aid))

    def _reset_idx_keep_lift(env_ids, *a, **kw):
        if hasattr(env, succ_attr) and len(env_ids):
            ids = env_ids.long()
            lo = getattr(env, succ_attr)[ids].bool()
            lifted_at_reset[ids] |= lo
            first_lift[ids] |= lo & ~first_done[ids]
            if stage_conds:
                _m = torch.zeros_like(first_done)
                _m[ids] = ~first_done[ids]
                _stage_accumulate(_m)
            first_done[ids] = True
        out = _reset_idx(env_ids, *a, **kw)
        if len(env_ids):
            grip_run[env_ids.long()] = 0
            _perturb(env_ids.long())
        return out
    env.reset_idx = _reset_idx_keep_lift

    target_frames_per_episode = int(args.fps * args.episode_duration)
    total_target = target_frames_per_episode * args.num_episodes

    logger.info(
        f"Recording {args.num_episodes} episodes x "
        f"{args.episode_duration}s = {total_target} frames at {args.fps}fps"
    )
    logger.info(f"Output: {args.video_path}")

    mp4_writer = imageio.get_writer(args.video_path, fps=args.fps)

    successes = 0
    all_env_lifted, all_env_windows, first_env_lifted = 0, 0, 0
    first_steps_all = []
    stage_tot = [0] * len(stage_conds)
    _film = [int(x) for x in args.film_envs.split(",")]
    episode_stats = []
    clip_dir = os.path.splitext(args.video_path)[0] + "_envs"
    if args.success_grid:
        os.makedirs(clip_dir, exist_ok=True)

    def _label(img, i):
        import cv2
        img = np.ascontiguousarray(img[:, :, :3])
        if succ_attr == "placed_ep":
            txt = f"env {i}" + ("  placed" if bool(env.placed[i]) else "")
        elif succ_attr == "opened_ep":
            txt = f"env {i}  drawer {100 * env.drawer_open[i].item():.0f} cm" + ("  held" if bool(env.drawer_held[i]) else "")
        else:
            txt = f"env {i}" + ("  lifted" if bool(env.lifted_object[i]) else "")
        cv2.putText(img, txt, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        if bool(first_lift[i]):
            cv2.putText(img, "SUCCESS", (12, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 0), 2, cv2.LINE_AA)
        return img

    for ep in range(args.num_episodes):
        logger.info(f"--- Episode {ep+1}/{args.num_episodes} ---")

        if args.fresh_episodes:
            env.reset_idx(torch.arange(env.num_envs, device=env.device))
            if hasattr(env, "_ensure_auto_latches"):
                env._ensure_auto_latches()
            env._compute_observations()
        first_lift[:] = False
        first_done[:] = False
        first_step[:] = -1
        stage_hit[:] = False
        grip_run[:] = 0
        obs = env.reset()
        while isinstance(obs, dict):
            obs = obs.get("obs", list(obs.values())[0])

        # Log episode start state
        try:
            initial_base_obj_dis = env.base_obj_dis[0].item() if hasattr(env, 'base_obj_dis') else None
            if initial_base_obj_dis is not None:
                logger.info(f"  Start base_obj_dis: {initial_base_obj_dis:.2f}m")
        except Exception:
            initial_base_obj_dis = None

        ep_frames = 0
        lifted_at_reset[:] = False
        ep_lifted = False
        ep_lifted_all = None
        ep_min_base_dis = float('inf')
        ep_min_curr_dist = float('inf')
        step = 0
        env_writers = []

        while ep_frames < target_frames_per_episode:
            with torch.no_grad():
                actions = trainer.agents.act(obs, timestep=0, timesteps=1000)[0]
            result = env.step(actions)
            obs = result[0]
            while isinstance(obs, dict):
                obs = obs.get("obs", list(obs.values())[0])

            # Track episode stats
            try:
                if hasattr(env, 'base_obj_dis'):
                    ep_min_base_dis = min(ep_min_base_dis, env.base_obj_dis[0].item())
                if hasattr(env, 'curr_dist'):
                    ep_min_curr_dist = min(ep_min_curr_dist, env.curr_dist[0].item())
                if hasattr(env, succ_attr):
                    _lo = getattr(env, succ_attr).bool()
                    ep_lifted_all = _lo.clone() if ep_lifted_all is None else (ep_lifted_all | _lo)
                    first_lift |= _lo & ~first_done
                    first_step[(first_step < 0) & first_lift] = step
            except Exception:
                pass
            if stage_conds:
                if not hasattr(env, "held_ep"):
                    _gi = _grasp_instant().long()
                    grip_run.add_(1).mul_(_gi)
                _stage_accumulate(~first_done)

            imgs = None if args.no_render else env.render_record(mode="rgb_array")
            if args.no_render:
                ep_frames += 1
            elif imgs is not None and args.success_grid:
                if not env_writers:
                    env_writers = [imageio.get_writer(os.path.join(clip_dir, f"ep{ep + 1}_env{i}.mp4"), fps=args.fps)
                                   for i in range(len(imgs))]
                for i, w in enumerate(env_writers):
                    w.append_data(_label(imgs[i], i))
                ep_frames += 1
            elif imgs is not None:
                # Stitch 4 envs in 2x2 grid for better diagnosis
                import numpy as _np
                _f = [i for i in _film if i < len(imgs)]
                g = args.grid
                if g > 2 and len(_f) >= g * g:
                    tiles = [imgs[i][:, :, :3] for i in _f[:g * g]]
                    stitched = _np.concatenate([_np.concatenate(tiles[r * g:(r + 1) * g], axis=1)
                                                for r in range(g)], axis=0)
                elif len(_f) >= 4:
                    top = _np.concatenate([imgs[_f[0]], imgs[_f[1]]], axis=1)
                    bot = _np.concatenate([imgs[_f[2]], imgs[_f[3]]], axis=1)
                    stitched = _np.concatenate([top, bot], axis=0)
                else:
                    stitched = imgs[_f[0]] if _f else imgs[0]
                mp4_writer.append_data(stitched)
                ep_frames += 1

            step += 1

            # Safety: abort episode if no frames
            if step > target_frames_per_episode * 10 and ep_frames == 0:
                logger.warning("  No frames captured this episode, aborting")
                break

        if ep_lifted_all is not None:
            ep_lifted_all = ep_lifted_all | lifted_at_reset
            _ids = torch.nonzero(ep_lifted_all).flatten().tolist()
            all_env_lifted += len(_ids)
            all_env_windows += ep_lifted_all.shape[0]
            first_env_lifted += int(first_lift.sum())
            first_steps_all.extend(first_step[first_lift].tolist())
            if stage_conds:
                # A success has passed every stage, even one the per-step reading missed.
                for k in range(len(stage_conds)):
                    stage_tot[k] += int((stage_hit[k] | first_lift).sum())
                logger.info(f"  [funnel] " + ", ".join(
                    f"{n}: {int((stage_hit[k] | first_lift).sum())}/{env.num_envs}"
                    for k, n in enumerate(stage_names)))
            logger.info(f"  [scout] {succ_name.lower()} env ids this episode: {_ids}")
            logger.info(f"  [first] {succ_name.lower()} before any reset: {int(first_lift.sum())}/{first_lift.shape[0]}"
                        f" at policy steps {sorted(first_step[first_lift].tolist())}")
            if succ_attr == "placed_ep":
                logger.info(f"  [end] placed now: {int(env.placed.sum())}/{env.num_envs} "
                            f"on_goal={int(env.on_goal.sum())} held_ep={int(env.held_ep.sum())} "
                            f"goal_dist={[round(v, 3) for v in env.goal_dist.tolist()]}")
            elif succ_attr == "opened_ep":
                logger.info(f"  [end] held+open now: {int(env.drawer_opened.sum())}/{env.num_envs} "
                            f"drawer_open={[round(v, 3) for v in env.drawer_open.tolist()]} "
                            f"max_open={[round(v, 3) for v in env.max_drawer_open.tolist()]} "
                            f"held_ep={int(env.held_ep.sum())}")
            ep_lifted = any(bool(ep_lifted_all[i].item()) for i in _film if i < ep_lifted_all.shape[0])
        if env_writers:
            for w in env_writers:
                w.close()
            g = args.success_grid
            ok_ids = torch.nonzero(first_lift).flatten().tolist()[:g * g]
            logger.info(f"  [grid] successful envs in this episode's {g}x{g} grid: {ok_ids}")
            if ok_ids:
                readers = [imageio.get_reader(os.path.join(clip_dir, f"ep{ep + 1}_env{i}.mp4")) for i in ok_ids]
                for frames in zip(*readers):
                    tiles = list(frames) + [np.zeros_like(frames[0])] * (g * g - len(frames))
                    mp4_writer.append_data(np.concatenate(
                        [np.concatenate(tiles[r * g:(r + 1) * g], axis=1) for r in range(g)], axis=0))
                for r in readers:
                    r.close()
        ep_success = ep_lifted
        if ep_success:
            successes += 1
            logger.info(f"  Episode {ep+1}: SUCCESS (lifted=True)")
        else:
            logger.info(f"  Episode {ep+1}: failed")
        logger.info(f"    min_base_obj_dis={ep_min_base_dis:.2f}m min_curr_dist={ep_min_curr_dist:.3f}m")

        episode_stats.append({
            "episode":            ep + 1,
            "start_base_obj_dis": initial_base_obj_dis,
            "min_base_obj_dis":   ep_min_base_dis,
            "min_curr_dist":      ep_min_curr_dist,
            "success":            ep_success,
        })

    mp4_writer.close()

    # Summary
    logger.info("=" * 60)
    logger.info(f"SHOWCASE SUMMARY: {successes}/{args.num_episodes} episodes succeeded ({100*successes/args.num_episodes:.0f}%)")
    logger.info(f"ALL-ENV {succ_name}: {all_env_lifted}/{all_env_windows} env-episodes "
                f"({100*all_env_lifted/max(all_env_windows, 1):.0f}%)")
    logger.info(f"FIRST-EPISODE {succ_name}: {first_env_lifted}/{all_env_windows} "
                f"({100*first_env_lifted/max(all_env_windows, 1):.0f}%)")
    if args.horizon > 0:
        _in = sum(1 for s in first_steps_all if s < args.horizon)
        logger.info(f"FIRST-EPISODE {succ_name} WITHIN {args.horizon} STEPS: {_in}/{all_env_windows} "
                    f"({100*_in/max(all_env_windows, 1):.0f}%)")
    logger.info("=" * 60)
    for s in episode_stats:
        logger.info(
            f"  Ep {s['episode']}: start={s['start_base_obj_dis']}m "
            f"min_base={s['min_base_obj_dis']:.2f}m "
            f"min_reach={s['min_curr_dist']:.3f}m "
            f"success={s['success']}"
        )
    logger.info(f"Video saved: {args.video_path}")

    # Save stats JSON alongside video
    import json
    stats_path = args.video_path.replace(".mp4", "_stats.json")
    with open(stats_path, "w") as f:
        json.dump({
            "num_episodes":    args.num_episodes,
            "success_count":   successes,
            "success_rate":    successes / args.num_episodes,
            "all_env_lifted":  all_env_lifted,
            "all_env_episodes": all_env_windows,
            "first_episode_lifted": first_env_lifted,
            "success_flag":    succ_attr,
            "first_success_steps": sorted(first_steps_all),
            "stage_funnel":    dict(zip(stage_names, stage_tot)),
            "perturbation":    {"obj_offset": obj_offset, "table_dz": args.table_dz,
                                "cube_scale": float(os.environ.get("H2Q_CUBE_SCALE") or 1.0),
                                "near_start": os.environ.get("H2Q_NEAR_START", "")},
            "episodes":        episode_stats,
            "checkpoint":      args.checkpoint,
        }, f, indent=2)
    logger.info(f"Stats saved: {stats_path}")

    try:
        env.gym.destroy_sim(env.sim)
    except Exception:
        pass

    print(f"SUCCESS:{args.video_path}")

if __name__ == "__main__":
    main()
