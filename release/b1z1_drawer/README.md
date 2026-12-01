# B1Z1 open drawer

Walk to the cabinet, grasp the handle, and open the drawer.

## Files

- `agent_45000.pt` — trained policy
- `stage_plan.json` — approach, grasp, pull
- `stage0_reward.py`, `stage0_params.json` — approach reward
- `stage1_reward.py`, `stage1_params.json` — grasp reward
- `pull_drawer_open_reward.py`, `pull_drawer_open_params.json` — pull reward
- `b1z1_drawer_eval.mp4` — rollout video

The three rewards are summed.

## Evaluation

16 environments, seeds 1, 2, and 3, one fresh 15 s episode per seed. Success is the top drawer at least 0.10 m open while held, before that environment's first reset. The spawn is the training spawn (`H2Q_NEAR_START=2.0`).

| Seed 1 | Seed 2 | Seed 3 | Total |
|---|---|---|---|
| 16/16 | 14/16 | 16/16 | 46/48 (95.8%) |

Stages on the same episodes: approach 48/48, grasp 47/48, open 46/48.

```bash
export PYTHONPATH=<repo root> H2Q_EMBODIMENT=b1z1_drawer
export H2Q_RESUME_STD_MAX= H2Q_RESUME_STD_MIN= H2Q_RESUME_OBS_STD_MIN= H2Q_NEAR_START=2.0
cd <repo root>/task-level
# repeat with H2Q_SEED 2 and 3
H2Q_SEED=1 python record_showcase.py --task B1Z1Drawer \
  --checkpoint ../release/b1z1_drawer/agent_45000.pt \
  --video_path b1z1_drawer_eval.mp4 --num_episodes 1 --episode_duration 15 \
  --success_grid 2 --fresh_episodes --hold_lift --horizon 150 \
  --headless --no_feature --observe_gait_commands --small_value_set_zero --rand_control \
  --near_goal_stop --roboinfo
```

Do not pass `--stop_pick`.
