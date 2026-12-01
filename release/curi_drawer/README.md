# CURI open drawer

Drive to the cabinet, grasp the handle, and open the drawer.

## Files

- `agent_45000.pt` — trained policy
- `stage_plan.json` — approach, grasp, open
- `stage0_reward.py`, `stage0_params.json` — approach reward
- `stage1_reward.py`, `stage1_params.json` — grasp reward
- `open_drawer_reward.py`, `open_drawer_params.json` — open reward
- `curi_drawer_eval.mp4` — rollout video

The three rewards are summed.

## Evaluation

16 environments, seeds 1, 2, and 3, one fresh 15 s episode per seed. Success is the top drawer at least 0.10 m open while held, before that environment's first reset. The spawn is the training spawn (`H2Q_NEAR_START=2.0`). Leave `H2Q_POLICY_BOUND_DIMS` unset.

| Seed 1 | Seed 2 | Seed 3 | Total |
|---|---|---|---|
| 15/16 | 16/16 | 16/16 | 47/48 (97.9%) |

Stages on the same episodes: approach 48/48, grasp 48/48, open 47/48.

```bash
export PYTHONPATH=<repo root> H2Q_EMBODIMENT=curi_drawer
export H2Q_RESUME_STD_MAX= H2Q_RESUME_STD_MIN= H2Q_RESUME_OBS_STD_MIN= H2Q_NEAR_START=2.0
cd <repo root>/task-level
# repeat with H2Q_SEED 2 and 3
H2Q_SEED=1 python record_showcase.py --task CURIDrawer \
  --checkpoint ../release/curi_drawer/agent_45000.pt \
  --video_path curi_drawer_eval.mp4 --num_episodes 1 --episode_duration 15 \
  --success_grid 2 --fresh_episodes --hold_lift --horizon 150 \
  --headless --no_feature --observe_gait_commands --small_value_set_zero --rand_control \
  --stop_pick --near_goal_stop --roboinfo
```
