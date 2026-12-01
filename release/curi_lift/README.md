# CURI pick-and-lift

Drive to the cube, grasp it, and lift it.

## Files

- `agent_36875.pt` — trained policy
- `stage_plan.json` — approach, grasp, lift
- `stage0_reward.py`, `stage0_params.json` — approach reward
- `stage1_reward.py`, `stage1_params.json` — grasp reward
- `lift_stage_reward.py`, `lift_stage_params.json` — lift reward
- `manifest.yaml` — robot description for this task
- `curi_lift_eval.mp4` — rollout video

The three rewards are summed.

## Evaluation

16 environments, seeds 1, 2, and 3, one fresh 15 s episode per seed. Success is the cube more than 0.35 m above its rest height for 30 consecutive steps, before that environment's first reset.

| Seed 1 | Seed 2 | Seed 3 | Total |
|---|---|---|---|
| 15/16 | 14/16 | 16/16 | 45/48 (93.8%) |

```bash
export PYTHONPATH=<repo root> H2Q_EMBODIMENT=curi
export H2Q_POLICY_BOUND_DIMS=0,1,3,4,5
export EUREKA_REWARD_PATHS=<repo root>/release/curi_lift/stage0_reward.py,<repo root>/release/curi_lift/stage1_reward.py,<repo root>/release/curi_lift/lift_stage_reward.py
export EUREKA_PARAMS_PATHS=<repo root>/release/curi_lift/stage0_params.json,<repo root>/release/curi_lift/stage1_params.json,<repo root>/release/curi_lift/lift_stage_params.json
cd <repo root>/task-level
# repeat with H2Q_SEED 2 and 3
H2Q_SEED=1 python record_showcase.py --task CURIPickMulti \
  --checkpoint ../release/curi_lift/agent_36875.pt \
  --video_path curi_lift_eval.mp4 --num_episodes 1 --episode_duration 15 \
  --success_grid 2 --fresh_episodes --hold_lift --horizon 150 \
  --headless --no_feature --observe_gait_commands --small_value_set_zero --rand_control \
  --stop_pick --near_goal_stop --roboinfo
```
