# B1Z1 pick-and-lift

Walk to the cube, grasp it, and lift it.

## Files

- `agent_9500.pt` — trained policy
- `stage_plan.json` — approach, grasp, lift
- `stage0_reward.py`, `stage0_params.json` — approach reward
- `stage1_reward.py`, `stage1_params.json` — grasp reward
- `lift_stage_reward.py`, `lift_stage_params.json` — lift reward
- `b1z1_lift_eval.mp4` — rollout video

The three rewards are summed.

## Evaluation

16 environments, seeds 1, 2, and 3, one fresh 15 s episode per seed. Success is the cube more than 0.35 m above its rest height and within 10 cm of the hand, before that environment's first reset.

36/48 (75.0%).

```bash
export PYTHONPATH=<repo root> H2Q_EMBODIMENT=b1z1
export EUREKA_REWARD_PATHS=<repo root>/release/b1z1_lift/stage0_reward.py,<repo root>/release/b1z1_lift/stage1_reward.py,<repo root>/release/b1z1_lift/lift_stage_reward.py
export EUREKA_PARAMS_PATHS=<repo root>/release/b1z1_lift/stage0_params.json,<repo root>/release/b1z1_lift/stage1_params.json,<repo root>/release/b1z1_lift/lift_stage_params.json
cd <repo root>/task-level
# repeat with H2Q_SEED 2 and 3
H2Q_SEED=1 python record_showcase.py --task B1Z1PickMulti \
  --checkpoint ../release/b1z1_lift/agent_9500.pt \
  --video_path b1z1_lift_eval.mp4 --num_episodes 1 --episode_duration 15 \
  --fresh_episodes --hold_lift \
  --headless --no_feature --observe_gait_commands --small_value_set_zero --rand_control \
  --stop_pick --near_goal_stop --roboinfo
```
