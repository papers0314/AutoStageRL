# G1 pick-and-lift

Walk to the cube, squat, grasp it, and lift it.

## Files

- `agent_72500.pt` — trained policy
- `stage_plan.json` — approach, grasp, lift
- `stage0_reward.py`, `stage0_params.json` — approach reward
- `stage1_reward.py`, `stage1_params.json` — grasp reward
- `lift_stage_reward.py`, `lift_stage_params.json` — lift reward
- `g1_lift_eval.mp4` — rollout video

The three rewards are summed.

## Evaluation

16 environments, seeds 1, 2, and 3, one fresh 15 s episode per seed. Success is the cube more than 0.35 m above its rest height and within 10 cm of the hand, before that environment's first reset.

| Seed 1 | Seed 2 | Seed 3 | Total |
|---|---|---|---|
| 10/16 | 14/16 | 13/16 | 37/48 (77.1%) |

```bash
export PYTHONPATH=<repo root> H2Q_EMBODIMENT=g1d1 H2Q_POLICY_BOUND_DIMS=0,1,2,3,4,5,6
cd <repo root>/task-level
# repeat with H2Q_SEED 2 and 3
H2Q_SEED=1 python record_showcase.py --task G1D1PickMulti \
  --checkpoint ../release/g1_lift/agent_72500.pt \
  --video_path g1_lift_eval.mp4 --num_episodes 1 --episode_duration 15 \
  --grid 4 --fresh_episodes --hold_lift \
  --headless --no_feature --observe_gait_commands --small_value_set_zero --rand_control \
  --stop_pick --near_goal_stop --roboinfo
```
