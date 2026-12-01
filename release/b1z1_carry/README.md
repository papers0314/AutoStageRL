# B1Z1 carry-and-place

Walk to the bottle, grasp it, carry it, and place it upright on the goal table.

## Files

- `agent_45000.pt` — place policy
- `carry_agent_20000.pt` — carry policy, loaded as `H2Q_FROZEN_POLICY`
- `stage_plan.json` — approach, grasp, carry, place
- `stage0_reward.py`, `stage0_params.json` — approach reward
- `stage1_reward.py`, `stage1_params.json` — grasp reward
- `stage2_reward.py`, `stage2_params.json` — carry reward
- `place_reward.py`, `place_params.json` — place reward
- `b1z1_carry_eval.mp4` — rollout video

The four rewards are summed. The carry policy acts until the goal stance; the place policy acts from there.

## Evaluation

16 environments, seeds 1, 2, and 3, one fresh 15 s episode per seed. Success is the bottle upright on the goal table, the gripper open, and the hand more than 8 cm from the bottle, before that environment's first reset. The spawn is the training spawn (`H2Q_NEAR_START=2.0`).

| Seed 1 | Seed 2 | Seed 3 | Total |
|---|---|---|---|
| 10/16 | 10/16 | 12/16 | 32/48 (66.7%) |

Stages on the same episodes: approach 48/48, grasp 47/48, carry 39/48, place 32/48.

```bash
export PYTHONPATH=<repo root> H2Q_EMBODIMENT=b1z1_carry H2Q_AUTO_CARRY=1 H2Q_NEAR_START=2.0
export H2Q_FROZEN_POLICY=<repo root>/release/b1z1_carry/carry_agent_20000.pt
export EUREKA_REWARD_PATHS=<repo root>/release/b1z1_carry/stage0_reward.py,<repo root>/release/b1z1_carry/stage1_reward.py,<repo root>/release/b1z1_carry/stage2_reward.py,<repo root>/release/b1z1_carry/place_reward.py
export EUREKA_PARAMS_PATHS=<repo root>/release/b1z1_carry/stage0_params.json,<repo root>/release/b1z1_carry/stage1_params.json,<repo root>/release/b1z1_carry/stage2_params.json,<repo root>/release/b1z1_carry/place_params.json
export EUREKA_REWARD_PATH=<repo root>/release/b1z1_carry/place_reward.py
export EUREKA_PARAMS_PATH=<repo root>/release/b1z1_carry/place_params.json
cd <repo root>/task-level
# repeat with H2Q_SEED 2 and 3
H2Q_SEED=1 python record_showcase.py --task B1Z1Carry \
  --checkpoint ../release/b1z1_carry/agent_45000.pt \
  --video_path b1z1_carry_eval.mp4 --num_episodes 1 --episode_duration 15 \
  --success_grid 2 --fresh_episodes --hold_lift --horizon 300 \
  --headless --no_feature --observe_gait_commands --small_value_set_zero --rand_control \
  --roboinfo
```

Do not pass `--stop_pick` or `--near_goal_stop`. Leave `H2Q_POLICY_BOUND_DIMS` and `H2Q_RESUME_STD_MIN` unset.
