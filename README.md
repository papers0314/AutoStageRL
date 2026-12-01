# Staged reward learning from a human demonstration

This repository is the code, prompts, stage plans, generated rewards, and
checkpoints for the paper. Three robots (B1Z1, G1, CURI) and three tasks
(pick-and-lift, open drawer, carry-and-place).

The VLM writes a stage plan from a human demonstration, then writes one reward
per stage. Each reward is checked, sampled, and trained. A non-final stage
stops once its advance bar holds. The final stage trains to its budget, with
up to two extensions while its metric is still improving. Finished stages stay
in the reward as an additive sum. Later stages retune only their own weights.
A skill-continuity check keeps an engagement stage's state in the next stage's
reward.

## Layout

| Path | What it is |
|---|---|
| `eureka.py` | Plan, reward generation, checks, selection, winner training |
| `eureka_extensions/` | Plan checks, reward checks, retuning, additive composition |
| `utils/` | Prompts |
| `cfg/env/` | One config per robot-task |
| `cfg/human_plans/` | Human plans used by the Human plan + additive baseline |
| `embodiments/` | Per-robot observation and reward signatures |
| `task-level/` | Isaac Gym environments and `record_showcase.py` (48-episode eval) |
| `wbc/` | B1Z1 whole-body controller used by that robot |
| `release/<cell>/` | Run 1 checkpoint, rewards, params, plan, and eval notes |
| `runs/<cell>/run{1,2,3}/` | Rewards, params, and checkpoints for all 27 runs |
| `tools/rerun_stages.py` | Retrains one release, stage by stage, with a new training seed |
| `tools/gate_regression.py` | Reward-check regression against `tools/fixtures/` |
| `tools/plot_fig4.py` | Figure 4. Needs training logs that are not in this repository |

Run commands from the repository root. `REPLICATE_API_TOKEN` must be set for
any step that calls the VLM. Demo videos are local files under
`task-level/data/video/` (`lift_demo.mp4`, `drawer_demo.mp4`, `carry_demo.mp4`).

## Main experiment

One full run of a cell. Pick the config with `env=` and set `H2Q_EMBODIMENT`
to the matching embodiment (`b1z1`, `b1z1_drawer`, `b1z1_carry`, `g1d1`,
`g1d1_drawer`, `g1d1_carry`, `curi`, `curi_drawer`, `curi_carry`).

```bash
H2Q_EMBODIMENT=b1z1 python eureka.py env=b1z1_pickmulti \
  sample=2 num_gpus=2 train_gpu=0 model=google/gemini-3.1-pro \
  max_iterations=5000 full_max_iterations=20000 \
  vlm.use_video=true vlm.use_stage_prompts=true vlm.use_gates=true \
  vlm.use_multi_component_fitness=true vlm.use_micro_iter=true \
  vlm.micro_iter_count=3 \
  vlm.use_task_analysis_caching=true vlm.use_additive_composition=true \
  vlm.use_auto_stages=true \
  hydra.run.dir=outputs/b1z1_lift
```

Training length is the stage budget, 20,000 steps unless you override it. That budget is split into `vlm.micro_iter_count` equal blocks. The model retunes once before training and once between blocks, and not after the last block. A non-final stage can stop once its advance condition has held, and not before a quarter of the budget. Only the final stage may take two further blocks while its metric is still improving. Carry-and-place
also needs the embodiment's carry settings (`H2Q_AUTO_CARRY=1` where that
embodiment uses it). Per-cell values that the released runs used are in
`tools/rerun_conditions.json` and the table below.

## The 27 runs

`runs/<cell>/run{1,2,3}/` is one full-pipeline run of that cell: the rewards,
params, stage plan, and checkpoints. Run 1 is also in `release/<cell>/`, with
the eval command and the recorded 48-episode count.

`status.json` records the training seed, the stages, and the checkpoint file
names. Some stages use extra param files named `layer*_params_iter*.json` in
the same folder. Per-cell training settings are in
`tools/rerun_conditions.json`.

## Results

48 episodes per run: 16 environments, seeds 1, 2, and 3. The mean and standard deviation are over the three runs.

| Robot and task | Run 1 | Run 2 | Run 3 | Mean ± std |
|---|---|---|---|---|
| B1Z1 pick-and-lift | 36/48 (75.0%) | 44/48 (91.7%) | 42/48 (87.5%) | 84.7 ± 8.7 |
| B1Z1 open drawer | 46/48 (95.8%) | 47/48 (97.9%) | 46/48 (95.8%) | 96.5 ± 1.2 |
| B1Z1 carry-and-place | 32/48 (66.7%) | 36/48 (75%) | 34/48 (70.8%) | 70.8 ± 4.2|
| G1 pick-and-lift | 37/48 (77.1%) | 42/48 (87.5%) | 36/48 (75.0%) | 79.9 ± 6.7 |
| G1 open drawer | 48/48 (100%) | 47/48 (97.9%) | 47/48 (97.9%) | 98.6 ± 1.2 |
| G1 carry-and-place | 32/48 (66.7%) | 41/48 (85.4%) | 39/48 (81.3%) | 77.8 ± 9.8 |
| CURI pick-and-lift | 45/48 (93.8%) | 48/48 (100%) | 48/48 (100%) | 97.9 ± 3.6 |
| CURI open drawer | 47/48 (97.9%) | 48/48 (100%) | 35/48 (72.9%) | 90.3 ± 15.1 |
| CURI carry-and-place | 31/48 (64.6%) | 32/48 (66.7.0%) | 35/48 (73.0%) | 68.1 ± 4.3 |

Run 1's command is in `release/<cell>/README.md`.

## Evaluation (48 episodes)

Each `release/<cell>/README.md` is the command for that cell: 16 parallel
environments, evaluation seeds 1, 2, and 3, one process per seed. Success is
defined in that README. Carry-and-place loads `carry_policy.pt` through
`H2Q_FROZEN_POLICY` and the place policy as the checkpoint.

## Baselines (B1Z1 pick-and-lift)

All of them use the same VLM, demonstration, environment, and 48-episode eval.

| Baseline | What changes |
|---|---|
| Eureka | `sample=4`, `vlm.use_auto_stages=false`, `vlm.use_gates=false`, `vlm.use_additive_composition=false`, `vlm.use_micro_iter=false`. Four rewards per round, three rounds, 5k steps each from scratch. |
| Eureka + scaffold | Also `vlm.use_scaffold_stage_text=true`. Each round resumes from the previous winner and trains on its own reward only. |
| Eureka + reward checks | `vlm.use_gates=true` and `H2Q_GATE_PLAN` set to a one-stage plan json. The winner then trains until it stops improving. |
| Human plan + additive | Copy `cfg/human_plans/b1z1_lift.json` to `<hydra run dir>/stage_plan.json` before launch. `vlm.use_gates=false`, `H2Q_SKIP_SEAM_RULE=1`, `H2Q_NO_REFINE=1`. Same sample count and per-stage budget as the main run. |
| VBC reward | No VLM. The hand-designed pick reward in `wbc/`, same controller and a comparable step budget. |

## Ablations

| Ablation | How |
|---|---|
| No reward checks | Same plan as the released run, `vlm.use_gates=false`. |
| No skill-continuity constraint | `H2Q_SKIP_SEAM_RULE=1`. From the released grasp checkpoint, train only the lift stage, with and without the flag. |
| No retuning | `H2Q_NO_REFINE=1`. The stage trains at its written weights. |

## Robustness

Same 48-episode eval, no retraining. Start distance: `H2Q_NEAR_START=2.5`.
Cube scale: `H2Q_CUBE_SCALE=0.8` or `1.2`. Cube shift: `record_showcase.py
--obj_offset dx,dy`. Table height: `--table_dz 0.05` or `--table_dz -0.05`.
G1 table thickness, separate from that height shift: `H2Q_TABLE_THICK`.

## Settings the released runs used

A blank entry means the code default. Stage-specific values are in
`tools/rerun_conditions.json`. Embodiment yaml files hold the values
that apply for the whole task (policy bound, contact offset, carry flags).

| Variable | Role |
|---|---|
| `H2Q_EMBODIMENT` | Which robot-task manifest to load |
| `H2Q_SEED` | Training seed, and eval seeds 1, 2, 3 |
| `H2Q_AUTO_CARRY` | Carry-and-place goal stance after the carry stage |
| `H2Q_FROZEN_POLICY` | Carry checkpoint. The place policy trains at the goal stance |
| `H2Q_NEAR_START` | Spawn distance. Eval uses 2.0. Robustness uses 2.5 |
| `H2Q_POLICY_BOUND_DIMS` | Tanh bound on listed action dims. Set per cell in the release README |
| `H2Q_RESTART_EVERY`, `H2Q_CKPT_INTERVAL`, `H2Q_MAX_RETRIES` | Fresh process every N steps, checkpoint spacing, crash retries |
| `H2Q_RESUME_STD_MIN`, `H2Q_RESUME_STD_MAX`, `H2Q_RESUME_OBS_STD_MIN` | One-shot std and observation-scaler floors at the first resume |
| `H2Q_RESUME_HEAD_RESET` | One-shot policy-head reset on listed action dims |
| `H2Q_EP_LEN` | Episode length override |
| `H2Q_CONTACT_OFFSET` | PhysX contact offset for CURI carry's early stages |
| `H2Q_WRIST_SELF_COLLISION` | B1Z1 carry stages before place |
| `H2Q_TIP_RESET_UP`, `H2Q_JAW_MIN_POS` | G1 carry grasp lead-in |
| `H2Q_SKIP_SEAM_RULE` | Ablation: no skill-continuity constraint |
| `H2Q_NO_REFINE` | Ablation: no retuning |
| `H2Q_GATE_PLAN` | Eureka + reward checks: plan json that gives the checks their context |
| `H2Q_CUBE_SCALE`, `H2Q_TABLE_THICK` | Robustness |

`python tools/gate_regression.py` checks the reward checks against the fixtures.
