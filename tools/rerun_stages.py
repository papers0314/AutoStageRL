"""Retrain a released reward chain from scratch with a new training seed.

No VLM, no reward checks, no selection, no retunes: stage k trains on the released
stage-0..k rewards and params (summed), from stage k-1's checkpoint.
Stage k before the last stops at the first checkpoint after its advance bar holds
(cap: --budget steps); the last stage trains the full --budget. A stage whose bar does
not hold within the budget ends the run (recorded in replay_result.json).

Usage (cell env vars such as H2Q_EMBODIMENT, H2Q_AUTO_CARRY, H2Q_SEED set by the caller):
  python tools/rerun_stages.py --release release/b1z1_carry --task B1Z1Carry \
      --out outputs/b1z1_carry_seed --budget 25000 --train_gpu 0
"""
import argparse
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from eureka_extensions.auto_stages import compile_condition
from eureka_extensions.embodiment import filter_train_flags
from eureka_extensions.micro_iter import _metric_history_from_log
from stage_curriculum import find_winner_checkpoint


def stage_files(rel, n):
    """Released reward/params per stage. The last stage's layer has a stage-specific name."""
    extra = [p for p in glob.glob(f"{rel}/*_reward.py")
             if not os.path.basename(p).startswith("stage")]
    out = []
    for k in range(n):
        r = f"{rel}/stage{k}_reward.py"
        if not os.path.exists(r):
            if k != n - 1 or len(extra) != 1:
                raise SystemExit(f"no reward file for stage {k} in {rel}")
            r = extra[0]
        out.append((r, r[: -len("_reward.py")] + "_params.json"))
    return out


def stage_conditions(rel, k):
    """Training settings for stage k (tools/rerun_conditions.json).
    min_steps: train at least this many steps even if the bar holds earlier.
    lead_in: earlier rewards to train before the released one, each
    [reward, params, steps] or [reward, params, steps, env]."""
    with open(os.path.join(ROOT, "tools", "rerun_conditions.json")) as f:
        cell = json.load(f).get(os.path.basename(rel), {})
    env, off, min_steps = {}, [], 0
    for key in ("all", str(k)):
        env.update(cell.get(key, {}).get("env", {}))
        off += cell.get(key, {}).get("flags_off", [])
        min_steps = max(min_steps, int(cell.get(key, {}).get("min_steps", 0)))
    lead_in = cell.get(str(k), {}).get("lead_in", [])
    return env, off, min_steps, lead_in


def ckpt_steps(exp_dir):
    pts = glob.glob(f"{exp_dir}/checkpoints/agent_*.pt") + glob.glob(f"{exp_dir}/winner_*/checkpoints/agent_*.pt")
    return sorted(int(os.path.basename(p).split("_")[-1].split(".")[0]) for p in pts if os.path.getsize(p) > 0)


def train_stage(a, plan, files, k, log):
    stage = plan[k]
    wdir = f"{a.out}/winner_iter{k:02d}"
    os.makedirs(wdir, exist_ok=True)
    reward, params = files[k]
    cur_r, cur_p = f"{a.out}/replay_reward_iter{k}.py", f"{a.out}/replay_params_iter{k}.json"
    shutil.copy(reward, cur_r)
    shutil.copy(params, cur_p)
    def apply_override(path, override):
        pj = json.load(open(path))
        # The envs read only schema[k]["value"]; the "params" block is informational.
        for name, v in override.items():
            ent = pj["schema"][name]
            if not ent["min"] <= v <= ent["max"]:
                raise SystemExit(f"override {name}={v} outside schema [{ent['min']}, {ent['max']}]")
            ent["value"] = float(v)
        pj.setdefault("params", {}).update(override)
        json.dump(pj, open(path, "w"), indent=2)

    override = a.params_override.get(str(k))
    if override:
        apply_override(cur_p, override)
        log(f"stage {k} {stage['name']}: params override {override}")
    # Earlier layers' params as composed into this stage's reward; winner_iterJ itself is untouched.
    layer_p = {j: f"{a.out}/winner_iter{j:02d}/eureka_params.json" for j in range(k)}
    for j, lo in a.layer_override.get(str(k), {}).items():
        j = int(j)
        layer_p[j] = f"{a.out}/layer{j}_params_iter{k}.json"
        shutil.copy(f"{a.out}/winner_iter{j:02d}/eureka_params.json", layer_p[j])
        apply_override(layer_p[j], lo)
        log(f"stage {k} {stage['name']}: layer {j} params override {lo}")
    step_of = lambda p: int(p.split("_")[-1][:-3]) if p else 0
    ckpts = lambda d: sorted(glob.glob(f"{d}/checkpoints/agent_*.pt") + glob.glob(f"{d}/*/checkpoints/agent_*.pt"),
                             key=step_of)
    cond_env, flags_off, min_steps, lead_in = stage_conditions(a.release, k)
    min_steps = max(min_steps, int(a.min_steps.get(str(k), 0)))
    if str(k) in a.lead_in:
        lead_in = [[cur_r if r == "released" else r, cur_p if p == "released" else p, *rest]
                   for r, p, *rest in a.lead_in[str(k)]]
    prev = find_winner_checkpoint(a.out, k - 1) if k > 0 else None
    if a.start_ckpt.get(str(k)):
        prev = a.start_ckpt[str(k)]
    budget = a.budget
    own = ckpts(wdir)
    if own:
        budget = max(a.budget - (step_of(own[-1]) - step_of(prev)), 1)
        prev = own[-1]

    def launch(r, p, start, steps, exp_dir, log_path, own_resume, extra_env=None):
        cmd = ["python", "-u", f"{ROOT}/train_sample_resilient.py", "train_full.py",
               "--task", a.task, "--timesteps", str(steps), "--reward_path", r,
               "--experiment_dir", exp_dir, "--rl_device", f"cuda:{a.train_gpu}",
               "--sim_device", f"cuda:{a.train_gpu}", "--graphics_device_id", str(a.train_gpu),
               "--headless", "--no_feature", "--observe_gait_commands", "--small_value_set_zero",
               "--rand_control", "--stop_pick", "--near_goal_stop", "--roboinfo",
               "--stage_name", stage["name"]]
        cmd = [c for c in filter_train_flags(cmd) if c not in flags_off]
        if stage.get("mask_arm"):
            cmd.append("--mask_arm")
        if start:
            cmd += ["--resume", "--checkpoint", start]
        env = os.environ.copy()
        env.update(cond_env)
        env.update(extra_env or {})
        if own_resume:
            # continuing this segment's own checkpoint: the one-shot resume knobs (env or task yaml) already ran
            for knob in ("H2Q_RESUME_STD_MAX", "H2Q_RESUME_STD_MIN", "H2Q_RESUME_OBS_STD_MIN", "H2Q_RESUME_HEAD_RESET"):
                env[knob] = ""
        env["EUREKA_WORKSPACE_DIR"] = a.out
        env["EUREKA_REWARD_PATH"], env["EUREKA_PARAMS_PATH"] = r, p
        env["EUREKA_REWARD_PATHS"] = ",".join([f"{a.out}/winner_iter{j:02d}/eureka_reward.py" for j in range(k)] + [r])
        env["EUREKA_PARAMS_PATHS"] = ",".join([layer_p[j] for j in range(k)] + [p])
        env.pop("H2Q_FROZEN_POLICY", None)
        if env.get("H2Q_AUTO_CARRY") == "1" and env.get("H2Q_PLACE_SKILL", "1") == "1":
            from eureka_extensions.validation import _place_gates_apply
            if _place_gates_apply(stage) and start:
                env["H2Q_FROZEN_POLICY"] = a.frozen_ckpt.get(str(k)) or start
        f = open(log_path, "a")
        return subprocess.Popen(cmd, env=env, stdout=f, stderr=f, cwd=ROOT, start_new_session=True), env

    # Earlier drafts of this stage, each for that draft's length, before the released reward.
    if not own and not a.skip_lead_in:
        for i, (lr, lp, steps, *lead_env) in enumerate(lead_in):
            lead_env = lead_env[0] if lead_env else {}
            ldir = f"{a.out}/lead_iter{k:02d}_{i}"
            os.makedirs(ldir, exist_ok=True)
            shutil.copy(os.path.join(ROOT, lr), f"{ldir}/eureka_reward.py")
            shutil.copy(os.path.join(ROOT, lp), f"{ldir}/eureka_params.json")
            if not os.path.exists(f"{ldir}/start_step"):
                with open(f"{ldir}/start_step", "w") as f:
                    f.write(str(step_of(prev)))
            end = int(open(f"{ldir}/start_step").read()) + int(steps)
            done = ckpts(ldir)
            start = done[-1] if done else prev
            if step_of(start) < end:
                log(f"stage {k} {stage['name']}: lead-in {i} ({lr}) from {start}, {end - step_of(start)} steps, "
                    f"env {lead_env or '-'}")
                proc, _ = launch(f"{ldir}/eureka_reward.py", f"{ldir}/eureka_params.json", start,
                                 end - step_of(start), ldir, f"{a.out}/lead_iter{k:02d}_{i}.log", bool(done), lead_env)
                proc.wait()
                done = ckpts(ldir)
                if not done or step_of(done[-1]) < end:
                    raise SystemExit(f"lead-in {i} of stage {k} stopped at {done[-1] if done else '-'} (target {end})")
            prev = done[-1]
            budget -= int(steps)

    cond = stage.get("advance_condition")
    met_fn = compile_condition(cond) if cond else None
    last = k == len(plan) - 1
    full_log = f"{a.out}/full_train_iter{k:02d}.log"
    stop_after = None
    proc, env = launch(cur_r, cur_p, prev, budget, wdir, full_log, bool(own))
    log(f"stage {k} {stage['name']}: train from {prev or 'scratch'}{' (own checkpoint, no one-shot knobs)' if own else ''}, budget {budget}, "
        f"frozen policy {env.get('H2Q_FROZEN_POLICY', '-')}, run-1 settings {cond_env or '-'}, "
        f"flags off {flags_off or '-'}, min steps {min_steps or '-'}")
    while proc.poll() is None:
        time.sleep(60)
        if last or met_fn is None:
            continue
        series = _metric_history_from_log(full_log, cond["metric"])
        if stop_after is None and met_fn({cond["metric"]: series}):
            steps = ckpt_steps(wdir)
            stop_after = max(steps[-1] if steps else 0, min_steps - 1)
            log(f"stage {k}: bar met ({cond['metric']} last={series[-1]:.4f}, n={len(series)}); "
                f"stopping at the next checkpoint after {stop_after}")
        if stop_after is not None and ckpt_steps(wdir) and ckpt_steps(wdir)[-1] > stop_after:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait()
            break
    shutil.copy(cur_r, f"{wdir}/eureka_reward.py")
    shutil.copy(cur_p, f"{wdir}/eureka_params.json")

    series = _metric_history_from_log(full_log, cond["metric"]) if cond else []
    met = True if met_fn is None else bool(met_fn({cond["metric"]: series}))
    detail = (f"{cond['metric']} last={series[-1]:.4f} n={len(series)} vs {cond['op']} "
              f"{cond['threshold']} x{cond['sustain_readings']}") if cond and series else "no readings"
    return met, detail, (ckpt_steps(wdir) or [None])[-1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--release", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--budget", type=int, required=True)
    p.add_argument("--train_gpu", type=int, default=0)
    p.add_argument("--params_override", type=json.loads, default={},
                   help='JSON {"<stage>": {"<param>": value}} merged into that stage\'s released params')
    p.add_argument("--skip_lead_in", action="store_true", help="train the released reward directly from the previous stage")
    p.add_argument("--min_steps", type=json.loads, default={},
                   help='{"k": steps}: stage k trains at least this many steps (absolute) before it may stop')
    p.add_argument("--start_ckpt", type=json.loads, default={},
                   help='{"k": path}: stage k starts from this checkpoint instead of stage k-1\'s last one')
    p.add_argument("--layer_override", type=json.loads, default={},
                   help='{"k": {"j": {"<param>": value}}}: while training stage k, layer j (< k) is composed with these params')
    p.add_argument("--frozen_ckpt", type=json.loads, default={},
                   help='{"k": path}: frozen pre-stance policy for place stage k (default: its start checkpoint)')
    p.add_argument("--lead_in", type=json.loads, default={},
                   help='JSON {"<stage>": [[reward, params, steps, env], ...]} replacing that stage\'s lead-ins; '
                        '"released" means the stage\'s released reward/params after --params_override')
    a = p.parse_args()
    a.release, a.out = os.path.abspath(a.release), os.path.abspath(a.out)
    os.makedirs(a.out, exist_ok=True)
    plan = json.load(open(f"{a.release}/stage_plan.json"))
    shutil.copy(f"{a.release}/stage_plan.json", f"{a.out}/stage_plan.json")
    files = stage_files(a.release, len(plan))
    res_path = f"{a.out}/replay_result.json"
    res = json.load(open(res_path)) if os.path.exists(res_path) else {
        "release": a.release, "seed": os.environ.get("H2Q_SEED"), "budget": a.budget, "stages": []}

    def log(msg):
        line = f"[rerun] {time.strftime('%m-%d %H:%M', time.gmtime())} {msg}"
        print(line, flush=True)
        with open(f"{a.out}/replay.log", "a") as f:
            f.write(line + "\n")

    for k in range(len(res["stages"]), len(plan)):
        met, detail, step = train_stage(a, plan, files, k, log)
        res["stages"].append({"stage": plan[k]["name"], "met": met, "detail": detail, "last_ckpt_step": step})
        json.dump(res, open(res_path, "w"), indent=2)
        log(f"stage {k} {plan[k]['name']}: bar {'MET' if met else 'NOT MET'} ({detail}), last checkpoint {step}")
        if not met:
            res["status"] = f"failed at stage {k} {plan[k]['name']}"
            break
    else:
        res["status"] = "all stages met"
    json.dump(res, open(res_path, "w"), indent=2)
    log(res["status"])


if __name__ == "__main__":
    main()
