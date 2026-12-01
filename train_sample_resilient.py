"""Run train_sample.py, resuming from the last checkpoint after a CUDA/PhysX crash.

The G1 env can die with "illegal memory access" inside PhysX after long runs.
Retries only on that failure class;
any other non-zero exit is passed through so real bugs stay visible.
Stats from all attempts are merged so fitness sees the whole run.

H2Q_RESTART_EVERY=N (steps, multiple of the checkpoint interval, 500 unless H2Q_CKPT_INTERVAL; 0 = off)
also restarts the process after every N steps. Gripper-on-cube contact force and
physics time grow inside one PhysX process (0.3 to 7.8 s/step); a fresh
process starts clean. Planned restarts do not count against H2Q_MAX_RETRIES.
H2Q_MAX_RETRIES counts crashes in a row with no new checkpoint; a crash after progress
starts the count again, so a long run that crashes now and then still finishes.
The one-shot resume knobs (H2Q_RESUME_STD_MAX, H2Q_RESUME_STD_MIN, H2Q_RESUME_OBS_STD_MIN) apply to
the first attempt only, so later attempts keep the std/scaler they learned.
H2Q_ROLLBACK_AFTER=K (0 = off): after K crashes in a row at one checkpoint, that checkpoint is
renamed crashloop_agent_<N>.pt and training continues from the one before it (at most
H2Q_MAX_ROLLBACKS times, default 5). Some checkpoints crash PhysX on every seed.
H2Q_RESUME_OWN=1: start from the newest checkpoint already in this run's own dir (if past
--checkpoint) and keep the stats saved so far, e.g. after the machine went down.
"""
import json
import math
import os
import re
import subprocess
import sys
import time

MAX_RETRIES = int(os.environ.get("H2Q_MAX_RETRIES", "5"))
RESTART_EVERY = int(os.environ.get("H2Q_RESTART_EVERY", "0"))
ROLLBACK_AFTER = int(os.environ.get("H2Q_ROLLBACK_AFTER", "0"))
MAX_ROLLBACKS = int(os.environ.get("H2Q_MAX_ROLLBACKS", "5"))
ONE_SHOT_ENV = ("H2Q_RESUME_STD_MAX", "H2Q_RESUME_STD_MIN", "H2Q_RESUME_OBS_STD_MIN",
                "H2Q_RESUME_HEAD_RESET")
CRASH_PAT = re.compile(r"illegal memory access|CUDA error|carb\.gym\.plugin.*cuda error", re.I)


def arg_of(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def latest_checkpoint(root, by_step=False):
    """Newest agent_<N>.pt anywhere under the experiment dir (train_sample and
    train_full use different subdir layouts). by_step picks the highest N, which is
    only safe when root holds a single run's checkpoints."""
    best = (None, 0, -1.0)
    for dp, _, fns in os.walk(root or "."):
        for f in fns:
            m = re.match(r"agent_(\d+)\.pt$", f)
            if not m:
                continue
            fp = os.path.join(dp, f)
            key = (int(m.group(1)), os.path.getmtime(fp)) if by_step else (os.path.getmtime(fp),)
            if best[0] is None or key > best[2]:
                best = (fp, int(m.group(1)), key)
    return best[0], best[1]


def merge_stats(path, keep):
    if not keep or not os.path.isfile(path):
        return
    cur = json.load(open(path))
    eh = cur.get("epoch_history", {})
    for k, v in keep.items():
        eh[k] = v + eh.get(k, [])
    cur["epoch_history"] = eh
    cur["resumed_attempts"] = cur.get("resumed_attempts", 0) + 1
    json.dump(cur, open(path, "w"))


def main():
    argv = sys.argv[1:]
    here = os.path.dirname(os.path.abspath(__file__))
    script = "train_sample.py"
    if argv and argv[0].endswith(".py"):
        script, argv = argv[0], argv[1:]
    results_path = arg_of(argv, "--results_path")
    exp_dir = arg_of(argv, "--experiment_dir") or (os.path.dirname(results_path) if results_path else ".")
    _stage, _rid = arg_of(argv, "--stage_name"), arg_of(argv, "--response_id")
    own_dir = os.path.basename(script) == "train_sample.py" and _stage is not None and _rid is not None
    if own_dir:
        # parallel samples share exp_dir; resume only from this sample's own checkpoints
        exp_dir = os.path.join(exp_dir, f"sample_{_stage}_resp{_rid}")
    # train_full's --experiment_dir is the winner_iterNN dir of one run, so highest step is safe too
    by_step = own_dir or os.path.basename(script) == "train_full.py"
    total = int(arg_of(argv, "--timesteps", "20000"))
    done, keep, attempt = 0, {}, 0
    _ck0 = arg_of(argv, "--checkpoint")
    base_step = 0
    if _ck0:
        try:
            base_step = int(os.path.basename(_ck0).split("_")[-1].split(".")[0])
        except Exception:
            base_step = 0
    chunk_idx = 0
    rollbacks = 0
    if os.environ.get("H2Q_RESUME_OWN") == "1" and by_step:
        _, reached = latest_checkpoint(exp_dir, by_step=True)
        if reached > base_step:
            done = min(reached - base_step, total)
            if results_path and os.path.isfile(results_path):
                keep = json.load(open(results_path)).get("epoch_history", {})
            print(f"[resilient] H2Q_RESUME_OWN: continuing from own step {reached} ({done}/{total} done)", flush=True)
    while True:
        cur = list(argv)
        child_env = dict(os.environ)
        left = total - done
        # chunks end on absolute multiples of RESTART_EVERY, so a crash-resume realigns
        run_steps = min(RESTART_EVERY - (base_step + done) % RESTART_EVERY, left) if RESTART_EVERY > 0 else left
        cur[cur.index("--timesteps") + 1] = str(max(run_steps, 1))
        child_env["H2Q_STEP_OFFSET"] = str(base_step + done)
        # Checkpoints land on absolute multiples of the interval; a chunk ending off that grid
        # (e.g. 5125 with 500) would save nothing and read as "no progress".
        interval = int(os.environ.get("H2Q_CKPT_INTERVAL") or 500)
        chunk_end = base_step + done + max(run_steps, 1)
        if chunk_end % interval:
            child_env["H2Q_CKPT_INTERVAL"] = str(math.gcd(interval, chunk_end))
        if done > 0:
            ck, _ = latest_checkpoint(exp_dir, by_step=by_step)
            if ck is None:
                print("[resilient] no checkpoint to resume from; giving up", flush=True)
                return 1
            if "--resume" not in cur:
                cur.append("--resume")
            if "--checkpoint" in cur:
                cur[cur.index("--checkpoint") + 1] = ck
            else:
                cur += ["--checkpoint", ck]
            for k in ONE_SHOT_ENV:
                child_env[k] = ""
            # Every chunk reseeds from H2Q_SEED, so a crash replayed from the same checkpoint repeats.
            if attempt >= 3 or rollbacks:
                child_env["H2Q_SEED"] = str(int(os.environ.get("H2Q_SEED", "43")) + attempt + 1000 * rollbacks)
                print(f"[resilient] {attempt} crashes in a row at this checkpoint, {rollbacks} rollbacks; "
                      f"chunk seed {child_env['H2Q_SEED']}", flush=True)
            print(f"[resilient] attempt {attempt} chunk {chunk_idx} ({script}): resuming from {ck} "
                  f"for {run_steps} of {left} remaining steps", flush=True)
        t_start = time.time()
        p = subprocess.Popen([sys.executable, "-u", os.path.join(here, script)] + cur, env=child_env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        tail = []
        for line in p.stdout:
            sys.stdout.write(line)
            tail.append(line)
            del tail[:-400]
        rc = p.wait()
        # A segfault (rc < 0) often dies before the CUDA line is flushed. Same retry as a
        # logged illegal-memory access. A positive exit that is not that crash stays fatal.
        crashed = bool(CRASH_PAT.search("".join(tail))) or rc < 0
        _, reached = latest_checkpoint(exp_dir, by_step=by_step)
        new_done = max(reached - base_step, 0)
        clean = rc == 0 and not crashed
        if clean and (RESTART_EVERY <= 0 or new_done >= total):
            if results_path:
                merge_stats(results_path, keep)
            return 0
        if clean and new_done <= done:
            print(f"[resilient] planned restart made no checkpoint progress ({new_done}/{total}); stopping", flush=True)
            if results_path:
                merge_stats(results_path, keep)
            return 0
        if not clean and (not crashed or new_done >= total or attempt >= MAX_RETRIES):
            print(f"[resilient] not retrying (rc={rc}, attempt={attempt})", flush=True)
            return rc
        if results_path and os.path.isfile(results_path) and os.path.getmtime(results_path) >= t_start:
            try:
                keep = {k: keep.get(k, []) + v for k, v in json.load(open(results_path)).get("epoch_history", {}).items()}
            except Exception:
                pass
        progressed = new_done > done
        done = new_done
        chunk_idx += 1
        if clean:
            # MAX_RETRIES bounds consecutive crashes without a new checkpoint, not
            # crashes per block: G1 PhysX crashes are random and frequent.
            attempt = 0
            print(f"[resilient] planned restart: {done}/{total} steps done", flush=True)
        else:
            attempt = 1 if progressed else attempt + 1
            print(f"[resilient] PhysX/CUDA crash detected; {done} steps completed, retrying ({attempt}/{MAX_RETRIES})", flush=True)
            if ROLLBACK_AFTER > 0 and attempt >= ROLLBACK_AFTER and rollbacks < MAX_ROLLBACKS:
                ck, _ = latest_checkpoint(exp_dir, by_step=by_step)
                aside = os.path.join(os.path.dirname(ck), "crashloop_" + os.path.basename(ck))
                os.rename(ck, aside)
                _, reached = latest_checkpoint(exp_dir, by_step=by_step)
                if reached <= base_step:
                    os.rename(aside, ck)
                else:
                    rollbacks += 1
                    done, attempt = reached - base_step, 0
                    print(f"[resilient] rollback {rollbacks}/{MAX_ROLLBACKS}: {os.path.basename(ck)} set aside; "
                          f"continuing from step {reached}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
