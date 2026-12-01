"""Fig. 4. Progress of each stage of one task per robot, with stage boundaries
and accepted VLM retunes.

Panels: B1Z1 pick-and-lift, G1 carry-and-place, CURI drawer. The training
logs are not in this repository. Pass their directories in
tools/local_logs.json under the key "plot_fig4", or the script stops.

    python tools/plot_fig4.py
"""
import glob
import json
import math
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_logs = os.path.join(ROOT, "tools", "local_logs.json")
if not os.path.isfile(_logs):
    raise SystemExit("training logs are not in this repository (tools/local_logs.json)")
_paths = json.load(open(_logs))["plot_fig4"]
def _p(key):
    return os.path.join(ROOT, _paths[key])
B1_LIFT = _p("b1z1_lift")
CURI_DRAWER = _p("curi_drawer")
G1_CARRY = {k: os.path.join(ROOT, v) for k, v in _paths["g1_carry"].items()}
# (step within the grasp stage, grasp rate). The stage's own log does not cover
# the whole stage, so these readings are supplied directly.
G1_GRASP = [(500, 0.0066), (1000, 0.0110), (1500, 0.0874), (2000, 0.4541),
            (2500, 0.6147), (7500, 0.7794), (12500, 0.8398)]
# Segment: (run, stage index, overrides).
RUNS = [
    ("B1Z1 pick-and-lift", [
        # Its behavior lines never print the base distance. The reward of this stage is
        # exactly exp(-2 d) - d, so the distance is recovered from the logged reward.
        (B1_LIFT, 0, {"reward_dir": "winner_iter00/winner_approach"}),
        (B1_LIFT, 1, {}), (B1_LIFT, 2, {}),
    ]),
    ("G1 carry-and-place", [
        (G1_CARRY["approach"], 0, {}),
        (G1_CARRY["grasp"], 1, {"points": G1_GRASP, "end": 17500, "retunes": False}),
        (G1_CARRY["carry"], 2, {}),
        (G1_CARRY["place"], 3, {}),
    ]),
    ("CURI open drawer", [(CURI_DRAWER, 0, {}), (CURI_DRAWER, 1, {}), (CURI_DRAWER, 2, {})]),
]
OUT = os.path.join(ROOT, "Demo2stage paper/figures/fig4_curves.pdf")
WRITE_EVERY = 100  # train_sample flushes the tracker on this interval
SMOOTH = 5  # running mean over this many readings; the caption states it

# [behavior] lines print some metrics as percents and some as means.
BEHAVIOR = {
    "arrived_base_obj_dis": (re.compile(r"arrived\[mean\]=([0-9.]+)"), 1.0),
    "grasp_rate": (re.compile(r"grasp_rate=([0-9.]+)%"), 0.01),
    "opened_rate": (re.compile(r"opened_rate=([0-9.]+)%"), 0.01),
    "lifted_rate": (re.compile(r"lifted_rate=([0-9.]+)%"), 0.01),
    "diag_frac_carried_ep": (re.compile(r"carried_ep=([0-9.]+)%"), 0.01),
    "placed_rate": (re.compile(r"placed_rate=([0-9.]+)%"), 0.01),
}
MOVE = "lift / open / carry"
LABELS = {
    "approach": "approach", "approach_cabinet": "approach", "approach_bottle": "approach",
    "reach_and_grasp": "grasp", "grasp_handle": "grasp", "grasp_bottle": "grasp",
    "lift": MOVE, "open_drawer": MOVE, "carry_bottle": MOVE,
    "place_bottle": "place",
}


def best_ids(lines):
    ids = {}
    for line in lines:
        m = re.search(r"Iteration (\d+): Best Generation ID: (\d+)", line)
        if m:
            ids[int(m.group(1))] = int(m.group(2))
    return ids


def stage_spans(lines):
    """Full-training (start, end) checkpoint step of each stage."""
    spans = {}
    iteration = None
    for line in lines:
        m = re.search(r"Iteration (\d+): Stage =", line)
        if m:
            iteration = int(m.group(1))
        if iteration is None:
            continue
        s = re.search(r"sub-iter 1/\d+ \((\d+) ->", line)
        if s and iteration not in spans:
            spans[iteration] = [int(s.group(1)), int(s.group(1))]
        d = re.search(r"sub-iter \d+ done; ckpt=agent_(\d+)\.pt", line)
        if d and iteration in spans:
            spans[iteration][1] = int(d.group(1))
    return spans


def accepted_retunes(lines):
    """(iteration, checkpoint step) of each retune that training actually used."""
    out = []
    iteration = None
    for i, line in enumerate(lines):
        m = re.search(r"Iteration (\d+): Stage =", line)
        if m:
            iteration = int(m.group(1))
        if "[refine_params] attempt" not in line or "succeeded" not in line:
            continue
        if "re-gate rejected" in "\n".join(lines[i:i + 8]):
            continue
        step = re.search(r"sub-iter \d+/\d+ \((\d+) ->", "\n".join(lines[i:i + 12]))
        if step and iteration is not None:
            out.append((iteration, int(step.group(1))))
    return out


def full_train_readings(run, stage_idx, metric):
    spec = BEHAVIOR.get(metric)
    if spec is None:
        return []
    rx, scale = spec
    logs = [n for n in sorted(os.listdir(run))
            if n.startswith(f"subiter_iter{stage_idx:02d}_") and n.endswith(".log")]
    vals = []
    for name in logs:
        for line in open(os.path.join(run, name), errors="ignore"):
            if "[behavior]" in line:
                m = rx.search(line)
                if m:
                    vals.append(float(m.group(1)) * scale)
    return vals


def distance_from_reward(run, subdir, temp=2.0, skip=400):
    """Invert r = exp(-temp d) - d. The first readings of each restarted process are the
    spawn distance, before the resumed policy acts, so they are dropped."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    out = []
    for name in sorted(glob.glob(os.path.join(run, subdir, "events.out.tfevents.*"))):
        acc = EventAccumulator(name, size_guidance={"scalars": 0})
        acc.Reload()
        ev = acc.Scalars("Reward / Instantaneous reward (mean)")
        for e in ev:
            if e.step < ev[0].step + skip:
                continue
            lo, hi = 0.0, 6.0
            for _ in range(50):
                mid = (lo + hi) / 2
                if math.exp(-temp * mid) - mid > e.value:
                    lo = mid
                else:
                    hi = mid
            out.append((e.step, (lo + hi) / 2))
    return out


def selection_readings(run, stage_idx, metric, resp):
    stats = os.path.join(run, f"stats_iter{stage_idx}_resp{resp}.json")
    hist = json.load(open(stats)).get("epoch_history", {}).get(metric, [])
    return [float(v) for v in hist]


def progress(ys, op, thr, d0, smooth=SMOOTH):
    """0 at the start, 1 at the bar. A distance starts from d0; a rate from 0."""
    if op == "<":
        p = [(d0 - y) / (d0 - thr) for y in ys]
    else:
        p = [y / thr for y in ys]
    return [sum(p[max(0, j - smooth + 1):j + 1]) / len(p[max(0, j - smooth + 1):j + 1])
            for j in range(len(p))]


def panel(ax, title, segments, colors):
    offset = 0
    prev_end = None
    for n, (run, i, opts) in enumerate(segments):
        stage = json.load(open(os.path.join(run, "stage_plan.json")))[i]
        lines = open(os.path.join(run, "eureka.log"), errors="ignore").read().splitlines()
        cond = stage["advance_condition"]
        full = full_train_readings(run, i, cond["metric"])
        # A distance stage starts where the selected reward's selection run started.
        sel = selection_readings(run, i, cond["metric"], best_ids(lines).get(i, 0))
        # A log cut off before the stage's sub-iter lines: train_full reads every 500 steps.
        start, end = stage_spans(lines).get(i, (0, 500 * len(full)))
        trial = 0
        smooth = SMOOTH
        if "points" in opts:
            xs = [s for s, _ in opts["points"]]
            ys = [v for _, v in opts["points"]]
            length = xs[-1]
            smooth = 1
        elif opts.get("reward_dir"):
            rec = distance_from_reward(run, opts["reward_dir"])
            trial = WRITE_EVERY * len(sel)
            xs = [(j + 1) * WRITE_EVERY for j in range(len(sel))]
            ys = list(sel)
            xs += [trial + s for s, _ in rec]
            ys += [d for _, d in rec]
            length = trial + end - start
        elif not full:
            # Not logged during full training: show the selected reward's selection run
            # and shade the rest of the stage.
            ys = sel
            xs = [(j + 1) * WRITE_EVERY for j in range(len(ys))]
            length = end - start
            ax.axvspan((offset + xs[-1]) / 1000, (offset + length) / 1000,
                       color="0.9", lw=0, label="distance not logged")
        else:
            # The selection run is the start of the stage: later stages resume full
            # training from its checkpoint. Approach full training restarts from scratch
            # but learns before its first reading, so its selection run shows the rise.
            if prev_end is not None and start > prev_end:
                trial = start - prev_end
            elif sel:
                trial = WRITE_EVERY * len(sel)
            xs = [(j + 1) * trial / len(sel) for j in range(len(sel))] if trial else []
            ys = sel if trial else []
            xs += [trial + (j + 1) * (end - start) / len(full) for j in range(len(full))]
            ys += full
            length = trial + end - start
        if ys:
            prog = progress(ys, cond["op"], float(cond["threshold"]), (sel or ys)[0], smooth)
            label = LABELS.get(stage["name"], stage["name"].replace("_", " "))
            ax.plot([(offset + x) / 1000 for x in xs], prog, color=colors[label], label=label)
        if opts.get("retunes", True):
            for iteration, step in accepted_retunes(lines):
                if iteration == i:
                    local = trial + min(max(0, step - start), end - start)
                    ax.plot((offset + local) / 1000, 0, marker="^", color="0.1", ms=4.5,
                            clip_on=False, zorder=5, label="retune")
        prev_end = opts.get("end", end)
        offset += length
        if n < len(segments) - 1:
            ax.axvline(offset / 1000, color="0.35", lw=0.6)
    ax.axhline(1.0, color="0.45", lw=0.7, ls="--", label="advance bar")
    ax.set_title(title)
    ax.set_xlabel("Training step (thousands)")


def main():
    missing = [p for p in (B1_LIFT, CURI_DRAWER, *G1_CARRY.values()) if not os.path.isdir(p)]
    if missing:
        raise SystemExit("training logs for Fig. 4 are not in this repository:\n  "
                         + "\n  ".join(missing))
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "pdf.fonttype": 42})
    colors = {"approach": "C0", "grasp": "C1", MOVE: "C2", "place": "C3"}
    fig, axes = plt.subplots(1, len(RUNS), figsize=(7.0, 2.1), sharey=True)
    for ax, (title, segments) in zip(axes, RUNS):
        panel(ax, title, segments, colors)
    axes[0].set_ylabel("Stage score / bar")
    axes[0].set_ylim(bottom=0)
    handles = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    order = [l for l in ("approach", "grasp", MOVE, "place", "advance bar", "retune")
             if l in handles]
    fig.legend([handles[l] for l in order], order, loc="upper center", ncol=len(order),
               fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
