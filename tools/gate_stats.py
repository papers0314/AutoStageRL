"""First-attempt reward-check rejections for the nine released policies.

Each release reward is matched to the run that wrote it. That run's
eureka.log is parsed. The log directories are not in this repository:
list them in tools/local_logs.json under "gate_stats".

params_knobs is reported apart from the others. It is a soft check: after
two tries a candidate can pass without tunable parameters.

    python tools/gate_stats.py
"""
import ast
import json
import os
import re
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_logs = os.path.join(ROOT, "tools", "local_logs.json")
if not os.path.isfile(_logs):
    raise SystemExit("training logs are not in this repository (tools/local_logs.json)")
RUNS = json.load(open(_logs))["gate_stats"]

SOFT = {"params_knobs"}
LINE = re.compile(
    r"\[gates\] choice (\d+) attempt (\d+): (PASSED|FAILED gates=(\[[^\]]*\])|no code block)"
)


def _event(kind, gates):
    if kind == "PASSED":
        return ("pass", [])
    if kind.startswith("FAILED"):
        return ("fail", list(ast.literal_eval(gates)))
    return ("fail", ["no_code"])


def parse_log(path):
    """One list of (attempt, kind, gates) per candidate.

    Choice ids restart at every stage. A second 'choice N attempt 0' while that
    choice is already open means the previous stage has finished, so every open
    candidate is closed first.
    """
    groups = []
    open_c = {}
    with open(path, errors="ignore") as f:
        for line in f:
            m = LINE.search(line)
            if not m:
                continue
            choice, attempt = int(m.group(1)), int(m.group(2))
            kind, names = _event(m.group(3), m.group(4))
            if attempt == 0 and choice in open_c:
                groups.extend(open_c[c] for c in sorted(open_c))
                open_c = {}
            open_c.setdefault(choice, []).append((attempt, kind, names))
    groups.extend(open_c[c] for c in sorted(open_c))
    return groups


def main():
    reject0 = defaultdict(int)
    pass_attempts = []
    n0 = 0
    never = 0
    per_run = []
    missing = []
    for cell, rels in RUNS.items():
        for rel in rels:
            path = os.path.join(ROOT, rel, "eureka.log")
            if not os.path.isfile(path):
                missing.append(rel)
                continue
            groups = parse_log(path)
            c0 = 0
            for g in groups:
                if not any(a == 0 for a, _k, _n in g):
                    continue
                n0 += 1
                c0 += 1
                for _a, _k, names in g:
                    if _a == 0 and _k == "fail":
                        for name in names:
                            reject0[name] += 1
                passed = [a for a, k, _n in g if k == "pass"]
                if passed:
                    pass_attempts.append(min(passed))
                else:
                    never += 1
            per_run.append((cell, rel, c0, len(groups)))
    lines = []
    lines.append(f"attempt-0 candidates: {n0}")
    lines.append(f"candidates that eventually passed: {len(pass_attempts)}")
    lines.append(f"candidates that never passed: {never}")
    if pass_attempts:
        lines.append(f"mean attempt index of the passing try: {sum(pass_attempts)/len(pass_attempts):.2f}")
    lines.append("")
    lines.append(f"{'gate':<32} {'attempt0 rejects':>16} {'rate':>8} {'note'}")
    for name, k in sorted(reject0.items(), key=lambda kv: -kv[1]):
        note = "soft" if name in SOFT else ""
        rate = 100.0 * k / n0 if n0 else 0
        lines.append(f"{name:<32} {k:>16} {rate:7.1f}% {note}")
    lines.append("")
    lines.append("logs:")
    for cell, rel, c0, groups in per_run:
        lines.append(f"  {cell:<14} {rel}  attempt0={c0} groups={groups}")
    if missing:
        lines.append("missing logs:")
        for m in missing:
            lines.append("  " + m)
    text = "\n".join(lines) + "\n"
    out = os.path.join(ROOT, "tools", "gate_stats_out.txt")
    with open(out, "w") as f:
        f.write(text)
    print(text, end="")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
