"""Embodiment manifest loader.

Everything the pipeline must know about a robot (VLM-facing descriptions,
logged metrics, metric->state mapping, behavior-line parsing, action layout)
lives in embodiments/<name>/manifest.yaml. Selected by env var
H2Q_EMBODIMENT (default: b1z1).
"""
import os
from types import SimpleNamespace

import yaml

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CACHE = {}


def current_name():
    return os.environ.get("H2Q_EMBODIMENT", "b1z1")


def manifest_path(name=None):
    return os.path.join(_REPO, "embodiments", name or current_name(), "manifest.yaml")


def load(name=None):
    name = name or current_name()
    if name in _CACHE:
        return _CACHE[name]
    path = manifest_path(name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"embodiment manifest not found: {path}")
    with open(path) as f:
        m = yaml.safe_load(f)
    e = SimpleNamespace(
        name=m["name"],
        raw=m,
        env_preamble=m["env_preamble"],
        variables=dict(m["variables"]),
        metrics=dict(m["metrics"]),
        metric_to_state={k: (v["state"], v["direction"]) for k, v in m["metric_to_state"].items()},
        engagement_metrics=set(m["engagement_metrics"]),
        condition_bands=m.get("condition_bands", {}),
        distance_metrics=set(m["distance_metrics"]),
        behavior_metric_regex={k: (v["pattern"], bool(v["percent"])) for k, v in m["behavior_metric_regex"].items()},
        reward_signature=list(m["reward_signature"]),
        reward_signature_text=m["reward_signature_text"],
        action_layout=dict(m.get("action_layout", {})),
        lockable_groups=dict(m.get("lockable_groups", {})),
    )
    _CACHE[name] = e
    return e


def filter_train_flags(cmd, name=None):
    """Drop the training-command flags the manifest lists under train_flags_off
    (e.g. b1z1_drawer trains without --stop_pick)."""
    off = {"--" + f for f in (load(name).raw.get("train_flags_off") or [])}
    return [a for a in cmd if a not in off]


def render_reward_signature_prompt(template, name=None):
    """Fill utils/prompts/reward_signature.txt placeholders from the manifest.
    The VLM-facing signature omits `params` (added post-hoc by Hook 6)."""
    e = load(name)
    lines = [l for l in e.reward_signature_text.split("\n")
             if l.strip() != "params: Dict[str, float],"]
    n = len([a for a in e.reward_signature if a["name"] != "params"])
    return (template.replace("<<REWARD_SIGNATURE>>", "\n".join(lines))
                    .replace("<<N_ARGS>>", str(n)))
