"""
eureka.py — staged reward learning.

Hydra entry, outer iteration loop, sample generation, code extraction,
signature checks, subprocess training, log parsing, and feedback.
Each iteration writes one stage reward, checks it, trains the samples,
and trains the winner so the next stage can resume.
"""

import hydra
import numpy as np
import json
import logging
import matplotlib.pyplot as plt
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from llm_call import call_gemini_chat
from stats_loader import find_stats_path, load_stats_logs
from utils.misc_eureka import set_freest_gpu, block_until_training, candidate_execution_ok
from utils.file_utils_eureka import find_files_with_substring
from utils.extract_task_code import file_to_string
from stage_curriculum import find_winner_checkpoint, run_full_training_for_winner


_CFG_FREEZE_WRITTEN = []


def _save_winner_artifacts(workspace_dir, iter_idx, reward_filepath, winner_sample_idx=None):
    """Step 2: Save winner reward source + final refined params alongside checkpoint.

    After winner training (run_full_training_for_winner or chain_with_refinement)
    completes, copies the winning candidate's reward .py and the final params JSON
    into <workspace>/winner_iter{N:02d}/. These become the stable source for
    additive composition in subsequent iters (loaded via EUREKA_REWARD_PATHS).

    Sources:
      - reward source: the per-candidate reward file (already on disk in workspace_dir)
      - params: <workspace>/eureka_params.json (Hook 5 writes refinements here),
                falls back to per-candidate file if shared one doesn't exist.

    Targets:
      - <workspace>/winner_iter{N:02d}/eureka_reward.py
      - <workspace>/winner_iter{N:02d}/eureka_params.json
    """
    import shutil as _shutil
    winner_dir = os.path.join(workspace_dir, f"winner_iter{iter_idx:02d}")
    if not os.path.isdir(winner_dir):
        logging.warning(f"[step2] winner_iter{iter_idx:02d} dir not found at {winner_dir}; skipping artifact save")
        return
    # Copy reward source
    if reward_filepath and os.path.exists(reward_filepath):
        target_reward = os.path.join(winner_dir, "eureka_reward.py")
        try:
            _shutil.copy(reward_filepath, target_reward)
            logging.info(f"[step2] saved iter {iter_idx} winner reward -> {target_reward}")
        except Exception as _e:
            logging.warning(f"[step2] failed to copy reward source: {_e}")
    else:
        logging.warning(f"[step2] reward_filepath missing or invalid: {reward_filepath}")
    # Copy the refined params into winner_iter{N}/eureka_params.json.
    # The workspace file is the winner's refined schema (seeded from the
    # winning sample, then updated while that stage trains). Prefer it so
    # the refinement is kept. Fall back to the per-candidate file only if
    # the workspace file is missing.
    # Escalation applies only while a stage is training. A frozen stage keeps
    # the weights written for it.
    refined_params = None
    workspace_params = os.path.join(workspace_dir, "eureka_params.json")
    per_cand = (os.path.join(workspace_dir, f"eureka_params_resp{winner_sample_idx}.json")
                if winner_sample_idx is not None else None)
    _snap = (os.path.join(workspace_dir, f"iter{iter_idx}_written_resp{winner_sample_idx}.json")
             if winner_sample_idx is not None else None)
    if _snap and os.path.exists(_snap):
        per_cand = _snap  # per-iteration snapshot of the written values
    _freeze_written = True
    try:
        from hydra.core.hydra_config import HydraConfig  # noqa: F401
        import omegaconf as _oc  # noqa: F401
        _freeze_written = bool(_CFG_FREEZE_WRITTEN[0]) if _CFG_FREEZE_WRITTEN else True
    except Exception:
        pass
    if _freeze_written and per_cand and os.path.exists(per_cand):
        refined_params = per_cand
        logging.info(f"[step2] freezing stage at WRITTEN params {per_cand} "
                     f"(escalated values stay stage-scoped)")
    elif os.path.exists(workspace_params):
        refined_params = workspace_params
        logging.warning(f"[step2] FREEZE MISS: written-params snapshot absent; freezing "
                        f"ESCALATED workspace params from {workspace_params} -- "
                        f"stage-scoped escalation is leaking into the composition")
    elif per_cand and os.path.exists(per_cand):
        refined_params = per_cand
        logging.info(f"[step2] workspace params missing; falling back to per-candidate {per_cand}")
    if refined_params is None:
        refined_params = workspace_params
    target_params = os.path.join(winner_dir, "eureka_params.json")
    if os.path.exists(refined_params):
        try:
            _shutil.copy(refined_params, target_params)
            logging.info(f"[step2] saved iter {iter_idx} refined params -> {target_params}")
        except Exception as _e:
            logging.warning(f"[step2] failed to copy params: {_e}")
    else:
        logging.warning(f"[step2] no refined params at {refined_params}; winner saved without params artifact")


def _full_train_advance_met(workspace_dir, iter_idx, stage_cfg):
    """Whether the stage bar holds on the winner's full-training behavior lines.

    The 5000-step samples only pick the reward. The advance bar is read after
    full_max_iterations, from the sub-iter logs and, if present, the plain
    full-train log. No condition means the stage may continue. A missing or
    short series does not.
    """
    import glob
    from omegaconf import OmegaConf as _OC
    from eureka_extensions.auto_stages import compile_condition
    from eureka_extensions.micro_iter import _metric_history_from_log
    if stage_cfg is None:
        sc = {}
    elif isinstance(stage_cfg, dict):
        sc = stage_cfg
    else:
        sc = _OC.to_container(stage_cfg, resolve=True)
    cond = (sc or {}).get("advance_condition")
    if not cond:
        return True, "no advance_condition"
    logs = sorted(glob.glob(os.path.join(workspace_dir, f"subiter_iter{iter_idx:02d}_*.log")))
    full_log = os.path.join(workspace_dir, f"full_train_iter{iter_idx:02d}.log")
    if os.path.exists(full_log):
        logs.append(full_log)
    series = []
    for lp in logs:
        series.extend(_metric_history_from_log(lp, cond["metric"]))
    if len(series) < int(cond.get("sustain_readings", 1)):
        return False, (f"{cond['metric']} has {len(series)} readings after full training")
    met = compile_condition(cond)({cond["metric"]: series})
    return bool(met), (
        f"{cond['metric']} last={series[-1]:.4f} n={len(series)} "
        f"vs {cond['op']} {cond['threshold']} x{cond['sustain_readings']}")


def _build_reward_chain(workspace_dir, iter_idx, current_reward_path, current_params_path=None):
    """Step 3: Build cumulative reward + params chains for additive composition.

    For iter N, returns:
      reward_paths_str = "winner_iter00/eureka_reward.py,...,winner_iter{N-1}/eureka_reward.py,<current>"
      params_paths_str = "winner_iter00/eureka_params.json,...,winner_iter{N-1}/eureka_params.json,<current>"

    For iter 0, returns just the current paths (no previous winners exist).
    Missing previous winner artifacts are logged and skipped from the chain.
    """
    reward_chain = []
    params_chain = []
    for k in range(iter_idx):
        prev_reward = os.path.join(workspace_dir, f"winner_iter{k:02d}", "eureka_reward.py")
        prev_params = os.path.join(workspace_dir, f"winner_iter{k:02d}", "eureka_params.json")
        if os.path.exists(prev_reward):
            reward_chain.append(prev_reward)
            params_chain.append(prev_params if os.path.exists(prev_params) else "")
        else:
            logging.warning(f"[step3] expected previous winner artifact missing: {prev_reward}; skipping from chain")
    reward_chain.append(current_reward_path)
    params_chain.append(current_params_path or "")
    return ",".join(reward_chain), ",".join(params_chain)


def _resolve_prev_ckpt(workspace_dir, iter_idx, cfg, stage_cfg=None):
    """Resolve the previous-iter winner checkpoint for resume.

    Default: look for `winner_iter{iter_idx-1}/checkpoints/` in workspace.

    Resume override: when iter_idx == cfg.start_iter > 0 AND cfg.start_checkpoint
    is set, return that absolute path instead. Lets a run skip iters
    [0..start_iter-1] and start `start_iter` from a checkpoint produced
    elsewhere.

    Stage gating: if stage_cfg is provided and stage_cfg.resume_from_prev is
    falsey, returns None regardless of override (preserves stage curriculum
    behavior — e.g., a fresh-start stage stays fresh-start).
    """
    import os as _os
    if stage_cfg is not None and not getattr(stage_cfg, "resume_from_prev", True):
        return None
    _start_iter = int(cfg.get("start_iter", 0))
    _start_ckpt = cfg.get("start_checkpoint", None)
    if iter_idx == _start_iter and _start_iter > 0 and _start_ckpt:
        _abs = _os.path.abspath(str(_start_ckpt))
        if not _os.path.isfile(_abs):
            import logging as _lg
            _lg.warning(f"[resume] start_checkpoint not found: {_abs}; falling back")
        else:
            return _abs
    if iter_idx <= 0:
        return None
    return find_winner_checkpoint(workspace_dir, iter_idx - 1)


def _resolve_winner_resume_ckpt(workspace_dir, iter_idx, best_sample_idx, cfg, stage_cfg=None):
    """Resume the winner from its OWN sample-phase checkpoint when possible.

    The sample phase trains each candidate for cfg.max_iterations steps and
    saves checkpoints (train_sample.py records the final one in its stats
    JSON as 'sample_checkpoint'). Continuing the winner from that
    checkpoint turns the sample phase into the first max_iterations steps of
    real training instead of discarding it.

    Falls back to _resolve_prev_ckpt (prev-stage / start_checkpoint) when:
      - stage_cfg.resume_from_prev is false (fresh-start stage), or
      - no valid sample checkpoint is recorded/found.
    """
    import json as _json
    fallback = _resolve_prev_ckpt(workspace_dir, iter_idx, cfg, stage_cfg=stage_cfg)
    if stage_cfg is not None and not getattr(stage_cfg, "resume_from_prev", True):
        return fallback
    if best_sample_idx is None:
        return fallback
    stats_path = os.path.join(workspace_dir,
                              f"stats_iter{iter_idx}_resp{best_sample_idx}.json")
    try:
        with open(stats_path) as f:
            ckpt = _json.load(f).get("sample_checkpoint")
        if ckpt and os.path.isfile(ckpt):
            logging.info(f"[resume] iter {iter_idx} winner continues from its "
                         f"sample checkpoint: {ckpt}")
            return ckpt
        # A sample that crash-looped records no sample_checkpoint but still saved its policy.
        import glob as _glob
        found = _glob.glob(os.path.join(workspace_dir, f"sample_*_resp{best_sample_idx}",
                                        "checkpoints", "agent_*.pt"))
        found = [p for p in found if os.path.basename(p)[6:-3].isdigit()]
        if found:
            ckpt = max(found, key=lambda p: int(os.path.basename(p)[6:-3]))
            logging.warning(f"[resume] no sample_checkpoint in {stats_path}; iter {iter_idx} "
                            f"winner continues from its newest sample checkpoint: {ckpt}")
            return ckpt
        logging.warning(f"[resume] no valid sample_checkpoint in {stats_path}; "
                        f"falling back to {fallback}")
    except Exception as e:
        logging.warning(f"[resume] could not read {stats_path}: {e}; "
                        f"falling back to {fallback}")
    return fallback


EUREKA_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
from eureka_extensions.embodiment import render_reward_signature_prompt as _render_sig_prompt

# Header for LLM-generated reward files (original eureka.py prepends these inside the
# spliced env code; we put them in the standalone reward file).
# REWARD_HEADER is new, this version will output a .py file instead, so we need to add the imports ourselves
REWARD_HEADER = """from typing import Tuple, Dict
import math
import torch
from torch import Tensor

"""


def _ensure_params_in_signature(code):
    """Normalize compute_reward_eureka signature to canonical 27-arg form.

    Gemini frequently violates the signature template: wrong function name,
    reordered args, types changed (float -> torch.Tensor), missing params:
    Dict. Sometimes outputs bare statements with no function definition at
    all. This normalizer replaces the entire def line with the canonical
    signature, preserving only the function body.

    Pipeline correctness, not design steering: reward content unchanged,
    only the wrapper is fixed so @torch.jit.script compiles and the env
    can call positionally with all 27 args."""
    import re as _re
    from eureka_extensions.embodiment import load as _load_embodiment
    canonical = _load_embodiment().reward_signature_text

    # Strip self.attr references. Gemini sometimes writes self.curr_dist
    # despite this being a standalone function. Just sanitize.
    code = _re.sub(r"\bself\.([a-zA-Z_][a-zA-Z0-9_]*)", r"\1", code)

    # Strip leading imports/decorators that Gemini sometimes adds.
    # The PREAMBLE prepended by the loader already provides these; duplicates
    # cause @torch.jit.script to attempt decorating an import statement
    # (SyntaxError: cannot decorate non-function).
    lines = code.split("\n")
    while lines and lines[0].strip() and not lines[0].lstrip().startswith("def "):
        if (lines[0].lstrip().startswith("import ") or
            lines[0].lstrip().startswith("from ") or
            lines[0].lstrip().startswith("@") or
            lines[0].strip() == ""):
            lines.pop(0)
        else:
            break
    # Also drop any blank lines at the very top
    while lines and not lines[0].strip():
        lines.pop(0)
    code = "\n".join(lines)

    # Match any function def (regardless of name) and replace its sig.
    pattern = _re.compile(
        r"def\s+[a-zA-Z_][a-zA-Z0-9_]*\s*\([\s\S]*?\)\s*(?:->\s*[\s\S]*?)?\s*:",
        _re.MULTILINE,
    )
    new_code, n = pattern.subn(canonical, code, count=1)
    if n == 0:
        # Code has no function definition (bare statements). Wrap them as body.
        body_indented = _re.sub(r"^", "    ", code, flags=_re.MULTILINE)
        new_code = canonical + "\n" + body_indented
    return new_code

def _is_weight_name(name):
    """True if a variable name denotes a tunable weight or temperature.
    Catches both prefix (w_, temp_) and suffix (_weight, _temp) conventions.
    """
    n = name.lower()
    return (n.startswith("w_") or n.startswith("temp_")
            or n.endswith("_weight") or n.endswith("_temp"))


def _strip_weight_name(name):
    """Strip weight/temp affixes so the param-namer can re-add a clean kind prefix."""
    n = name
    for pre in ("w_", "temp_"):
        if n.startswith(pre):
            return n[len(pre):]
    for suf in ("_weight", "_temp"):
        if n.lower().endswith(suf):
            return n[: -len(suf)]
    return n


def _extract_params_from_hardcoded_reward(code):
    """Fixed Issue: rewrite a hardcoded LLM reward into params[...] form.

    Walks the AST of compute_reward_eureka, finds numeric literals in
    coefficient positions (multiplication, exp temperatures), replaces them
    with params["w_<varname>"] / params["temp_<varname>"] lookups, and adds
    `params: Dict[str, float]` as the 25th argument. Returns (new_code,
    extracted_schema, n_replacements).

    Skips structural literals: comparison thresholds (`< 0.05`), subscript
    indices (`actions[:, 6]`), masking constants (0.0, 0.5, 1.0). The signal
    that a literal IS a coefficient is its position as a Mult operand, optionally
    nested under a UnaryOp(USub) for negative coefficients.

    Names are derived from the enclosing assignment target so the VLM can
    reason about them in Hook 5 refinement (e.g. "policy hovers, increase
    w_grasp_reward"). Returns the original code unchanged if no candidates
    found or if the function definition can't be located.
    """
    import ast as _ast
    import re as _re
    try:
        tree = _ast.parse(code)
    except SyntaxError:
        return code, {}, 0
    parent_map = {}
    for parent in _ast.walk(tree):
        for child in _ast.iter_child_nodes(parent):
            parent_map[id(child)] = parent
    fn_def = None
    for node in tree.body:
        if isinstance(node, _ast.FunctionDef) and node.name == "compute_reward_eureka":
            fn_def = node
            break
    if fn_def is None:
        return code, {}, 0
    def _is_coeff(n):
        p = parent_map.get(id(n))
        if p is None:
            return False
        if isinstance(p, (_ast.Compare, _ast.Slice, _ast.Subscript)):
            return False
        if isinstance(p, _ast.Tuple):
            gp = parent_map.get(id(p))
            if isinstance(gp, _ast.Subscript):
                return False
        if isinstance(p, _ast.BinOp) and isinstance(p.op, _ast.Mult):
            return True
        if isinstance(p, _ast.UnaryOp) and isinstance(p.op, _ast.USub):
            gp = parent_map.get(id(p))
            if isinstance(gp, _ast.BinOp) and isinstance(gp.op, _ast.Mult):
                return True
            # A negative literal assigned to a w_* or temp_* name is a weight.
            if isinstance(gp, _ast.Assign):
                for t in gp.targets:
                    if isinstance(t, _ast.Name) and _is_weight_name(t.id):
                        return True
        # A literal assigned to a w_* or temp_* name is a weight.
        if isinstance(p, _ast.Assign):
            for t in p.targets:
                if isinstance(t, _ast.Name) and _is_weight_name(t.id):
                    return True
        return False
    def _in_exp(n):
        cur = parent_map.get(id(n))
        depth = 0
        while cur is not None and depth < 6:
            if isinstance(cur, _ast.Call):
                fn = cur.func
                if isinstance(fn, _ast.Attribute) and fn.attr == "exp":
                    return True
                if isinstance(fn, _ast.Name) and fn.id == "exp":
                    return True
            cur = parent_map.get(id(cur))
            depth += 1
        return False
    def _name_from_expr(node):
        """Extract a snake_case identifier from an AST expression.
        Returns None if no clean name available.
        """
        if isinstance(node, _ast.Name):
            return node.id
        if isinstance(node, _ast.Call) and node.args:
            inner = _name_from_expr(node.args[0])
            if inner:
                return inner
        if isinstance(node, _ast.Attribute) and isinstance(node.attr, str):
            return None
        if isinstance(node, _ast.UnaryOp):
            return _name_from_expr(node.operand)
        if isinstance(node, _ast.BinOp):
            for side in (node.left, node.right):
                inner = _name_from_expr(side)
                if inner:
                    return inner
        return None

    def _operand_name(n):
        """Find the variable that the literal `n` is multiplying.
        For `2.0 * base_approach`, returns "base_approach".
        For `torch.exp(-10.0 * dist_error)`, returns "dist_error".
        Returns None if no descriptive sibling name is found.
        """
        target = n
        p = parent_map.get(id(target))
        if isinstance(p, _ast.UnaryOp) and isinstance(p.op, _ast.USub):
            target = p
            p = parent_map.get(id(target))
        if not (isinstance(p, _ast.BinOp) and isinstance(p.op, _ast.Mult)):
            return None
        sibling = p.right if p.left is target else p.left
        return _name_from_expr(sibling)

    def _enclosing_name(n):
        # A literal assigned directly to a w_* or temp_* name uses that name
        # (strip the prefix so it is not doubled).
        p = parent_map.get(id(n))
        if isinstance(p, _ast.UnaryOp) and isinstance(p.op, _ast.USub):
            p = parent_map.get(id(p))
        if isinstance(p, _ast.Assign):
            for t in p.targets:
                if isinstance(t, _ast.Name) and _is_weight_name(t.id):
                    # Return name without prefix/suffix; kind ("w"/"temp") will re-add it
                    return _strip_weight_name(t.id)
        # Prefer the operand being multiplied (semantic name).
        op_name = _operand_name(n)
        if op_name is not None:
            return op_name
        # Fallback: walk up to enclosing assignment LHS.
        cur = parent_map.get(id(n))
        while cur is not None:
            if isinstance(cur, _ast.Assign):
                for t in cur.targets:
                    if isinstance(t, _ast.Name):
                        return t.id
                return None
            cur = parent_map.get(id(cur))
        return None
    replacements = []
    used = set()
    for n in _ast.walk(fn_def):
        if not isinstance(n, _ast.Constant) or not isinstance(n.value, (int, float)):
            continue
        if isinstance(n.value, bool):
            continue
        if n.value in (0.0, 0, 1.0, 1, 0.5, -1.0, -1):
            continue
        if not _is_coeff(n):
            continue
        var = _enclosing_name(n)
        if var is None:
            continue
        kind = "temp" if _in_exp(n) else "w"
        base = f"{kind}_{var}"
        name = base
        i = 2
        while name in used:
            name = f"{base}_{i}"
            i += 1
        used.add(name)
        replacements.append((n, name, float(n.value), kind, var))
    if not replacements:
        return code, {}, 0
    lines = code.split("\n")
    sorted_r = sorted(replacements, key=lambda r: (r[0].lineno, r[0].col_offset), reverse=True)
    schema = {}
    for n, pname, val, kind, var in sorted_r:
        idx = n.lineno - 1
        line = lines[idx]
        col = n.col_offset
        end = getattr(n, "end_col_offset", None)
        if end is None:
            m = _re.search(r"-?\d+\.?\d*", line[col:])
            if not m:
                continue
            end = col + m.end()
        lines[idx] = line[:col] + f'params["{pname}"]' + line[end:]
        if kind == "temp":
            # Temps are NOT tunable: lock min==max so the micro-iter cannot move them.
            # Cap at 10 -- in exp(-temp*dist), the grip happens at ~0.06m, so temp>~10
            # cliffs the reward to near-zero at the real grip distance (exp(-10*0.06)=0.55
            # vs exp(-100*0.06)=0.002). Gemini repeatedly sharpened temp to 100 and
            # collapsed the grasp; freezing temps removes that footgun. Weights stay tunable.
            _t = min(abs(val), 10.0)
            mn, mx = _t, _t
            # Store the capped value too, so the schema bounds stay consistent.
            val = _t
        else:
            # Schema max is 50x the written value so a retune can reach it.
            # Each individual move is still limited to 2x.
            SCHEMA_HEADROOM = 50.0
            mn, mx = 0.5 * val, SCHEMA_HEADROOM * val
            if val < 0:
                mn, mx = SCHEMA_HEADROOM * val, 0.5 * val
        schema[pname] = {"value": val, "min": mn, "max": mx,
                         "description": f"auto-extracted from {var} ({kind})"}
    out = "\n".join(lines)
    sig_re = _re.compile(
        r"(def\s+compute_reward_eureka\s*\([\s\S]*?min_base_obj_dis:\s*torch\.Tensor)(\s*,?\s*)\)",
        _re.MULTILINE,
    )
    out, k = sig_re.subn(r"\1,\n    params: Dict[str, float],\n)", out, count=1)
    if k == 0:
        sig_re2 = _re.compile(
            r"(def\s+compute_reward_eureka\s*\([\s\S]*?min_base_obj_dis[^)]*?)(\))",
            _re.MULTILINE,
        )
        out, k = sig_re2.subn(
            r"\1,\n    params: Dict[str, float],\n\2", out, count=1)
    return out, schema, len(replacements)


def _parse_unified_response(content):
    """Parse Gemini's JSON response with three fields: task_analysis, reward_function_code, params_schema.

    Returns:
        (task_analysis: str|None, reward_code: str|None, params_schema: dict|None)
        Any field that fails to parse returns None; caller handles fallback.
    """
    import json as _json
    import re as _re

    if not content:
        return None, None, None

    # Strip optional markdown fences
    text = content.strip()
    if text.startswith("```json"):
        text = text[len("```json"):].strip()
    elif text.startswith("```"):
        text = text[3:].strip()
    if text.endswith("```"):
        text = text[:-3].strip()

    # Strict JSON parse
    data = None
    try:
        data = _json.loads(text)
    except _json.JSONDecodeError:
        # Fallback: find the largest {...} block
        m = _re.search(r"\{[\s\S]*\}", text)
        if m:
            try:
                data = _json.loads(m.group(0))
            except _json.JSONDecodeError:
                pass

    if not isinstance(data, dict):
        return None, None, None

    task_analysis = data.get("task_analysis")
    reward_code = data.get("reward_function_code")
    params_schema = data.get("params_schema")

    # Type checks
    if task_analysis is not None and not isinstance(task_analysis, str):
        task_analysis = None
    if reward_code is not None and not isinstance(reward_code, str):
        reward_code = None
    if params_schema is not None and not isinstance(params_schema, dict):
        params_schema = None

    return task_analysis, reward_code, params_schema


@hydra.main(config_path="cfg", config_name="config", version_base="1.1")
def main(cfg):
    workspace_dir = Path.cwd()
    # Make workspace_dir discoverable to validation.py's gate-side params lookup.
    # Gates run in the same process; setting env once per run is sufficient.
    os.environ["EUREKA_WORKSPACE_DIR"] = str(workspace_dir)
    from eureka_extensions.embodiment import load as _load_emb
    _emb = _load_emb()
    if not str(cfg.env.task).startswith(_emb.raw.get("task_name", "")):
        raise RuntimeError(f"embodiment/task mismatch: H2Q_EMBODIMENT={_emb.name} (task {_emb.raw.get('task_name')}) but cfg.env.task={cfg.env.task}")
    logging.info(f"[embodiment] {_emb.name} task={cfg.env.task}")
    logging.info(f"Workspace: {workspace_dir}")
    logging.info(f"Samples round-robin across {max(int(getattr(cfg, 'num_gpus', 1)), 1)} GPU(s); "
                 f"winner training on cuda:{int(cfg.get('train_gpu', 0) or 0)}")
    logging.info(f"Project Root: {EUREKA_ROOT_DIR}")

    # API key check
    if not os.environ.get("REPLICATE_API_TOKEN"):
        logging.error("REPLICATE_API_TOKEN is not set.")
        return

    # A requested video with no file is a configuration error. Do not continue
    # as a text-only run.
    if not cfg.get("human_video") and cfg.env.get("human_video"):
        cfg.human_video = cfg.env.human_video
    _hv = cfg.get("human_video")
    if _hv and not str(_hv).startswith(("http://", "https://")) and not os.path.isabs(str(_hv)):
        cfg.human_video = os.path.join(EUREKA_ROOT_DIR, str(_hv))
    _plan_text = cfg.vlm.get("plan_text")
    _plan_needs_video = (cfg.vlm.get("use_auto_stages", False) and not _plan_text
                         and not os.path.exists(os.path.join(workspace_dir, "stage_plan.json")))
    if (cfg.vlm.use_video or _plan_needs_video) and not cfg.get("human_video"):
        logging.error(
            f"no demo video for env {cfg.env.env_name}: set human_video=<url or path> "
            f"(the stage plan and vlm.use_video read it). Aborting."
        )
        return
    logging.info(f"[vlm] demo video: {cfg.get('human_video')}")

    task = cfg.env.task
    task_description = cfg.env.description

    # Pipeline Fix A: when iter-0 video is the task source, do not pass
    # the redundant YAML task description text. The VLM grounds its task
    # understanding in the video frames; this scaffold tells it to do so.
    # Avoids contradictory inputs (vague text + actual video) and keeps
    # the methodology principle: minimal human textual intervention.
    if cfg.vlm.use_video and cfg.get("human_video"):
        task_description = (
            "Watch the attached demonstration video frames and design a "
            "reward function for the robot to perform the same task. "
            "Use the environment variables to express your reward."
        )
        logging.info("[vlm] Pipeline Fix A: video-grounded task description")
    suffix = cfg.suffix
    model = cfg.model
    logging.info(f"Using LLM: {model}")
    logging.info(f"Task: {task}")
    logging.info(f"Task description: {task_description}")

    # One sample: ask for a reward, check it, and train it.
    def get_function_signature(code_string):
        import ast
        module = ast.parse(code_string)
        func_defs = [n for n in module.body if isinstance(n, ast.FunctionDef)]
        if not func_defs:
            raise ValueError("No function definition found")
        return func_defs[0].name, [arg.arg for arg in func_defs[0].args.args]

    # Env variables are documented in auto_stages.VARIABLE_MANIFEST,
    # injected per-stage by refresh_messages_for_stage. We no longer dump
    # the entire env source file (1000+ lines of asset loading + init code
    # that diluted the prompt).
    task_obs_code_string = __import__("eureka_extensions.embodiment", fromlist=["load"]).load().raw["obs_summary"]

    # Load prompts- identical to the orignal Eureka
    prompt_dir = os.path.join(EUREKA_ROOT_DIR, "utils", "prompts")
    initial_system           = file_to_string(f'{prompt_dir}/initial_system.txt')
    code_output_tip          = file_to_string(f'{prompt_dir}/code_output_tip.txt')
    code_feedback            = file_to_string(f'{prompt_dir}/code_feedback.txt')
    initial_user             = file_to_string(f'{prompt_dir}/initial_user.txt')
    reward_signature         = _render_sig_prompt(file_to_string(f'{prompt_dir}/reward_signature.txt'))
    policy_feedback          = file_to_string(f'{prompt_dir}/policy_feedback.txt')
    execution_error_feedback = file_to_string(f'{prompt_dir}/execution_error_feedback.txt')

    initial_system = initial_system.format(task_reward_signature_string=reward_signature) + code_output_tip
    initial_user   = initial_user.format(task_obs_code_string=task_obs_code_string,
                                         task_description=task_description)

    messages = [
        {"role": "system", "content": initial_system},
        {"role": "user",   "content": initial_user},
    ]

    DUMMY_FAILURE = -10000.
    max_successes = []
    max_successes_reward_correlation = []
    execute_rates = []
    best_code_paths = []
    max_success_overall = DUMMY_FAILURE
    max_success_reward_correlation_overall = DUMMY_FAILURE
    max_reward_code_path = None

    # ============================================================
    # Outer loop. Each flag under cfg.vlm can be turned off.
    # ============================================================
    # Stage plan from the demonstration, before reward generation.
    _auto_prompt_arts = None
    if cfg.vlm.get("use_auto_stages", False):
        try:
            from eureka_extensions.auto_stages import (
                validate_stage_plan, plan_to_stages, assemble_stage_prompts,
                VARIABLE_MANIFEST, clip_plan_thresholds)
            from eureka_extensions.auto_stages import (
                render_stage_plan_instruction, ENV_PREAMBLE)
            from eureka_extensions.micro_iter import prepare_iter0_video_frames
            import json as _json, re as _re2
            from omegaconf import OmegaConf
            _plan_path = os.path.join(workspace_dir, "stage_plan.json")
            if os.path.exists(_plan_path):
                with open(_plan_path) as _f:
                    _plan = _json.load(_f)
                _plan = clip_plan_thresholds(_plan)
                logging.info(f"[auto_stages] loaded cached plan ({len(_plan)} stages)")
                # a cached plan predates manifest edits (condition_bands, metrics)
                _ok, _errs = validate_stage_plan(_plan)
                if not _ok and cfg.vlm.get("skip_cached_plan_validation", False):
                    logging.warning(f"[auto_stages] cached plan {_plan_path} fails validation; "
                                    f"running it unchanged (skip_cached_plan_validation): {_errs}")
                elif not _ok:
                    logging.error(f"[auto_stages] cached plan {_plan_path} fails validation; "
                                  f"fix or delete it: {_errs}")
                    return
            else:
                _frames = None if _plan_text else prepare_iter0_video_frames(
                    cfg.human_video, cfg.vlm.num_video_frames, workspace_dir)
                _vars_block = ("ENVIRONMENT VARIABLES available for reward design:\n"
                               + "\n".join(f"    {k}: {v}"
                                            for k, v in sorted(VARIABLE_MANIFEST.items())))
                from eureka_extensions.validation import CONDITION_BANDS as _CB
                _bl = ["ATTAINABLE THRESHOLD RANGES (advance_conditions outside these are auto-rejected):"]
                for _mname, _band in (_CB or {}).items():
                    _parts = []
                    if _band.get("min_threshold") is not None:
                        _parts.append(f"'<' thresholds must be >= {_band['min_threshold']}")
                    if _band.get("max_threshold") is not None:
                        _parts.append(f"'>' thresholds must be <= {_band['max_threshold']}")
                    if _band.get("note"):
                        _parts.append(str(_band["note"]))
                    _bl.append(f"- {_mname}: " + "; ".join(_parts))
                _bands_block = "\n".join(_bl)
                _source = ("a human demonstration video.\n" if not _plan_text else
                           f"a one-line task description (no video is available).\nTASK: {_plan_text}\n")
                _base_prompt = (
                    "You are designing a staged training curriculum for a robot, "
                    "based on " + _source + ENV_PREAMBLE + "\n"
                    + _vars_block + "\n" + _bands_block + "\n" + render_stage_plan_instruction()
                    + "\n\nReturn ONLY a JSON object: {\"task_analysis\": \"...\", "
                      "\"stage_plan\": [...]}. No fences, no commentary.")
                _plan, _err_feedback = None, ""
                _all_errs = []
                # Algorithm 1 returns a bad plan until it is valid. The bound
                # below only stops a model that never complies.
                _attempt = 0
                while _plan is None and _attempt < 30:
                    # API failures retry here and do not count as plan-validation attempts.
                    _resp = None
                    for _api_try in range(5):
                        try:
                            _resp = call_gemini_chat(
                                messages=[{"role": "user", "content": _base_prompt + _err_feedback}],
                                model=model, n=1, temperature=cfg.temperature,
                                image_urls=_frames)
                            break
                        except Exception as _api_e:
                            logging.warning(f"[auto_stages] pre-pass API attempt "
                                            f"{_api_try+1}/5 failed: {_api_e}; retrying in 30s")
                            time.sleep(30)
                    if _resp is None:
                        raise RuntimeError("pre-pass: Gemini unreachable after 5 attempts")
                    _text = _resp["choices"][0]["message"]["content"]
                    try:
                        _data = _json.loads(_text.strip())
                    except Exception:
                        _m = _re2.search(r"\{[\s\S]*\}", _text)
                        _data = _json.loads(_m.group(0)) if _m else {}
                    _cand = _data.get("stage_plan")
                    _cand = clip_plan_thresholds(_cand)
                    _ok, _errs = validate_stage_plan(_cand)
                    if _ok:
                        _plan = _cand
                        _ta = _data.get("task_analysis", "")
                        if cfg.vlm.use_task_analysis_caching and _ta:
                            with open(os.path.join(workspace_dir,
                                                   "iter0_task_analysis.txt"), "w") as _f:
                                _f.write(_ta)
                        break
                    logging.warning(f"[auto_stages] attempt {_attempt}: invalid plan: {_errs}")
                    _all_errs = list(dict.fromkeys(_all_errs + _errs))
                    _err_feedback = ("\n\nYour previous stage_plans were INVALID. ALL of the "
                                     "following constraints have been violated across your attempts; "
                                     "your next plan must satisfy EVERY one simultaneously (a fix for "
                                     "one must not reintroduce another):\n- " + "\n- ".join(_all_errs)
                                     + "\nReturn the corrected JSON.")
                    _attempt += 1
                if _plan is None:
                    logging.error("[auto_stages] no valid stage_plan after retries; aborting "
                                  "(no silent fallback -- a failed plan must stop the run)")
                    return
                with open(_plan_path, "w") as _f:
                    _json.dump(_plan, _f, indent=2)
            if cfg.get("plan_only", False):
                logging.info(f"[auto_stages] plan_only: wrote {_plan_path}; stopping before reward generation")
                return
            _mapped = plan_to_stages(_plan)
            cfg.stages = OmegaConf.create(_mapped)
            cfg.iteration = len(_mapped)
            _auto_prompt_arts = assemble_stage_prompts(_plan)
            from eureka_extensions import micro_iter as _mi
            _mi.STAGE_REFINE_GUIDANCE = {a["name"]: a["refine_guidance"]
                                         for a in _auto_prompt_arts}
            logging.info(f"[auto_stages] curriculum: {[m['name'] for m in _mapped]}; "
                         f"iteration={cfg.iteration}")
        except Exception as _e:
            logging.error(f"[auto_stages] pre-pass failed: {type(_e).__name__}: {_e}; aborting")
            return

    if cfg.vlm.get("use_scaffold_stage_text", False) and not cfg.vlm.get("use_auto_stages", False) \
            and len(cfg.stages) == 0:
        cfg.stages = cfg.eureka_scaffold_stages
        logging.info(f"[scaffold] human stages: {[s.name for s in cfg.stages]}")

    _CFG_FREEZE_WRITTEN.clear()
    _CFG_FREEZE_WRITTEN.append(bool(cfg.vlm.get("freeze_written_params", True)))
    logging.info(f"[step2] freeze_written_params={_CFG_FREEZE_WRITTEN[0]}")

    for iter_idx in range(int(cfg.get('start_iter', 0)), cfg.iteration):
        # This iteration's stage. Each stage has its own settings.
        stage_cfg = cfg.stages[iter_idx] if iter_idx < len(cfg.stages) else None
        stage_name = stage_cfg.name if stage_cfg else f"iter_{iter_idx}"
        logging.info(f"Iteration {iter_idx}: Stage = {stage_name}")
        # Place skill: the previous winner (carry) is frozen up to the auto-carry goal stance and
        # this stage trains the policy that acts from there (envs/g1d1_carry H2Q_FROZEN_POLICY).
        # Set in this process so samples, Path B sub-iters and the video subprocess inherit it.
        # H2Q_PLACE_SKILL=0 trains one policy end to end instead.
        os.environ.pop("H2Q_FROZEN_POLICY", None)
        if stage_cfg is not None and os.environ.get("H2Q_AUTO_CARRY") == "1" \
                and os.environ.get("H2Q_PLACE_SKILL", "1") == "1":
            try:
                from omegaconf import OmegaConf as _OCp
                from eureka_extensions.validation import _place_gates_apply
                if _place_gates_apply(_OCp.to_container(stage_cfg, resolve=True)):
                    _frozen_ckpt = _resolve_prev_ckpt(workspace_dir, iter_idx, cfg, stage_cfg=stage_cfg)
                    if _frozen_ckpt:
                        os.environ["H2Q_FROZEN_POLICY"] = _frozen_ckpt
                        logging.info(f"[place_skill] iter {iter_idx}: frozen policy before the goal stance: {_frozen_ckpt}")
                    else:
                        logging.warning(f"[place_skill] iter {iter_idx}: no previous checkpoint; one policy end to end")
            except Exception as _e:
                logging.warning(f"[place_skill] setup failed; one policy end to end: {_e}")
        # VLM_feature_1_VIDEO: Extract frames in human video send to VLM as instruction 
        # (note: only runs in iter 0-navigation, the beginning of the task)
        image_urls_for_iter = None
        if cfg.vlm.use_video and iter_idx == 0 and cfg.get("human_video"):
            try:
                from eureka_extensions.micro_iter import prepare_iter0_video_frames
                image_urls_for_iter = prepare_iter0_video_frames(
                    cfg.human_video, cfg.vlm.num_video_frames, workspace_dir)
                logging.info(f"[vlm] iter 0 video: {len(image_urls_for_iter)} frames uploaded")
            except Exception as _e:
                logging.warning(f"[vlm] video upload failed; falling back to text-only: {_e}")
                image_urls_for_iter = None
        # JSON output instructions are appended after the stage-prompt rebuild,
        # so a stage-specific user prompt does not drop them.
        # Later iterations get a stage-specific system prompt. Navigation and
        # manipulation ask for different reward priorities.
        # When rewards compose additively, iteration 0 is the first stage and
        # needs that prompt too. Otherwise iteration 0 keeps the generic prompt.
        _additive_for_stage = cfg.vlm.get("use_additive_composition", False)
        _stage_prompt_iter_min = 0 if _additive_for_stage else 1
        if cfg.vlm.use_stage_prompts and iter_idx >= _stage_prompt_iter_min and stage_cfg:
            try:
                # In additive mode, drop earlier turns when entering a new stage.
                # The previous iteration's reward would otherwise appear as an
                # assistant turn and leak that stage's code into this one.
                _additive = cfg.vlm.get("use_additive_composition", False)
                if _additive and len(messages) > 2:
                    messages = messages[:2]  # keep only system+user, drop prev turns
                    logging.info(f"[stage-prompt] additive mode: cleared sliding window for stage {stage_cfg.name}")
                # In additive mode, rebuild the user prompt with this stage's description.
                if _additive:
                    try:
                        _stage_task_desc = str(stage_cfg.description)  # from the VLM plan
                        _new_user = initial_user.replace(task_description, _stage_task_desc) if task_description in initial_user else initial_user
                        messages = list(messages)
                        messages[1] = {"role": "user", "content": _new_user}
                        logging.info(f"[stage-prompt] additive mode: rebuilt user prompt for stage {stage_cfg.name}")
                    except Exception as _e:
                        logging.warning(f"[stage-prompt] failed to rebuild user prompt: {_e}")
                if _auto_prompt_arts is not None:
                    # Per-stage prompts come from the assembler. There is no
                    # hand-written prompt for a stage name the plan invented.
                    _art = _auto_prompt_arts[iter_idx]
                    _sys = initial_system + _art["addendum"] + "\n\n" + _art["obs_doc"]
                    _usr = (initial_user.replace(task_description, stage_cfg.description)
                            if task_description in initial_user else initial_user)
                    messages = [{"role": "system", "content": _sys},
                                {"role": "user", "content": _usr}]
                    logging.info(f"[auto_stages] assembled prompts for {stage_cfg.name}")
                else:
                    raise RuntimeError("auto-stages branch: manual stage prompts removed; "
                                       "set vlm.use_auto_stages=true")
            except Exception as _e:
                logging.warning(f"[vlm] stage prompt refresh failed: {_e}")
        # Eureka baseline with a human scaffold: name the current stage in the request.
        # Earlier rounds' stage notes are stripped so only the current one is visible.
        if cfg.vlm.get("use_scaffold_stage_text", False) and stage_cfg is not None \
                and not cfg.vlm.use_stage_prompts:
            _mark = "\n\nCURRENT STAGE"
            messages = [dict(m, content=m["content"].split(_mark)[0]) if m["role"] == "user" else m
                        for m in messages]
            _note = (f"{_mark} ({iter_idx + 1} of {len(cfg.stages)}): {stage_cfg.name}. "
                     f"{str(stage_cfg.description).strip()} Write the reward for this stage.")
            if iter_idx > 0 and stage_cfg.resume_from_prev:
                _note += " Training continues from the previous stage's policy."
            messages[-1] = dict(messages[-1], content=messages[-1]["content"] + _note)
            logging.info(f"[scaffold] stage text for {stage_cfg.name}: {_note.strip()}")
        # Append the JSON output instructions after the stage prompt is rebuilt.
        # Rebuilding the user message would otherwise drop them.
        if cfg.vlm.use_task_analysis_caching:
            json_instruction = (
                "\n\nOUTPUT FORMAT - IMPORTANT:\n"
                "Return a single JSON object with EXACTLY two fields:\n"
                "  \"task_analysis\": Plain-English description of the task ONLY.\n"
                "    Cover (1) overall goal, (2) sub-goals or phases, (3) success criteria.\n"
                "    Do NOT include reward function design choices, penalty values,\n"
                "    weight magnitudes, formulas, or any other implementation details.\n"
                "    Implementation details belong ONLY in reward_function_code.\n"
                "  \"reward_function_code\": Python code as a JSON-encoded string.\n"
                "    Same signature/rules as a normal reward function. Use \\n for newlines\n"
                "    and \\\" for quotes inside the code string.\n"
                "    Write hardcoded numeric coefficients normally (e.g., 2.0 * exp(-20.0 * d)).\n"
                "    The system will auto-parameterize them post-response — you do not need\n"
                "    to declare params or use params[\"...\"] yourself.\n"
                "    When a component weight is assigned to a named variable, name it with a\n"
                "    w_ prefix (e.g. w_reach, w_grasp) so it is recognized as tunable.\n"
                "Output ONLY the JSON object. No ```json fences. No commentary.\n"
            )
            messages = list(messages)
            messages[-1] = {
                "role": messages[-1]["role"],
                "content": messages[-1]["content"] + json_instruction,
            }
            logging.info("[stage-prompt] JSON output instruction appended after stage prompt refresh")
        # VLM_feature_6_CACHE_INJECT (so it rmbs)
        if cfg.vlm.use_task_analysis_caching and iter_idx > 0:
            _ta_path = os.path.join(workspace_dir, "iter0_task_analysis.txt")
            if os.path.exists(_ta_path):
                try:
                    with open(_ta_path) as _f: _cached_ta = _f.read().strip()
                    if _cached_ta:
                        _refinement_block = (
                            "\n\nREFINEMENT CONTEXT - You previously analyzed the demonstration "
                            "video as follows (no need to re-watch):\n" + _cached_ta
                        )
                        messages = list(messages)
                        messages[0] = {
                            "role": messages[0]["role"],
                            "content": messages[0]["content"] + _refinement_block,
                        }
                        logging.info(f"[vlm] iter {iter_idx}: injected cached task_analysis ({len(_cached_ta)} chars)")
                except Exception as _e:
                    logging.warning(f"[vlm] cache injection failed: {_e}")
            else:
                logging.warning(f"[vlm] iter {iter_idx}: cache file not found at {_ta_path}")

                # VLM_feature_3_GATES: Regex pattern checks, if the generated code contains known bad patterns, 
                # like progress_vel which causes overshoot, we ask the LLM to fix it before training
        gates_active = cfg.vlm.use_gates
        if gates_active:
            try:
                from eureka_extensions.validation import generate_with_gates_and_retry
                gates_fn = generate_with_gates_and_retry
                # Per-stage gate context: the generic gates and the stage's variables.
                from eureka_extensions import validation as _Vmod
                if _auto_prompt_arts is not None:
                    from omegaconf import OmegaConf as _OC
                    import json as _json
                    _init_path = os.path.join(workspace_dir, "initial_values.json")
                    if os.path.exists(_init_path):
                        with open(_init_path) as _f:
                            _initials = _json.load(_f)
                    else:
                        _initials = dict(_emb.raw.get("gate_model", {}).get("initial_values")
                                         or {"base_obj_dis": 2.0, "curr_dist": 1.7,
                                             "curr_height": 0.003,
                                             "lifted_success_threshold": 0.35})
                        with open(_init_path, "w") as _f:
                            _json.dump(_initials, _f, indent=2)
                    _stage_plain = _OC.to_container(cfg.stages[iter_idx], resolve=True)
                    with open(os.path.join(workspace_dir, "stage_plan.json")) as _f:
                        _full_plan = _json.load(_f)
                    _Vmod.AUTO_STAGE_CONTEXT = {"stage": _stage_plain,
                                                "initials": _initials,
                                                "plan": _full_plan,
                                                "stage_idx": iter_idx}
                elif os.environ.get("H2Q_GATE_PLAN"):
                    # Eureka + gates baseline: one whole-task stage gives the gates their
                    # context; every Eureka round is gated against it.
                    import json as _json
                    with open(os.environ["H2Q_GATE_PLAN"]) as _f:
                        _gplan = _json.load(_f)
                    _init_path = os.path.join(workspace_dir, "initial_values.json")
                    if os.path.exists(_init_path):
                        with open(_init_path) as _f:
                            _initials = _json.load(_f)
                    else:
                        _initials = dict(_emb.raw.get("gate_model", {}).get("initial_values")
                                         or {"base_obj_dis": 2.0, "curr_dist": 1.7,
                                             "curr_height": 0.003,
                                             "lifted_success_threshold": 0.35})
                        with open(_init_path, "w") as _f:
                            _json.dump(_initials, _f, indent=2)
                    _Vmod.AUTO_STAGE_CONTEXT = {"stage": _gplan[0], "initials": _initials,
                                                "plan": _gplan, "stage_idx": 0}
                else:
                    _Vmod.AUTO_STAGE_CONTEXT = None
            except Exception as _e:
                logging.warning(f"[vlm] gates import failed; disabling: {_e}")
                gates_active = False

        # Generate samples
        responses = []
        total_samples = 0
        chunk_size = cfg.sample
        logging.info(f"Iteration {iter_idx}: Generating {cfg.sample} samples with {model}")

        # Generates N reward function candidates per iteration. Using gemini instead here
        while total_samples < cfg.sample:
            response_cur = None
            for attempt in range(1000):
                try:
                    # Model call. The response shape matches a chat completion.
                    if gates_active:
                        response_cur = gates_fn(
                            messages=messages, model=model, n=chunk_size, temperature=cfg.temperature,
                            image_urls=image_urls_for_iter,
                            max_retries=cfg.vlm.gate_max_retries,
                            stage_name=stage_name,
                            additive=cfg.vlm.get("use_additive_composition", False),
                        )
                    else:
                        response_cur = call_gemini_chat(
                            messages=messages, model=model, n=chunk_size, temperature=cfg.temperature,
                            image_urls=image_urls_for_iter,  # VLM_HOOK_1_VIDEO
                        )
                    total_samples += chunk_size
                    break
                except Exception as e:
                    if "no candidate passed" in str(e):
                        logging.error(f"[vlm] {e}")
                        return
                    if attempt >= 10:
                        chunk_size = max(int(chunk_size / 2), 1)
                        logging.info(f"Reduced chunk size to {chunk_size}")
                    import traceback as _tb
                    logging.info(f"Attempt {attempt+1} failed: {e}\n{_tb.format_exc()}")
                    time.sleep(1)
            if response_cur is None:
                logging.error("Too many failed attempts; aborting.")
                return
            responses.extend(response_cur["choices"])
            prompt_tokens = response_cur["usage"]["prompt_tokens"]
            total_completion_token = response_cur["usage"]["completion_tokens"]
            total_token = response_cur["usage"]["total_tokens"]

        # VLM_feature_6
        _ta_to_cache = None
        _ps_to_cache = None
        _ps_per_candidate = {}  # per-candidate schemas: {response_id: schema}
        if cfg.vlm.use_task_analysis_caching:
            for _i, _resp in enumerate(responses):
                _content = _resp["message"]["content"]
                _ta, _rc, _ps = _parse_unified_response(_content)
                if _rc:
                    # Strip markdown fences from _rc BEFORE extractor: Gemini sometimes
                    # wraps the reward_function_code field's string in ```python ... ```
                    # which breaks ast.parse() in the extractor.
                    _rc_stripped = _rc.strip()
                    for _fence in ("```python", "```py", "```"):
                        if _rc_stripped.startswith(_fence):
                            _rc_stripped = _rc_stripped[len(_fence):].lstrip()
                    if _rc_stripped.endswith("```"):
                        _rc_stripped = _rc_stripped[:-3].rstrip()
                    _rc = _rc_stripped
                    # (Hook 5): always auto-extract params from hardcoded reward.
                    _rc_extracted, _extracted_schema, _n_repl = _extract_params_from_hardcoded_reward(_rc)
                    if _n_repl > 0:
                        _rc = _rc_extracted
                        _ps = _extracted_schema
                        logging.info(f"[vlm] iter {iter_idx} sample {_i}: auto-extracted {_n_repl} params from hardcoded reward")
                    # Critical: env passes 25 args (params dict as 25th); reward MUST accept it.
                    # Run signature transform unconditionally, even when extractor found 0 replacements
                    # or LLM wrote params natively (its sig may still be 26-arg with local dict).
                    _rc = _ensure_params_in_signature(_rc)
                    # Wrap in markdown fences so the regular code-extraction path
                    # downstream finds it. _rc was already fence-stripped above.
                    _resp["message"]["content"] = "```python\n" + _rc.strip() + "\n```"
                    if _ta_to_cache is None and _ta:
                        _ta_to_cache = _ta
                    if _ps_to_cache is None and _ps:
                        _ps_to_cache = _ps
                    # Track per-candidate schema (every one, not just first)
                    if _ps:
                        _ps_per_candidate[_i] = _ps
                    logging.info(f"[vlm] iter {iter_idx} sample {_i}: JSON parsed, code rewritten")
                else:
                    logging.warning(f"[vlm] iter {iter_idx} sample {_i}: JSON parse produced no code")
            if iter_idx == 0 and _ta_to_cache:
                _ta_path = os.path.join(workspace_dir, "iter0_task_analysis.txt")
                with open(_ta_path, "w") as _f: _f.write(_ta_to_cache)
                logging.info(f"[vlm] cached task_analysis ({len(_ta_to_cache)} chars)")

            if _ps_to_cache:
                import json as _json
                # Per-candidate params files (each subprocess loads its own)
                for _resp_id, _schema in _ps_per_candidate.items():
                    _per_path = os.path.join(workspace_dir, f"eureka_params_resp{_resp_id}.json")
                    _per_initial = {k: float(v["value"]) for k, v in _schema.items()
                                    if isinstance(v, dict) and "value" in v}
                    with open(_per_path, "w") as _f:
                        _json.dump({"_meta": {"iter": iter_idx, "stage": stage_name, "resp": _resp_id},
                                    "schema": _schema, "params": _per_initial}, _f, indent=2)
                    # freeze-at-written raced on the shared
                    # resp{N}.json names -- next iteration's generation overwrites them,
                    # and iter-0's freeze silently fell back to escalated workspace
                    # params (w_w_approach_success froze at 20 vs written 5). Snapshot
                    # under a per-iteration name nothing ever recycles.
                    _snap_path = os.path.join(workspace_dir,
                                              f"iter{iter_idx}_written_resp{_resp_id}.json")
                    with open(_snap_path, "w") as _f:
                        _json.dump({"_meta": {"iter": iter_idx, "stage": stage_name, "resp": _resp_id},
                                    "schema": _schema, "params": _per_initial}, _f, indent=2)
                logging.info(f"[vlm] iter {iter_idx}: wrote {len(_ps_per_candidate)} per-candidate params files")

                # Union schema for the shared file (Hook 6 cache reference)
                _union_schema = {}
                for _schema in _ps_per_candidate.values():
                    _union_schema.update(_schema)
                _ps_path = os.path.join(workspace_dir, f"iter{iter_idx}_params_schema.json")
                with open(_ps_path, "w") as _f: _json.dump(_union_schema, _f, indent=2)
                _initial = {k: float(v["value"]) for k, v in _union_schema.items()
                            if isinstance(v, dict) and "value" in v}
                _params_path = os.path.join(workspace_dir, "eureka_params.json")
                with open(_params_path, "w") as _f:
                    _json.dump({"_meta": {"iter": iter_idx, "stage": stage_name},
                                "schema": _union_schema, "params": _initial}, _f, indent=2)
                logging.info(f"[vlm] iter {iter_idx}: cached unified params_schema ({len(_union_schema)} keys union of {len(_ps_per_candidate)} candidates)")

        if cfg.sample == 1:
            logging.info(f"Iteration {iter_idx}: Output:\n{responses[0]['message']['content']}\n")
        logging.info(f"Iteration {iter_idx}: Tokens prompt={prompt_tokens} completion={total_completion_token} total={total_token}")

        # Process each response: extract code, write reward file, spawn training
        code_runs = []
        rl_runs = []
        rl_filepaths = []
        reward_filepaths = []

        # Regex patter
        for response_id in range(len(responses)):
            response_cur = responses[response_id]["message"]["content"]
            logging.info(f"Iteration {iter_idx}: Processing Code Run {response_id}")

            # Code extraction.
            patterns = [
                r'```python(.*?)```', r'```(.*?)```',
                r'"""(.*?)"""', r'""(.*?)""', r'"(.*?)"',
            ]
            code_string = None
            for pattern in patterns:
                m = re.search(pattern, response_cur, re.DOTALL)
                if m is not None:
                    code_string = m.group(1).strip()
                    break
            if not code_string:
                code_string = response_cur

            lines = code_string.split("\n")
            for i, line in enumerate(lines):
                if line.strip().startswith("def "):
                    code_string = "\n".join(lines[i:])
                    break

            # Validate signature
            try:
                gpt_reward_signature, _ = get_function_signature(code_string)
            except Exception as e:
                logging.info(f"Iteration {iter_idx} Run {response_id}: signature parse failed: {e}")
                continue

            if gpt_reward_signature != "compute_reward_eureka":
                code_string = code_string.replace(
                    f"def {gpt_reward_signature}", "def compute_reward_eureka", 1)
            code_runs.append(code_string)

            # Write the reward to its own file. Training loads it through
            # EUREKA_REWARD_PATH. The saved file always takes a params dict,
            # whether the response was JSON or a plain code block.
            code_string = _ensure_params_in_signature(code_string)

            # When the response has no param schema, derive one from params.get calls.
            if response_id not in _ps_per_candidate:
                _pg = re.findall(r"params\.get\(\s*['\"](\w+)['\"]\s*,\s*(-?\d+(?:\.\d+)?(?:e-?\d+)?)\s*\)", code_string)
                if _pg:
                    _sch = {}
                    for _k7, _pval in _pg:
                        _val = float(_pval)
                        if "temp" in _k7.lower():
                            _t = min(abs(_val), 10.0)   # freeze temps
                            _val, _mn, _mx = _t, _t, _t
                        elif _val < 0:
                            _mn, _mx = 50.0 * _val, 0.5 * _val
                        else:
                            _mn, _mx = 0.5 * _val, 50.0 * _val   # 50x range; a 2x cap blocks the lift weights
                        _sch[_k7] = {"value": _val, "min": _mn, "max": _mx,
                                     "description": "regex-extracted from params.get default"}
                    _ps_per_candidate[response_id] = _sch
                    logging.info(f"[params] iter {iter_idx} resp {response_id}: extracted {len(_pg)} params")
                # Write this response's params file before training starts. Training
                # reads EUREKA_PARAMS_PATH only if the file already exists, and an
                # empty file still replaces a stale file from the previous iteration.
                import json as _json7
                _schema7 = _ps_per_candidate.get(response_id, {})
                _pi7 = {k: float(v["value"]) for k, v in _schema7.items()}
                for _pp7 in (os.path.join(workspace_dir, f"eureka_params_resp{response_id}.json"),
                             os.path.join(workspace_dir, f"iter{iter_idx}_written_resp{response_id}.json")):
                    with open(_pp7, "w") as _f7:
                        _json7.dump({"_meta": {"iter": iter_idx, "stage": stage_name, "resp": response_id},
                                     "schema": _schema7, "params": _pi7}, _f7, indent=2)

            # Write the reward to its own file and tell the env where to find it
            # add @torch.jit.script manually because our reward is standalone, not part of a JIT'd class
            reward_filepath = os.path.join(workspace_dir, f"eureka_reward_iter{iter_idx}_resp{response_id}.py")
            with open(reward_filepath, "w") as f:
                f.write(REWARD_HEADER)
                if "@torch.jit.script" not in code_string:
                    f.write("@torch.jit.script\n")
                f.write(code_string + "\n")
            reward_filepaths.append(reward_filepath)
            shutil.copy(reward_filepath, f"env_iter{iter_idx}_response{response_id}.py")
            with open(f"env_iter{iter_idx}_response{response_id}_rewardonly.py", "w") as f:
                f.write(code_string + "\n")

            # Stage-aware checkpoint resume.
            # _resolve_prev_ckpt handles stage gating (resume_from_prev) and
            # the cfg.start_iter/start_checkpoint override.

            # each candidate trains in its own subprocess, calling training script (train_sample.py)
            # prev_ckpt means we resume from the previous iteration winner to continue the curriculum (eg. iter1 starts where iter0 left off..etc)
            prev_ckpt = _resolve_prev_ckpt(workspace_dir, iter_idx, cfg, stage_cfg=stage_cfg)
            if prev_ckpt:
                logging.info(f"Iteration {iter_idx} Run {response_id}: resuming from {prev_ckpt}")

            # Sample training.
            results_path = os.path.join(workspace_dir, f"stats_iter{iter_idx}_resp{response_id}.json")
            # H2Q_SAMPLE_GPUS="1" (comma list) pins samples to those GPUs instead of round-robin over num_gpus.
            _sample_gpus = [int(g) for g in os.environ.get("H2Q_SAMPLE_GPUS", "").split(",") if g.strip()] \
                or list(range(max(getattr(cfg, 'num_gpus', 1), 1)))
            _sample_gpu = _sample_gpus[response_id % len(_sample_gpus)]
            train_cmd = [
                "python", "-u"] + ([os.path.join(EUREKA_ROOT_DIR, "train_sample_resilient.py"), "train_sample.py"]
                    if os.environ.get("H2Q_RESILIENT") == "1" else [os.path.join(EUREKA_ROOT_DIR, "train_sample.py")]) + [
                "--task",         cfg.env.task,
                "--timesteps",    str(cfg.max_iterations),
                "--reward_path",  reward_filepath,
                "--results_path", results_path,
                "--rl_device",    f"cuda:{_sample_gpu}",
                "--sim_device",   f"cuda:{_sample_gpu}",
                "--graphics_device_id", str(_sample_gpu),
                "--headless", "--no_feature",
                "--observe_gait_commands", "--small_value_set_zero",
                "--rand_control", "--stop_pick", "--near_goal_stop", "--roboinfo",
                "--stage_name", stage_name,
                "--response_id", str(response_id),
            ]
            from eureka_extensions.embodiment import filter_train_flags
            train_cmd = filter_train_flags(train_cmd)
            # Pass entropy_loss_scale on the lift stage so a converged grasp
            # policy keeps exploring.
            _entropy = float(getattr(cfg.vlm, "entropy_loss_scale", 0.0))
            if _entropy > 0 and stage_name == "lift":
                train_cmd += ["--entropy_loss_scale", str(_entropy)]
            if stage_cfg and stage_cfg.mask_arm:
                train_cmd.append("--mask_arm")
            if prev_ckpt:
                train_cmd += ["--resume", "--checkpoint", prev_ckpt]

            env = os.environ.copy()
            env["EUREKA_REWARD_PATH"] = reward_filepath  # legacy
            # Hook 6 fix: each candidate gets its own params file (else shared file
            # last-writer-wins drops params keys some candidates need → KeyError).
            _per_params = os.path.join(workspace_dir, f"eureka_params_resp{response_id}.json")
            if os.path.exists(_per_params):
                env["EUREKA_PARAMS_PATH"] = _per_params  # legacy
            # Step 3: build cumulative chain for additive composition
            _rew_chain, _par_chain = _build_reward_chain(
                workspace_dir, 0 if cfg.vlm.get("use_scaffold_stage_text", False) else iter_idx,
                reward_filepath,
                _per_params if os.path.exists(_per_params) else None,
            )
            env["EUREKA_REWARD_PATHS"] = _rew_chain
            env["EUREKA_PARAMS_PATHS"] = _par_chain

            rl_filepath = f"env_iter{iter_idx}_response{response_id}.txt"
            rl_filepaths.append(rl_filepath)
            with open(rl_filepath, "w") as f:
                process = subprocess.Popen(train_cmd, env=env, stdout=f, stderr=f, cwd=EUREKA_ROOT_DIR)
            block_until_training(rl_filepath, log_status=True, iter_num=iter_idx, response_id=response_id)
            rl_runs.append(process)

        # Write the schema derived from the code when the response had none.
        if _ps_per_candidate and not _ps_to_cache:
            import json as _json
            _us = {}
            for _schema in _ps_per_candidate.values(): _us.update(_schema)
            _ui = {k: float(v["value"]) for k, v in _us.items()}
            with open(os.path.join(workspace_dir, "eureka_params.json"), "w") as _f:
                _json.dump({"_meta": {"iter": iter_idx, "stage": stage_name},
                            "schema": _us, "params": _ui}, _f, indent=2)
            logging.info(f"[params] iter {iter_idx}: wrote fallback params files ({len(_us)} union keys)")

        # Wait for the samples, then score them.
        code_feedbacks = []
        contents = []
        successes = []
        reward_correlations = []
        code_paths = []
        exec_success = False

        # After training, check each candidate's log for crashes and parse its stats for success metrics
        for response_id, (code_run, rl_run) in enumerate(zip(code_runs, rl_runs)):
            rl_run.communicate()
            rl_filepath = rl_filepaths[response_id]
            code_paths.append(f"env_iter{iter_idx}_response{response_id}.py")

            try:
                with open(rl_filepath, "r") as f:
                    stdout_str = f.read()
            except Exception:
                content = execution_error_feedback.format(
                    traceback_msg="Code Run cannot be executed; signature error or stdout missing!")
                content += code_output_tip
                contents.append(content)
                successes.append(DUMMY_FAILURE)
                reward_correlations.append(DUMMY_FAILURE)
                continue

            content = ""
            # Resilient retries leave a mid-log Traceback in this same file and
            # then finish with stats.status=success. Trust that status. Scanning
            # the whole log discards the sample and skips winner_iter.
            stats_path = find_stats_path(rl_filepath)
            stats_doc = {}
            if stats_path and os.path.exists(stats_path):
                try:
                    with open(stats_path, "r") as _sf:
                        stats_doc = json.load(_sf)
                except Exception:
                    stats_doc = {}
            exec_ok, traceback_msg = candidate_execution_ok(stdout_str, stats_doc)

            if exec_ok:
                exec_success = True
                # Read stats.json.
                tensorboard_logs = load_stats_logs(stats_path) if stats_path else {}

                if not tensorboard_logs:
                    successes.append(DUMMY_FAILURE)
                    reward_correlations.append(DUMMY_FAILURE)
                    content += execution_error_feedback.format(
                        traceback_msg=f"Training completed but stats.json missing or empty at {stats_path}")
                    content += code_output_tip
                    contents.append(content)
                    continue

                gt_array = tensorboard_logs.get("gt_reward", [])
                epoch_freq = max(int(len(gt_array) // 10), 1) if gt_array else 1
                content += policy_feedback.format(epoch_freq=epoch_freq)

                if "gt_reward" in tensorboard_logs and "gpt_reward" in tensorboard_logs:
                    gt = np.array(tensorboard_logs["gt_reward"])
                    gpt = np.array(tensorboard_logs["gpt_reward"])
                    if len(gt) > 1 and len(gpt) > 1 and len(gt) == len(gpt):
                        rc = np.corrcoef(gt, gpt)[0, 1]
                        reward_correlations.append(float(rc) if not np.isnan(rc) else DUMMY_FAILURE)
                    else:
                        reward_correlations.append(DUMMY_FAILURE)
                else:
                    reward_correlations.append(DUMMY_FAILURE)

                for metric in tensorboard_logs:
                    # component keys are staged as component_{stage}/{name}.
                    # A filter that drops every key containing "/" also drops the
                    # reward's own components, so refinement only sees terms that
                    # stay at zero. Component keys need the stage prefix. Plain
                    # metrics are unchanged.
                    _is_comp = metric.startswith("component_")
                    if (_is_comp and "/" in metric) or ((not _is_comp) and "/" not in metric):
                        series = tensorboard_logs[metric]
                        if not series:
                            continue
                        metric_cur = ['{:.2f}'.format(x) for x in series[::epoch_freq]]
                        metric_cur_max = max(series)
                        metric_cur_mean = sum(series) / len(series)
                        metric_cur_min = min(series)
                        if metric == "consecutive_successes":
                            successes.append(metric_cur_max)
                        if metric not in ("gt_reward", "gpt_reward"):
                            metric_name = metric if metric != "consecutive_successes" else "task_score"
                            content += f"{metric_name}: {metric_cur}, Max: {metric_cur_max:.2f}, Mean: {metric_cur_mean:.2f}, Min: {metric_cur_min:.2f}\n"
                        else:
                            if "consecutive_successes" not in tensorboard_logs:
                                content += f"ground-truth score: {metric_cur}, Max: {metric_cur_max:.2f}, Mean: {metric_cur_mean:.2f}, Min: {metric_cur_min:.2f}\n"

                if "consecutive_successes" not in tensorboard_logs:
                    successes.append(DUMMY_FAILURE)

                code_feedbacks.append(code_feedback)
                content += code_feedback
            else:
                successes.append(DUMMY_FAILURE)
                reward_correlations.append(DUMMY_FAILURE)
                content += execution_error_feedback.format(traceback_msg=traceback_msg)

            content += code_output_tip
            contents.append(content)

        if not exec_success and cfg.sample != 1:
            execute_rates.append(0.)
            max_successes.append(DUMMY_FAILURE)
            max_successes_reward_correlation.append(DUMMY_FAILURE)
            best_code_paths.append(None)
            logging.error("All code generation failed. Stopping the curriculum; "
                          "the next stage would start from scratch.")
            break

        # VLM_feature_4_FITNESS, to avoid WBC reward dimination, rank_candidates score on three axes:
        # 1. final success 2. efficiency (how fast they got there) 3. quality (per-component reward stats)
        # The 5000-step reading is recorded only. The stage gate runs after full training.
        _met_at_selection = None
        if cfg.vlm.use_multi_component_fitness:
            try:
                stats_for_ranking = []
                for response_id in range(len(responses)):
                    stats_path = os.path.join(workspace_dir,
                                              f"stats_iter{iter_idx}_resp{response_id}.json")
                    stats_for_ranking.append(stats_path)
                if _auto_prompt_arts is not None:
                    from eureka_extensions.fitness import generic_behavior_score
                    from eureka_extensions.auto_stages import compile_condition
                    from omegaconf import OmegaConf as _OC
                    import json as _json
                    _stage_plain = _OC.to_container(cfg.stages[iter_idx], resolve=True)
                    from eureka_extensions.fitness import rank_with_silent_fallback
                    _pairs, _ehs = [], []
                    for _sp in stats_for_ranking:
                        try:
                            with open(_sp) as _f:
                                _eh = _json.load(_f).get("epoch_history", {})
                        except Exception:
                            _eh = {}
                        _sc, _info = generic_behavior_score(_eh, _stage_plain)
                        _pairs.append((_sc, _info)); _ehs.append(_eh)
                        logging.info(f"[auto_fitness] {os.path.basename(_sp)}: "
                                     f"{_sc:.1f} {_info}")
                    best_sample_idx, _fb_used, _fb_det = rank_with_silent_fallback(
                        _pairs, _stage_plain, _ehs)
                    if _fb_used:
                        logging.info(f"[auto_fitness] criterion silent across cohort; "
                                     f"ranked by declared-variable movement: {_fb_det}")
                    logging.info(f"[auto_fitness] selected sample={best_sample_idx}")
                    # 5000-step reading only. It picks which reward continues.
                    # The advance bar is applied after full_max_iterations.
                    _cond = _stage_plain.get("advance_condition")
                    if _cond:
                        try:
                            with open(stats_for_ranking[best_sample_idx]) as _f:
                                _eh = _json.load(_f).get("epoch_history", {})
                            _met = compile_condition(_cond)(_eh)
                            _met_at_selection = bool(_met)
                            logging.info(f"[auto_stages] advance_condition "
                                         f"{'MET' if _met else 'NOT MET'} at 5000-step selection "
                                         f"(stage gate runs after full training): {_cond}")
                            with open(os.path.join(workspace_dir,
                                     f"stage_condition_iter{iter_idx:02d}.json"), "w") as _f:
                                _json.dump({"condition": _cond, "met_at_selection": bool(_met)},
                                           _f, indent=2)
                        except Exception as _ce:
                            logging.error(f"[auto_stages] 5000-step condition check failed "
                                          f"(stage gate still runs after full training): {_ce}")
                else:
                    raise RuntimeError("auto-stages branch: manual fitness removed; "
                                       "set vlm.use_auto_stages=true")
                logging.info(f"[vlm] multi-component fitness picked sample {best_sample_idx}")
            except Exception as _e:
                # Selection failure invalidates the run. Do not fall back to argmax.
                raise RuntimeError(f"auto-stages selection failed: {_e}") from _e
        else:
            best_sample_idx = int(np.argmax(np.array(successes)))
        best_content = contents[best_sample_idx]
        max_success = successes[best_sample_idx]
        max_success_reward_correlation = reward_correlations[best_sample_idx]
        execute_rate = float(np.sum(np.array(successes) >= 0.) / max(len(successes), 1))

        if max_success > max_success_overall:
            max_success_overall = max_success
            max_success_reward_correlation_overall = max_success_reward_correlation
            max_reward_code_path = code_paths[best_sample_idx]

        execute_rates.append(execute_rate)
        max_successes.append(max_success)
        max_successes_reward_correlation.append(max_success_reward_correlation)
        best_code_paths.append(code_paths[best_sample_idx])

        logging.info(
            f"Iteration {iter_idx}: Max Success: {max_success}, "
            f"Execute Rate: {execute_rate}, "
            f"Reward Correlation: {max_success_reward_correlation}")
        logging.info(f"Iteration {iter_idx}: Best Generation ID: {best_sample_idx}")
        logging.info(f"Iteration {iter_idx}: Output:\n{responses[best_sample_idx]['message']['content']}\n")
        logging.info(f"Iteration {iter_idx}: User Content:\n{best_content}\n")

        # Plot max success and execution rate per iteration.
        fig, axs = plt.subplots(2, figsize=(6, 6))
        fig.suptitle(f'{task}')
        x_axis = np.arange(len(max_successes))
        axs[0].plot(x_axis, np.array(max_successes)); axs[0].set_title("Max Success"); axs[0].set_xlabel("Iteration")
        axs[1].plot(x_axis, np.array(execute_rates));  axs[1].set_title("Execute Rate"); axs[1].set_xlabel("Iteration")
        fig.tight_layout(pad=3.0)
        plt.savefig('summary.png'); plt.close(fig)
        np.savez('summary.npz',
                 max_successes=max_successes, execute_rates=execute_rates,
                 best_code_paths=best_code_paths,
                 max_successes_reward_correlation=max_successes_reward_correlation)

        # Update the message window.         
        # keep the conversation history bounded by always replacing the last assistant/user pair. 
        # VLM only ever sees: original system prompt, original user prompt, last winner's code, last winner's feedback. Prevents context bloat across many iterations.
        if len(messages) == 2:
            messages.append({"role": "assistant", "content": responses[best_sample_idx]["message"]["content"]})
            messages.append({"role": "user",      "content": best_content})
        else:
            assert len(messages) == 4
            messages[-2] = {"role": "assistant", "content": responses[best_sample_idx]["message"]["content"]}
            messages[-1] = {"role": "user",      "content": best_content}

        with open('messages.json', 'w') as f:
            json.dump(messages, f, indent=4)

        # Train the winner so the next iteration can resume from it.
        # With mid-training refinement, pause on a schedule, look at the policy,
        # and retune this stage's weights.

        if cfg.full_max_iterations > 0 and best_sample_idx is not None:
            if cfg.vlm.use_micro_iter:
                try:
                    from eureka_extensions.micro_iter import chain_with_refinement
                    chain_with_refinement(
                        cfg=cfg, iter_idx=iter_idx, stage_cfg=stage_cfg,
                        workspace_dir=workspace_dir,
                        reward_filepath=reward_filepaths[best_sample_idx],
                        prev_ckpt=_resolve_winner_resume_ckpt(workspace_dir, iter_idx, best_sample_idx, cfg, stage_cfg=stage_cfg),
                        eureka_root=EUREKA_ROOT_DIR,
                        substeps=cfg.vlm.micro_iter_substeps,
                        num_refine=cfg.vlm.micro_iter_count,
                        best_sample_idx=best_sample_idx,
                    )
                except Exception as _e:
                    logging.warning(f"[vlm] micro-iter failed; falling back to full training: {_e}")
                    run_full_training_for_winner(
                        cfg=cfg, iter_idx=iter_idx, stage_cfg=stage_cfg,
                        workspace_dir=workspace_dir,
                        reward_filepath=reward_filepaths[best_sample_idx],
                        prev_ckpt=_resolve_winner_resume_ckpt(workspace_dir, iter_idx, best_sample_idx, cfg, stage_cfg=stage_cfg),
                        eureka_root=EUREKA_ROOT_DIR,
                    )
            else:
                run_full_training_for_winner(
                cfg=cfg, iter_idx=iter_idx, stage_cfg=stage_cfg,
                workspace_dir=workspace_dir,
                reward_filepath=reward_filepaths[best_sample_idx],
                prev_ckpt=_resolve_winner_resume_ckpt(workspace_dir, iter_idx, best_sample_idx, cfg, stage_cfg=stage_cfg),
                eureka_root=EUREKA_ROOT_DIR,
            )
            # Step 2: save winner artifacts (reward source + refined params) into winner_iter{N:02d}/
            # for additive composition in subsequent iters.
            _save_winner_artifacts(workspace_dir, iter_idx, reward_filepaths[best_sample_idx], winner_sample_idx=best_sample_idx)
            _met_full, _detail = _full_train_advance_met(workspace_dir, iter_idx, stage_cfg)
            logging.info(f"[auto_stages] advance_condition "
                         f"{'MET' if _met_full else 'NOT MET'} after full training: {_detail}")
            _cond_path = os.path.join(workspace_dir, f"stage_condition_iter{iter_idx:02d}.json")
            try:
                with open(_cond_path) as _f:
                    _cond_doc = json.load(_f)
            except Exception:
                _cond_doc = {}
            _cond_doc["met_after_full_training"] = bool(_met_full)
            _cond_doc["full_training_detail"] = _detail
            with open(_cond_path, "w") as _f:
                json.dump(_cond_doc, _f, indent=2)
            if not _met_full:
                logging.error(f"[auto_stages] stage {stage_name} did not meet its "
                              f"advance condition after full training; not training the next stage")
                break
        elif _met_at_selection is False:
            logging.error(f"[auto_stages] stage {stage_name} did not meet its "
                          f"advance condition at selection and no full training ran; "
                          f"not training the next stage")
            break

    # Final summary
    if max_reward_code_path is None:
        logging.info("All iterations of code generation failed.")
        return
    logging.info(
        f"Task: {task}, Max Training Success {max_success_overall}, "
        f"Correlation {max_success_reward_correlation_overall}, "
        f"Best Reward Code Path: {max_reward_code_path}")


if __name__ == "__main__":
    main()
