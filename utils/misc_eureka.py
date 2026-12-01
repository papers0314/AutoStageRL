import subprocess
import os
import json
import logging

from utils.extract_task_code import file_to_string

def set_freest_gpu():
    freest_gpu = get_freest_gpu()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(freest_gpu)

def get_freest_gpu():
    sp = subprocess.Popen(['gpustat', '--json'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out_str, _ = sp.communicate()
    gpustats = json.loads(out_str.decode('utf-8'))
    # Find GPU with most free memory
    freest_gpu = min(gpustats['gpus'], key=lambda x: x['memory.used'])

    return freest_gpu['index']

def filter_traceback(s):
    lines = s.split('\n')
    filtered_lines = []
    for i, line in enumerate(lines):
        if line.startswith('Traceback'):
            for j in range(i, len(lines)):
                if "Set the environment variable HYDRA_FULL_ERROR=1" in lines[j]:
                    break
                filtered_lines.append(lines[j])
            return '\n'.join(filtered_lines)
    return ''  # Return an empty string if no Traceback is found


def last_attempt_text(stdout_str):
    """Log text of the last H2Q_RESILIENT attempt. The whole file keeps the
    crashed attempt's Traceback; the lines after the last resume are the run
    that actually finished."""
    text = stdout_str or ""
    marker = "[resilient] attempt "
    idx = text.rfind(marker)
    if idx < 0:
        return text
    nl = text.rfind("\n", 0, idx)
    return text[nl + 1:]


def candidate_execution_ok(stdout_str, stats=None):
    """Whether a finished sample should be ranked and can win the iteration.

    H2Q_RESILIENT appends every attempt to one log. A PhysX illegal-memory
    Traceback from an earlier attempt is still in the file after the retry
    writes stats.status == "success". filter_traceback() on that whole file
    is non-empty, so Eureka leaves exec_success false, prints
    "All code generation failed!", and skips ranking / winner_iter.

    Final stats.status == "success" wins over any Traceback in the log.
    Otherwise only the last resilient attempt is scanned, so a recovered
    crash is not reported as the final failure.
    """
    status = stats.get("status") if isinstance(stats, dict) else None
    if status == "success":
        return True, ""
    tail = last_attempt_text(stdout_str)
    tb = filter_traceback(tail)
    if status == "error":
        if not tb:
            tb = filter_traceback(stdout_str or "") or "stats.status=error"
        return False, tb
    return tb == "", tb


def block_until_training(rl_filepath, log_status=False, iter_num=-1, response_id=-1):
    # Ensure that the RL training has started before moving on
    while True:
        rl_log = file_to_string(rl_filepath)
        if "fps step:" in rl_log or "Traceback" in rl_log:
            if log_status and "fps step:" in rl_log:
                logging.info(f"Iteration {iter_num}: Code Run {response_id} successfully training!")
            if log_status and "Traceback" in rl_log:
                logging.info(f"Iteration {iter_num}: Code Run {response_id} execution error!")
            break

if __name__ == "__main__":
    print(get_freest_gpu())