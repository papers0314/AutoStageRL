"""
Reads numEnvs from the task yaml. Returns the environment counts used here.
"""

class _Hardware:
    sample_num_envs = 4096
    full_num_envs   = 4096


class _Config:
    hardware = _Hardware()


def get_config():
    return _Config()
