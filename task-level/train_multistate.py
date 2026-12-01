from isaacgym import gymapi
from isaacgym import gymtorch
from isaacgym.torch_utils import *

import numpy as np
import torch
import os

import torch.nn as nn

from skrl.models.torch import Model, GaussianMixin, DeterministicMixin
from skrl.memories.torch import RandomMemory
from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG
from skrl.resources.preprocessors.torch import RunningStandardScaler
from skrl.resources.schedulers.torch import KLAdaptiveRL
from skrl.trainers.torch import SequentialTrainer

# Mid-training refinement.
import tqdm as _tqdm_mi
import torch as _torch_mi


def checkpoint_step(path):
    """Step count from a `_<step>.pt` name, or 0 when the name has none."""
    tail = os.path.basename(str(path)).rsplit(".", 1)[0].rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else 0


def create_env(cfg, args):
    cfg["env"]["enableDebugVis"] = args.debugvis
    cfg["env"]["cameraMode"] = "full"
    cfg["env"]["smallValueSetZero"] = args.small_value_set_zero
    if args.last_commands:
        cfg["env"]["lastCommands"] = True
    if args.record_video:
        cfg["record_video"] = True
    if args.control_freq is not None:
        cfg["env"]["controlFrequencyLow"] = int(args.control_freq)
    robot_start_pose = (-2.00, 0, 0.55)
    if args.eval:
        robot_start_pose = (-0.85, 0, 0.55)
    _env = eval(args.task)(cfg=cfg, rl_device=args.rl_device, sim_device=args.sim_device, 
                         graphics_device_id=args.graphics_device_id, headless=args.headless, 
                         use_roboinfo=args.roboinfo, observe_gait_commands=args.observe_gait_commands, no_feature=args.no_feature, mask_arm=args.mask_arm, pitch_control=args.pitch_control,
                         rand_control=args.rand_control, arm_delay=args.arm_delay, robot_start_pose=robot_start_pose,
                         rand_cmd_scale=args.rand_cmd_scale, rand_depth_clip=args.rand_depth_clip, stop_pick=args.stop_pick, table_height=args.table_height, eval=args.eval)
    wrapped_env = wrapper.IsaacGymPreview3Wrapper(_env)
    return wrapped_env

# define models (stochastic and deterministic models) using mixins
class Policy(GaussianMixin, Model):
    def __init__(self, observation_space, action_space, device, num_features, encode_dim, use_tanh=False, clip_actions=False,
                 clip_log_std=True, min_log_std=-20, max_log_std=2, reduction="sum", deterministic=False, bound_dims=()):
        Model.__init__(self, observation_space, action_space, device)
        transform_func = torch.distributions.transforms.TanhTransform() if use_tanh else None
        GaussianMixin.__init__(self, clip_actions, clip_log_std, min_log_std, max_log_std, reduction, transform_func=transform_func, deterministic=deterministic)

        self.num_features = num_features
        self.encode_dim = encode_dim
        
        if num_features > 0:
            self.feature_encoder = nn.Sequential(nn.Linear(self.num_features, 512),
                                                  nn.ELU(),
                                                  nn.Linear(512, self.encode_dim),)
        self.net = nn.Sequential(nn.Linear(self.num_observations - self.num_features + self.encode_dim, 512),
                            nn.ELU(),
                            nn.Linear(512, 256),
                            nn.ELU(),
                            nn.Linear(256, 128),
                            nn.ELU(),
                            nn.Linear(128, self.num_actions)
                            )
        self.log_std_parameter = nn.Parameter(torch.zeros(self.num_actions))
        # The env clips actions to [-1, 1]; an unbounded mean can drift past the clip where
        # the reward no longer sees it (gripper mean +2.4, arm z -1.84).
        bm = torch.zeros(self.num_actions, dtype=torch.bool)
        bm[list(bound_dims)] = True
        self.register_buffer("_bound_mask", bm, persistent=False)

    def compute(self, inputs, role):
        if self.num_features > 0:
            features_encode = self.feature_encoder(inputs["states"][..., :self.num_features])
            actions = self.net(torch.cat([inputs["states"][..., self.num_features:], features_encode], dim=-1))
        else:
            actions = self.net(inputs["states"])
        if self._bound_mask.any():
            actions = torch.where(self._bound_mask, torch.tanh(actions), actions)
        return actions, self.log_std_parameter, {}

class Value(DeterministicMixin, Model):
    def __init__(self, observation_space, action_space, device, num_features, encode_dim):
        Model.__init__(self, observation_space, action_space, device)
        DeterministicMixin.__init__(self)
        
        self.num_features = num_features
        self.encode_dim = encode_dim
        
        if num_features > 0:
            self.feature_encoder = nn.Sequential(nn.Linear(self.num_features, 512),
                                                    nn.ELU(),
                                                    nn.Linear(512, self.encode_dim))

        self.net = nn.Sequential(nn.Linear(self.num_observations - self.num_features + self.encode_dim, 512),
                                 nn.ELU(),
                                 nn.Linear(512, 256),
                                 nn.ELU(),
                                 nn.Linear(256, 128),
                                 nn.ELU(),
                                 nn.Linear(128, 1))

    def compute(self, inputs, role):
        if self.num_features > 0:
            feature_encode = self.feature_encoder(inputs["states"][..., :self.num_features])
            return self.net(torch.cat([inputs["states"][..., self.num_features:], feature_encode], dim=-1)), {}
        else:
            return self.net(inputs["states"]), {}

from envs import *
from utils.config import load_cfg, get_params, copy_cfg
import utils.wrapper as wrapper
from skrl.utils import set_seed
set_seed(int(os.environ.get("H2Q_SEED", "43")))


def get_trainer(is_eval=False):
    args = get_params()
    args.eval = is_eval
    args.wandb = args.wandb and (not args.eval) and (not args.debug)
    cfg_file = (args.task[:-9].lower() + "_pickmulti.yaml") if args.task.endswith("PickMulti") else (args.task[:4].lower() + "_" + args.task[4:].lower() + ".yaml")  # B1Z1PickMulti->b1z1_pickmulti, G1D1PickMulti->g1d1_pickmulti
    file_path = "data/cfg/" + cfg_file
    
    if args.resume:
        experiment_dir = os.path.join(args.experiment_dir, args.wandb_name)
        checkpoint_dir = os.path.join(experiment_dir, "checkpoints")
        # If checkpoint explicitly provided and exists, use it directly
        if args.checkpoint and os.path.exists(str(args.checkpoint)):
            print("Using explicitly provided checkpoint: ", args.checkpoint)
        elif os.path.exists(checkpoint_dir):
            pt_files = os.listdir(checkpoint_dir)
            pt_files = [file for file in pt_files if file.endswith(".pt") and (not file.startswith("best"))]
            checkpoint_steps = 0
            if len(pt_files) > 0:
                args.checkpoint = os.path.join(checkpoint_dir, sorted(pt_files, key=checkpoint_step)[-1])
                checkpoint_steps = checkpoint_step(args.checkpoint)
            cfg_files = os.listdir(experiment_dir)
            cfg_files = [file for file in cfg_files if file.endswith(".yaml")]
            if len(cfg_files) > 0:
                cfg_file = cfg_files[0]
                file_path = os.path.join(experiment_dir, cfg_file)
        else:
            print(f"Warning: checkpoint dir not found: {checkpoint_dir}, resuming with provided checkpoint")
        
        print("Find the latest checkpoint: ", args.checkpoint)
    print("Using config file: ", file_path)
        
    cfg = load_cfg(file_path)
    cfg['env']['wandb'] = args.wandb
    cfg['env']["useTanh"] = args.use_tanh
    cfg['env']["near_goal_stop"] = args.near_goal_stop
    cfg['env']["obj_move_prob"] = args.obj_move_prob
    if args.debug:
        from eureka_utils.eureka_config_loader import get_config as _get_cfg
        cfg['env']['numEnvs'] = _get_cfg().hardware.sample_num_envs
        
    if args.eval:
        cfg['env']['numEnvs'] = 16  # small number for video recording
        cfg["env"]["maxEpisodeLength"] = 1500
        if args.checkpoint:
            checkpoint_steps = checkpoint_step(args.checkpoint)
            cfg["env"]["globalStepCounter"] = checkpoint_steps
    if not args.debug and not args.eval:
        from eureka_utils.eureka_config_loader import get_config as _get_cfg3
        cfg['env']['numEnvs'] = _get_cfg3().hardware.full_num_envs
    env = create_env(cfg=cfg, args=args)
    device = env.rl_device
    memory = RandomMemory(memory_size=24, num_envs=env.num_envs, device=device)
    
    num_features = 0 if args.no_feature else 1024
    encode_dim = 0 if args.no_feature else 128
    # Opt-in (absent = off): env vars override cfg["env"] so an already-launched run's
    # crash retry keeps its launch-time behaviour.
    _bd = os.environ.get("H2Q_POLICY_BOUND_DIMS", None)
    _bd = _bd if _bd is not None else ",".join(str(i) for i in cfg["env"].get("policyBoundDims", []))
    bound_dims = [int(i) for i in _bd.split(",") if i.strip()]
    _sm = os.environ.get("H2Q_RESUME_STD_MAX", None)
    _sm = _sm if _sm is not None else cfg["env"].get("resumeStdMax", "")
    std_max = {}
    for kv in str(_sm).split(","):
        if ":" in kv:
            k, v = kv.split(":")
            std_max[int(k)] = float(v)
    _sn = os.environ.get("H2Q_RESUME_STD_MIN", None)
    _sn = _sn if _sn is not None else cfg["env"].get("resumeStdMin", "")
    std_min = {}
    for kv in str(_sn).split(","):
        if ":" in kv:
            k, v = kv.split(":")
            std_min[int(k)] = float(v)
    _om = os.environ.get("H2Q_RESUME_OBS_STD_MIN", None)
    _om = _om if _om is not None else cfg["env"].get("resumeObsStdMin", "")
    obs_std_min = {}
    for kv in str(_om).split(","):
        if ":" in kv:
            k, v = kv.split(":")
            lo, hi = (k.split("-") + [k])[:2]
            for i in range(int(lo), int(hi) + 1):
                obs_std_min[i] = float(v)
    head_reset = {int(k): float(v) for k, v in (kv.split(":") for kv in
                  os.environ.get("H2Q_RESUME_HEAD_RESET", "").split(",") if ":" in kv)}
    # Place skill (env H2Q_FROZEN_POLICY): a frozen policy acts before the goal stance, so this
    # policy's updates cannot reach the walk, grasp or carry. Normal lr and KL budget, and a
    # wider a2/a6 at the first resume from the carry weights (H2Q_PLACE_STD_MIN).
    _frozen = os.environ.get("H2Q_FROZEN_POLICY")
    place_skill = bool(_frozen) and not args.eval
    place_init = (place_skill and bool(args.checkpoint) and
                  os.path.abspath(str(args.checkpoint)) == os.path.abspath(_frozen))
    if place_init:
        for kv in os.environ.get("H2Q_PLACE_STD_MIN", "0:0.5,1:0.3,2:0.5,6:0.8").split(","):
            if ":" in kv:
                k, v = kv.split(":")
                std_min[int(k)] = max(std_min.get(int(k), 0.0), float(v))
    if place_skill:
        # Re-applied at every resume (H2Q_RESUME_STD_MAX is one-shot in train_sample_resilient).
        for kv in os.environ.get("H2Q_PLACE_STD_MAX", "").split(","):
            if ":" in kv:
                k, v = kv.split(":")
                std_max[int(k)] = min(std_max.get(int(k), float("inf")), float(v))
    # Re-applied at every resume of any stage, unlike the one-shot H2Q_RESUME_STD_MAX.
    for kv in os.environ.get("H2Q_STD_MAX_ALWAYS", "").split(","):
        if ":" in kv:
            k, v = kv.split(":")
            std_max[int(k)] = min(std_max.get(int(k), float("inf")), float(v))
    models_ppo = {}
    models_ppo["policy"] = Policy(env.observation_space, env.action_space, device, num_features=num_features, encode_dim=encode_dim, use_tanh=args.use_tanh, clip_actions=args.use_tanh, deterministic=args.eval, bound_dims=bound_dims)
    if bound_dims:
        print(f"[train] policy mean bounded by tanh on dims {bound_dims}")
    models_ppo["value"] = Value(env.observation_space, env.action_space, device, num_features=num_features, encode_dim=encode_dim)
    
    cfg_ppo = PPO_DEFAULT_CONFIG.copy()
    cfg_ppo["rollouts"] = 24  # memory_size
    cfg_ppo["learning_epochs"] = 5
    cfg_ppo["mini_batches"] = 6  # 24 * 8192 / 32768
    cfg_ppo["discount_factor"] = 0.99
    cfg_ppo["lambda"] = 0.95
    cfg_ppo["learning_rate"] = 5e-4
    cfg_ppo["learning_rate_scheduler"] = KLAdaptiveRL
    cfg_ppo["learning_rate_scheduler_kwargs"] = {
        "kl_threshold": float(os.environ.get("H2Q_PLACE_KL", "0.016")) if place_skill else 0.008}
    cfg_ppo["random_timesteps"] = 0
    cfg_ppo["learning_starts"] = 0
    cfg_ppo["grad_norm_clip"] = 1.0
    cfg_ppo["ratio_clip"] = 0.2
    cfg_ppo["value_clip"] = 0.2
    cfg_ppo["clip_predicted_values"] = True
    cfg_ppo["value_loss_scale"] = 1.0
    # entropy_loss_scale forces exploration. Default 0.0 (no entropy bonus).
    # Set above 0 when the policy resumes from a converged grasp, so it can
    # still try the lift.
    cfg_ppo["entropy_loss_scale"] = getattr(args, "entropy_loss_scale", 0.0)
    cfg_ppo["kl_threshold"] = 0
    cfg_ppo["rewards_shaper"] = None
    cfg_ppo["state_preprocessor"] = RunningStandardScaler
    cfg_ppo["state_preprocessor_kwargs"] = {"size": env.observation_space, "device": device}
    cfg_ppo["value_preprocessor"] = RunningStandardScaler
    cfg_ppo["value_preprocessor_kwargs"] = {"size": 1, "device": device}
    # logging to TensorBoard and write checkpoints each 120 and 1200 timesteps respectively
    cfg_ppo["experiment"]["write_interval"] = 24
    # H2Q_CKPT_INTERVAL: shorter planned restarts (H2Q_RESTART_EVERY) need a checkpoint at each chunk end
    cfg_ppo["experiment"]["checkpoint_interval"] = int(os.environ.get("H2Q_CKPT_INTERVAL") or 500)
    cfg_ppo["experiment"]["directory"] = args.experiment_dir
    cfg_ppo["experiment"]["experiment_name"] = args.wandb_name
    cfg_ppo["experiment"]["wandb"] = args.wandb
    if args.wandb:
        cfg_ppo["experiment"]["wandb_kwargs"] = {"project": args.wandb_project, "tensorboard": False, "name": args.wandb_name}
        # cfg_ppo["experiment"]["wandb_kwargs"]["resume"] = True
        
    if place_skill:
        from learning.place_ppo import OwnedPPO
        act_dims = env._env.place_action_dims()
        agent = OwnedPPO(models=models_ppo, memory=memory, cfg=cfg_ppo,
                         observation_space=env.observation_space, action_space=env.action_space,
                         device=device, own_fn=env._env.place_owned, act_dims=act_dims)
        print(f"[train] place skill: policy loss and KL on the goal-stance transitions only, "
              f"log-prob over action dims {act_dims}")
    else:
        agent = PPO(models=models_ppo,
                memory=memory,
                cfg=cfg_ppo,
                observation_space=env.observation_space,
                action_space=env.action_space,
                device=device)
    
    cfg_trainer = {"timesteps": args.timesteps, "headless": True}
    if args.checkpoint:
        print("Resuming from checkpoint: ", args.checkpoint)
        agent.load(args.checkpoint)
        if head_reset and not args.eval:
            # One-shot: a policy that arrives at the object with the jaws already shut never
            # sees the close/force terms; a constant output on these dims restarts from open.
            head = models_ppo["policy"].net[-1]
            with torch.no_grad():
                for i, b in head_reset.items():
                    head.weight[i] = 0.0
                    head.bias[i] = b
            print(f"[train] resume head reset {head_reset}")
        if std_max and not args.eval:
            # Arm and gripper were locked during walk training, so their std never trained
            # and buried the aim signal. Only lowers, so a crash retry or a
            # later stage resuming a trained policy is unchanged.
            ls = models_ppo["policy"].log_std_parameter
            with torch.no_grad():
                for i, smax in std_max.items():
                    ls[i] = torch.clamp(ls[i], max=float(np.log(smax)))
            print(f"[train] resume std capped {std_max} -> std {[round(v, 3) for v in ls.exp().tolist()]}")
        if std_min and not args.eval:
            # A converged grasp policy has arm-z std ~0.1 and a mean pinned on the lower
            # stop, so it almost never samples arm-up and never sees the cube rise; a larger
            # lift reward only shrinks the KL-adaptive lr. Only raises.
            ls = models_ppo["policy"].log_std_parameter
            with torch.no_grad():
                for i, smin in std_min.items():
                    ls[i] = torch.clamp(ls[i], min=float(np.log(smin)))
            print(f"[train] resume std floored {std_min} -> std {[round(v, 3) for v in ls.exp().tolist()]}")
        if obs_std_min and not args.eval:
            # The walk checkpoint's scaler saw a locked arm (goal std 1-5 mm, arm action std
            # 2e-4) and clips at 5 std, so arm inputs saturate at resume; with a ~4e7 count
            # it takes thousands of iterations to adapt. Only raises.
            sp = agent._state_preprocessor
            with torch.no_grad():
                for i, smin in obs_std_min.items():
                    sp.running_variance[i] = torch.clamp(sp.running_variance[i], min=smin ** 2)
            print(f"[train] resume obs std floored on {len(obs_std_min)} dims: "
                  f"{ {i: round(float(sp.running_variance[i].sqrt()), 3) for i in sorted(obs_std_min)} }")
        if place_init:
            # The carry head servoes the hand height (: a2 +0.15 per cm below the
            # hold height), so a2 noise at the stance is undone within a few steps and the
            # hold height barely moves. A zero head holds the hand goal and lets it drift.
            dims = [int(i) for i in os.environ.get("H2Q_PLACE_RESET_DIMS", "0,1,2,6").split(",") if i.strip()]
            bias = {int(k): float(v) for k, v in (kv.split(":") for kv in
                    os.environ.get("H2Q_PLACE_RESET_BIAS", "0:-0.25,2:-0.35,6:-0.3").split(",") if ":" in kv)}
            head = models_ppo["policy"].net[-1]
            with torch.no_grad():
                head.weight[dims] = 0.0
                for i in dims:
                    head.bias[i] = bias.get(i, 0.0)
            print(f"[train] place skill: policy output head zeroed on dims {dims}, bias {bias}")
        checkpoint_steps = checkpoint_step(args.checkpoint)
        if args.record_video:
            experiment_dir = args.checkpoint.split("/")[0]
            wandb_name = args.checkpoint.split("/")[1]
            cfg_trainer["video_name"] = wandb_name +"-"+str(checkpoint_steps)
            cfg_trainer["log_dir"] = experiment_dir
            cfg_trainer["record_video"] = True
        if not args.eval:
            cfg_trainer["initial_timestep"] = checkpoint_steps
            cfg_trainer["timesteps"] = checkpoint_steps + args.timesteps
            agent.set_running_mode("eval")
            # Reset learning rate to initial value to prevent KLAdaptiveRL collapse
            # When reward explodes in prev iteration, KL divergence causes LR -> 0
            # which gets saved in checkpoint and inherited by next iteration
            try:
                # skrl PPO uses self.optimizer (singular)
                # Stage-aware resume LR, keyed off composition depth (set via
                # EUREKA_REWARD_PATHS by ALL launch paths: sample, micro-iter,
                # full-train). 3+ layers = lift stage (nav+grasp+lift): a converged
                # grasp policy collapses under a 5e-4 first update at resume
                # . 2 layers = manip, 0/1 = nav: keep 5e-4.
                # Single chokepoint -> no launch path can miss it.
                import os as _oslr
                _rp = _oslr.environ.get("EUREKA_REWARD_PATHS", "")
                _nlayers = len([p for p in _rp.split(",") if p.strip()]) if _rp else 0
                _reset_lr = 5e-5 if _nlayers >= 3 else 5e-4
                if place_skill:
                    _reset_lr = float(_oslr.environ.get("H2Q_PLACE_LR", "3e-4"))
                _lr_env = _oslr.environ.get("RESUME_LR_OVERRIDE", "")
                if _lr_env:
                    _reset_lr = float(_lr_env)
                print(f"[train] stage-aware resume LR: {_nlayers} reward layers -> LR {_reset_lr}"
                      + (f" (place skill, KL {cfg_ppo['learning_rate_scheduler_kwargs']['kl_threshold']})" if place_skill else ""))
                if hasattr(agent, "optimizer"):
                    for param_group in agent.optimizer.param_groups:
                        param_group["lr"] = _reset_lr
                    print(f"[train] Reset optimizer LR to {_reset_lr}")
                elif hasattr(agent, "optimizers"):
                    for optimizer in agent.optimizers:
                        for param_group in optimizer.param_groups:
                            param_group["lr"] = _reset_lr
                    print(f"[train] Reset optimizer LR to {_reset_lr}")
                else:
                    print("[train] WARNING: Could not find optimizer to reset LR")
                # Also reset KLAdaptiveRL scheduler state
                if hasattr(agent, "scheduler") and agent.scheduler is not None:
                    if hasattr(agent.scheduler, "_last_lr"):
                        agent.scheduler._last_lr = [_reset_lr]
                    if hasattr(agent.scheduler, "optimizer"):
                        for param_group in agent.scheduler.optimizer.param_groups:
                            param_group["lr"] = _reset_lr
                    print(f"[train] Reset scheduler LR to {_reset_lr}")
            except Exception as _e:
                print(f"[train] Could not reset learning rate: {_e}")
    
    trainer = SequentialTrainer(cfg=cfg_trainer, env=env, agents=agent)
    if args.wandb:
        import wandb
        wandb.save("data/cfg/" + cfg_file, policy="now")
        wandb.save("envs/b1z1_" + args.task[4:].lower() + ".py", policy="now")
        wandb.save("train_multistate.py", policy="now")
    if not args.eval:
        if not os.path.exists(os.path.join(args.experiment_dir, args.wandb_name, cfg_file)):
            copy_cfg(file_path, os.path.join(args.experiment_dir, args.wandb_name))
    
    return trainer
    
if __name__ == "__main__":
    trainer = get_trainer()
    trainer.train()
    
