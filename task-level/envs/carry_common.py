"""Paper task 3: carry an upright bottle from one table to another and set it down.

Shared by G1D1Carry, B1Z1Carry and CURICarry. The bottle takes the cube actor slot. The start
table stays the pick env's table actor. The goal table is a second fixed box.

Scene, fixed before training:
  * each top is 0.60 m by 1.00 m. G1 tops are 0.75 m high; B1 tops are 0.40 m;
  * start table centred at the origin, goal table centred 1.20 m to the right
    (0.20 m of clear gap, so the bottle cannot be slid across);
  * bottle: cylinder, 0.06 m across, 0.18 m tall, 0.2 kg, spawned upright on the
    start table;
  * success: the bottle standing on the goal table, nearly stopped, gripper open,
    and the grasp point clear of the bottle.
"""
import os

import torch
from isaacgym import gymapi
from isaacgym.torch_utils import quat_apply

BOTTLE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "asset", "bottle")
BOTTLE_URDF = "bottle.urdf"


TABLES_URDF = "tables.urdf"


def load_tables(gym, sim, friction=0.5):
    """G1 table actor: start top at the root, goal top 1.20 m along -y. Fixed base."""
    o = gymapi.AssetOptions()
    o.fix_base_link = True
    o.collapse_fixed_joints = False
    o.flip_visual_attachments = False
    o.disable_gravity = False
    o.density = 0.0
    asset = gym.load_asset(sim, BOTTLE_DIR, TABLES_URDF, o)
    assert asset is not None, f"table URDF failed to load from {BOTTLE_DIR}/{TABLES_URDF}"
    if friction is not None:
        sp = gym.get_asset_rigid_shape_properties(asset)
        for s in sp:
            s.friction = float(friction)
        gym.set_asset_rigid_shape_properties(asset, sp)
    return asset


def load_bottle(gym, sim, friction=2.0):
    o = gymapi.AssetOptions()
    o.fix_base_link = False
    o.collapse_fixed_joints = True
    o.flip_visual_attachments = False
    o.replace_cylinder_with_capsule = False
    o.disable_gravity = False
    o.density = 0.0  # keep the URDF mass (0.2 kg); a nonzero density would override it
    o.override_com = False
    o.override_inertia = False
    asset = gym.load_asset(sim, BOTTLE_DIR, BOTTLE_URDF, o)
    assert asset is not None, f"bottle URDF failed to load from {BOTTLE_DIR}/{BOTTLE_URDF}"
    if friction is not None:
        sp = gym.get_asset_rigid_shape_properties(asset)
        for s in sp:
            s.friction = float(friction)
        gym.set_asset_rigid_shape_properties(asset, sp)
    return asset


class CarryTask:
    """Bottle pose, hold, and placed-and-released success.

    Host env provides _bottle_root() (N, 13), _jaw_point() (N, 3), _jaw_forces() (N, 2),
    and _gripper_closed() (N,). The bottle root is the cube actor. base_obj_dis is the
    host's distance to that actor.
    """

    extra_metric_keys = ("placed_rate", "diag_frac_placed_ep", "diag_frac_on_goal",
                         "diag_frac_held_ep", "diag_frac_carried_ep", "goal_dist")

    def _carry_read_cfg(self, E):
        C = E.get("carry", {})
        self.table_top = float(C.get("tableTop", 0.40))
        self.table_xy = [float(v) for v in C.get("tableSize", [0.60, 1.00])]
        self.bottle_radius = float(C.get("bottleRadius", 0.03))
        self.bottle_height = float(C.get("bottleHeight", 0.18))
        self.bottle_half_h = 0.5 * self.bottle_height
        self.bottle_friction = float(C.get("bottleFriction", 2.0))
        self.start_xy = [float(v) for v in C.get("startXY", [0.0, 0.0])]
        self.goal_xy = [float(v) for v in C.get("goalXY", [0.0, -1.20])]
        self.held_dist = float(C.get("heldDist", 0.06))
        self.held_min_force = float(C.get("heldMinForce", 1.0))
        self.clear_dist = float(C.get("clearDist", 0.08))
        self.upright_min = float(C.get("uprightMin", 0.94))
        # Below this world-z of the bottle axis the bottle counts as tipped: not held, and the
        # host may reset on it. -1 disables both.
        self.tip_reset_up = float(os.environ.get("H2Q_TIP_RESET_UP") or C.get("tipResetUp", -1.0))
        self.place_z_tol = float(C.get("placeZTol", 0.04))
        self.place_speed = float(C.get("placeSpeed", 0.15))
        self.arrived_gate = float(C.get("arrivedGateDist", 0.75))
        # Held bottle this close to the goal-table centre counts as carried for the episode.
        self.carried_dist = float(C.get("carriedGoalDist", 0.30))

    def _carry_init_buffers(self):
        N, d = self.num_envs, self.device
        z = self.table_top + self.bottle_half_h
        self.place_pos = torch.tensor([self.goal_xy[0], self.goal_xy[1], z], device=d).repeat(N, 1)
        self.bottle_pos = torch.zeros(N, 3, device=d)
        self.goal_dist = torch.zeros(N, device=d)
        self.carry_height = torch.zeros(N, device=d)
        self.max_carry_height = torch.zeros(N, device=d)
        self.bottle_up = torch.ones(N, device=d)
        self.bottle_held = torch.zeros(N, dtype=torch.bool, device=d)
        self.on_goal = torch.zeros(N, dtype=torch.bool, device=d)
        self.placed = torch.zeros(N, dtype=torch.bool, device=d)
        self.held_ep = torch.zeros(N, dtype=torch.bool, device=d)
        self.carried_ep = torch.zeros(N, dtype=torch.bool, device=d)
        self.placed_ep = torch.zeros(N, dtype=torch.bool, device=d)
        self.jaw_force_held = torch.zeros(N, device=d)
        self._bottle_up_axis = torch.tensor([0.0, 0.0, 1.0], device=d).repeat(N, 1)

    def _carry_update(self):
        """curr_dist, hold, and placed from the current sim state."""
        root = self._bottle_root()
        self.bottle_pos[:] = root[:, :3]
        jaw = self._jaw_point()
        self.curr_dist[:] = torch.norm(jaw - self.bottle_pos, dim=-1)
        self.closest_dist = torch.where(self.closest_dist < 0, self.curr_dist,
                                        torch.minimum(self.closest_dist, self.curr_dist))
        self.goal_dist[:] = torch.norm(self.bottle_pos[:, :2] - self.place_pos[:, :2], dim=-1)
        self.carry_height[:] = self.bottle_pos[:, 2] - self.table_top - self.bottle_half_h
        self.max_carry_height[:] = torch.maximum(self.max_carry_height, self.carry_height)
        self.bottle_up[:] = quat_apply(root[:, 3:7], self._bottle_up_axis)[:, 2]
        f = self._jaw_forces()
        near = self.curr_dist < self.held_dist
        self.jaw_force_held[:] = f.mean(1) * near.float()
        self.bottle_held[:] = self._gripper_closed() & near & (f.min(1).values > self.held_min_force) \
            & (self.bottle_up > self.tip_reset_up)
        hx = 0.5 * self.table_xy[0] - self.bottle_radius
        hy = 0.5 * self.table_xy[1] - self.bottle_radius
        on_xy = ((self.bottle_pos[:, 0] - self.place_pos[:, 0]).abs() < hx) & \
                ((self.bottle_pos[:, 1] - self.place_pos[:, 1]).abs() < hy)
        on_z = (self.bottle_pos[:, 2] - self.place_pos[:, 2]).abs() < self.place_z_tol
        slow = torch.norm(root[:, 7:10], dim=-1) < self.place_speed
        upright = self.bottle_up > self.upright_min
        self.on_goal[:] = on_xy & on_z & upright & slow
        released = (~self._gripper_closed()) & (self.curr_dist > self.clear_dist)
        self.placed[:] = self.on_goal & released
        self.held_ep |= self.bottle_held
        self.carried_ep |= self.bottle_held & (self.goal_dist < self.carried_dist)
        newly = self.placed & ~self.placed_ep
        self.placed_ep |= self.placed
        self.success_counter += newly.long()
        self._carry_metrics()

    def _carry_reset(self, env_ids):
        self.goal_dist[env_ids] = 0.0
        self.carry_height[env_ids] = 0.0
        self.max_carry_height[env_ids] = 0.0
        self.bottle_up[env_ids] = 1.0
        self.bottle_held[env_ids] = False
        self.on_goal[env_ids] = False
        self.placed[env_ids] = False
        self.held_ep[env_ids] = False
        self.carried_ep[env_ids] = False
        self.placed_ep[env_ids] = False
        self.jaw_force_held[env_ids] = 0.0

    def _carry_metrics(self):
        from eureka_extensions.approach_stop import arrived_base_obj_dis as _arrived
        grip = self.actions[:, 6]
        x = self.extras
        x["base_obj_dis"] = self.base_obj_dis.mean().item()
        x["min_base_obj_dis"] = self.min_base_obj_dis.mean().item()
        x["arrived_base_obj_dis"] = _arrived(self.base_obj_dis, gate=self.arrived_gate)
        x["curr_dist"] = self.curr_dist.mean().item()
        x["closest_dist"] = self.closest_dist.mean().item()
        x["grasp_rate"] = self.bottle_held.float().mean().item()
        x["placed_rate"] = self.placed.float().mean().item()
        x["diag_frac_placed_ep"] = self.placed_ep.float().mean().item()
        x["diag_frac_on_goal"] = self.on_goal.float().mean().item()
        x["diag_frac_held_ep"] = self.held_ep.float().mean().item()
        x["diag_frac_carried_ep"] = self.carried_ep.float().mean().item()
        x["diag_frac_gripper_closed"] = (grip < -0.3).float().mean().item()
        x["goal_dist"] = self.goal_dist.mean().item()
        x["gt_reward"] = x["placed_rate"]

    def _carry_behavior_line(self):
        x = self.extras
        cd, close = self.curr_dist, self.closest_dist
        grip = self.actions[:, 6]
        return (f"[behavior] step={int(self.global_step_counter)} "
                f"curr_dist[min/mean/max]={cd.min().item():.3f}/{cd.mean().item():.3f}/{cd.max().item():.3f} "
                f"closest[min/mean]={close.min().item():.3f}/{close.mean().item():.3f} "
                f"gripper[min/mean/max]={grip.min().item():+.3f}/{grip.mean().item():+.3f}/{grip.max().item():+.3f} "
                f"grasp_rate={x['grasp_rate']:.2%} placed_rate={x['placed_rate']:.2%} "
                f"| DIAG frac_closed={x['diag_frac_gripper_closed']:.2%} "
                f"held_ep={x['diag_frac_held_ep']:.2%} carried_ep={x['diag_frac_carried_ep']:.2%} "
                f"placed_ep={x['diag_frac_placed_ep']:.2%} "
                f"on_goal={x['diag_frac_on_goal']:.2%} goal_dist={x['goal_dist']:.3f} "
                f"bottle_up={self.bottle_up.mean().item():.2f} "
                f"bdist[mean]={x['base_obj_dis']:.3f} bdist_min[mean]={x['min_base_obj_dis']:.3f} "
                f"arrived[mean]={x['arrived_base_obj_dis']:.3f}")

    def _carry_reward_state(self):
        return dict(
            curr_dist=self.curr_dist, closest_dist=self.closest_dist,
            base_obj_dis=self.base_obj_dis, min_base_obj_dis=self.min_base_obj_dis,
            bottle_pos=self.bottle_pos, gripper_force=self.jaw_force_held,
            goal_dist=self.goal_dist,
            carry_height=self.carry_height, max_carry_height=self.max_carry_height,
            bottle_up=self.bottle_up, on_goal=self.on_goal.float(), placed=self.placed.float(),
            base_object_distance_threshold=float(self.base_object_distace_threshold),
            global_step_counter=float(self.global_step_counter))

    def _carry_eureka_load(self):
        import importlib.util as ilu
        import logging
        import yaml
        log = logging.getLogger(__name__)
        multi = os.environ.get("EUREKA_REWARD_PATHS")
        paths = [os.path.abspath(x.strip()) for x in multi.split(",") if x.strip()] if multi \
            else [os.path.abspath(os.environ["EUREKA_REWARD_PATH"])]
        mp = os.environ.get("EUREKA_PARAMS_PATHS")
        pps = [x.strip() for x in mp.split(",")] if mp else (
            [os.environ["EUREKA_PARAMS_PATH"]] if os.environ.get("EUREKA_PARAMS_PATH") else [None] * len(paths))
        pps += [None] * (len(paths) - len(pps))
        fns, ppaths, plist, pmt = [], [], [], []
        for i, path in enumerate(paths):
            spec = ilu.spec_from_file_location(f"eureka_reward_stage{i}", path)
            mod = ilu.module_from_spec(spec); spec.loader.exec_module(mod)
            fns.append(mod.compute_reward_eureka)
            log.info(f"[EurekaReward] Stage {i}: loaded reward from {path}")
            pp = os.path.abspath(pps[i] or os.path.join(os.path.dirname(path), "eureka_params.json"))
            ppaths.append(pp)
            try:
                plist.append(self._load_eureka_params(pp)); pmt.append(os.path.getmtime(pp))
            except FileNotFoundError:
                plist.append({}); pmt.append(0.0)
        repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        man = yaml.safe_load(open(os.path.join(repo, "embodiments", self.MANIFEST, "manifest.yaml")))
        self._sig_names = [a["name"] for a in man["reward_signature"]]
        assert self._sig_names[-1] == "params", "manifest signature must end with params"
        self._eureka_params_paths, self._eureka_params_list, self._eureka_params_mtimes = ppaths, plist, pmt
        self._eureka_reward_fns = fns

    def _carry_eureka_reload(self):
        import logging
        k = len(self._eureka_params_paths) - 1
        pp = self._eureka_params_paths[k]
        try:
            mt = os.path.getmtime(pp)
        except OSError:
            return
        if mt > self._eureka_params_mtimes[k]:
            try:
                self._eureka_params_list[k] = self._load_eureka_params(pp)
                logging.getLogger(__name__).info(f"[EurekaReward] Reloaded stage {k} params from {pp}")
            except Exception as e:
                logging.getLogger(__name__).error(f"[EurekaReward] Failed to reload stage {k} params: {e}")
            self._eureka_params_mtimes[k] = mt

    def _carry_eureka_reward(self):
        if not hasattr(self, "_eureka_reward_fns"):
            self._carry_eureka_load()
        self._carry_eureka_reload()
        S = self._eureka_state()
        args = [S[n] for n in self._sig_names[:-1]]
        tags = ["nav", "manip", "lift", "place"]
        comp, total = {}, None
        for i, (fn, prm) in enumerate(zip(self._eureka_reward_fns, self._eureka_params_list)):
            r, rd = fn(*args, prm)
            total = r if total is None else total + r
            for k, v in rd.items():
                comp[f"{tags[i] if i < len(tags) else f'stage{i}'}/{k}"] = v
        self.rew_buf[:] = total
        return comp
