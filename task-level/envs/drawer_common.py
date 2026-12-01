"""Paper task 2: walk to a Sektion cabinet and pull its top drawer open by the handle.

Shared by G1D1Drawer, B1Z1Drawer and CURIDrawer. The cabinet (IsaacGym's sektion_cabinet_2,
copied to data/asset/sektion_cabinet) takes the cube's actor slot and the table is
parked under the floor, so actor order and ids stay those of the pick envs.

Fixed before training:
  * handle: the stock horizontal top-drawer bar, centre 0.70 m above the floor
    (stock cabinet standing on the floor), facing the robot spawn;
  * success: drawer >= openSuccessThreshold (0.10 m) open while held, where held =
    gripper commanded closed, jaw grasp point within heldDist (0.04 m) of the
    handle grasp point and more than heldMinForce (1 N) on each jaw.
"""
import os

import torch
from isaacgym import gymapi
from isaacgym.torch_utils import quat_apply, quat_from_euler_xyz

DRAWER_JOINT = (0.0515, 0.0, 0.3172)   # drawer_top_joint origin in the cabinet root frame; axis +x, 0..0.4 m
HANDLE_LOCAL = (0.2925, 0.0, 0.009)    # handle collision hull centre in the drawer_top frame
CAB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "asset", "sektion_cabinet")
CAB_URDF = "urdf/sektion_cabinet_2.urdf"
DRAWER_DOF = "drawer_top_joint"
DRAWER_BODY = "drawer_top"
HIDDEN_TABLE_Z = -2.0


def load_cabinet(gym, sim, friction=None):
    o = gymapi.AssetOptions()
    o.fix_base_link = True
    o.collapse_fixed_joints = True
    o.flip_visual_attachments = False
    o.disable_gravity = False
    o.default_dof_drive_mode = int(gymapi.DOF_MODE_NONE)
    o.armature = 0.005
    asset = gym.load_asset(sim, CAB_DIR, CAB_URDF, o)
    assert asset is not None, f"cabinet URDF failed to load from {CAB_DIR}/{CAB_URDF}"
    names = list(gym.get_asset_dof_names(asset))
    assert DRAWER_DOF in names, names
    if friction is not None:
        sp = gym.get_asset_rigid_shape_properties(asset)
        for s in sp:
            s.friction = float(friction)
        gym.set_asset_rigid_shape_properties(asset, sp)
    return asset, names


def configure_cabinet(gym, env_ptr, actor, names, damping=10.0, friction=0.0):
    """Top drawer slides passively (viscous damping as in IsaacGymEnvs FrankaCabinet); the
    bottom drawer and both doors are held shut."""
    props = gym.get_actor_dof_properties(env_ptr, actor)
    for i, n in enumerate(names):
        if n == DRAWER_DOF:
            props["driveMode"][i] = gymapi.DOF_MODE_NONE
            props["stiffness"][i] = 0.0
            props["damping"][i] = float(damping)
            props["friction"][i] = float(friction)
        else:
            props["driveMode"][i] = gymapi.DOF_MODE_POS
            props["stiffness"][i] = 800.0
            props["damping"][i] = 40.0
    gym.set_actor_dof_properties(env_ptr, actor, props)
    return names.index(DRAWER_DOF)


def drawer_body_index(gym, env_ptr, actor):
    idx = gym.find_actor_rigid_body_index(env_ptr, actor, DRAWER_BODY, gymapi.DOMAIN_ENV)
    assert idx >= 0, f"no {DRAWER_BODY} body in {gym.get_actor_rigid_body_names(env_ptr, actor)}"
    return idx


def cabinet_root_pos(handle_xy, handle_z, yaw):
    """Cabinet root position that puts the closed-drawer handle centre at (handle_xy, handle_z)."""
    import math
    ox, oy, oz = (DRAWER_JOINT[k] + HANDLE_LOCAL[k] for k in range(3))
    c, s = math.cos(yaw), math.sin(yaw)
    return (handle_xy[0] - (c * ox - s * oy), handle_xy[1] - (s * ox + c * oy), handle_z - oz)


class DrawerTask:
    """Drawer state, success and metrics. Host env provides _drawer_body_state() (N,13),
    _drawer_dof_state() (N,2), _jaw_point() (N,3), _jaw_forces() (N,2), _gripper_closed() (N,)
    and _jaw_axis() (N,3)."""

    extra_metric_keys = ("opened_rate", "diag_held_open", "diag_drawer_open", "diag_frac_drawer_moved",
                         "diag_frac_held_ep", "diag_frac_opened_ep")

    def _drawer_read_cfg(self, E):
        D = E.get("drawer", {})
        self.handle_z = float(D.get("handleHeight", 0.70))
        self.handle_xy = [float(v) for v in D.get("handleXY", [-0.3440, 0.0])]
        self.cab_yaw = float(D.get("cabinetYaw", 3.14159265))
        self.cab_friction = D.get("cabinetFriction", None)
        self.drawer_damping = float(D.get("drawerDamping", 10.0))
        self.drawer_friction = float(D.get("drawerFriction", 0.0))
        self.grasp_local = [float(v) for v in D["graspPointLocal"]]
        self.held_dist = float(D.get("heldDist", 0.04))
        self.held_min_force = float(D.get("heldMinForce", 1.0))
        self.open_success = float(D.get("openSuccessThreshold", 0.10))
        self.cab_pos = cabinet_root_pos(self.handle_xy, self.handle_z, self.cab_yaw)

    def _cabinet_quat(self, n):
        z = torch.zeros(n, device=self.device)
        return quat_from_euler_xyz(z, z, torch.full((n,), self.cab_yaw, device=self.device))

    def _cabinet_transform(self):
        import math
        t = gymapi.Transform()
        t.p = gymapi.Vec3(*self.cab_pos)
        t.r = gymapi.Quat(0.0, 0.0, math.sin(self.cab_yaw / 2), math.cos(self.cab_yaw / 2))
        return t

    def _hidden_table_transform(self):
        t = gymapi.Transform()
        t.p = gymapi.Vec3(self.cab_pos[0], self.cab_pos[1], HIDDEN_TABLE_Z)
        return t

    def _drawer_init_buffers(self):
        N, d = self.num_envs, self.device
        self.grasp_local_t = torch.tensor(self.grasp_local, device=d).repeat(N, 1)
        self.handle_pos = torch.zeros(N, 3, device=d)
        self.drawer_open = torch.zeros(N, device=d)
        self.drawer_vel = torch.zeros(N, device=d)
        self.max_drawer_open = torch.zeros(N, device=d)
        self.drawer_held = torch.zeros(N, dtype=torch.bool, device=d)
        self.drawer_opened = torch.zeros(N, dtype=torch.bool, device=d)
        self.held_ep = torch.zeros(N, dtype=torch.bool, device=d)
        self.opened_ep = torch.zeros(N, dtype=torch.bool, device=d)
        self.jaw_force_held = torch.zeros(N, device=d)
        self.jaw_axis_up = torch.zeros(N, device=d)

    def _handle_point(self):
        b = self._drawer_body_state()
        return b[:, :3] + quat_apply(b[:, 3:7], self.grasp_local_t)

    def _drawer_update(self):
        """curr_dist / held / opened from the current sim state."""
        self.handle_pos[:] = self._handle_point()
        ds = self._drawer_dof_state()
        self.drawer_open[:] = ds[:, 0]
        self.drawer_vel[:] = ds[:, 1]
        self.max_drawer_open[:] = torch.maximum(self.max_drawer_open, self.drawer_open)
        jaw = self._jaw_point()
        self.curr_dist[:] = torch.norm(jaw - self.handle_pos, dim=-1)
        self.closest_dist = torch.where(self.closest_dist < 0, self.curr_dist, torch.minimum(self.closest_dist, self.curr_dist))
        f = self._jaw_forces()
        near = self.curr_dist < self.held_dist
        self.jaw_force_held[:] = f.mean(1) * near.float()
        self.drawer_held[:] = self._gripper_closed() & near & (f.min(1).values > self.held_min_force)
        self.drawer_opened[:] = self.drawer_held & (self.drawer_open >= self.open_success)
        self.held_ep |= self.drawer_held
        newly = self.drawer_opened & ~self.opened_ep
        self.opened_ep |= self.drawer_opened
        self.success_counter += newly.long()
        self.jaw_axis_up[:] = self._jaw_axis()[:, 2].abs()

    def _drawer_reset(self, env_ids):
        self.drawer_open[env_ids] = 0.0
        self.drawer_vel[env_ids] = 0.0
        self.max_drawer_open[env_ids] = 0.0
        self.drawer_held[env_ids] = False
        self.drawer_opened[env_ids] = False
        self.held_ep[env_ids] = False
        self.opened_ep[env_ids] = False
        self.jaw_force_held[env_ids] = 0.0

    def _arrived_base_distances(self):
        """Distances fed to arrived_base_obj_dis. B1 and G1 count every env."""
        return self.base_obj_dis

    def _drawer_metrics(self, grip_action):
        from eureka_extensions.approach_stop import arrived_base_obj_dis as _arrived
        h = self.drawer_held.float()
        nh = h.sum().item()
        x = self.extras
        x["base_obj_dis"] = self.base_obj_dis.mean().item()
        x["min_base_obj_dis"] = self.min_base_obj_dis.mean().item()
        x["arrived_base_obj_dis"] = _arrived(self._arrived_base_distances(), gate=self.arrived_gate)
        x["curr_dist"] = self.curr_dist.mean().item()
        x["closest_dist"] = self.closest_dist.mean().item()
        x["grasp_rate"] = h.mean().item()
        x["opened_rate"] = self.drawer_opened.float().mean().item()
        x["diag_held_open"] = (self.drawer_open * h).sum().item() / nh if nh > 0 else 0.0
        x["diag_drawer_open"] = self.drawer_open.mean().item()
        x["diag_frac_drawer_moved"] = (self.drawer_open > 0.02).float().mean().item()
        x["diag_frac_gripper_closed"] = (grip_action < -0.3).float().mean().item()
        x["diag_frac_held_ep"] = self.held_ep.float().mean().item()
        x["diag_frac_opened_ep"] = self.opened_ep.float().mean().item()
        x["gt_reward"] = x["opened_rate"]

    def _drawer_behavior_line(self, grip_action):
        x = self.extras
        cd, close = self.curr_dist, self.closest_dist
        f = self._jaw_forces().min(1).values
        h = self.drawer_held
        fh = f[h].mean().item() if bool(h.any()) else 0.0
        return (f"[behavior] step={int(self.global_step_counter)} "
                f"curr_dist[min/mean/max]={cd.min().item():.3f}/{cd.mean().item():.3f}/{cd.max().item():.3f} "
                f"closest[min/mean]={close.min().item():.3f}/{close.mean().item():.3f} "
                f"gripper[min/mean/max]={grip_action.min().item():+.3f}/{grip_action.mean().item():+.3f}/{grip_action.max().item():+.3f} "
                f"grasp_rate={x['grasp_rate']:.2%} opened_rate={x['opened_rate']:.2%} "
                f"| DIAG frac_closed={x['diag_frac_gripper_closed']:.2%} "
                f"held_open={x['diag_held_open']:.3f} drawer[mean/max]={x['diag_drawer_open']:.3f}/{self.drawer_open.max().item():.3f} "
                f"moved={x['diag_frac_drawer_moved']:.2%} held_ep={x['diag_frac_held_ep']:.2%} opened_ep={x['diag_frac_opened_ep']:.2%} "
                f"jawF_held={fh:.1f} jaw_up={self.jaw_axis_up.mean().item():.2f} "
                f"bdist[mean]={x['base_obj_dis']:.3f} bdist_min[mean]={x['min_base_obj_dis']:.3f} "
                f"arrived[mean]={x['arrived_base_obj_dis']:.3f}")

    def _drawer_eureka_load(self):
        """Stage reward stack from EUREKA_REWARD_PATHS / EUREKA_PARAMS_PATHS; argument order from
        embodiments/<MANIFEST>/manifest.yaml."""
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

    def _drawer_eureka_reload(self):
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

    def _drawer_eureka_reward(self):
        """Pure composition: sum of every stage layer. Returns the per-component dict."""
        if not hasattr(self, "_eureka_reward_fns"):
            self._drawer_eureka_load()
        self._drawer_eureka_reload()
        S = self._eureka_state()
        args = [S[n] for n in self._sig_names[:-1]]
        tags = ["nav", "manip", "lift"]
        comp, total = {}, None
        for i, (fn, prm) in enumerate(zip(self._eureka_reward_fns, self._eureka_params_list)):
            r, rd = fn(*args, prm)
            total = r if total is None else total + r
            for k, v in rd.items():
                comp[f"{tags[i] if i < len(tags) else f'stage{i}'}/{k}"] = v
        self.rew_buf[:] = total
        return comp

    def _drawer_reward_state(self):
        return dict(
            curr_dist=self.curr_dist, closest_dist=self.closest_dist,
            base_obj_dis=self.base_obj_dis, min_base_obj_dis=self.min_base_obj_dis,
            handle_pos=self.handle_pos, gripper_force=self.jaw_force_held,
            drawer_open=self.drawer_open, max_drawer_open=self.max_drawer_open, drawer_vel=self.drawer_vel,
            drawer_opened=self.drawer_opened.float(), jaw_axis_up=self.jaw_axis_up,
            open_success_threshold=float(self.open_success),
            base_object_distance_threshold=float(self.base_object_distace_threshold),
            global_step_counter=float(self.global_step_counter))
