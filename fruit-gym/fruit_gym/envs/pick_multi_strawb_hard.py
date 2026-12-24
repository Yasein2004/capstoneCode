import sys

import numpy as np
import os
from pathlib import Path
from typing import List, Optional, Union, Tuple
import yaml
import mujoco
from gymnasium import utils
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.envs.mujoco.mujoco_rendering import MujocoRenderer
from gymnasium.spaces import Box, Dict
from scipy.spatial.transform import Rotation

# External helpers (clean refactor)
from .constants import (
    PANDA_HOME,
    GRIPPER_HOME,
    GRIPPER_MIN,
    GRIPPER_MAX,
    PANDA_XYZ,
    CARTESIAN_BOUNDS,
    ROTATION_BOUNDS,
    default_obj_pos,
    gripper_sleep,
    grasp_threshold,
    ripe_mats,
)
from .control import (
    handle_gripper_control,
    run_opspace_substeps,
)
from .observation import get_obs
from .indexing import index_fruits_and_stems
from .reward import (
    compute_reward,
    RewardConfig,
    get_privileged_info,
    init_hybrid_state,
    init_potentials,
    init_task_records,
    rebase_potentials_after_removal,
    reset_staged_state,
    shaping_potential,
    shaping_terms,
)
from .mujoco_utils import snapshot_pending_removals, tick_removal_timers
import os
sys.path.append(r'C:\Users\ACER\Desktop\f_2\fruit-gym\fruit-gym')
from fruit_gym.controllers.opspace import opspace
from fruit_gym.randomisers.factory import build_randomisers


# ---------------------------
# Utilities
# ---------------------------

FIXED_SCENE_KEYS = ("position_deviation_std", "leaf_offsets")


def validate_fixed_scene(fixed_scene) -> dict:
    """Check a fixed_scene override and return it with plain float lists and str leaf indices.

    position_deviation_std: 3 stds (m) of the per-body placement noise of the plant pose randomiser
      (domain_randomization.object_positions.position_deviation_std in the YAML), used for the fixed
      scene only.  The same random draws are scaled, so only the spread of the seed-17 scene changes.
    leaf_offsets: {leaf plant index i: (dx, dy, dz) m} added to body vine_root_leaves_<i> after the
      plants are placed, before the reset settles the scene.
    """
    if not isinstance(fixed_scene, dict) or not fixed_scene:
        raise ValueError("fixed_scene must be a non-empty dict")
    unknown = set(fixed_scene) - set(FIXED_SCENE_KEYS)
    if unknown:
        raise ValueError(f"fixed_scene keys must be in {FIXED_SCENE_KEYS}, got {sorted(unknown)}")
    out = {}
    if "position_deviation_std" in fixed_scene:
        std = np.asarray(fixed_scene["position_deviation_std"], dtype=float)
        if std.shape != (3,) or not np.all(np.isfinite(std)) or np.any(std < 0):
            raise ValueError("fixed_scene position_deviation_std must be 3 finite numbers >= 0")
        out["position_deviation_std"] = [float(v) for v in std]
    if "leaf_offsets" in fixed_scene:
        offsets = fixed_scene["leaf_offsets"]
        if not isinstance(offsets, dict):
            raise ValueError("fixed_scene leaf_offsets must be a dict {leaf plant index: (dx, dy, dz)}")
        out["leaf_offsets"] = {}
        for key, value in offsets.items():
            if isinstance(key, bool) or not str(key).isdigit():
                raise ValueError(f"fixed_scene leaf_offsets index must be an integer >= 0, got {key!r}")
            off = np.asarray(value, dtype=float)
            if off.shape != (3,) or not np.all(np.isfinite(off)):
                raise ValueError(f"fixed_scene leaf_offsets[{key!r}] must be 3 finite numbers")
            out["leaf_offsets"][str(int(key))] = [float(v) for v in off]
    return out


def load_config(config_path: Union[str, Path]):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ---------------------------
# Environment
# ---------------------------

class PickMultiStrawbHardEnv(MujocoEnv, utils.EzPickle):
    r"""Hard-mode strawberry picking environment using shared helpers for control, obs, and indexing."""

    metadata = {"render_modes": ["human", "rgb_array", "depth_array"]}

    def __init__(
        self,
        image_obs: bool = True,
        randomize_domain: bool = False,
        ee_dof: int = 6,  # 3 for position, 3 for orientation
        control_dt: float = 0.05,
        physics_dt: float = 0.001,
        width: int = 480,
        height: int = 480,
        pos_scale: float = 0.0045,
        rot_scale: float = 0.065,
        cameras: Optional[List[str]] = None,
        reward_type: str = "dense",
        reward_scales: Optional[dict] = None,
        use_potential_rewards: bool = False,
        shaping_gamma: float = 0.99,
        disappear_delay_steps: int = 20,
        gripper_pause: bool = False,
        discrete_gripper: bool = True,
        render_mode: str = "rgb_array",
        config_path: Optional[Union[str, Path]] = None,
        include_privileged_obs: bool = False,
        settle_extra_s: float = 3.0,
        settle_v_tol: float = 0.003,
        settle_damping_scale: float = 0.3,
        potential_stem_rule: str = "nearest",
        disp_tol_m: float = 0.0,
        target_berry_grace_m: float = 0.0,
        task_records: bool = False,
        fixed_scene: Optional[dict] = None,
        **kwargs,
    ):
        control_dt, physics_dt, n_substeps = self._validate_timing(control_dt, physics_dt)
        settle_extra_s, settle_v_tol, settle_damping_scale = self._validate_settle(
            settle_extra_s, settle_v_tol, settle_damping_scale
        )
        if ee_dof not in (3, 4, 6):
            raise ValueError("ee_dof must be 3, 4, or 6")
        if (
            isinstance(disappear_delay_steps, (bool, np.bool_))
            or not isinstance(disappear_delay_steps, (int, np.integer))
            or disappear_delay_steps < 0
        ):
            raise ValueError("disappear_delay_steps must be a non-negative integer")

        utils.EzPickle.__init__(self, image_obs=image_obs, **kwargs)

        # Basic paths and timing
        p = Path(__file__).parent
        self.xml_path = os.path.join(p, "xmls")
        self.scene_path = os.path.join(self.xml_path, "scene.xml")
        self._control_dt = control_dt
        self._physics_dt = physics_dt
        self._n_substeps = n_substeps
        self._reset_settle_steps = int(np.ceil(0.5 / physics_dt))
        # Extra settling before the fruit reference positions are recorded (see
        # _settle_fruit_before_snapshot).
        self._settle_extra_s = settle_extra_s
        self._settle_v_tol = settle_v_tol
        self._settle_damping_scale = settle_damping_scale
        self._last_reset_stats = {}
        self._pending_texture_sync = []
        self.frame_skip = 1

        # Defaults
        if cameras is None:
            cameras = ["wrist1", "wrist2"]
        if not cameras:
            raise ValueError("cameras must contain at least one camera name")

        # Public config
        self.image_obs = image_obs
        self.randomize_domain = randomize_domain
        self.ee_dof = ee_dof
        self.render_mode = render_mode
        self.width = width
        self.height = height
        self.pos_scale = pos_scale
        self.rot_scale = rot_scale
        self._base_pos_scale = pos_scale  # for DR scaling
        self._base_rot_scale = rot_scale  # for DR scaling
        self.cameras = list(cameras)
        if reward_type in ("staged", "hybrid") and use_potential_rewards:
            raise ValueError(f"reward_type={reward_type!r} cannot be combined with use_potential_rewards=True")
        self.reward_type = reward_type
        self.gripper_pause = gripper_pause
        self.discrete_gripper = discrete_gripper
        self.include_privileged_obs = include_privileged_obs

        self.reward_cfg = RewardConfig(
            reward_type=reward_type,
            disappear_delay_steps=disappear_delay_steps,
            reward_scales=reward_scales,
            use_potential_rewards=use_potential_rewards,
            shaping_gamma=shaping_gamma,
            potential_stem_rule=potential_stem_rule,
            disp_tol_m=disp_tol_m,
            target_berry_grace_m=target_berry_grace_m,
            task_records=task_records,
        )
        self._pending_removals = {}
        self._grasped_pending = set()
        self._ripe_fruits_picked = 0
        self._unripe_fruits_picked = 0
        self._prev_phi_red = 0.0
        self._prev_phi_align = 0.0
        self._prev_phi_inbox = 0.0

        # Load YAML cfg (domain randomization, etc.)
        if config_path is None:
            config_path = Path(__file__).parent.parent / "configs" / "multi_strawb.yaml"
        self.cfg = load_config(config_path)

        # Fixed-scene overrides (stage 1 only; the randomised scenes keep the YAML as it is)
        self.fixed_scene = None
        if fixed_scene is not None:
            if randomize_domain:
                raise ValueError("fixed_scene applies to the fixed scene only; it cannot be combined "
                                 "with randomize_domain=True")
            self.fixed_scene = validate_fixed_scene(fixed_scene)
            std = self.fixed_scene.get("position_deviation_std")
            if std is not None:
                positions = self.cfg.get("domain_randomization", {}).get("object_positions")
                if not positions or not positions.get("enabled", False):
                    raise ValueError("fixed_scene position_deviation_std needs the YAML's "
                                     "domain_randomization.object_positions to be enabled")
                positions["position_deviation_std"] = list(std)  # read back by environment_fingerprint
        a_cfg = self.cfg.get("domain_randomization", {}).get("action_scale", {})
        m = float(a_cfg.get("mult", 0.0))
        self._as_enabled = bool(a_cfg.get("enabled", False))
        self._pos_jitter = float(a_cfg.get("pos_mult", m))  # symmetric ±fraction
        self._rot_jitter = float(a_cfg.get("rot_mult", m))

        # Build randomisers once
        self._randomisers = build_randomisers(self.cfg, xml_dir=self.xml_path)

        # Observation space (state-only here; image keys added below if needed)
        state_space = {
            "tcp_pose": Box(-np.inf, np.inf, shape=(7,), dtype=np.float32),
            "tcp_vel": Box(-np.inf, np.inf, shape=(6,), dtype=np.float32),
            "gripper_pos": Box(-1, 1, shape=(1,), dtype=np.float32),
        }
        if self.discrete_gripper:
            state_space["gripper_vec"] = Box(0, 1, shape=(4,), dtype=np.float32)

        self.observation_space = Dict({"state": Dict(state_space)})

        # Privileged head for asymmetric RL critics
        if self.include_privileged_obs:
            priv_space = Dict({
                "min_red_distance":              Box(0, np.inf, shape=(1,), dtype=np.float32),
                "gripper_alignment_quality":     Box(0, np.inf, shape=(1,), dtype=np.float32),
                "good_grasp_detected":           Box(0.0, 1.0, shape=(1,), dtype=np.float32),
                "bad_grasp_detected":            Box(0.0, 1.0, shape=(1,), dtype=np.float32),
                "collision_detected":            Box(0.0, 1.0, shape=(1,), dtype=np.float32),
                "red_stems_in_box_count":        Box(0, 255, shape=(1,), dtype=np.float32),
                "green_stems_in_box_count":      Box(0, 255, shape=(1,), dtype=np.float32),
                "left_finger_contacts":          Box(0, 255, shape=(1,), dtype=np.float32),
                "right_finger_contacts":         Box(0, 255, shape=(1,), dtype=np.float32),
                "total_distractor_displacement": Box(0, np.inf, shape=(1,), dtype=np.float32),
            })
            self.observation_space["priv_state"] = priv_space
        if image_obs:
            self.observation_space["images"] = Dict()
            for cam in self.cameras:
                self.observation_space["images"][cam] = Box(
                    0, 255, shape=(self.height, self.width, 3), dtype=np.uint8
                )

        # Initialise MujocoEnv
        MujocoEnv.__init__(
            self,
            self.scene_path,
            self.frame_skip,
            observation_space=self.observation_space,
            render_mode=self.render_mode,
            width=self.width,
            height=self.height,
            **kwargs,
        )
        self.metadata = {
            **self.metadata,
            "render_fps": max(1, int(round(1.0 / self._control_dt))),
        }
        self.model.opt.timestep = self._physics_dt

        # Action space: xyz + rpy + gripper (depending on ee_dof)
        self.action_space = Box(
            np.array([-1.0] * (self.ee_dof + 1), dtype=np.float32),
            np.array([1.0] * (self.ee_dof + 1), dtype=np.float32),
            dtype=np.float32,
        )

        self._closed = False
        self._set_renderer_camera(self.cameras[0])

        # Internal set-up
        self._bootstrap_constants()
        self._index_handles()
        self._init_state()

    # ---------------------------
    # Internal helpers
    # ---------------------------

    @staticmethod
    def _validate_timing(control_dt: float, physics_dt: float) -> tuple[float, float, int]:
        try:
            control_dt = float(control_dt)
            physics_dt = float(physics_dt)
        except (TypeError, ValueError) as exc:
            raise ValueError("control_dt and physics_dt must be positive finite numbers") from exc

        if not np.isfinite(control_dt) or control_dt <= 0:
            raise ValueError("control_dt must be a positive finite number")
        if not np.isfinite(physics_dt) or physics_dt <= 0:
            raise ValueError("physics_dt must be a positive finite number")

        ratio = control_dt / physics_dt
        n_substeps = int(round(ratio))
        if n_substeps < 1 or not np.isclose(ratio, n_substeps, rtol=1e-10, atol=1e-12):
            raise ValueError("control_dt must be an integer multiple of physics_dt")
        return control_dt, physics_dt, n_substeps

    @staticmethod
    def _validate_settle(settle_extra_s, settle_v_tol, settle_damping_scale) -> tuple[float, float, float]:
        values = {}
        for name, value in (
            ("settle_extra_s", settle_extra_s),
            ("settle_v_tol", settle_v_tol),
            ("settle_damping_scale", settle_damping_scale),
        ):
            try:
                value = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} must be a finite number") from exc
            if not np.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
            values[name] = value
        if values["settle_extra_s"] < 0:
            raise ValueError("settle_extra_s must be non-negative")
        if values["settle_v_tol"] <= 0:
            raise ValueError("settle_v_tol must be positive")
        if not 0 < values["settle_damping_scale"] <= 1:
            raise ValueError("settle_damping_scale must be in (0, 1]")
        return values["settle_extra_s"], values["settle_v_tol"], values["settle_damping_scale"]

    def _bootstrap_constants(self) -> None:
        """Mirror constants to instance attributes used by helpers for compatibility."""
        self._PANDA_HOME = PANDA_HOME.astype(np.float32)
        self._GRIPPER_HOME = GRIPPER_HOME.astype(np.float32)
        self._GRIPPER_MAX = float(GRIPPER_MAX)
        self._GRIPPER_MIN = float(GRIPPER_MIN)
        self._CARTESIAN_BOUNDS = CARTESIAN_BOUNDS.astype(np.float32)
        self._ROTATION_BOUNDS = ROTATION_BOUNDS.astype(np.float32)
        self.ripe_mats = set(ripe_mats)
        self.gripper_sleep = float(gripper_sleep)
        self.grasp_threshold = float(grasp_threshold)

    def _index_handles(self) -> None:
        self._panda_dof_ids = np.array([self.model.joint(f"joint{i}").id for i in range(1, 8)])
        self._panda_ctrl_ids = np.array([self.model.actuator(f"actuator{i}").id for i in range(1, 8)])
        self._gripper_ctrl_id = self.model.actuator("fingers_actuator").id
        self._pinch_site_id = self.model.site("pinch").id

    def _set_renderer_camera(self, camera_name: str) -> None:
        camera_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if camera_id < 0:
            raise ValueError(f"Unknown MuJoCo camera: {camera_name!r}")
        if self.mujoco_renderer is not None:
            self.mujoco_renderer.camera_id = camera_id

    def _render_camera(self, camera_name: str, render_mode: str = "rgb_array"):
        if self.mujoco_renderer is None:
            raise RuntimeError("Cannot render a closed environment")
        self._set_renderer_camera(camera_name)
        if render_mode in {"rgb_array", "depth_array", "rgbd_tuple"}:
            viewer = self._offscreen_viewer()
            return viewer.render(render_mode, camera_id=self.mujoco_renderer.camera_id)
        return self.mujoco_renderer.render(render_mode)

    def _offscreen_viewer(self):
        """Return this env's offscreen viewer with its OpenGL context made current.

        gymnasium binds a GLFW context only when it is created (or when one renderer
        owns several viewers), so with two envs in one process the context created
        last stays current and the other env would render into it with the wrong GPU
        assets.  Re-binding is cheap, so do it before every use.
        """
        viewer = self.mujoco_renderer._get_viewer("rgb_array")
        viewer.make_context_current()
        return viewer

    # Model sizes that determine the layout of an MjrContext / MjvScene.
    _GPU_ASSET_COUNT_FIELDS = ("nmesh", "ntex", "nmat", "nhfield", "nskin", "nflex")

    @classmethod
    def _gpu_asset_counts(cls, model) -> tuple:
        return tuple(int(getattr(model, name, 0)) for name in cls._GPU_ASSET_COUNT_FIELDS)

    @staticmethod
    def _context_material_table_matches(con, model) -> bool:
        """True if the material->texture table cached in `con` matches `model`.

        mjr_makeContext copies texrepeat/texuniform only for textured materials,
        so those are compared for textured materials only.
        """
        nmat = int(model.nmat)
        if nmat == 0:
            return True
        texid = np.asarray(model.mat_texid).reshape(nmat, -1)
        if not np.array_equal(np.asarray(con.mat_texid)[: texid.size], texid.ravel()):
            return False
        textured = np.any(texid >= 0, axis=1)
        con_uniform = np.asarray(con.mat_texuniform)[:nmat]
        con_repeat = np.asarray(con.mat_texrepeat)[: 2 * nmat].reshape(nmat, 2)
        return bool(
            np.array_equal(con_uniform[textured], np.asarray(model.mat_texuniform)[textured])
            and np.allclose(con_repeat[textured], np.asarray(model.mat_texrepeat)[textured])
        )

    @staticmethod
    def _texture_segment(model, i: int):
        size = int(model.tex_width[i]) * int(model.tex_height[i]) * int(model.tex_nchannel[i])
        adr = int(model.tex_adr[i])
        return slice(adr, adr + size)

    @classmethod
    def _texture_differs(cls, old_model, new_model, i: int) -> bool:
        def shape(m):
            return (int(m.tex_type[i]), int(m.tex_width[i]), int(m.tex_height[i]), int(m.tex_nchannel[i]))

        if shape(old_model) != shape(new_model):
            return True
        return not np.array_equal(
            old_model.tex_data[cls._texture_segment(old_model, i)],
            new_model.tex_data[cls._texture_segment(new_model, i)],
        )

    # (data array, address array, count array, values per element) uploaded by mjr_uploadMesh.
    _MESH_ARRAYS = (
        ("mesh_vert", "mesh_vertadr", "mesh_vertnum", 3),
        ("mesh_normal", "mesh_normaladr", "mesh_normalnum", 3),
        ("mesh_texcoord", "mesh_texcoordadr", "mesh_texcoordnum", 2),
        ("mesh_face", "mesh_faceadr", "mesh_facenum", 3),
        ("mesh_facenormal", "mesh_faceadr", "mesh_facenum", 3),
        ("mesh_facetexcoord", "mesh_faceadr", "mesh_facenum", 3),
    )

    @classmethod
    def _mesh_differs(cls, old_model, new_model, i: int) -> bool:
        for data_name, adr_name, num_name, width in cls._MESH_ARRAYS:
            n_old = int(getattr(old_model, num_name)[i])
            n_new = int(getattr(new_model, num_name)[i])
            if n_old != n_new:
                return True
            a_old = int(getattr(old_model, adr_name)[i])
            a_new = int(getattr(new_model, adr_name)[i])
            if n_new == 0 or a_old < 0 or a_new < 0:
                if (a_old < 0) != (a_new < 0):
                    return True
                continue
            old = getattr(old_model, data_name).reshape(-1)[a_old * width:(a_old + n_new) * width]
            new = getattr(new_model, data_name).reshape(-1)[a_new * width:(a_new + n_new) * width]
            if not np.array_equal(old, new):
                return True
        return False

    def _refresh_viewer_gpu_assets(self, viewer, built_from):
        """Bring the viewer's MjrContext in line with the freshly compiled self.model.

        reset_model recompiles the model every episode and the scale/mesh
        randomisers change mesh vertices, so the meshes uploaded when the context
        was created would be drawn at stale sizes.  Re-upload into the viewer's own
        context (which is never freed, see _rebuild_renderer) every mesh whose
        geometry differs from `built_from` (the model the context currently
        mirrors), and every height field.  If the asset layout differs from
        `built_from`, rebuild the context in place instead.

        Returns the texture plan _sync_viewer_textures needs once the randomisers
        have run: {"rebuilt": bool, "stale": {texture id: compiled pixels} for the
        textures whose compiled pixels differ from what the context holds,
        "compiled": {texture id: compiled pixels} of every texture if the context
        was rebuilt (it then holds the compiled pixels), else None}.
        """
        model = self.model
        viewer.make_context_current()
        con = viewer.con
        if (
            self._gpu_asset_counts(built_from) != self._gpu_asset_counts(model)
            or int(con.ntexture) != int(model.ntex)
            or not self._context_material_table_matches(con, model)
        ):
            con.free()
            viewer.con = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
            viewer.scn = mujoco.MjvScene(model, int(viewer.scn.maxgeom))
            viewer._set_mujoco_buffer()
            return {
                "rebuilt": True,
                "stale": {},
                "compiled": {
                    i: model.tex_data[self._texture_segment(model, i)].copy()
                    for i in range(int(model.ntex))
                },
            }
        for i in range(int(model.nmesh)):
            if self._mesh_differs(built_from, model, i):
                mujoco.mjr_uploadMesh(model, con, i)
        for i in range(int(model.nhfield)):
            mujoco.mjr_uploadHField(model, con, i)
        return {
            "rebuilt": False,
            "stale": {
                i: model.tex_data[self._texture_segment(model, i)].copy()
                for i in range(int(model.ntex))
                if self._texture_differs(built_from, model, i)
            },
            "compiled": None,
        }

    def _sync_viewer_textures(self) -> None:
        """Upload the textures whose pixels differ from what each context holds.

        Called after the model-level randomisers.  Invariant: a context's textures
        equal the tex_data of the model its viewer pointed at after the previous
        sync (`built_from`), or the compiled pixels if the context was just rebuilt,
        because everything that uploads into the context (the skybox randomiser,
        this method) writes model.tex_data first.  A texture a randomiser modified
        during this reset was already uploaded by it into the "rgb_array" viewer's
        context (the only context passed as ctx), so it is skipped there; other
        viewers (e.g. "human") get every texture that differs from what they hold.
        This avoids uploading the 512x3072 skybox cube map (~150 ms) twice per reset.
        """
        pending, self._pending_texture_sync = self._pending_texture_sync, []
        model = self.model
        for viewer_key, viewer, built_from, plan in pending:
            if viewer.model is not model:
                continue
            viewer.make_context_current()
            receives_ctx = viewer_key == "rgb_array"
            stale, compiled = plan["stale"], plan["compiled"]
            for i in range(int(model.ntex)):
                current = model.tex_data[self._texture_segment(model, i)]
                if i in stale:
                    # The context holds built_from's pixels; upload unless a
                    # randomiser already uploaded its own version through ctx.
                    if receives_ctx and not np.array_equal(current, stale[i]):
                        continue
                elif receives_ctx:
                    continue
                elif compiled is not None:
                    if np.array_equal(current, compiled[i]):
                        continue
                elif not self._texture_differs(built_from, model, i):
                    continue
                mujoco.mjr_uploadTexture(model, viewer.con, i)

    def _rebuild_renderer(self) -> None:
        """Point the existing renderer at the new model/data and refresh its GPU assets.

        The renderer and its OpenGL contexts are deliberately reused: closing a
        gymnasium OffScreenViewer calls glfw.terminate(), which destroys every GLFW
        context in the process (including those of other envs).  Meshes are
        re-uploaded here; textures are synchronised by _sync_viewer_textures once
        the model-level randomisers have run.
        """
        self._pending_texture_sync = []
        if getattr(self, "mujoco_renderer", None) is None:
            self.mujoco_renderer = MujocoRenderer(
                self.model,
                self.data,
                width=self.width,
                height=self.height,
                camera_name=self.cameras[0],
            )
        else:
            self.mujoco_renderer.model = self.model
            self.mujoco_renderer.data = self.data
            for viewer_key in ("human", "rgb_array", "depth_array"):
                viewer = self.mujoco_renderer._viewers.get(viewer_key)
                if viewer is not None:
                    built_from = viewer.model
                    viewer.model = self.model
                    viewer.data = self.data
                    plan = self._refresh_viewer_gpu_assets(viewer, built_from)
                    self._pending_texture_sync.append((viewer_key, viewer, built_from, plan))

    def _apply_leaf_offsets(self) -> None:
        """Move the leaf plants of the fixed scene by fixed_scene["leaf_offsets"] (after the pose
        randomiser placed them, before the reset settles the scene)."""
        offsets = (self.fixed_scene or {}).get("leaf_offsets")
        if not offsets:
            return
        for index, offset in offsets.items():
            name = f"vine_root_leaves_{index}"
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid < 0:
                raise ValueError(f"fixed_scene leaf_offsets: the scene has no body {name!r}")
            self.model.body_pos[bid] += np.asarray(offset, dtype=float)

    def reset(self, *, seed=None, options=None):
        """`options`: wishes for this one scene that the randomisers of the settings file understand
        (configs/x02_bush_natural.yaml: places, random_look, background).  Without options the scene is
        fully random; nothing is kept from an earlier reset."""
        options = dict(options or {})
        unknown = set(options) - {name for r in self._randomisers for name in r.options}
        if unknown:
            raise ValueError(f"these scenes do not know the reset options {sorted(unknown)}")
        for r in self._randomisers:
            r.begin_episode(options, seed)
        return super().reset(seed=seed, options=options)

    def _reset_episode_state(self) -> None:
        self.prev_action = np.zeros(self.action_space.shape, dtype=np.float32)
        self.grasp = -1.0
        self.prev_grasp = 0.0
        self.prev_grasp_time = self.data.time - self.gripper_sleep
        self.gripper_state = 0
        self.prev_gripper_state = 0
        self.gripper_blocked = False
        self.gripper_vec = self.gripper_dict["open"].copy()

        self._pending_removals = {}
        self._grasped_pending = set()
        self._grasped_unripe_pending = set()
        self._ripe_fruits_picked = 0
        self._unripe_fruits_picked = 0
        self._prev_phi_red = 0.0
        self._prev_phi_align = 0.0
        self._prev_phi_inbox = 0.0
        self._progress_best = None  # task records (potential_v3pro); set by init_task_records
        self._ready_best = {}
        reset_staged_state(self)
        self.current_privileged_info = None

    def _init_state(self) -> None:
        self.gripper_dict = {
            "open": np.array([1, 0, 0, 0], dtype=np.float32),
            "closed": np.array([0, 1, 0, 0], dtype=np.float32),
            "opening": np.array([0, 0, 1, 0], dtype=np.float32),
            "closing": np.array([0, 0, 0, 1], dtype=np.float32),
        }
        self.prev_action = np.zeros(self.action_space.shape, dtype=np.float32)
        self.prev_grasp_time = 0.0
        self.prev_grasp = 0.0
        self.gripper_state = 0
        self.prev_gripper_state = 0
        self.gripper_blocked = False

        for cam in self.cameras:
            setattr(self, f"{cam}_pos", self.model.body_pos[self.model.body(cam).id].copy())
            setattr(self, f"{cam}_quat", self.model.body_quat[self.model.body(cam).id].copy())
        self.init_light_pos = self.model.body_pos[self.model.body("light0").id].copy()

        self.initial_position = np.array([0.1, 0.0, 0.75], dtype=np.float32)
        self.initial_orientation = np.array([0.725, 0.0, 0.688, 0.0], dtype=np.float32)
        self.initial_rotation = Rotation.from_quat(self.initial_orientation)

        self.init_headlight_diffuse = self.model.vis.headlight.diffuse.copy()
        self.init_headlight_ambient = self.model.vis.headlight.ambient.copy()
        self.init_headlight_specular = self.model.vis.headlight.specular.copy()

        self._reset_arm_and_gripper()

    # ---------------------------
    # MujocoEnv overrides
    # ---------------------------

    @property
    def dt(self) -> float:
        return self._control_dt

    def _initialize_simulation(self) -> Tuple[mujoco.MjModel, mujoco.MjData]:
        self._base_spec = mujoco.MjSpec.from_file(self.scene_path)
        self._mj_spec = self._base_spec.copy()
        model = self._base_spec.compile()
        model.opt.timestep = self._physics_dt
        model.vis.global_.offwidth = self.width
        model.vis.global_.offheight = self.height
        data = mujoco.MjData(model)
        return model, data

    # Maximum number of compile/settle attempts in reset_model before giving up.
    _max_reset_attempts = 100

    def _opspace_hold_step(self) -> None:
        """One physics step holding the pinch site at the mocap target (reset settling)."""
        tau = opspace(
            model=self.model,
            data=self.data,
            site_id=self._pinch_site_id,
            dof_ids=self._panda_dof_ids,
            pos=self.data.mocap_pos[0],
            ori=self.data.mocap_quat[0],
            joint=self._PANDA_HOME,
            gravity_comp=True,
        )
        self.data.ctrl[self._panda_ctrl_ids] = tau
        mujoco.mj_step(self.model, self.data)

    def _pinch_pose_is_finite(self) -> bool:
        return bool(
            np.all(np.isfinite(self.data.sensor("pinch_pos").data))
            and np.all(np.isfinite(self.data.sensor("pinch_quat").data))
        )

    def _plant_dof_ids(self) -> np.ndarray:
        """DoFs that do not belong to the robot (arm joints and fingers), i.e. the plants."""
        robot_joints = {int(j) for j in self._panda_dof_ids}
        for name in ("finger_joint1", "finger_joint2"):
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid >= 0:
                robot_joints.add(int(jid))
        dof_jnt = np.asarray(self.model.dof_jntid)
        return np.flatnonzero(~np.isin(dof_jnt, sorted(robot_joints)))

    def _settle_fruit_before_snapshot(self) -> bool:
        """Let the vines finish sagging before the fruit reference positions are taken.

        After the 0.5 s settle the vines are still moving (measured: with an idle
        robot ripe fruit drifted up to 4.7 cm from the old snapshot, and the pick
        check in reward.py requires < 5 cm).  Keep holding the arm with the same
        opspace hold and step in ~0.1 s chunks until the fastest fruit moves slower
        than settle_v_tol (finite difference over the chunk) or settle_extra_s of
        simulated time has passed.

        The vine joints are heavily over-damped, so the sag creeps slowly.  While
        the speed is above the tolerance the plant DoF damping is temporarily
        scaled by settle_damping_scale (the equilibrium is unchanged, it is only
        reached sooner); the stopping test is always confirmed on a chunk run with
        the original damping, which is restored before returning.

        Returns False if the simulation became non-finite.
        """
        dt = self._physics_dt
        max_steps = int(round(self._settle_extra_s / dt))
        chunk = max(1, int(round(0.1 / dt)))
        gids = np.array(
            [int(inst.fruit_geoms[0]) for inst in self.fruit_instances.values() if inst.fruit_geoms],
            dtype=int,
        )
        steps = 0
        speed = float("nan")
        if max_steps > 0 and gids.size > 0:
            plant_dofs = self._plant_dof_ids()
            damping = self.model.dof_damping[plant_dofs].copy()
            reduced = self._settle_damping_scale != 1.0 and plant_dofs.size > 0
            if reduced:
                self.model.dof_damping[plant_dofs] = damping * self._settle_damping_scale
            try:
                while steps < max_steps:
                    n = min(chunk, max_steps - steps)
                    p0 = self.data.geom_xpos[gids].copy()
                    for _ in range(n):
                        self._opspace_hold_step()
                    steps += n
                    disp = self.data.geom_xpos[gids] - p0
                    if not np.all(np.isfinite(disp)):
                        return False
                    speed = float(np.max(np.linalg.norm(disp, axis=1))) / (n * dt)
                    if speed < self._settle_v_tol:
                        if not reduced:
                            break
                        # Confirm with the original damping on the next chunk.
                        self.model.dof_damping[plant_dofs] = damping
                        reduced = False
            finally:
                self.model.dof_damping[plant_dofs] = damping
        self._last_reset_stats.update(
            settle_extra_time=steps * dt,
            settle_final_speed=speed,
        )
        return self._pinch_pose_is_finite()

    def reset_model(self):
        self._last_reset_stats = {}
        for attempt in range(1, self._max_reset_attempts + 1):
            self._mj_spec = self._base_spec.copy()
            rng = self.np_random if self.randomize_domain else np.random.default_rng(17)

            for r in self._randomisers:
                if r.affects_spec:
                    r.apply(spec=self._mj_spec, model=None, data=None, rng=rng, ctx=None)

            self.model = self._mj_spec.compile()
            self.model.opt.timestep = self._physics_dt
            self.model.vis.global_.offwidth = self.width
            self.model.vis.global_.offheight = self.height
            self.data = mujoco.MjData(self.model)
            self._rebuild_renderer()
            self._index_handles()
            # Every spawned plant is still at its default mount here (the pose
            # randomiser moves them below), so they all overlap: with collisions
            # enabled this forward/step generated thousands of contacts (up to
            # 1.6 GB of arena) and kicked the plants.  Only the arm kinematics matter.
            self._reset_arm_and_gripper(disable_contacts=True)

            self.data.mocap_pos[0] = self.initial_position
            self.data.mocap_quat[0] = np.roll(self.initial_orientation, 1)

            for r in self._randomisers:
                if not r.affects_spec:
                    ctx = None
                    if r.needs_ctx:
                        # Bind this env's context first: textures uploaded through
                        # ctx must land in this env's context, not another env's.
                        ctx = self._offscreen_viewer().con
                    r.apply(spec=None, model=self.model, data=self.data, rng=rng, ctx=ctx)
            self._apply_leaf_offsets()
            self._sync_viewer_textures()

            self.data.qvel[:] = 0
            self.data.qacc[:] = 0
            self.data.qfrc_applied[:] = 0
            self.data.xfrc_applied[:] = 0
            mujoco.mj_forward(self.model, self.data)

            if not self.randomize_domain:
                self.data.mocap_pos[0] = self.initial_position
                self.data.mocap_quat[0] = np.roll(self.initial_orientation, 1)

            desired_pos = self.data.mocap_pos[0].copy()
            desired_quat = self.data.mocap_quat[0].copy()

            for _ in range(self._reset_settle_steps):
                self._opspace_hold_step()

            # Every failure path below falls through to the next attempt, so the
            # attempt cap applies to all of them (a persistent NaN used to loop forever).
            if not self._pinch_pose_is_finite():
                continue

            current_pos = self.data.sensor("pinch_pos").data.copy()
            current_quat = self.data.sensor("pinch_quat").data.copy()
            pos_diff = np.linalg.norm(current_pos - desired_pos)
            cq = current_quat / np.linalg.norm(current_quat)
            dq = desired_quat / np.linalg.norm(desired_quat)
            dot = float(np.clip(abs(np.dot(cq, dq)), -1.0, 1.0))
            orient_diff = 2 * np.arccos(dot)

            if not (pos_diff < 0.1 and orient_diff < 0.2):
                continue

            (
                fruit_instances,
                ripe_ids,
                unripe_ids,
                stem_to_fruit,
            ) = index_fruits_and_stems(self.model, ripe_mats=self.ripe_mats)

            self.fruit_instances = {int(fid): inst for fid, inst in fruit_instances.items()}
            self.ripe_ids = [int(i) for i in ripe_ids]
            self.unripe_ids = [int(i) for i in unripe_ids]
            self.stem_to_fruit = {int(k): int(v) for k, v in stem_to_fruit.items()}

            if not self._settle_fruit_before_snapshot():
                continue
            if any(r.after_settle(self, rng) is False for r in self._randomisers):
                continue  # this scene cannot be used (configs/x02_bush_natural.yaml): draw the next one

            self.red_blocks = sorted(self.ripe_ids)
            self.green_blocks = sorted(self.unripe_ids)

            self.red_positions = {}
            self.green_positions = {}

            for fid in self.red_blocks:
                inst = self.fruit_instances.get(fid)
                if inst and getattr(inst, "fruit_geoms", None):
                    gid = int(inst.fruit_geoms[0])
                    self.red_positions[fid] = self.data.geom_xpos[gid].copy()

            for fid in self.green_blocks:
                inst = self.fruit_instances.get(fid)
                if inst and getattr(inst, "fruit_geoms", None):
                    gid = int(inst.fruit_geoms[0])
                    self.green_positions[fid] = self.data.geom_xpos[gid].copy()

            self._reset_episode_state()

            if self.randomize_domain and self._as_enabled:
                pos_mult = self.np_random.uniform(1.0 - self._pos_jitter, 1.0 + self._pos_jitter) if self._pos_jitter > 0.0 else 1.0
                rot_mult = self.np_random.uniform(1.0 - self._rot_jitter, 1.0 + self._rot_jitter) if self._rot_jitter > 0.0 else 1.0
                self.pos_scale = self._base_pos_scale * pos_mult
                self.rot_scale = self._base_rot_scale * rot_mult
            else:
                self.pos_scale = self._base_pos_scale
                self.rot_scale = self._base_rot_scale

            priv = None
            if self.reward_cfg.use_potential_rewards or self.include_privileged_obs:
                priv = get_privileged_info(self)
            if self.reward_cfg.use_potential_rewards:
                # Start the shaping from the potentials of the actual initial state;
                # starting from 0 put a spurious -Phi(s0) term on the first step.
                init_potentials(self, priv)
            if self.reward_cfg.task_records:
                init_task_records(self)
            if self.reward_cfg.reward_type == "hybrid":
                init_hybrid_state(self)  # stem rest positions of the settled scene
            if self.include_privileged_obs:
                self.current_privileged_info = priv
            self._last_reset_stats["attempts"] = attempt
            for r in self._randomisers:
                self._last_reset_stats.update(r.episode_stats())
            return get_obs(self)

        raise RuntimeError(
            f"Failed to achieve valid reset after {self._max_reset_attempts} attempts"
        )

    def step(self, action):
        if np.array(action).shape != self.action_space.shape:
            raise ValueError("Action dimension mismatch")
        action = np.clip(action, self.action_space.low, self.action_space.high)

        if self.ee_dof == 3:
            z, y, x, grasp = action
            drot = None
        elif self.ee_dof == 4:
            z, y, x, yaw, grasp = action
            drot = np.array([0.0, 0.0, yaw]) * self.rot_scale
        elif self.ee_dof == 6:
            z, y, x, roll, pitch, yaw, grasp = action
            drot = np.array([roll, pitch, yaw]) * self.rot_scale
        else:
            raise ValueError("ee_dof must be 3, 4, or 6")

        dpos_local = np.array([x, y, z], dtype=np.float32) * self.pos_scale
        current_quat_xyzw = np.roll(self.data.sensor("pinch_quat").data, -1)
        current_rot = Rotation.from_quat(current_quat_xyzw)
        dpos_world = current_rot.apply(dpos_local)
        npos = np.clip(self.data.sensor("pinch_pos").data + dpos_world, *self._CARTESIAN_BOUNDS)
        self.data.mocap_pos[0] = npos

        if drot is not None:
            current_rot = Rotation.from_quat(current_quat_xyzw)
            action_rot = Rotation.from_euler("xyz", drot)
            new_rot = action_rot * current_rot
            rel_rot = self.initial_rotation.inv() * new_rot
            rel_euler = rel_rot.as_euler("xyz")
            clipped = np.clip(rel_euler, self._ROTATION_BOUNDS[0], self._ROTATION_BOUNDS[1])
            final_rot = self.initial_rotation * Rotation.from_euler("xyz", clipped)
            self.data.mocap_quat[0] = np.roll(final_rot.as_quat(), 1)

        handle_gripper_control(self, action)
        run_opspace_substeps(self, n_substeps=self._n_substeps, warmup_ratio=0.2)

        phi_prev = shaping_potential(self)
        pending_before = snapshot_pending_removals(self)
        reward, info = compute_reward(self, action)
        removed = tick_removal_timers(self, pending_before)
        if removed and self.reward_cfg.use_potential_rewards:
            # compute_reward evaluated Phi(s_t) with the removed fruit still present;
            # use the post-removal potentials (Phi = 0 once no ripe fruit remain).
            reward = float(np.clip(reward + rebase_potentials_after_removal(self, info), -1e4, 1e4))
        info["success"] = len(self.red_blocks) == 0
        # The potential-based shaping inside this step's reward (after any removal rebase) and the
        # weighted potential before and after the step; all 0 without potential shaping. Loggers
        # report reward - shaping as the task reward (student_rl/returns.py). Only reads.
        info["shaping"] = float(sum(info[k] for k in shaping_terms(self.reward_cfg)))
        info["shaping_phi_prev"] = phi_prev
        info["shaping_phi_next"] = shaping_potential(self)

        if self.include_privileged_obs:
            self.current_privileged_info = get_privileged_info(self)
        else:
            self.current_privileged_info = None

        obs = get_obs(self)
        if self.render_mode == "human":
            self.render()

        if self.reward_cfg.reward_type == "sparse":
            info["dense_reward"] = reward
            reward = 1.0 if info.get("r_grasp", 0.0) > 0 else 0.0
            info["shaping"] = info["shaping_phi_prev"] = info["shaping_phi_next"] = 0.0  # no shaping in it
        terminated = bool(info.get("success", False))
        self.prev_gripper_state = self.gripper_state
        self.prev_action = action.copy()
        return obs, reward, terminated, False, info

    def render(self):
        mode = self.render_mode or "rgb_array"
        return self._render_camera(self.cameras[0], mode)

    def close(self) -> None:
        if getattr(self, "_closed", False):
            return
        self._closed = True
        renderer = getattr(self, "mujoco_renderer", None)
        if renderer is not None:
            # Free only this env's GL resources.  gymnasium's viewer.close() also
            # calls glfw.terminate(), which would destroy the OpenGL contexts of
            # every other env still alive in this process.
            for viewer in list(renderer._viewers.values()):
                try:
                    viewer.make_context_current()
                    viewer.con.free()
                finally:
                    viewer.free()
            renderer._viewers.clear()
            renderer.viewer = None
        self.mujoco_renderer = None

    # ---------------------------
    # Robot reset helpers
    # ---------------------------

    def _reset_arm_and_gripper(self, disable_contacts: bool = False) -> None:
        disableflags = self.model.opt.disableflags
        if disable_contacts:
            self.model.opt.disableflags = disableflags | int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        try:
            self.data.qpos[self._panda_dof_ids] = self._PANDA_HOME
            self.data.qpos[7:9] = self._GRIPPER_HOME
            self.data.ctrl[self._gripper_ctrl_id] = self._GRIPPER_MAX
            self.gripper_vec = self.gripper_dict["open"]
            mujoco.mj_forward(self.model, self.data)
            self.data.mocap_pos[0] = self.data.sensor("pinch_pos").data.copy()
            self.data.mocap_quat[0] = self.data.sensor("pinch_quat").data.copy()
            mujoco.mj_step(self.model, self.data)
        finally:
            self.model.opt.disableflags = disableflags