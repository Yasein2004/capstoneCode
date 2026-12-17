"""Third-person camera: watch the arm from outside, in an MP4 file or a live window.

The agent never sees this camera. It is a MuJoCo free camera (not a camera in the scene
XML), rendered in its own OpenGL context, so the model, the physics, the rewards, domain
randomization and ``--resume`` are unchanged: rendering only reads the simulation state.
The agent's wrist images stay within the environment's own rendering noise (replaying the
same states, a few pixels can differ by one brightness level, with or without this camera).

Used by train_fruitgym.py (low-resolution videos of the evaluation episodes, and a live
window opened and closed with a key while training runs) and by student_rl.evaluate_record
(full-resolution test of a finished run, with a screen-sized live window). Videos and
windows need OpenCV (``cv2``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np


@dataclass(frozen=True)
class ThirdPersonView:
    """A free camera: it looks at `lookat` from `distance` metres, at `azimuth` and
    `elevation` degrees (MuJoCo's convention: azimuth 90 looks along +y)."""

    lookat: tuple[float, float, float]
    distance: float
    azimuth: float
    elevation: float

    def camera(self) -> mujoco.MjvCamera:
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = self.lookat
        cam.distance = self.distance
        cam.azimuth = self.azimuth
        cam.elevation = self.elevation
        return cam


# The robot's left side, slightly from above: gripper, wrist, elbow and the ripe fruit
# (chosen on 2026-12-15 as "zoom A"; framed in 4:3, so keep a 4:3 frame to keep this view).
ZOOM_A = ThirdPersonView(lookat=(0.28, -0.04, 0.79), distance=1.00, azimuth=90.0, elevation=-10.0)

# During training: small, so the extra rendering is light on the GPU that trains the agent.
TRAINING_VIDEO_SIZE = (480, 360)
# After training: the largest 4:3 frame at 4K height (2160 lines), the most that common
# H.264/MPEG-4 players decode, and still exactly the zoom-A framing.
TEST_VIDEO_SIZE = (2880, 2160)

CODECS = ("mp4v", "h264")


def _rebind(env) -> None:
    """Make the environment's own OpenGL context current again.

    The environment binds its context before it renders or uploads textures, but rebinding
    here too means our context is never left current behind its back."""
    if getattr(env, "mujoco_renderer", None) is not None and hasattr(env, "_offscreen_viewer"):
        env._offscreen_viewer()


class SceneCamera:
    """Offscreen renderer for one free camera, at any size (the environment's own renderer
    is fixed at the 84x84 observation size).

    The environment recompiles its model at every reset, so make a new SceneCamera after
    each reset and close it at the end of the episode."""

    def __init__(self, env, width: int, height: int, view: ThirdPersonView = ZOOM_A, *,
                 samples: int | None = None, shadow_size: int | None = None):
        self._env = env.unwrapped
        self.model = self._env.model
        self.width, self.height = int(width), int(height)
        vis = self.model.vis
        saved = (vis.global_.offwidth, vis.global_.offheight, vis.quality.offsamples, vis.quality.shadowsize)
        self._gl = mujoco.GLContext(self.width, self.height)
        self._con = None
        try:
            # MjrContext sizes its offscreen buffer from these model settings when it is created;
            # they are put back straight away, so the environment's model is left as it was.
            vis.global_.offwidth = max(self.width, saved[0])
            vis.global_.offheight = max(self.height, saved[1])
            if samples is not None:
                vis.quality.offsamples = int(samples)
            if shadow_size is not None:
                vis.quality.shadowsize = int(shadow_size)
            self._gl.make_current()
            self._con = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_100)
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self._con)
        except Exception:
            self.close()
            raise
        finally:
            (vis.global_.offwidth, vis.global_.offheight,
             vis.quality.offsamples, vis.quality.shadowsize) = saved
            _rebind(self._env)
        self._scene = mujoco.MjvScene(self.model, maxgeom=10_000)
        self._option = mujoco.MjvOption()
        self._camera = view.camera()
        self._rect = mujoco.MjrRect(0, 0, self.width, self.height)
        self._pixels = np.empty((self.height, self.width, 3), dtype=np.uint8)

    def render(self) -> np.ndarray:
        """The current simulation state as an (height, width, 3) RGB image."""
        if self._gl is None:
            raise RuntimeError("SceneCamera is closed")
        if self._env.model is not self.model:
            raise RuntimeError("the environment rebuilt its model (reset); make a new SceneCamera")
        self._gl.make_current()
        try:
            mujoco.mjv_updateScene(self.model, self._env.data, self._option, None, self._camera,
                                   mujoco.mjtCatBit.mjCAT_ALL, self._scene)
            mujoco.mjr_render(self._rect, self._scene, self._con)
            mujoco.mjr_readPixels(self._pixels, None, self._rect, self._con)
        finally:
            _rebind(self._env)
        return np.ascontiguousarray(self._pixels[::-1])  # OpenGL rows start at the bottom

    def close(self) -> None:
        if self._gl is None:
            return
        try:
            self._gl.make_current()
            if self._con is not None:
                self._con.free()
        finally:
            self._con = None
            self._gl.free()
            self._gl = None
            _rebind(self._env)


def open_writer(path: Path, codec: str, fps: float, size: tuple[int, int]):
    """An OpenCV VideoWriter for `path`. 'mp4v' (MPEG-4) works everywhere; 'h264' keeps more
    detail but uses Windows Media Foundation, whose bitrate OpenCV cannot set (larger files)."""
    import cv2  # only needed for videos

    path.parent.mkdir(parents=True, exist_ok=True)
    if codec == "mp4v":
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    elif codec == "h264":
        api = getattr(cv2, "CAP_MSMF", None)  # this OpenCV build's FFmpeg has no usable H.264 encoder
        if api is None:
            raise RuntimeError("codec 'h264' needs Windows Media Foundation; use 'mp4v'")
        writer = cv2.VideoWriter(str(path), api, cv2.VideoWriter_fourcc(*"H264"), fps, size)
    else:
        raise ValueError(f"codec must be one of {CODECS}, got {codec!r}")
    if not writer.isOpened():
        raise RuntimeError(f"could not open a {codec} video writer for {path} at {size[0]}x{size[1]}")
    return writer


def _caption(frame_bgr: np.ndarray, text: str) -> None:
    """Write one line of text on a dark band at the top of the frame, scaled to fit."""
    import cv2

    h, w = frame_bgr.shape[:2]
    band = max(14, int(round(0.06 * h)))
    thickness = max(1, int(round(h / 540)))
    scale = 0.7 * band / 22.0
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    if tw > 0.98 * w:
        scale *= 0.98 * w / tw
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    frame_bgr[:band] = (0.35 * frame_bgr[:band]).astype(np.uint8)
    cv2.putText(frame_bgr, text, (max(2, band // 4), (band + th) // 2), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (255, 255, 255), thickness, cv2.LINE_AA)


class EpisodeVideo:
    """Writes one episode, seen by the third-person camera, to an MP4 file.

    Create it right after env.reset() (it renders the model of that episode), call
    capture() after the reset and after every step, and close() at the end."""

    def __init__(self, env, path: Path, size: tuple[int, int] = TRAINING_VIDEO_SIZE, *,
                 view: ThirdPersonView = ZOOM_A, codec: str = "mp4v", fps: float | None = None,
                 samples: int | None = None, shadow_size: int | None = None):
        unwrapped = env.unwrapped
        if fps is None:
            fps = unwrapped.metadata.get("render_fps") or round(1.0 / unwrapped._control_dt)
        self.path = Path(path)
        self.size = (int(size[0]), int(size[1]))
        self.frames = 0
        self._writer = open_writer(self.path, codec, float(fps), self.size)
        try:
            self._camera = SceneCamera(env, *self.size, view=view, samples=samples, shadow_size=shadow_size)
        except Exception:
            self._writer.release()
            raise

    def capture(self, caption: str = ""):
        """Render, caption and write one frame; returns it (BGR) so a live window can show it."""
        import cv2

        frame = cv2.cvtColor(self._camera.render(), cv2.COLOR_RGB2BGR)
        if caption:
            _caption(frame, caption)
        self._writer.write(frame)
        self.frames += 1
        return frame

    def close(self) -> None:
        try:
            if self._writer is not None:
                self._writer.release()
        finally:
            self._writer = None
            self._camera.close()


# ---------------------------------------------------------------------- live window
def _cv2():
    """OpenCV, for the window functions (a separate function so tests can replace the GUI)."""
    import cv2

    return cv2


def console_keys() -> list[str]:
    """Keys typed in this program's terminal since the last call (Windows console; elsewhere
    none, and then only --live / --show and closing the window control the live view)."""
    try:
        import msvcrt
    except ImportError:
        return []
    keys = []
    try:
        while msvcrt.kbhit():
            keys.append(msvcrt.getwch())
    except OSError:
        pass
    return keys


def screen_fit_size(aspect: tuple[int, int] = (4, 3), fraction: float = 0.85) -> tuple[int, int]:
    """The largest frame of this aspect ratio that fits in `fraction` of the main screen.

    Call it after the environment exists: its GLFW makes the process DPI-aware, so these are
    real screen pixels (1920x1080 on a 125%-scaled laptop, not 1536x864) and the window is sharp."""
    try:
        import ctypes

        screen_w, screen_h = ctypes.windll.user32.GetSystemMetrics(0), ctypes.windll.user32.GetSystemMetrics(1)
    except Exception:  # noqa: BLE001 - not Windows
        screen_w, screen_h = 1600, 1000
    h = int(screen_h * fraction)
    w = h * aspect[0] // aspect[1]
    if w > screen_w * fraction:
        w = int(screen_w * fraction)
        h = w * aspect[1] // aspect[0]
    return max(2, w - w % 2), max(2, h - h % 2)


class LiveView:
    """An on-screen window with the third-person view that can be opened and closed while a
    program runs: type `key` in the terminal the program runs in to open or close it; closing
    the window, or pressing `key` or Esc in it, closes it too.

    Nothing is rendered while it is closed; then poll() is a keyboard check. Frames are scaled
    to the window, so it can be resized or maximised. update() renders the current state of an
    environment at `render_size`; show() displays a frame that was rendered anyway (a video's)."""

    def __init__(self, title: str, render_size: tuple[int, int], *, key: str = "v",
                 start_open: bool = False, window_size: tuple[int, int] | None = None,
                 view: ThirdPersonView = ZOOM_A, samples: int | None = None,
                 shadow_size: int | None = None, key_source=None):
        self.title = title
        self.render_size = (int(render_size[0]), int(render_size[1]))
        self.window_size = tuple(window_size or self.render_size)
        self.key = key.lower()
        self.view, self.samples, self.shadow_size = view, samples, shadow_size
        self._key_source = key_source
        self._camera = None
        self.is_open = False
        if start_open:
            self.open()

    def poll(self) -> bool:
        """Apply the keys typed in the terminal; True while the window is open."""
        for ch in (self._key_source or console_keys)():
            if ch.lower() == self.key:
                self.close() if self.is_open else self.open()
        return self.is_open

    def open(self) -> None:
        if self.is_open:
            return
        cv2 = _cv2()
        cv2.namedWindow(self.title, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(self.title, *self.window_size)
        self.is_open = True
        print(f"live view on: type {self.key} in this terminal, or close the window, to hide it", flush=True)

    def close(self, announce: bool = True) -> None:
        if self._camera is not None:
            camera, self._camera = self._camera, None
            camera.close()
        if self.is_open:
            self.is_open = False
            cv2 = _cv2()
            try:
                cv2.destroyWindow(self.title)
                cv2.pollKey()  # let the window actually disappear
            except cv2.error:
                pass  # already closed by the user
            if announce:
                print(f"live view off: type {self.key} in this terminal to show it again", flush=True)

    def update(self, env, caption: str = "") -> None:
        """Render the environment's current state and show it (only while the window is open)."""
        if not self.is_open:
            return
        cv2 = _cv2()
        if not self._still_open(cv2):
            return
        model = env.unwrapped.model
        if self._camera is None or self._camera.model is not model:  # a new episode recompiled the model
            if self._camera is not None:
                self._camera.close()
                self._camera = None
            self._camera = SceneCamera(env, *self.render_size, view=self.view,
                                       samples=self.samples, shadow_size=self.shadow_size)
        frame = cv2.cvtColor(self._camera.render(), cv2.COLOR_RGB2BGR)
        if caption:
            _caption(frame, caption)
        self._display(cv2, frame)

    def show(self, frame_bgr: np.ndarray) -> None:
        """Show a frame rendered elsewhere (only while the window is open)."""
        if not self.is_open:
            return
        cv2 = _cv2()
        if self._still_open(cv2):
            self._display(cv2, frame_bgr)

    def _still_open(self, cv2) -> bool:
        """False (and the view closed) once the user has closed the window; imshow would reopen it."""
        try:
            visible = cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:
            visible = False
        if not visible:
            self.close()
        return visible

    def _display(self, cv2, frame: np.ndarray) -> None:
        fh, fw = frame.shape[:2]
        try:
            _, _, ww, wh = cv2.getWindowImageRect(self.title)
        except cv2.error:
            ww = wh = 0
        if ww > 0 and wh > 0 and (ww, wh) != (fw, fh):
            scale = min(ww / fw, wh / fh)  # keep the aspect ratio
            size = (max(1, round(fw * scale)), max(1, round(fh * scale)))
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        cv2.imshow(self.title, frame)
        key = cv2.pollKey()  # pumps the window's events without waiting
        if key >= 0 and (key & 0xFF) in (27, ord(self.key), ord(self.key.upper())):
            self.close()
