"""Interactive Pygame launcher for the multi-fruit picking simulation."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import gymnasium as gym
import numpy as np


ENV_ID = "PickMultiStrawbHardEnv-v1"
DEFAULT_SEED = 17
MOUSE_DEAD_ZONE = 0.08
CAMERAS = ("wrist1", "wrist2", "front")


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return parsed


def _unit_scale(value: str) -> float:
    parsed = float(value)
    if not 0.0 < parsed <= 1.0:
        raise argparse.ArgumentTypeError("must be greater than zero and at most 1")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fruit-gym-sim",
        description="Run the local multi-fruit picking simulation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--camera", choices=CAMERAS, default="wrist1")
    parser.add_argument("--seed", type=_non_negative_int, default=DEFAULT_SEED)
    parser.add_argument(
        "--resolution",
        type=_positive_int,
        default=480,
        metavar="PIXELS",
        help="square simulation camera resolution",
    )
    parser.add_argument(
        "--window-size",
        type=_positive_int,
        default=640,
        metavar="PIXELS",
        help="square Pygame window size",
    )
    parser.add_argument("--fps", type=_positive_int, default=20)
    parser.add_argument(
        "--move-scale",
        type=_unit_scale,
        default=0.5,
        help="normalized translation command magnitude",
    )
    parser.add_argument(
        "--yaw-scale",
        type=_unit_scale,
        default=0.5,
        help="normalized yaw command magnitude",
    )
    parser.add_argument(
        "--randomize-domain",
        action="store_true",
        help="enable seeded domain randomization (off by default)",
    )
    return parser


def mouse_axis(position: float, extent: float, dead_zone: float = MOUSE_DEAD_ZONE) -> float:
    """Map an absolute mouse coordinate to [-1, 1] with a central dead zone."""
    if extent <= 0:
        raise ValueError("extent must be greater than zero")
    if not 0.0 <= dead_zone < 1.0:
        raise ValueError("dead_zone must be in [0, 1)")

    normalized = float(np.clip((position - extent / 2.0) / (extent / 2.0), -1.0, 1.0))
    magnitude = abs(normalized)
    if magnitude <= dead_zone:
        return 0.0
    return float(np.sign(normalized) * (magnitude - dead_zone) / (1.0 - dead_zone))


def build_action(
    mouse_position: tuple[float, float],
    window_size: tuple[int, int],
    *,
    forward: bool = False,
    backward: bool = False,
    yaw_left: bool = False,
    yaw_right: bool = False,
    gripper_closed: bool = False,
    move_scale: float = 0.5,
    yaw_scale: float = 0.5,
) -> np.ndarray:
    """Build the hard environment's `[z, y, x, yaw, grasp]` action."""
    mouse_x, mouse_y = mouse_position
    width, height = window_size
    action = np.zeros(5, dtype=np.float32)
    action[0] = (float(forward) - float(backward)) * move_scale
    action[1] = mouse_axis(mouse_x, width) * move_scale
    action[2] = -mouse_axis(mouse_y, height) * move_scale
    action[3] = (float(yaw_left) - float(yaw_right)) * yaw_scale
    action[4] = 1.0 if gripper_closed else -1.0
    return action


def image_for_display(image: np.ndarray, camera: str) -> np.ndarray:
    """Return a display-oriented RGB frame without changing the observation."""
    frame = np.asarray(image, dtype=np.uint8)
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"expected an RGB camera image, got shape {frame.shape}")
    if camera == "wrist1":
        return np.ascontiguousarray(frame[::-1, ::-1])
    return frame


def _draw_frame(
    pygame, screen, image: np.ndarray, camera: str, window_size: int
) -> None:
    frame = image_for_display(image, camera)
    surface = pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
    if surface.get_size() != (window_size, window_size):
        surface = pygame.transform.smoothscale(surface, (window_size, window_size))
    screen.blit(surface, (0, 0))
    pygame.display.flip()


def _center_mouse(pygame, screen) -> None:
    width, height = screen.get_size()
    pygame.mouse.set_pos((width // 2, height // 2))


def run(args: argparse.Namespace) -> None:
    try:
        import pygame
    except ModuleNotFoundError as exc:  # pragma: no cover - depends on optional install
        raise SystemExit(
            'Pygame is required. Install the simulator with: pip install -e ".[sim]"'
        ) from exc

    env = None
    pygame_started = False
    try:
        pygame.init()
        pygame_started = True
        screen = pygame.display.set_mode((args.window_size, args.window_size))
        pygame.display.set_caption(f"Fruit Gym — {args.camera}")
        clock = pygame.time.Clock()
        _center_mouse(pygame, screen)

        env = gym.make(
            ENV_ID,
            image_obs=True,
            randomize_domain=args.randomize_domain,
            cameras=[args.camera],
            reward_type="dense",
            ee_dof=4,
            width=args.resolution,
            height=args.resolution,
            gripper_pause=False,
            render_mode="rgb_array",
        )
        observation, _ = env.reset(seed=args.seed)
        gripper_closed = False
        running = True
        _draw_frame(
            pygame,
            screen,
            observation["images"][args.camera],
            args.camera,
            args.window_size,
        )

        while running:
            clock.tick(args.fps)
            reset_requested = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                    elif event.key == pygame.K_SPACE:
                        gripper_closed = not gripper_closed
                    elif event.key == pygame.K_r:
                        reset_requested = True

            if not running:
                break
            if reset_requested:
                observation, _ = env.reset()
                gripper_closed = False
                _center_mouse(pygame, screen)
                _draw_frame(
                    pygame,
                    screen,
                    observation["images"][args.camera],
                    args.camera,
                    args.window_size,
                )
                continue

            pressed = pygame.key.get_pressed()
            action = build_action(
                pygame.mouse.get_pos(),
                screen.get_size(),
                forward=pressed[pygame.K_w],
                backward=pressed[pygame.K_s],
                yaw_left=pressed[pygame.K_a],
                yaw_right=pressed[pygame.K_d],
                gripper_closed=gripper_closed,
                move_scale=args.move_scale,
                yaw_scale=args.yaw_scale,
            )
            observation, reward, terminated, truncated, _ = env.step(action)
            pygame.display.set_caption(
                f"Fruit Gym — {args.camera} | reward {float(reward):.3f}"
            )
            _draw_frame(
                pygame,
                screen,
                observation["images"][args.camera],
                args.camera,
                args.window_size,
            )

            if terminated or truncated:
                observation, _ = env.reset()
                gripper_closed = False
                _center_mouse(pygame, screen)
                _draw_frame(
                    pygame,
                    screen,
                    observation["images"][args.camera],
                    args.camera,
                    args.window_size,
                )
    finally:
        if env is not None:
            env.close()
        if pygame_started:
            pygame.quit()


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
