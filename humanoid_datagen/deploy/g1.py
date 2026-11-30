"""G1 constants and quaternion helpers for the client: numpy only (no mujoco / torch on the robot computer).
Orders, stand pose: utils/sonic.py; limits: assets/robots/g1 MJCF."""
from __future__ import annotations

import numpy as np

MJ_OF_IL = np.array([0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28])
STAND = np.array([-0.312, 0, 0, 0.669, -0.363, 0, -0.312, 0, 0, 0.669, -0.363, 0, 0, 0, 0,
                  0.2, 0.2, 0, 0.6, 0, 0, 0, 0.2, -0.2, 0, 0.6, 0, 0, 0])
STAND_Z = 0.79
LIMITS = np.array([
    [-2.5307, 2.8798], [-0.5236, 2.9671], [-2.7576, 2.7576], [-0.087267, 2.8798], [-0.87267, 0.5236], [-0.2618, 0.2618],
    [-2.5307, 2.8798], [-2.9671, 0.5236], [-2.7576, 2.7576], [-0.087267, 2.8798], [-0.87267, 0.5236], [-0.2618, 0.2618],
    [-2.618, 2.618], [-0.52, 0.52], [-0.52, 0.52],
    [-3.0892, 2.6704], [-1.5882, 2.2515], [-2.618, 2.618], [-1.0472, 2.0944], [-1.97222, 1.97222], [-1.61443, 1.61443], [-1.61443, 1.61443],
    [-3.0892, 2.6704], [-2.2515, 1.5882], [-2.618, 2.618], [-1.0472, 2.0944], [-1.97222, 1.97222], [-1.61443, 1.61443], [-1.61443, 1.61443]])


def qmul(a, b):
    aw, ax, ay, az = np.moveaxis(np.asarray(a, float), -1, 0)
    bw, bx, by, bz = np.moveaxis(np.asarray(b, float), -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def yaw_of(q):
    w, x, y, z = np.moveaxis(np.asarray(q, float), -1, 0)
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def qz(yaw):
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def tilt_deg(q):
    w, x, y, z = np.moveaxis(np.asarray(q, float), -1, 0)
    return np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def mix(f0, f1, w):
    """Blend qpos frames (..., 36): lerp position and joints, nlerp the quaternion (hemisphere aligned)."""
    w = np.asarray(w, float)[..., None]
    f1 = np.array(f1, float, copy=True)
    d = np.sum(f0[..., 3:7] * f1[..., 3:7], -1, keepdims=True)
    f1[..., 3:7] = np.where(d < 0, -f1[..., 3:7], f1[..., 3:7])
    out = (1 - w) * f0 + w * f1
    out[..., 3:7] /= np.linalg.norm(out[..., 3:7], axis=-1, keepdims=True)
    return out


def sample(frames, u):
    """Frames (N, 36) at fractional indices u, clamped."""
    u = np.clip(np.asarray(u, float), 0, len(frames) - 1)
    i = np.floor(u).astype(int)
    return mix(frames[i], frames[np.minimum(i + 1, len(frames) - 1)], u - i)


def check_plan(frames, ref, S: dict) -> tuple[np.ndarray | None, str]:
    """Validate a 50 Hz plan (N, 36) that takes over from reference frame ref. Returns (joint-clipped plan, "") or (None, why)."""
    if frames.ndim != 2 or frames.shape[1] != 36 or len(frames) < 2:
        return None, f"shape {frames.shape}"
    if not np.isfinite(frames).all():
        return None, "non-finite values"
    if np.abs(np.linalg.norm(frames[:, 3:7], axis=1) - 1).max() > 0.01:
        return None, "quaternion not unit"
    q = frames[:, 7:]
    over = max((LIMITS[:, 0] - q).max(), (q - LIMITS[:, 1]).max())
    if over > S["max_limit_excess_rad"]:
        return None, f"joint limit exceeded by {over:.2f} rad"
    v = np.abs(np.diff(q, axis=0)).max() * 50
    if v > S["max_joint_vel"]:
        return None, f"joint velocity {v:.1f} rad/s"
    t = tilt_deg(frames[:, 3:7]).max()
    if t > S["max_tilt_deg"]:
        return None, f"pelvis tilt {t:.0f} deg"
    j = np.abs(q[0] - ref[7:]).max()
    if j > S["max_joint_jump_rad"]:
        return None, f"joint jump {j:.2f} rad at the hand-over"
    y = abs(float(wrap(yaw_of(frames[0, 3:7]) - yaw_of(ref[3:7]))))
    if y > np.radians(S["max_yaw_jump_deg"]):
        return None, f"heading jump {np.degrees(y):.0f} deg at the hand-over"
    out = frames.copy()
    out[:, 7:] = np.clip(q, LIMITS[:, 0], LIMITS[:, 1])
    return out, ""
