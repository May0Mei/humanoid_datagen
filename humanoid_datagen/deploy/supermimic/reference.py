"""Live 50 Hz reference for a motion tracker. Pure numpy, no IO or clocks (times are passed in).

Frames are (36,): xyz, wxyz, 29 joints (SDK = MuJoCo order) in the IMU world. Index g counts control steps; the tracker owns
playback (advance() once per step), so none of bridge.py's SONIC readback is needed.
"""
from __future__ import annotations

import numpy as np

from .. import g1

from .stream_const import HZ
KEEP = 2 * HZ            # frames kept behind playback


class Reference:
    def __init__(self, lead=1, blend_s=0.1, hold_blend_s=1.0, start_blend_s=2.0):
        self.lead = int(lead)
        self.blend_n, self.hold_n, self.start_n = [int(round(x * HZ)) for x in (blend_s, hold_blend_s, start_blend_s)]
        self.reset(g1.STAND, np.array([1.0, 0, 0, 0]), 0.0)

    @staticmethod
    def stand(yaw, xyz=(0.0, 0.0, g1.STAND_Z)):
        return np.concatenate([xyz, g1.qz(float(yaw)), g1.STAND])

    @staticmethod
    def _ease(a, b, n):
        """n frames from a (excluded) to b (included) along a smoothstep."""
        x = np.arange(1, n + 1) / n
        return g1.mix(np.repeat(a[None], n, 0), np.repeat(b[None], n, 0), x * x * (3 - 2 * x))

    def reset(self, q, quat, t):
        """Start from the measured pose and ease into the stand at the same heading."""
        a = np.concatenate([[0, 0, g1.STAND_Z], quat, q]).astype(float)
        a[3:7] /= np.linalg.norm(a[3:7])
        self.start = 0
        self.frames = np.concatenate([a[None], self._ease(a, self.stand(g1.yaw_of(a[3:7])), self.start_n)])
        self.g, self.t = 0, t
        self._velocity()

    def _velocity(self):
        """Central differences, as in the clips the policy was trained on."""
        self.jv = np.gradient(self.frames[:, 7:], axis=0) * HZ

    @property
    def end(self):
        return self.start + len(self.frames)

    def advance(self, t):
        self.g, self.t = self.g + 1, t

    def playback(self, t):
        return self.g + (t - self.t) * HZ

    def ref(self, g):
        return g1.sample(self.frames, np.asarray(g, float) - self.start)

    def remaining_s(self):
        return (self.end - 1 - self.g) / HZ

    def window(self, stride, n):
        """Indices into frames / jv of the goal window (starts at the frame the next step should reach)."""
        return np.minimum(self.g + 1 + stride * np.arange(n), self.end - 1) - self.start

    def _splice(self, s, new):
        k = max(self.start, self.g - KEEP)
        head = self.frames[k - self.start:s - self.start]
        if s > self.end:                                   # reference already ran out: it froze on its last frame
            head = np.concatenate([head, np.repeat(self.frames[-1:], s - max(self.end, k), 0)])
            if not len(head):
                head, k = self.frames[-1:], s - 1
        self.frames, self.start = np.concatenate([head, new]), k
        self._velocity()

    def hold(self):
        s = self.g + 1 + self.lead
        a = self.ref(s - 1)
        self._splice(s, self._ease(a, self.stand(g1.yaw_of(a[3:7]), (a[0], a[1], g1.STAND_Z)), self.hold_n))

    def plan(self, frames, fps, t_capture, t, S, commit=True):
        """World-frame plan whose frame 0 is at t_capture. Returns "" if accepted, else the reason."""
        frames = np.asarray(frames, float)
        if frames.ndim != 2 or frames.shape[1] != 36 or not np.isfinite(frames).all():
            return "bad shape or non-finite values"
        if not (np.isfinite(fps) and 1 <= fps <= 200 and 2 <= len(frames) <= 2000):
            return f"bad fps {fps} or length {len(frames)}"
        s, g0 = self.g + 1 + self.lead, self.playback(t_capture)
        age = (s - g0) / HZ
        if not 0 <= t - t_capture or age > S["max_plan_age_s"]:
            return f"plan is {age:.2f} s old"
        e = int(np.floor(g0 + (len(frames) - 1) * HZ / fps))
        new, why = g1.check_plan(g1.sample(frames, (np.arange(s, e + 1) - g0) * fps / HZ), self.ref(s), S)
        if new is None:
            return why
        prev = self.ref(s)
        new[:, :3] += prev[:3] - new[0, :3]                # plans share no position origin
        n = min(self.blend_n, len(new))
        if n:
            new[:n] = g1.mix(self.ref(np.arange(s, s + n)), new[:n], (np.arange(n) + 1) / (n + 1))
        v = np.abs(np.diff(np.concatenate([self.ref(s - 1)[None, 7:], new[:n + 1, 7:]]), axis=0)).max() * HZ
        if v > S["max_joint_vel"]:
            return f"joint velocity {v:.1f} rad/s at the hand-over"
        if commit:
            self._splice(s, new)
        return ""
