"""Plans -> SONIC's ZMQ stream (protocol v1). No sockets or clocks here: the client passes times in and sends the bytes.

Global frame g = 50 Hz index in SONIC's stream. Reference frames (36: xyz, wxyz, 29 joints MuJoCo order) live in the
IMU world (heading = the robot's base_quat heading). Three SONIC behaviours shape this file (unmodified C++,
streamed_motion_merger.hpp / zmq_endpoint_interface.hpp):
  * A packet that starts at or before SONIC's window start, or ends at or before its window end, resets playback to
    frame 0 and re-captures heading. So packets start a few frames ahead of playback and their end always grows
    (the last frame is repeated if needed).
  * SONIC does not publish its playback frame, but publishes that frame's joint targets (doubles). joint TAG_J carries
    g mod TAG_MOD below TAG_Q (<= 1e-4 rad), so every g1_debug message tells which frame is playing.
  * SONIC rotates the stream by a heading offset it captures on entry. base_quat_target (published) vs the quaternion
    we sent for that frame gives the offset; quaternions are sent pre-rotated by its inverse.
Until the tag is seen SONIC is not streaming (operator has not pressed Enter): the same hold packet is repeated.
"""
from __future__ import annotations

import numpy as np

from . import g1
from .wire import pack_sonic_v1

HZ = 50
TAG_J, TAG_Q, TAG_STEP, TAG_OFF, TAG_MOD = 21, 1e-4, 1e-7, 2e-5, 500   # joint 21 = left_wrist_yaw
LOST_AFTER = 15        # consecutive non-matching g1_debug messages (0.3 s) = SONIC left streaming


def add_tag(q_tag, g):
    return np.floor(np.asarray(q_tag) / TAG_Q) * TAG_Q + TAG_OFF + TAG_STEP * (np.asarray(g) % TAG_MOD)


def read_tag(v: float) -> int | None:
    r = v - np.floor(v / TAG_Q) * TAG_Q - TAG_OFF
    k = int(round(r / TAG_STEP))
    return k if 0 <= k < TAG_MOD and abs(r - k * TAG_STEP) < 0.2 * TAG_STEP else None


class SonicBridge:
    def __init__(self, topic: str = "pose", lead: int = 3, blend_s: float = 0.1, hold_blend_s: float = 1.0,
                 hold_s: float = 4.0):
        self.topic, self.lead = topic, int(lead)
        self.blend_n, self.hold_blend_n, self.hold_n = [int(round(x * HZ)) for x in (blend_s, hold_blend_s, hold_s)]
        self.reset()

    def reset(self) -> None:
        """Unsynced: timeline = a standing hold from g = 0, yaw 0 (SONIC maps it onto the robot's heading)."""
        self.synced = False
        self.miss = 0
        self.delta = 0.0                 # SONIC's heading offset (rad): played = Rz(delta) * sent
        self.play = None                 # (g, time) of the newest playback readback
        self.start = 0                   # g of frames[0]
        self.frames = np.repeat(self._stand(0.0)[None], self.hold_n, axis=0)
        self.sent_quat = self.frames[:, 3:7].copy()
        self.valid_end = self.end        # frames from here on are padding

    @property
    def end(self) -> int:
        return self.start + len(self.frames)

    @staticmethod
    def _stand(yaw, xyz=(0.0, 0.0, g1.STAND_Z)) -> np.ndarray:
        return np.concatenate([xyz, g1.qz(yaw), g1.STAND])

    # ------------------------------------------------------------------ playback
    def on_state(self, msg: dict, t: float) -> None:
        """One g1_debug message received at local time t."""
        q = np.asarray(msg["body_q_target"], float)
        tag = read_tag(q[TAG_J]) if q.shape == (29,) else None
        g = None
        if tag is not None:
            ref = self.start if not self.synced else int(round(self.playback(t)))
            g = ref + (tag - ref + TAG_MOD // 2) % TAG_MOD - TAG_MOD // 2
            if not (self.start <= g < self.end):
                g = None
        if g is not None:
            want = self.frames[g - self.start, 7:]
            if np.abs(np.delete(q - want, TAG_J)).max() > 1e-6:
                g = None
        if g is None:
            self.miss += 1
            if self.synced and self.miss >= LOST_AFTER:
                self.reset()
            return
        self.miss = 0
        self.play = (g, t)
        off = float(g1.wrap(g1.yaw_of(msg["base_quat_target"]) - g1.yaw_of(self.sent_quat[g - self.start])))
        if not self.synced:              # the hold was authored at yaw 0: move the timeline into the IMU world
            self.synced = True
            self.frames[:, 3:7] = g1.qmul(g1.qz(off), self.frames[:, 3:7])
        self.delta = off

    def playback(self, t: float) -> float:
        """Fractional g that SONIC plays at time t (extrapolated at 50 Hz)."""
        g, t0 = self.play
        return g + (t - t0) * HZ

    def ref(self, g) -> np.ndarray:
        return g1.sample(self.frames, np.asarray(g, float) - self.start)

    def remaining_s(self, t: float) -> float:
        return (self.valid_end - self.playback(t)) / HZ

    def next_start(self, t: float) -> int:
        return int(np.ceil(self.playback(t))) + self.lead

    # ------------------------------------------------------------------ packets
    def packet(self, s: int) -> bytes:
        """Message with the timeline from g = s to its end."""
        F = self.frames[s - self.start:]
        g = np.arange(s, self.end)
        jp = F[:, 7:].copy()
        jv = np.zeros_like(jp)
        jv[:-1] = np.diff(F[:, 7:], axis=0) * HZ
        jp[:, TAG_J] = add_tag(jp[:, TAG_J], g)
        quat = self.sent_quat[s - self.start:]
        return pack_sonic_v1(self.topic, jp[:, g1.MJ_OF_IL], jv[:, g1.MJ_OF_IL], quat, g)

    def _splice(self, s: int, new: np.ndarray, blend_n: int) -> bytes:
        old_end = self.end
        prev = self.ref(s)
        new = new.copy()
        new[:, :3] += prev[:3] - new[0, :3]          # plans share no position origin: keep the timeline continuous
        n = min(blend_n, len(new))
        if n > 0:
            w = (np.arange(n) + 1) / (n + 1)
            new[:n] = g1.mix(self.ref(np.arange(s, s + n)), new[:n], w)
        self.valid_end = s + len(new)
        pad = old_end + 1 - self.valid_end
        if pad > 0:
            new = np.concatenate([new, np.repeat(new[-1:], pad, axis=0)])
        k = max(self.start, min(s, int(self.play[0])) - 2 * HZ)   # keep 2 s behind playback
        quat = g1.qmul(g1.qz(-self.delta), new[:, 3:7])
        self.sent_quat = np.concatenate([self.sent_quat[k - self.start:s - self.start], quat])
        self.frames = np.concatenate([self.frames[k - self.start:s - self.start], new])
        self.start = k
        return self.packet(s)

    def hold(self, t: float, ease: bool) -> bytes:
        """Standing hold from now on (ease: from the current reference over hold_blend_s)."""
        if not self.synced:
            return self.packet(self.start)
        s = min(self.next_start(t), self.end - 1)
        r = self.ref(s)
        new = np.repeat(self._stand(float(g1.yaw_of(r[3:7])))[None], self.hold_n, axis=0)
        if ease:
            n = self.hold_blend_n
            x = np.arange(n) / n
            new[:n] = g1.mix(np.repeat(r[None], n, 0), new[:n], x * x * (3 - 2 * x))
        return self._splice(s, new, 0 if ease else self.blend_n)

    def prefix(self, t_capture: float, n: int = 15, fps: float = 30.0) -> np.ndarray:
        """What SONIC plays from t_capture on, at the planner's rate: the inpainted prefix of the next plan."""
        return self.ref(self.playback(t_capture) + np.arange(n) * HZ / fps)

    def plan(self, frames: np.ndarray, fps: float, t_capture: float, t: float, S: dict) -> tuple[bytes | None, str]:
        """World-frame plan whose frame 0 is at t_capture. Takes over at the next free frame; (None, why) if rejected."""
        if not self.synced:
            return None, "not synced"
        s, g0 = self.next_start(t), self.playback(t_capture)
        age = (s - g0) / HZ
        if age > S["max_plan_age_s"]:
            return None, f"plan is {age:.2f} s old"
        if s >= self.end:
            return None, "reference ran out"
        if frames.ndim != 2 or frames.shape[1] != 36 or not np.isfinite(frames).all():
            return None, "bad shape or non-finite values"
        e = int(np.floor(g0 + (len(frames) - 1) * HZ / fps))
        new, why = g1.check_plan(g1.sample(frames, (np.arange(s, e + 1) - g0) * fps / HZ), self.ref(s), S)
        if new is None:
            return None, why
        return self._splice(s, new, self.blend_n), ""
