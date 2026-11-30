"""Command source `supermimic_stream` for g1_deploy: a live reference instead of a saved clip.

The tracker is the safety authority: it checks every plan itself and eases to a standing hold when plans or the client stop.
Messages in : {op: hb} {op: go, shadow} {op: hold} {op: plan, id, epoch, fps, t_capture} + frames
Messages out: {op: state, ...} + (61 + 1, 36): measured pose, then the reference from g - 30 to g + 30;  {op: ack, id, why}
"""
from __future__ import annotations

import time

import numpy as np
from g1deploy.commands import Command, command
from g1deploy.runlog import say

from .. import g1
from .link import Link
from .reference import Reference
from .stream_const import BACK, HZ




@command("supermimic_stream")
class SuperMimicStream(Command):
    clock = staticmethod(time.monotonic)

    def __init__(self, name, cfg, policy):
        super().__init__(name, cfg, policy)
        if list(policy.ids) != list(range(29)) or abs(policy.step_dt * HZ - 1) > 1e-9:
            raise ValueError("supermimic_stream needs 29 joints in SDK order at 50 Hz")
        if np.abs(policy.default - g1.STAND).max() > 1e-3:
            raise ValueError("the policy's default pose differs from g1.STAND")
        self.S = cfg["safety"]
        self.r = Reference(**(cfg.get("reference") or {}))
        self.hold_key = cfg.get("hold_key", "B")
        self.link = Link(cfg.get("tracker_name", "tracker"), cfg.get("client_name", "client"))
        self.init_q = np.array([1.0, 0, 0, 0])            # reference is already in the IMU world
        self.active = self.shadow = False
        self.epoch, self.rejects, self.errors = int(time.time() * 1000), 0, 0
        self.last_hb = self.last_plan = -1e9
        self.used = False                                  # an accepted plan since go, live (the reference has moved)
        self.accepted = False                              # an accepted plan since go, live or shadow
        self._pub()

    # arrays and methods the supermimic_* observation terms read
    def _pub(self):
        self.jp, self.jv, self.root_q = self.r.frames[:, 7:], self.r.jv, self.r.frames[:, 3:7]

    def window(self, stride):
        return self.r.window(stride, 10).tolist()

    def reset(self, ctx):
        while self.link.recv():                            # nothing queued while another policy ran may act now
            pass
        self.active = False
        self.epoch += 1
        self.started = False
        self.r.reset(ctx.q, ctx.quat, self.clock())
        self._pub()

    def _hold(self, why):
        if self.active:
            say(f"[stream] hold: {why}")
            if self.used:
                self.r.hold()
        self.active, self.used = False, False
        self.epoch += 1

    def update(self, ctx):
        now = self.clock()
        if self.started:
            self.r.advance(now)
        else:
            self.started, self.r.t = True, now
        try:
            for d, arr in self.link.recv(8):
                self._message(d, arr, now)
        except Exception as e:  # noqa: BLE001 - the control loop must survive any message
            self.errors += 1
            self._hold(f"message error {type(e).__name__}: {e}")
        if self.active:
            why = self._fault(ctx, now)
            if why:
                self._hold(why)
        self._pub()
        pose = np.concatenate([[0, 0, g1.STAND_Z], ctx.quat, ctx.q])
        ref = self.r.ref(np.arange(self.r.g - BACK, self.r.g + BACK + 1))
        self.link.send(dict(op="state", t=now, g=self.r.g, epoch=self.epoch, active=self.active, shadow=self.shadow,
                            used=self.used, remaining_s=self.r.remaining_s()), np.vstack([pose, ref]))

    def _message(self, d, arr, now):
        op = d.get("op")
        self.last_hb = now
        if op == "go":
            if self.r.remaining_s() > 0:
                return say("[stream] go refused: still easing into the stand")
            self.epoch += 1
            self.active, self.shadow, self.used, self.accepted = True, bool(d.get("shadow", True)), False, False
            self.rejects, self.last_plan = 0, now
            say(f"[stream] go ({'shadow' if self.shadow else 'LIVE'})")
        elif op == "hold":
            self._hold("client")
        elif op == "plan":
            if not self.active or d["epoch"] != self.epoch:
                why = "stale epoch"
            else:
                why = self.r.plan(arr if arr is not None else np.zeros(0), float(d["fps"]), float(d["t_capture"]), now, self.S,
                                  commit=not self.shadow)
                if why:
                    self.rejects += 1
                else:
                    self.rejects, self.last_plan, self.accepted = 0, now, True
                    self.used = not self.shadow
            self.link.send(dict(op="ack", id=d["id"], why=why))
            if self.rejects >= self.S["max_rejects"] and self.active and self.accepted:   # before the first: time limit only
                self._hold(f"{self.rejects} plans rejected, last: {why}")

    def _fault(self, ctx, now):
        if self.hold_key in ctx.remote.keys:
            return f"remote {self.hold_key}"
        if now - self.last_hb > self.S["max_client_gap_s"]:
            return "client silent"
        if now - self.last_plan > self.S["max_plan_gap_s" if self.accepted else "max_first_plan_s"]:
            return "no accepted plan" if self.accepted else "no plan accepted after go"
        tilt = float(g1.tilt_deg(ctx.quat))
        if tilt > self.S["max_robot_tilt_deg"]:
            return f"robot tilt {tilt:.0f} deg"
        if self.used and self.r.remaining_s() < self.S["min_remaining_s"]:
            return "reference running out"
        return ""

    def log(self):
        return {"motion_t": self.r.g / HZ, "ref_q": self.r.ref(self.r.g)[7:]}

    def describe(self):
        return f"supermimic_stream  lead {self.r.lead} frames, hold on remote {self.hold_key}"
