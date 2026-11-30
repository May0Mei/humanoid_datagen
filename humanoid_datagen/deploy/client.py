"""Robot-side client: newest camera frame -> policy server -> SONIC stream. Planning never blocks streaming.

    python -m humanoid_datagen.deploy.client --config_name deploy/push_ours

Runs on the robot computer or any computer that reaches the camera, SONIC (g1_debug) and the server.
Keys (then Enter): g = go (VLA plans drive SONIC), p = pause (ease to a standing hold), q = hold and quit.
mode shadow: the VLA plans on live images, plans are checked and logged, SONIC only ever gets the standing hold.
SONIC's own keys stay in charge: ] start, Enter stream on/off, O emergency stop. Quitting this client does not stop
SONIC: it keeps standing on the last hold.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections import deque

import cv2
import msgpack
import numpy as np
import zmq

from . import g1
from .bridge import SonicBridge
from .wire import pack, unpack


class OakCamera:
    """HALO's OAKCameraStream (unmodified) + the frame's estimated capture time."""

    def __init__(self, c: dict):
        from humanoid_datagen.utils.paths import third_party
        sys.path.insert(0, third_party("ml-halo", "system"))
        from halo_system.lib.camera import OAKCameraStream
        self.s = OAKCameraStream(c["oak_index"], 1280, 800)
        self.latency = float(c["latency_s"])
        self.s.start()

    def latest(self):
        with self.s._lock:
            if self.s._frame is None:
                return None, 0.0
            f, tw = self.s._frame.copy(), self.s._frame_time
        return f, time.monotonic() - (time.time() - tw) - self.latency

    def close(self):
        self.s.stop()


class ImageCamera:
    """A still image as camera (tests without an OAK)."""

    def __init__(self, c: dict):
        self.img = cv2.cvtColor(cv2.imread(c["image"]), cv2.COLOR_BGR2RGB)

    def latest(self):
        return self.img, time.monotonic()

    def close(self):
        pass


class Client:
    def __init__(self, C: dict):
        c = C["client"]
        self.c, self.S = c, C["safety"]
        if c["mode"] not in ("live", "shadow"):
            raise ValueError(f"client.mode must be live or shadow, got {c['mode']}")
        ctx = zmq.Context.instance()
        self.ctx = ctx
        self.pub = ctx.socket(zmq.PUB)
        self.pub.setsockopt(zmq.LINGER, 200)
        self.pub.bind(f"tcp://{c['sonic']['bind']}:{c['sonic']['stream_port']}")
        self.sub = ctx.socket(zmq.SUB)
        self.sub.connect(f"tcp://{c['sonic']['host']}:{c['sonic']['state_port']}")
        self.state_topic = c["sonic"]["state_topic"].encode()
        self.sub.setsockopt(zmq.SUBSCRIBE, self.state_topic)
        self.server = f"tcp://{c['server_host']}:{C['server']['port']}"
        self.bridge = SonicBridge(c["sonic"]["stream_topic"], **c["bridge"])
        self.camera = dict(oak=OakCamera, image=ImageCamera)[c["camera"]["source"]](c["camera"])
        self.states = deque(maxlen=100)          # (time, proprio 36)
        self.lock = threading.Lock()             # bridge + states + epoch
        self.running, self.active = True, False  # active: VLA drives (live) / plans (shadow)
        self.epoch = 0                           # bumped on go / pause: plans from an older epoch are dropped
        self.fresh = True                        # no accepted plan since go: cold-start prefix
        self.rejects = 0
        self.last_plan = None
        self.last_send = 0.0
        self.n = 0
        self.keys = deque()
        self.out = os.path.join(c["log_dir"], time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(os.path.join(self.out, "plans"))
        json.dump(C, open(os.path.join(self.out, "config.json"), "w"), indent=1)
        self.logf = open(os.path.join(self.out, "events.jsonl"), "a", buffering=1)
        self.statef = open(os.path.join(self.out, "states.msgpack"), "ab")

    def log(self, event: str, **kw):
        self.logf.write(json.dumps(dict(t=time.monotonic(), event=event, **kw)) + "\n")
        print(f"[client] {event} " + " ".join(f"{k}={v}" for k, v in kw.items()), flush=True)

    def send(self, msg: bytes):
        self.pub.send(msg)
        self.last_send = time.monotonic()

    # ------------------------------------------------------------------ modes (lock held)
    def set_hold(self, why: str):
        was = self.active
        self.active = False
        self.epoch += 1
        if was or why == "quit":
            self.log("hold", why=why)
        if self.bridge.synced and self.c["mode"] == "live" and was:
            self.send(self.bridge.hold(time.monotonic(), ease=True))

    def go(self):
        if not self.bridge.synced:
            return self.log("refused", why="SONIC is not playing our stream (press ] then Enter in SONIC)")
        _, t = self.camera.latest()
        if time.monotonic() - t > self.S["max_camera_age_s"]:
            return self.log("refused", why="no fresh camera frame")
        self.active, self.fresh, self.rejects = True, True, 0
        self.epoch += 1
        self.last_plan = time.monotonic()
        self.log("go", mode=self.c["mode"], instruction=self.c["instruction"])

    # ------------------------------------------------------------------ planning thread
    def planner_loop(self):
        sock = None
        while self.running:
            t0 = time.monotonic()
            with self.lock:
                active, epoch = self.active, self.epoch
            if not active:
                time.sleep(0.01)
                continue
            img, tc = self.camera.latest()
            with self.lock:
                past = [q for ts, q in self.states if ts <= tc]
                if img is None or not past or not self.bridge.synced:
                    req = None
                else:
                    cold = self.fresh or self.c["mode"] == "shadow"
                    req = dict(op="plan", id=self.n, instruction=self.c["instruction"], proprio=past[-1],
                               prefix=None if cold else self.bridge.prefix(tc))
            if req is None:
                time.sleep(0.01)
                continue
            req["jpeg"] = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                                       [cv2.IMWRITE_JPEG_QUALITY, int(self.c["camera"]["jpeg_quality"])])[1].tobytes()
            if sock is None:
                sock = self.ctx.socket(zmq.REQ)
                sock.setsockopt(zmq.LINGER, 0)
                sock.setsockopt(zmq.RCVTIMEO, int(1e3 * self.c["server_timeout_s"]))
                sock.setsockopt(zmq.SNDTIMEO, int(1e3 * self.c["server_timeout_s"]))
                sock.connect(self.server)
            try:
                sock.send(pack(req))
                rep = unpack(sock.recv())
            except zmq.ZMQError as e:              # timeout: a REQ socket cannot be reused
                sock.close()
                sock = None
                self.log("server_error", error=str(e))
                continue
            if not rep.get("ok"):
                self.log("server_error", error=rep.get("error"))
                time.sleep(0.1)
                continue
            self.on_plan(req, rep, tc, epoch)
            self.n += 1
            time.sleep(max(0.0, self.c["replan_s"] - (time.monotonic() - t0)))
        if sock is not None:
            sock.close()

    def on_plan(self, req, rep, tc, epoch):
        why = ""
        with self.lock:
            now = time.monotonic()
            if epoch != self.epoch or not self.active:
                why = "stale epoch"
            elif self.c["mode"] == "live":
                msg, why = self.bridge.plan(rep["frames"], float(rep["fps"]), tc, now, self.S)
                if msg is not None:
                    self.send(msg)
                    self.fresh = False
            else:                                  # shadow: same checks as a plan taking over the measured pose
                f = rep["frames"]
                if f.ndim != 2 or f.shape[1] != 36 or not np.isfinite(f).all():
                    why = "bad shape or non-finite values"
                else:
                    u = np.arange(0, (len(f) - 1) * 50 / rep["fps"]) * rep["fps"] / 50
                    why = g1.check_plan(g1.sample(f, u), req["proprio"], self.S)[1]
                if now - tc > self.S["max_plan_age_s"]:
                    why = why or f"plan is {now - tc:.2f} s old"
            if why == "stale epoch":
                return
            if why:
                self.rejects += 1
            else:
                self.rejects, self.last_plan = 0, now
            if self.rejects >= self.S["max_rejects"]:
                self.set_hold(f"{self.rejects} plans rejected, last: {why}")
        f = rep["frames"]
        self.log("plan", id=req["id"], ok=not why, why=why, age_ms=round(1e3 * (now - tc)),
                 infer_ms=round(1e3 * rep["plan_s"]), travel_m=round(float(np.linalg.norm(f[-1, :2] - f[0, :2])), 2))
        stem = os.path.join(self.out, "plans", f"{req['id']:05d}")
        np.savez_compressed(stem + ".npz", frames=f.astype(np.float32), proprio=req["proprio"], t_capture=tc, t_recv=now,
                            prefix=np.zeros((0, 36)) if req["prefix"] is None else req["prefix"], why=why)
        with open(stem + ".jpg", "wb") as fh:
            fh.write(req["jpeg"])

    # ------------------------------------------------------------------ main loop
    def poll_states(self):
        while True:
            try:
                raw = self.sub.recv(zmq.NOBLOCK)
            except zmq.Again:
                return
            t = time.monotonic()
            m = msgpack.unpackb(raw[len(self.state_topic):], raw=False)
            q = np.concatenate([[0.0, 0.0, g1.STAND_Z], m["base_quat"], m["body_q"]])
            if q.shape != (36,) or not np.isfinite(q).all():
                continue
            was = self.bridge.synced
            self.states.append((t, q))
            self.bridge.on_state(m, t)
            self.statef.write(msgpack.packb(dict(t=t, g=self.bridge.play and self.bridge.play[0], body_q=m["body_q"],
                              body_dq=m["body_dq"], base_quat=m["base_quat"], body_q_target=m["body_q_target"],
                              base_quat_target=m["base_quat_target"], motor_temperature=m.get("motor_temperature"))))
            if was != self.bridge.synced:
                self.log("synced" if self.bridge.synced else "lost SONIC stream", heading_offset=round(self.bridge.delta, 3))
                if was:
                    self.active = False
                    self.epoch += 1

    def fault(self, now: float) -> str:
        if not self.states or now - self.states[-1][0] > self.S["max_state_age_s"]:
            return "no robot state"
        tilt = float(g1.tilt_deg(self.states[-1][1][3:7]))
        if tilt > self.S["max_robot_tilt_deg"]:
            return f"robot tilt {tilt:.0f} deg"
        if now - self.camera.latest()[1] > self.S["max_camera_age_s"]:
            return "camera stale"
        if now - self.last_plan > self.S["max_plan_gap_s"]:
            return "no accepted plan"
        if not self.fresh and self.bridge.remaining_s(now) < self.S["min_remaining_s"]:
            return "reference running out"
        return ""

    def tick(self):
        with self.lock:
            now = time.monotonic()
            self.poll_states()
            while self.keys:
                k = self.keys.popleft()
                if k == "g":
                    self.go()
                elif k == "p":
                    self.set_hold("operator")
                elif k == "q":
                    self.set_hold("quit")
                    self.running = False
            if self.active:
                why = self.fault(now)
                if why:
                    self.set_hold(why)
            if not self.bridge.synced:
                if now - self.last_send > 0.2:
                    self.send(self.bridge.hold(now, ease=False))
            elif (self.c["mode"] == "shadow" or not self.active or self.fresh) \
                    and self.bridge.remaining_s(now) < 2.5 and now - self.last_send > 0.2:
                self.send(self.bridge.hold(now, ease=False))

    def run(self):
        def read_keys():
            for line in sys.stdin:
                self.keys.extend(line.strip().lower()[:1])
        threading.Thread(target=read_keys, daemon=True).start()
        th = threading.Thread(target=self.planner_loop, daemon=True)
        th.start()
        self.log("start", mode=self.c["mode"], out=self.out)
        try:
            while self.running:
                self.tick()
                time.sleep(0.005)
        except KeyboardInterrupt:
            with self.lock:
                self.set_hold("quit")
        finally:
            self.running = False
            th.join(timeout=2 * self.c["server_timeout_s"])
            self.camera.close()
            self.statef.close()
            self.pub.close()


def main():
    from omegaconf import OmegaConf
    from humanoid_datagen.utils.config import load_config
    Client(OmegaConf.to_container(load_config("deploy/push_ours"), resolve=True)).run()


if __name__ == "__main__":
    main()
