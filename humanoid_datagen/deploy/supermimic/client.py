"""Robot-side client: newest camera frame -> policy server (WiFi) -> tracker. Needs no SONIC.

    python -m humanoid_datagen.deploy.supermimic.client [--mode live] [--server HOST] [--camera image --image X.png]

Keys (then Enter): g = go, p = pause (ease to a standing hold), q = hold and quit. Default mode is shadow: plans are checked
by the tracker and logged, the robot only stands. Stopping this program makes the tracker hold by itself.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from collections import deque

import numpy as np
import yaml

from .. import g1
from .link import Link
from .resize import train_resize
from .stream_const import BACK, HZ

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


class OakCamera:
    def __init__(self, c):
        from humanoid_datagen.utils.paths import third_party
        sys.path.insert(0, third_party("ml-halo", "system"))
        from halo_system.lib.camera import OAKCameraStream
        self.s, self.latency = OAKCameraStream(c["oak_index"], 1280, 800), float(c["latency_s"])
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
    def __init__(self, c):
        import cv2
        im = cv2.imread(c["image"])
        if im is None:
            raise SystemExit(f"cannot read {c['image']}")
        self.img = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    def latest(self):
        return self.img, time.monotonic()

    def close(self):
        pass


class Server:
    """policy_server.py over ZMQ REQ; a timed-out socket is replaced."""

    def __init__(self, host, port, timeout_s):
        import zmq
        from ..wire import pack, unpack
        self.zmq, self.pack, self.unpack = zmq, pack, unpack
        self.url, self.ms, self.sock = f"tcp://{host}:{port}", int(1e3 * timeout_s), None

    def plan(self, req, timeout_s=None):
        z = self.zmq
        if self.sock is None:
            self.sock = z.Context.instance().socket(z.REQ)
            for o, v in ((z.LINGER, 0), (z.RCVTIMEO, self.ms), (z.SNDTIMEO, self.ms)):
                self.sock.setsockopt(o, v)
            self.sock.connect(self.url)
        self.sock.setsockopt(z.RCVTIMEO, int(1e3 * timeout_s) if timeout_s else self.ms)
        try:
            self.sock.send(self.pack(req))
            rep = self.unpack(self.sock.recv())
        except Exception:
            self.sock.close()
            self.sock = None
            raise
        if not rep.get("ok"):
            raise RuntimeError(str(rep.get("error")))
        return rep


def make_prefix(state, ref, t_capture, n=15, fps=30.0):
    """What the tracker plays from t_capture on. XY is shifted so that it starts at the proprio origin."""
    u = BACK + (t_capture - state["t"]) * HZ + np.arange(n) * HZ / fps
    p = g1.sample(ref, u)
    p[:, :2] -= p[0, :2].copy()
    return p


class Client:
    def __init__(self, C, server, camera, link=None, encode=None):
        self.C, self.c, self.S = C, C["client"], C["safety"]
        if self.c["mode"] not in ("shadow", "live"):
            raise ValueError("mode must be shadow or live")
        self.server, self.camera = server, camera
        self.link = link or Link("client", "tracker")
        self.encode = encode or self._jpeg
        self.lock = threading.Lock()
        self.hist = deque(maxlen=100)                      # (t, measured pose)
        self.state, self.ref = None, None
        self.running, self.n, self.last_hb, self.was = True, 0, 0.0, None
        self.warm_ok, self.warm_ms, self.want_go = False, None, False
        self.keys = deque()
        self.out = os.path.join(self.c["log_dir"], time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(os.path.join(self.out, "plans"), exist_ok=True)
        with open(os.path.join(self.out, "config.json"), "w") as f:
            json.dump(C, f, indent=1)
        self.logf = open(os.path.join(self.out, "events.jsonl"), "a", buffering=1)

    def _jpeg(self, img):
        import cv2
        cam = self.c["camera"]
        if cam.get("send_hw"):                             # the model's input size, lossless (the server decodes PNG too)
            return cv2.imencode(".png", train_resize(img, tuple(cam["send_hw"]))[..., ::-1])[1].tobytes()
        return cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, int(cam["jpeg_quality"])])[1].tobytes()

    def log(self, event, **kw):
        self.logf.write(json.dumps(dict(t=time.monotonic(), event=event, **kw)) + "\n")
        print(f"[client] {event} " + " ".join(f"{k}={v}" for k, v in kw.items()), flush=True)

    def fresh_state(self):
        return self.state is not None and time.monotonic() - self.state["t"] < self.S["max_state_age_s"]

    def tick(self):
        now = time.monotonic()
        for d, arr in self.link.recv(50):
            if d["op"] == "ack":
                self.log("plan", id=d["id"], ok=not d["why"], why=d["why"])
            elif d["op"] == "state":
                with self.lock:
                    self.state, self.ref = d, arr[1:]
                    self.hist.append((d["t"], arr[0]))
                if d["active"] != self.was:
                    self.was = d["active"]
                    self.log("active" if self.was else "holding")
        while self.keys:
            k = self.keys.popleft()
            if k == "g":
                self.want_go = True                        # sent by the planner thread, after any warm-up request
            elif k in "pq":
                self.link.send(dict(op="hold"))
                self.running = self.running and k != "q"
        if self.was and self.camera_age() > self.S["max_camera_age_s"]:
            self.log("camera stale")
            self.link.send(dict(op="hold"))
        if now - self.last_hb > 0.1:
            self.link.send(dict(op="hb"))
            self.last_hb = now

    def camera_age(self):
        return time.monotonic() - self.camera.latest()[1]

    def go(self):
        if not self.fresh_state():
            return self.log("refused", why="the tracker is not running the stream policy")
        if self.camera_age() > self.S["max_camera_age_s"]:
            return self.log("refused", why="no fresh camera frame")
        if not self.warm_ok:
            return self.log("refused", why="the policy server does not answer")
        self.link.send(dict(op="go", shadow=self.c["mode"] != "live"))

    def plan_once(self):
        """One request; returns False if there was nothing to do."""
        with self.lock:
            st, ref, hist = self.state, self.ref, list(self.hist)
        if not self.fresh_state() or not st["active"]:
            return False
        img, tc = self.camera.latest()
        past = [q for t, q in hist if t <= tc]
        if img is None or not past:
            return False
        with self.lock:
            req = dict(op="plan", id=self.n, instruction=self.c["instruction"], proprio=past[-1],
                       prefix=make_prefix(st, ref, tc) if st["used"] else None)
        self.n += 1
        req["jpeg"] = self.encode(img)
        t0 = time.monotonic()
        try:
            rep = self.server.plan(req)
            frames, fps = np.asarray(rep["frames"], float), float(rep["fps"])
        except Exception as e:  # noqa: BLE001 - network or server: keep trying, the tracker holds on its own
            self.log("server_error", error=f"{type(e).__name__}: {e}")
            time.sleep(0.05)
            return True
        self.link.send(dict(op="plan", id=req["id"], epoch=st["epoch"], fps=fps, t_capture=tc), frames)
        self.log("reply", id=req["id"], round_trip_ms=round(1e3 * (time.monotonic() - t0)),
                 infer_ms=round(1e3 * rep.get("plan_s", 0)), age_ms=round(1e3 * (time.monotonic() - tc)))
        stem = os.path.join(self.out, "plans", f"{req['id']:05d}")
        np.savez(stem + ".npz", frames=frames.astype(np.float32), proprio=req["proprio"], t_capture=tc,
                 prefix=np.zeros((0, 36)) if req["prefix"] is None else req["prefix"])
        with open(stem + (".png" if req["jpeg"][:4] == b"\x89PNG" else ".jpg"), "wb") as f:
            f.write(req["jpeg"])
        return True

    def warm(self):
        """Throwaway plan while not driving: a cold connection is slower than the live timeout and would never recover."""
        img, _ = self.camera.latest()
        if img is None:
            return
        cur = np.concatenate([[0, 0, g1.STAND_Z], g1.qz(0.0), g1.STAND])
        req = dict(op="plan", id=-1, instruction=self.c["instruction"], proprio=cur, prefix=None, jpeg=self.encode(img))
        t0 = time.monotonic()
        try:
            self.server.plan(req, timeout_s=5.0)
            self.warm_ms = 1e3 * (time.monotonic() - t0)
        except Exception as e:  # noqa: BLE001
            self.warm_ms = None
            self.log("server_error", error=f"{type(e).__name__}: {e}")
        if not self.warm_ok and self.warm_ms:
            self.log("server ready", round_trip_ms=round(self.warm_ms))
        self.warm_ok = self.warm_ms is not None

    def planner_loop(self):
        last = 0.0
        while self.running:
            t0 = time.monotonic()
            try:
                if self.want_go:
                    self.want_go = False
                    self.go()
                did = self.plan_once()
                if not did and not self.want_go and not (self.state and self.state["active"]) and t0 - last > self.c.get("warm_s", 1.0):
                    self.warm()
                    last = time.monotonic()
            except Exception as e:  # noqa: BLE001
                self.log("planner_error", error=f"{type(e).__name__}: {e}")
                did = True
            time.sleep(max(0.005, self.c["replan_s"] - (time.monotonic() - t0)) if did else 0.01)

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
            pass
        finally:
            self.running = False
            self.link.send(dict(op="hold"))
            th.join(timeout=2 * self.c["server"]["timeout_s"])
            self.camera.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(ROOT, "humanoid_datagen/configs/deploy/push_supermimic.yaml"))
    ap.add_argument("--mode", choices=["shadow", "live"])
    ap.add_argument("--server")
    ap.add_argument("--camera", choices=["oak", "image"])
    ap.add_argument("--image")
    a = ap.parse_args()
    with open(a.config) as f:
        C = yaml.safe_load(f)
    c = C["client"]
    c["mode"], c["server"]["host"] = a.mode or c["mode"], a.server or c["server"]["host"]
    c["camera"]["source"], c["camera"]["image"] = a.camera or c["camera"]["source"], a.image or c["camera"].get("image")
    c["log_dir"] = os.path.join(ROOT, c["log_dir"])
    if c.get("cpus"):
        os.sched_setaffinity(0, c["cpus"])
    s = c["server"]
    server = Server(s["host"], s["port"], s["timeout_s"])   # fails here if pyzmq / msgpack are missing
    Client(C, server, dict(oak=OakCamera, image=ImageCamera)[c["camera"]["source"]](c["camera"])).run()


if __name__ == "__main__":
    main()
