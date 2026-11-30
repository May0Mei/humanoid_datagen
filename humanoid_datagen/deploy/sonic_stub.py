"""SONIC's stream side without physics: a port of streamed_motion_merger.hpp + the playback / heading rules, publishing
g1_debug like ZMQOutputHandler. The "robot" follows the reference exactly. For tests and for trying the client:

    python -m humanoid_datagen.deploy.sonic_stub --config_name deploy/push_ours      (then start the client)
"""
from __future__ import annotations

import time

import msgpack
import numpy as np

from . import g1
from .wire import unpack_sonic_v1

IL_OF_MJ = np.argsort(g1.MJ_OF_IL)
OBS_WINDOW = 46                # (10 - 1) * 5 + 1 frames kept ahead of playback


class SonicStub:
    def __init__(self, robot_yaw: float = 0.0):
        self.base_quat = g1.qz(robot_yaw)
        self.q = g1.STAND.copy()
        self.disable()
        self.resets = 0

    def disable(self):
        self.streaming, self.jp, self.reinit, self.cur, self.win = False, None, True, 0, 0

    def enable(self):
        self.disable()
        self.streaming = True

    def packet(self, topic: str, msg: bytes):
        if not self.streaming:
            return
        d = unpack_sonic_v1(topic, msg)
        jp, quat, idx = d["joint_pos"], d["body_quat"], d["frame_index"]
        s, e = int(idx[0]), int(idx[-1])
        if self.jp is None:
            catchup = True
        else:
            end = self.win + len(self.jp) - 1
            gp = self.win + max(0, self.cur - 5)
            w = min(gp, s)
            catchup = s <= self.win or e <= end or s - w > 205 or s > end + 1
        if catchup:
            self.jp, self.quat, self.win, self.cur, self.reinit = jp.copy(), quat.copy(), s, 0, True
            self.resets += 1
        else:
            a = w - self.win
            self.jp = np.concatenate([self.jp[a:s - self.win], jp])
            self.quat = np.concatenate([self.quat[a:s - self.win], quat])
            self.cur, self.win = max(self.cur - a, 0), w

    def tick(self) -> dict:
        """One 50 Hz control step; returns the g1_debug map."""
        tq, tquat = np.zeros(29), np.array([1.0, 0, 0, 0])
        if self.jp is not None:
            if self.reinit:
                self.init_yaw, self.ref_yaw, self.reinit = g1.yaw_of(self.base_quat), g1.yaw_of(self.quat[self.cur]), False
            if self.cur == 0:
                self.ref_yaw = g1.yaw_of(self.quat[0])
            tq = self.jp[self.cur][IL_OF_MJ]
            tquat = g1.qmul(g1.qz(float(self.init_yaw - self.ref_yaw)), self.quat[self.cur])
            self.q, self.base_quat = tq.copy(), tquat.copy()
            self.cur += 1
            if self.cur >= len(self.jp) - OBS_WINDOW:
                self.cur -= 1
        return dict(body_q=self.q.tolist(), body_dq=[0.0] * 29, base_quat=self.base_quat.tolist(),
                    body_q_target=tq.tolist(), base_quat_target=tquat.tolist())


def main():
    import zmq
    from omegaconf import OmegaConf
    from humanoid_datagen.utils.config import load_config
    c = OmegaConf.to_container(load_config("deploy/push_ours"), resolve=True)["client"]["sonic"]
    ctx = zmq.Context.instance()
    sub, pub = ctx.socket(zmq.SUB), ctx.socket(zmq.PUB)
    sub.connect(f"tcp://localhost:{c['stream_port']}")
    sub.setsockopt(zmq.SUBSCRIBE, c["stream_topic"].encode())
    pub.bind(f"tcp://*:{c['state_port']}")
    stub = SonicStub(robot_yaw=0.7)
    stub.enable()
    k, t0 = 0, time.monotonic()
    while True:
        while sub.poll(0):
            stub.packet(c["stream_topic"], sub.recv())
        pub.send(c["state_topic"].encode() + msgpack.packb(stub.tick()))
        k += 1
        if k % 50 == 0:
            print(f"[stub] frame {stub.win + stub.cur} resets {stub.resets}", flush=True)
        time.sleep(max(0.0, t0 + k * 0.02 - time.monotonic()))


if __name__ == "__main__":
    main()
