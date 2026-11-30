"""VLA policy server: HaloPlanner (humanoid_datagen repo, vla/halo.py) behind a ZMQ REP socket. One request = one plan.

From the repo root:
    python -m humanoid_datagen.deploy.policy_server                          # CUDA (Della)
    python -m humanoid_datagen.deploy.policy_server --device mps --mlx       # Apple silicon Mac

Paths in the planner block of configs/deploy/push_ours.yaml are relative to the repo root; ml-halo is found through
$THIRD_PARTY_ROOT (default utilities/repos). --mlx needs halo-serve installed with its mlx extra.

Request  {op: "plan", id, jpeg, instruction, proprio (36), prefix (15, 36) | None}   {op: "reset", seed}   {op: "info"}
Reply    {ok, id, frames (150, 36) world, fps, plan_s}                                {ok: False, error}
The image may be a JPEG or PNG (the robot client sends 224x224 PNG). The client sends the prefix (what the robot is
playing), so the server keeps no plan state. No authentication: use it on a private network.
"""
from __future__ import annotations

import argparse
import os
import time
import traceback

import cv2
import numpy as np
import zmq

from .wire import pack, unpack

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(os.path.dirname(HERE), "configs", "deploy", "push_ours.yaml")


def handle(planner, req: dict) -> dict:
    op = req["op"]
    if op == "info":
        return dict(ok=True, info=planner.info, prefix_n=planner.prefix_n, fps=planner.fps)
    if op == "reset":
        planner.reset("", int(req["seed"]))
        return dict(ok=True)
    if op != "plan":
        raise ValueError(f"unknown op {op!r}")
    img = cv2.imdecode(np.frombuffer(req["jpeg"], np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("bad image")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    prefix = req.get("prefix")
    if prefix is not None:
        prefix = np.asarray(prefix, np.float64)
        if prefix.shape != (planner.prefix_n, 36):
            raise ValueError(f"prefix {prefix.shape}")
    planner.plan = None if prefix is None else (0.0, prefix)
    a = planner.act(dict(replan=True, time=0.0, images=img[None], instruction=req["instruction"],
                         proprio_qpos=np.asarray(req["proprio"], np.float64)))
    return dict(ok=True, id=req["id"], frames=a["chunk"].frames, fps=planner.fps, plan_s=a["plan_s"])


def load_planner(hcfg: dict, mlx: bool):
    from humanoid_datagen.vla.halo import HaloPlanner
    planner = HaloPlanner(hcfg)
    backend = "torch"
    if mlx:
        from halo_serve.integrations.halo_system import accelerate
        planner.model._halo_serve_checkpoint = hcfg["checkpoint"]
        backend = accelerate(planner.model)                   # falls back to torch (with a warning) if MLX fails
        if backend != "mlx":
            print("[server] WARNING: --mlx requested but MLX could not be used; running torch", flush=True)
    return planner, backend


def main():
    import yaml
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--device", help="cuda | mps | cpu (default: the config's)")
    ap.add_argument("--mlx", action="store_true", help="Apple silicon: MLX DiT and VLM encoder through halo-serve")
    ap.add_argument("--port", type=int)
    a = ap.parse_args()
    with open(a.config) as f:
        C = yaml.safe_load(f)
    hcfg = dict(C["planner"])
    hcfg["device"] = a.device or hcfg["device"]
    port = a.port or C["server"]["port"]
    planner, backend = load_planner(hcfg, a.mlx)
    planner.reset("", 0)
    cur = np.zeros(36)
    cur[2], cur[3] = 0.79, 1.0
    blank = cv2.imencode(".png", np.zeros((224, 224, 3), np.uint8))[1].tobytes()
    for prefix in (None, np.repeat(cur[None], planner.prefix_n, 0), np.repeat(cur[None], planner.prefix_n, 0)):
        r = handle(planner, dict(op="plan", id=-1, jpeg=blank, instruction=C["client"]["instruction"], proprio=cur, prefix=prefix))
        print(f"[server] warm-up plan {1e3 * r['plan_s']:.0f} ms", flush=True)
    sock = zmq.Context.instance().socket(zmq.REP)
    sock.bind(f"tcp://{C['server']['bind']}:{port}")
    print(f"[server] ready on {C['server']['bind']}:{port} ({planner.device}, {backend})", flush=True)
    while True:
        raw = sock.recv()
        t = time.perf_counter()
        try:
            rep = handle(planner, unpack(raw))
        except Exception as e:  # noqa: BLE001 - a bad request must not stop the server
            traceback.print_exc()
            rep = dict(ok=False, error=f"{type(e).__name__}: {e}")
        sock.send(pack(rep))
        if "frames" in rep:
            print(f"[server] plan {rep['id']}: {1e3 * (time.perf_counter() - t):.0f} ms", flush=True)


if __name__ == "__main__":
    main()
