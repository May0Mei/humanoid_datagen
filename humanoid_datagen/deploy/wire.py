"""Message formats. Policy server <-> client: msgpack maps with raw numpy arrays (no pickle).
Client -> SONIC: the packed ZMQ format of gear_sonic_deploy zmq_packed_message_subscriber.hpp, protocol v1."""
from __future__ import annotations

import json

import msgpack
import numpy as np

HEADER_SIZE = 1280


def _enc(o):
    if isinstance(o, np.ndarray):
        return {"__nd__": o.dtype.str, "shape": list(o.shape), "data": o.tobytes()}
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def _dec(o):
    if "__nd__" in o:
        dt = np.dtype(o["__nd__"])
        if dt.kind not in "fiub":
            raise ValueError(f"refused dtype {dt}")
        return np.frombuffer(o["data"], dt).reshape(o["shape"]).copy()
    return o


def pack(d: dict) -> bytes:
    return msgpack.packb(d, default=_enc, use_bin_type=True)


def unpack(b: bytes) -> dict:
    return msgpack.unpackb(b, object_hook=_dec, raw=False)


def pack_sonic_v1(topic: str, joint_pos_il, joint_vel_il, quat_wxyz, frame_index) -> bytes:
    arrays = [("joint_pos", np.asarray(joint_pos_il, "<f8"), "f64"), ("joint_vel", np.asarray(joint_vel_il, "<f8"), "f64"),
              ("body_quat", np.asarray(quat_wxyz, "<f8"), "f64"), ("frame_index", np.asarray(frame_index, "<i8"), "i64")]
    head = json.dumps({"v": 1, "endian": "le", "count": len(frame_index),
                       "fields": [{"name": n, "dtype": t, "shape": list(a.shape)} for n, a, t in arrays]}).encode()
    if len(head) >= HEADER_SIZE:
        raise ValueError("SONIC header too long")
    return topic.encode() + head.ljust(HEADER_SIZE, b"\0") + b"".join(a.tobytes() for _, a, _ in arrays)


def unpack_sonic_v1(topic: str, msg: bytes) -> dict:
    """Inverse of pack_sonic_v1 (tests / stub)."""
    b = msg[len(topic.encode()):]
    h = json.loads(b[:HEADER_SIZE].rstrip(b"\0"))
    out, off = {}, HEADER_SIZE
    for f in h["fields"]:
        dt = {"f64": "<f8", "i64": "<i8"}[f["dtype"]]
        n = int(np.prod(f["shape"]))
        out[f["name"]] = np.frombuffer(b, dt, n, off).reshape(f["shape"])
        off += 8 * n
    return out
