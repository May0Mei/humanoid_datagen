"""Tracker <-> client on the robot computer: Unix datagrams (abstract names, so a second tracker cannot start by accident).
Message = u32 header length | JSON header | raw little-endian array. Both ends share CLOCK_MONOTONIC. No pickle."""
from __future__ import annotations

import json
import socket
import struct

import numpy as np

MAX = 190_000


def addr(name):
    return "\0humanoid_datagen." + name


def pack(d, arr=None):
    d = dict(d)
    body = b""
    if arr is not None:
        a = np.ascontiguousarray(arr, "<f8")
        d["shape"], body = list(a.shape), a.tobytes()
    h = json.dumps(d).encode()
    return struct.pack("<I", len(h)) + h + body


def unpack(b):
    n, = struct.unpack_from("<I", b)
    d = json.loads(b[4:4 + n])
    arr = np.frombuffer(b, "<f8", offset=4 + n).reshape(d.pop("shape")).copy() if "shape" in d else None
    return d, arr


class Link:
    def __init__(self, me, peer):
        self.peer = addr(peer)
        self.s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.s.setblocking(False)
        self.s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 * MAX)
        self.s.bind(addr(me))

    def send(self, d, arr=None):
        """Never blocks; False if the peer is absent or its queue is full."""
        try:
            self.s.sendto(pack(d, arr), self.peer)
            return True
        except OSError:
            return False

    def recv(self, limit=20):
        out = []
        for _ in range(limit):
            try:
                out.append(unpack(self.s.recv(MAX)))
            except OSError:
                break
            except (ValueError, KeyError, TypeError, struct.error):
                continue
        return out

    def close(self):
        self.s.close()
