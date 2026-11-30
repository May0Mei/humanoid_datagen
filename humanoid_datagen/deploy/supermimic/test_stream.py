"""python -m unittest humanoid_datagen.deploy.supermimic.test_stream   (robot env, from the repo root; no DDS, nothing is sent)"""
import os, sys, tempfile, threading, time, types, unittest
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from humanoid_datagen.deploy import g1
from humanoid_datagen.deploy.supermimic import tracker
tracker.setup()
from g1deploy.policy import Policy, StepContext
from g1deploy.io import Remote
from humanoid_datagen.deploy.supermimic import client as cl
from humanoid_datagen.deploy.supermimic.link import Link, pack, unpack
from humanoid_datagen.deploy.supermimic.reference import Reference
from humanoid_datagen.deploy.supermimic.stream import SuperMimicStream

G1D = tracker.G1_DEPLOY
POL = Policy(tracker.policy_dir())
M = POL.commands["motion"]
S = dict(M.S)


def ctx(q=None, quat=(1.0, 0, 0, 0), keys=0):
    raw = bytearray(40); raw[2:4] = int(keys).to_bytes(2, "little")
    st = types.SimpleNamespace(imu_state=types.SimpleNamespace(quaternion=list(quat), gyroscope=[0.0] * 3), wireless_remote=bytes(raw))
    q = g1.STAND.astype(np.float32) if q is None else q
    return StepContext(st, q, np.zeros(29, np.float32), Remote(st.wireless_remote))


def arm_plan(r, g0, fps=30, n=150, amp=0.3):
    f = np.repeat(Reference.stand(g1.yaw_of(r.ref(g0)[3:7]))[None], n, 0)
    f[:, 7 + 15] += amp * np.sin(np.arange(n) / fps * 2)
    f[:, 0] += np.arange(n) / fps * 0.3
    return f


def ready(yaw=0.0):
    r = Reference(); r.reset(g1.STAND, g1.qz(yaw), 0.0)
    for k in range(1, 151): r.advance(k * 0.02)
    return r


class TestReference(unittest.TestCase):
    def test_start_ends_in_stand(self):
        r = Reference(); q = g1.STAND + 0.2; r.reset(q, g1.qz(0.7), 0)
        np.testing.assert_allclose(r.frames[0, 7:], q); np.testing.assert_allclose(r.frames[-1], Reference.stand(0.7), atol=1e-9)

    def test_plan_continuous_and_timed(self):
        r = ready(); t = 3.0; tc = t - 0.2
        f = arm_plan(r, r.g); self.assertEqual(r.plan(f, 30, tc, t, S), "")
        self.assertLess(np.abs(np.diff(r.frames[:, 7:], axis=0)).max() * 50, 5)
        self.assertLess(np.abs(np.diff(r.frames[:, :3], axis=0)).max(), 0.02)
        g = r.g + 60; want = g1.sample(f, np.array((g - (r.g - 10)) * 30 / 50))
        np.testing.assert_allclose(r.ref(g)[7:], want[7:], atol=1e-9)      # time-aligned to capture
        for k in range(1, 20): r.advance(t + k * .02)
        self.assertEqual(r.plan(arm_plan(r, r.g, amp=0.5), 30, r.t - 0.2, r.t, S), "")

    def test_rejects(self):
        r = ready(); t = 3.0; f = arm_plan(r, r.g); before = r.frames.copy()
        bad = f.copy(); bad[5, 9] = np.nan; self.assertIn("finite", r.plan(bad, 30, t, t, S))
        self.assertIn("old", r.plan(f, 30, t - 0.5, t, S)); self.assertIn("old", r.plan(f, 30, t + 1, t, S))
        bad = f.copy(); bad[:, 7 + 3] = 5; self.assertIn("limit", r.plan(bad, 30, t, t, S))
        bad = f.copy(); bad[:, 3:7] = g1.qz(1.0); self.assertIn("heading", r.plan(bad, 30, t, t, S))
        bad = f.copy(); bad[:, 7 + 18] += 0.9; self.assertIn("jump", r.plan(bad, 30, t, t, S))
        bad = f[:, :30]; self.assertIn("shape", r.plan(bad, 30, t, t, S))
        self.assertNotEqual(r.plan(f, 0, t, t, S), ""); self.assertNotEqual(r.plan(f, float("nan"), t, t, S), "")
        self.assertEqual(r.plan(f, 30, t, t, S, commit=False), "")
        np.testing.assert_array_equal(before, r.frames)

    def test_hold_and_runout(self):
        r = ready(0.5)
        for extra in (0, 3, 400):
            for _ in range(extra): r.advance(r.t + .02)
            r.hold(); self.assertTrue(np.isfinite(r.jv).all())
            self.assertGreaterEqual(r.window(5, 10).min(), 0); self.assertLess(r.window(5, 10).max(), len(r.frames))
            for _ in range(100): r.advance(r.t + .02)
            np.testing.assert_allclose(r.ref(r.g)[7:], g1.STAND, atol=1e-9)
            self.assertAlmostEqual(float(g1.yaw_of(r.ref(r.g)[3:7])), 0.5, 6)
        self.assertEqual(r.plan(arm_plan(r, r.g), 30, r.t - .1, r.t, S), "")


class TestParity(unittest.TestCase):
    def test_same_observations_as_clip(self):
        """The same frames give the same 1570-d observation through the stream and through the saved clip."""
        clip = Policy(os.path.join(G1D, "policies/supermimic_lafan1_1h")); c = clip.commands["motion"]
        z = np.load(os.path.join(G1D, "policies/supermimic_lafan1_1h/params/dance1_subject3.npz"))
        a, n = 1075, 250; jp = z["joint_pos"][a:a + n].astype(float); rq = z["body_quat_w"][a:a + n, 0].astype(float)
        M.reset(ctx()); M.started = False
        M.r.frames = np.hstack([np.zeros((n, 3)), rq, jp]); M.r.start = M.r.g = 0; M.r._velocity(); M._pub()
        c.jp, c.jv, c.root_q, c.frames = z["joint_pos"][a:a + n], z["joint_vel"][a:a + n], rq, n
        c.init_q = np.array([1.0, 0, 0, 0]); worst = 0
        from g1deploy.observations import OBSERVATIONS
        for k in range(1, 150, 7):
            M.r.g = c.frame = k
            for term in ("supermimic_motion_window", "supermimic_anchor_ori_window"):
                f = OBSERVATIONS[term][0]; x = ctx(quat=g1.qz(0.3))
                worst = max(worst, np.abs(f(x, POL, {}, {}) - f(x, clip, {}, {})).max())
        print("parity max diff", worst); self.assertLess(worst, 1e-3)


class TestLoop(unittest.TestCase):
    """Real ONNX + command + client with threads at 50 Hz; state = perfect tracking; fake server with delay."""
    def run_case(self, mode, delay=0.15, secs=5.0, server_stop=None, kill_client=None, key_at=None, fast_after=None, warm_delay=0.15):
        link = Link("client", "tracker")
        C = dict(client=dict(mode=mode, instruction="x", replan_s=0.5, log_dir=tempfile.mkdtemp(), server=dict(timeout_s=1), camera={}),
                 safety=dict(max_camera_age_s=.3, max_state_age_s=.1))
        t0 = time.monotonic()
        class Srv:
            prefixes = []
            def plan(self, req, timeout_s=None):
                if req["id"] < 0: time.sleep(warm_delay); return dict(ok=True)
                time.sleep(delay if not fast_after or time.monotonic() - t0 < fast_after else .15)
                if server_stop and time.monotonic() - t0 > server_stop: raise TimeoutError("down")
                self.prefixes.append(req["prefix"])
                f = np.repeat(req["proprio"][None], 150, 0)
                if req["prefix"] is not None: f[:] = req["prefix"][0]
                f[:, 7 + 15] += 0.2 * np.sin(np.arange(150) / 30 * 2)
                return dict(ok=True, frames=f, fps=30, plan_s=delay)
        srv = Srv()
        cam = types.SimpleNamespace(latest=lambda: (np.zeros((8, 8, 3), np.uint8), time.monotonic() - .06), close=lambda: None)
        c = cl.Client(C, srv, cam, link=link, encode=lambda i: b"x")
        threading.Thread(target=c.planner_loop, daemon=True).start()
        def ticks():
            while c.running: c.tick(); time.sleep(.005)
        threading.Thread(target=ticks, daemon=True).start()
        M.errors = 0; x = ctx(); POL.reset(x); refs, act, ms, went = [], [], [], False
        nxt = time.perf_counter(); t0 = time.monotonic()
        while time.monotonic() - t0 < secs + 2.3:
            el = time.monotonic() - t0
            if el > 2.2 and not went: c.keys.append("g"); went = True
            if kill_client and el > kill_client: c.running = False
            a = time.perf_counter()
            obs, raw, _ = POL.step(ctx(M.r.ref(M.r.g)[7:].astype(np.float32), M.r.ref(M.r.g)[3:7], keys=(1 << 9) if key_at and key_at < el < key_at + .1 else 0))
            ms.append(1e3 * (time.perf_counter() - a)); self.assertTrue(np.isfinite(obs).all() and np.isfinite(raw).all())
            refs.append(M.r.ref(M.r.g)[7:]); act.append(M.active)
            nxt += .02; time.sleep(max(0, nxt - time.perf_counter()))
        c.running = False; time.sleep(.7); link.close()
        refs = np.array(refs)
        print(f"{mode} delay={delay}: plans {len(srv.prefixes)}, step ms p50/p99/max {np.percentile(ms,[50,99,100]).round(1)}, max ref vel {np.abs(np.diff(refs,axis=0)).max()*50:.2f}, errors {M.errors}")
        self.assertEqual(M.errors, 0); self.assertLess(np.abs(np.diff(refs, axis=0)).max() * 50, 5)
        return refs, act, srv
    def test_live(self):
        r, a, s = self.run_case("live"); self.assertTrue(a[-1]); self.assertGreater(np.ptp(r[:, 15]), .1)
        self.assertIsNone(s.prefixes[0]); self.assertEqual(s.prefixes[-1].shape, (15, 36))
    def test_shadow_never_moves(self):
        r, a, _ = self.run_case("shadow"); self.assertTrue(a[-1]); self.assertLess(np.ptp(r, 0).max(), 1e-6)
    def test_server_dies(self):
        r, a, _ = self.run_case("live", server_stop=3.5); self.assertFalse(a[-1]); np.testing.assert_allclose(r[-1], g1.STAND, atol=1e-6)
    def test_client_dies(self):
        r, a, _ = self.run_case("live", kill_client=4.0); self.assertFalse(a[-1]); np.testing.assert_allclose(r[-1], g1.STAND, atol=1e-6)
    def test_slow_network(self):
        r, a, _ = self.run_case("live", delay=.5); self.assertFalse(a[-1]); self.assertLess(np.ptp(r, 0).max(), 1e-6)
    def test_first_plans_late_then_ok(self):
        """Slow at first (rejected), then fast: no hold before the first acceptance, then live."""
        r, a, s = self.run_case("live", delay=.5, secs=5, fast_after=3.8); self.assertTrue(a[-1]); self.assertGreater(np.ptp(r[:, 15]), .1)
    def test_go_waits_for_warmup(self):
        r, a, _ = self.run_case("live", warm_delay=1.5); self.assertTrue(a[-1])
    def test_remote_hold(self):
        r, a, _ = self.run_case("live", key_at=4.5, secs=5); self.assertFalse(a[-1]); np.testing.assert_allclose(r[-1], g1.STAND, atol=1e-6)


class TestLink(unittest.TestCase):
    def test_garbage(self):
        s = Link("client", "tracker")
        M.reset(ctx())
        for b in (b"", b"abc", b"\xff" * 50, pack(dict(op="plan")), pack(dict(op="plan", id=1, epoch=M.epoch, fps="x", t_capture=0)), b"\x02\0\0\0[]"):
            s.s.sendto(b, s.peer)
        for _ in range(3): M.update(ctx())
        s.close(); self.assertFalse(M.active)
    def test_second_tracker_refused(self):
        with self.assertRaises(OSError): Link("tracker", "client")
