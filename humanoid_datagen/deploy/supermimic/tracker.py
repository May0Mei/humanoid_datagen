"""g1_deploy's runner with ONNX threads and CPU cores fixed. All arguments go to g1_deploy/deploy.py, which keeps its
preflight, tilt / stale-data / NaN trips, joint clamp, logs and remote keys.

    python -m humanoid_datagen.deploy.supermimic.tracker --iface eth0 --dry-run          (from the repo root)
Default policies: mjlab_velocity_v0 (A) and supermimic_stream (R1+A). The supermimic_stream folder is assembled in
outputs/deploy/supermimic_stream: policy/ (policy.yaml, terms.py) + the checkpoint's exported/ and params/.
Env: G1_DEPLOY (default ~/g1_deploy), SUPERMIMIC_POLICY (a g1_deploy policy folder, default
$G1_DEPLOY/policies/supermimic_lafan1_1h), TRACKER_CPUS (4-7; "" = all), TRACKER_THREADS (3).
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
G1_DEPLOY = os.path.expanduser(os.environ.get("G1_DEPLOY", "~/g1_deploy"))
POLICY_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "policy")


def policy_dir():
    """outputs/deploy/supermimic_stream with links to policy/ and to the checkpoint (relinked on every start)."""
    ck = os.path.expanduser(os.environ.get("SUPERMIMIC_POLICY", os.path.join(G1_DEPLOY, "policies/supermimic_lafan1_1h")))
    for sub in ("exported/policy.onnx", "params/deploy.yaml", "terms.py"):
        if not os.path.exists(os.path.join(ck, sub)):
            raise SystemExit(f"SUPERMIMIC_POLICY={ck}: missing {sub}")
    d = os.path.join(ROOT, "outputs/deploy/supermimic_stream")
    os.makedirs(d, exist_ok=True)
    for name, src in (("policy.yaml", POLICY_SRC), ("terms.py", POLICY_SRC), ("exported", ck), ("params", ck)):
        link = os.path.join(d, name)
        if os.path.islink(link):
            os.unlink(link)
        os.symlink(os.path.join(src, name), link)
    return d


def setup():
    cpus = os.environ.get("TRACKER_CPUS", "4-7")
    if cpus:
        a, _, b = cpus.partition("-")
        os.sched_setaffinity(0, range(int(a), int(b or a) + 1))
    sys.path[:0] = [p for p in (G1_DEPLOY, ROOT) if p not in sys.path]
    import g1deploy.policy as gp
    import onnxruntime as ort

    class Ort:                                             # only InferenceSession is used there
        @staticmethod
        def InferenceSession(path, providers=None):
            o = ort.SessionOptions()
            o.intra_op_num_threads = int(os.environ.get("TRACKER_THREADS", "3"))
            return ort.InferenceSession(path, o, providers=providers)
    gp.ort = Ort


def main():
    setup()
    import deploy
    argv = sys.argv[1:]
    if "--policy" not in argv:
        argv += ["--policy", os.path.join(G1_DEPLOY, "policies/mjlab_velocity_v0"),
                 "--policy", policy_dir()]
    if "--log-dir" not in argv:
        argv += ["--log-dir", os.path.join(ROOT, "outputs/deploy/tracker")]
    deploy.main(argv)


if __name__ == "__main__":
    main()
