"""Observation terms come unchanged from the SuperMimic checkpoint's own terms.py (in the g1_deploy policy folder that
exported/ links to); only the command source is new. Loaded by g1_deploy from outputs/deploy/supermimic_stream (tracker.py)."""
import importlib.util
import os
import sys

_folder = os.path.dirname(os.path.abspath(__file__))                       # the assembled folder (links)
_repo = os.path.realpath(__file__)
for _ in range(5):                                                          # policy/supermimic/deploy/humanoid_datagen/<repo>
    _repo = os.path.dirname(_repo)
if _repo not in sys.path:
    sys.path.insert(0, _repo)
_src = os.path.join(os.path.dirname(os.path.realpath(os.path.join(_folder, "exported"))), "terms.py")
_spec = importlib.util.spec_from_file_location("supermimic_source_terms", _src)
_spec.loader.exec_module(importlib.util.module_from_spec(_spec))
import humanoid_datagen.deploy.supermimic.stream  # noqa: E402,F401  registers supermimic_stream
