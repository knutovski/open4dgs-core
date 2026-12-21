"""Views cut from one 360 camera share a centre and must not be paired."""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "visual-epipolar-sync.py"
SPEC = importlib.util.spec_from_file_location("visual_sync_colocated_test", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def _cams(*centers):
    return [SimpleNamespace(center_world=np.asarray(c, float)) for c in centers]


RIG = _cams([0, 0, 0], [1, 0, 0], [2, 0, 0], [2, 0, 1e-9], [2, 1e-9, 0])


def test_colocated_views_are_never_paired():
    for neighbors in (0, 1, 2, 3, 4):
        pairs = MODULE.choose_camera_pairs(RIG, neighbors, 0)
        assert pairs and not {(2, 3), (2, 4), (3, 4)} & set(pairs)
    # The nearest real neighbour is used instead of a sibling view.
    assert (1, 3) in MODULE.choose_camera_pairs(RIG, 1, 0)


def test_ordinary_rig_keeps_all_pairs():
    assert len(MODULE.choose_camera_pairs(_cams([0, 0, 0], [1, 0, 0], [0, 2, 0], [3, 3, 0]), 0, 0)) == 6
