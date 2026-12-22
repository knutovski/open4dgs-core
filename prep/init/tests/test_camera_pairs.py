import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "prep-roma-trigs-memory.py"
SPEC = importlib.util.spec_from_file_location("prep_roma_trigs_camera_pairs", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

CAMS = [SimpleNamespace(folder=f) for f in ("cam01_a", "cam01_b", "cam03")]


def test_pairs_resolve_by_folder_and_are_deduplicated():
    assert MODULE.parse_camera_pairs("cam03-cam01_a, cam01_b-cam03,cam01_a-cam03", CAMS) == [(0, 2), (1, 2)]


@pytest.mark.parametrize("spec", ["cam01_a", "cam01_a-cam09", "cam03-cam03"])
def test_bad_pairs_fail(spec):
    with pytest.raises(ValueError):
        MODULE.parse_camera_pairs(spec, CAMS)
