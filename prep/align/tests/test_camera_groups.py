import argparse
import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import pytest

pytest.importorskip("pycolmap")
SCRIPT = Path(__file__).resolve().parents[1] / "build-colmap-ref-trigs.py"
SPEC = importlib.util.spec_from_file_location("build_colmap_ref_trigs", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

NAMES = {f: f"{f}/000001.jpg" for f in ("cam01", "cam02", "cam03_a", "cam03_b")}


def _write(tmp_path, groups):
    path = tmp_path / "groups.json"
    path.write_text(json.dumps({"groups": groups}))
    return path


def _groups():
    return [
        {"name": "osmo", "folders": ["cam01", "cam02"], "model": "RADIAL", "shared": True, "params": None},
        {"name": "pano", "folders": ["cam03_a", "cam03_b"], "model": "PINHOLE", "shared": False,
         "params": [500, 500, 500, 500], "constant": True},
    ]


def test_one_extraction_run_per_group(tmp_path):
    groups = MODULE.load_camera_groups(_write(tmp_path, _groups()), NAMES)
    osmo, pano = MODULE.feature_extraction_runs(None, NAMES, tmp_path, groups)
    flag = lambda run, name: run[run.index(name) + 1]
    assert flag(osmo, "--ImageReader.camera_model") == "RADIAL"
    assert flag(osmo, "--ImageReader.single_camera") == "1"
    assert "--ImageReader.camera_params" not in osmo
    assert flag(pano, "--ImageReader.single_camera_per_folder") == "1"
    assert flag(pano, "--ImageReader.camera_params") == "500.0,500.0,500.0,500.0"
    assert Path(flag(pano, "--image_list_path")).read_text().split() == [NAMES["cam03_a"], NAMES["cam03_b"]]


def test_without_groups_the_flags_are_unchanged(tmp_path):
    args = argparse.Namespace(camera_model="OPENCV", single_camera=False, single_camera_per_folder=1)
    assert MODULE.feature_extraction_runs(args, NAMES, tmp_path, None) == [[
        "--ImageReader.camera_model", "OPENCV",
        "--ImageReader.single_camera_per_folder", "1",
        "--ImageReader.single_camera", "0",
    ]]


@pytest.mark.parametrize("change", ["missing", "duplicate", "constant"])
def test_bad_groups_are_rejected(tmp_path, change):
    groups = _groups()
    if change == "missing":
        groups[0]["folders"].pop()
    elif change == "duplicate":
        groups[1]["folders"].append("cam01")
    else:
        groups[1]["params"] = None
    with pytest.raises(ValueError):
        MODULE.load_camera_groups(_write(tmp_path, groups), NAMES)


def test_constant_ids_come_from_the_database(tmp_path):
    db = tmp_path / "database.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE images (image_id INTEGER, name TEXT, camera_id INTEGER)")
    con.executemany("INSERT INTO images VALUES (?, ?, ?)", zip(range(1, 5), NAMES.values(), (1, 1, 2, 3)))
    con.commit()
    con.close()
    assert MODULE.constant_camera_ids(db, NAMES, _groups()) == [2, 3]
