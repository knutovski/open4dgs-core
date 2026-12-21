#!/usr/bin/env python3
"""
Build a clean reference COLMAP model for a static multi-camera rig,
using a TriGS-compatible image-name layout.

Expected source dataset layout:

    data_dir/
        images/
            01/000001.jpg
            02/000001.jpg
            ...

This script creates a temporary COLMAP reference set like:

    data_dir/_colmap_ref/ref_images/
        01/000001.jpg
        02/000001.jpg
        ...

so COLMAP image names become:

    01/000001.jpg
    02/000001.jpg

instead of flat names like:

    01.jpg
    02.jpg

That makes sparse/0 compatible with TriGSVanilla's COLMAP parser.
"""

from __future__ import annotations

import json
import shutil
import argparse
import sqlite3
import subprocess
from pathlib import Path
from typing import Dict, Tuple, Any

import numpy as np
import pycolmap


_COLMAP_OPTIONS: Dict[str, set] = {}


def colmap_options(subcommand: str) -> set:
    """CLI flags of the installed COLMAP (3.x and 4.x renamed some), cached per subcommand."""
    if subcommand not in _COLMAP_OPTIONS:
        import re
        out = subprocess.run(["colmap", subcommand, "-h"], capture_output=True, text=True)
        _COLMAP_OPTIONS[subcommand] = set(re.findall(r"--[A-Za-z0-9_.-]+", out.stdout + out.stderr))
    return _COLMAP_OPTIONS[subcommand]


def opt(subcommand: str, *candidates: str) -> str:
    """First candidate flag the installed COLMAP accepts (COLMAP 4: Feature*, 3.x: Sift*)."""
    supported = colmap_options(subcommand)
    for name in candidates:
        if name in supported:
            return name
    return candidates[-1]  # unknown help output: keep the legacy name


def colmap_has_cuda() -> bool:
    out = subprocess.run(["colmap", "help"], capture_output=True, text=True)
    return "without GPU" not in (out.stdout + out.stderr)


def run(cmd):
    print("\n[RUN]", " ".join(map(str, cmd)))
    subprocess.run(cmd, check=True)


def select_largest_sparse_model(sparse_dir: Path) -> Tuple[Path, Any]:
    """Return the retained COLMAP model with the most registered images.

    COLMAP can emit several numbered reconstructions even when the mapper is
    asked for a single model.  Directory ``0`` is not guaranteed to be the
    largest (or the last model seen in the mapper log), so treating
    ``sparse/0`` as the result can silently publish a tiny two-view component.
    """
    candidates = []
    for model_path in sorted(
        (p for p in sparse_dir.iterdir() if p.is_dir()),
        key=lambda p: (not p.name.isdigit(), int(p.name) if p.name.isdigit() else p.name),
    ):
        try:
            rec = pycolmap.Reconstruction(str(model_path))
        except Exception as exc:
            print(f"[WARN] Could not load retained model {model_path}: {exc}")
            continue
        candidates.append((len(rec.images), len(rec.points3D), model_path, rec))

    if not candidates:
        raise RuntimeError(f"Reference SfM failed: no readable models under {sparse_dir}")

    print("[INFO] Retained COLMAP models:")
    for n_images, n_points, model_path, _rec in candidates:
        print(
            f"  {model_path.name}: {n_images} registered images, "
            f"{n_points} points"
        )

    _n_images, _n_points, selected_path, selected_rec = max(
        candidates,
        key=lambda item: (item[0], item[1]),
    )
    print(
        f"[INFO] Selected largest retained model: {selected_path} "
        f"({_n_images} registered images, {_n_points} points)"
    )
    return selected_path, selected_rec


def collect_frame_images(images_dir: Path, frame_idx: int) -> Dict[str, Path]:
    exts = [".jpg", ".jpeg", ".png"]
    frame_stem = f"{frame_idx:06d}"

    paths: Dict[str, Path] = {}
    for cam in sorted(images_dir.iterdir()):
        if not cam.is_dir():
            continue

        found = None
        for ext in exts:
            p = cam / f"{frame_stem}{ext}"
            if p.exists():
                found = p
                break

        if found is not None:
            paths[cam.name] = found

    return paths


def copy_reference_images_trigs_layout(
    frame_paths: Dict[str, Path],
    dst_dir: Path,
    ref_frame: int,
    force_name_frame: int | None = None,
) -> Dict[str, str]:
    """
    Copy reference images into nested TriGS-compatible layout.

    Args:
        frame_paths:
            cam_folder -> source image path.
        dst_dir:
            _colmap_ref/ref_images.
        ref_frame:
            Actual source reference frame.
        force_name_frame:
            Optional image filename frame index to use inside COLMAP.
            If None, preserves ref_frame.

    Returns:
        Mapping cam_folder -> relative COLMAP image name, e.g. "01/000001.jpg".
    """
    dst_dir.mkdir(parents=True, exist_ok=True)

    image_name_frame = ref_frame if force_name_frame is None else force_name_frame
    frame_stem = f"{image_name_frame:06d}"

    rel_names: Dict[str, str] = {}

    for cam, src in frame_paths.items():
        cam_dir = dst_dir / cam
        cam_dir.mkdir(parents=True, exist_ok=True)

        suffix = src.suffix.lower()
        dst_name = f"{frame_stem}{suffix}"
        dst = cam_dir / dst_name

        shutil.copy2(src, dst)

        rel_names[cam] = f"{cam}/{dst_name}"

    return rel_names


def load_camera_groups(path: Path, folders) -> list:
    """Read and check a camera-group file.

    Format: {"groups": [{"name", "folders": [...], "model",
    "shared": bool, "params": [...] | null, "constant": bool}]}.
    ``shared`` uses one set of intrinsics for the group, ``params`` are initial
    COLMAP parameters, ``constant`` keeps them fixed in bundle adjustment.
    """
    groups = json.loads(Path(path).read_text())["groups"]
    seen: Dict[str, str] = {}
    for group in groups:
        for folder in group["folders"]:
            if folder in seen:
                raise ValueError(f"Camera {folder} is in groups {seen[folder]} and {group['name']}")
            seen[folder] = group["name"]
        if group.get("constant") and not group.get("params"):
            raise ValueError(f"Group {group['name']}: constant intrinsics need params")
    missing, unknown = sorted(set(folders) - set(seen)), sorted(set(seen) - set(folders))
    if missing or unknown:
        raise ValueError(f"Camera groups do not match images/: missing {missing}, unknown {unknown}")
    return groups


def feature_extraction_runs(args, rel_names: Dict[str, str], work_dir: Path, groups) -> list:
    """Per-run ImageReader flags: one run, or one per camera group."""
    if not groups:
        return [[
            "--ImageReader.camera_model", args.camera_model,
            "--ImageReader.single_camera_per_folder", str(0 if args.single_camera else args.single_camera_per_folder),
            "--ImageReader.single_camera", str(1 if args.single_camera else 0),
        ]]
    runs = []
    for index, group in enumerate(groups):
        list_path = work_dir / f"images_group{index}.txt"
        list_path.write_text("".join(f"{rel_names[f]}\n" for f in group["folders"]))
        shared = bool(group.get("shared"))
        flags = [
            "--image_list_path", str(list_path),
            "--ImageReader.camera_model", group["model"],
            "--ImageReader.single_camera_per_folder", "0" if shared else "1",
            "--ImageReader.single_camera", "1" if shared else "0",
        ]
        if group.get("params"):
            flags += ["--ImageReader.camera_params", ",".join(repr(float(v)) for v in group["params"])]
        runs.append(flags)
    return runs


def constant_camera_ids(db_path: Path, rel_names: Dict[str, str], groups) -> list:
    """Database camera ids of all groups marked ``constant``."""
    names = [rel_names[f] for g in groups or [] if g.get("constant") for f in g["folders"]]
    con = sqlite3.connect(str(db_path))
    try:
        ids = {con.execute("SELECT camera_id FROM images WHERE name = ?", (n,)).fetchone()[0] for n in names}
    finally:
        con.close()
    return sorted(ids)


def _get_image_pose_world_to_cam(image) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return COLMAP image world->camera R, t robustly across pycolmap versions.
    """
    if hasattr(image, "cam_from_world"):
        cam_from_world = image.cam_from_world
        if callable(cam_from_world):
            cam_from_world = cam_from_world()

        rot = cam_from_world.rotation
        if hasattr(rot, "matrix"):
            R = rot.matrix()
            if callable(R):
                R = R()
        else:
            R = np.asarray(rot)

        t = cam_from_world.translation
        return np.asarray(R, dtype=np.float64), np.asarray(t, dtype=np.float64)

    if hasattr(image, "rotation_matrix"):
        R = image.rotation_matrix()
        if callable(R):
            R = R()
        t = image.tvec
        return np.asarray(R, dtype=np.float64), np.asarray(t, dtype=np.float64)

    raise RuntimeError(
        "Could not read image pose from pycolmap Image. "
        "Update _get_image_pose_world_to_cam for this pycolmap version."
    )


def _camera_model_name(camera) -> str:
    model = camera.model
    if hasattr(model, "name"):
        return str(model.name)
    return str(model)


def export_scene_bounds(model_path: Path, out_json: Path) -> Dict[str, Any]:
    rec = pycolmap.Reconstruction(str(model_path))
    xyz = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float32)

    if len(xyz) == 0:
        meta = {
            "scene_center": [0.0, 0.0, 0.0],
            "scene_radius_p90": 1.0,
            "scene_radius_p95": 1.0,
            "scene_radius_max": 1.0,
            "n_points": 0,
        }
    else:
        center = np.median(xyz, axis=0)
        dists = np.linalg.norm(xyz - center[None, :], axis=1)
        meta = {
            "scene_center": center.tolist(),
            "scene_radius_p90": float(np.percentile(dists, 90)),
            "scene_radius_p95": float(np.percentile(dists, 95)),
            "scene_radius_max": float(dists.max()),
            "n_points": int(len(xyz)),
        }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"[INFO] Wrote scene metadata: {out_json}")
    print(json.dumps(meta, indent=2))

    return meta


def export_reference_json(
    model_path: Path,
    out_json: Path,
    scene_meta: Dict[str, Any] | None,
) -> None:
    """
    Export camera data for RoMa/TriGS prep.

    Output format matches the reference JSON expected by the RoMa prep script:
        cameras: [
          {
            name,
            folder,
            R,
            t,
            camera_model_name,
            width,
            height,
            params
          }
        ],
        scene_meta: {...}
    """
    rec = pycolmap.Reconstruction(str(model_path))

    cameras = []

    # Sort by folder/name for deterministic camera order.
    images_sorted = sorted(
        rec.images.values(),
        key=lambda img: str(img.name),
    )

    for img in images_sorted:
        cam = rec.cameras[img.camera_id]
        R, t = _get_image_pose_world_to_cam(img)

        img_name = str(img.name)
        p = Path(img_name)

        if p.parent.as_posix() == ".":
            # Should not happen in TriGS layout, but keep fallback.
            folder = p.stem
        else:
            folder = p.parent.as_posix()

        cameras.append(
            {
                "name": img_name,
                "folder": folder,
                "image_name": p.name,
                "R": R.tolist(),
                "t": t.reshape(3).tolist(),
                "camera_model_name": _camera_model_name(cam),
                "width": int(cam.width),
                "height": int(cam.height),
                "params": np.asarray(cam.params, dtype=np.float64).tolist(),
            }
        )

    payload = {
        "cameras": cameras,
        "scene_meta": scene_meta,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"[INFO] Wrote reference export: {out_json}")
    print(f"[INFO] Exported {len(cameras)} cameras")


def verify_trigs_sparse_model(model_path: Path, source_images_dir: Path) -> None:
    rec = pycolmap.Reconstruction(str(model_path))
    names = [str(img.name) for img in rec.images.values()]

    flat = [n for n in names if "/" not in n]
    if flat:
        raise RuntimeError(
            "TriGS-incompatible flat COLMAP image names remain. Examples: "
            + ", ".join(flat[:10])
        )

    missing = []
    for name in names:
        p = source_images_dir / name
        if not p.exists():
            missing.append(name)

    if missing:
        raise RuntimeError(
            "COLMAP image names do not exist under source images/. Examples: "
            + ", ".join(missing[:10])
        )

    print("[INFO] TriGS sparse model verification OK")
    print("[INFO] First 20 COLMAP image names:")
    for n in sorted(names)[:20]:
        print(" ", n)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--ref-frame", type=int, required=True)
    parser.add_argument(
        "--work-dir",
        type=str,
        default=None,
        help=(
            "Optional isolated COLMAP work directory. Defaults to "
            "data-dir/_colmap_ref. Use a separate path when comparing static "
            "and dynamic reference solves."
        ),
    )
    parser.add_argument(
        "--reference-images-dir",
        type=str,
        default=None,
        help=(
            "Optional static reference image tree with the same camera-folder "
            "layout as data-dir/images. Defaults to data-dir/images. This is "
            "useful for 4DV snapshot/reference images."
        ),
    )
    parser.add_argument("--camera-model", type=str, default="OPENCV")
    parser.add_argument(
        "--matcher",
        type=str,
        default="exhaustive",
        choices=["exhaustive", "sequential"],
    )
    parser.add_argument("--use-gpu", type=int, default=1)
    parser.add_argument("--min-num-matches", type=int, default=15)
    parser.add_argument("--min-inlier-ratio", type=float, default=0.1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--require-all-cameras",
        action="store_true",
        help=(
            "Fail before publishing sparse/0 and reference_export.json unless "
            "the selected COLMAP model registers every reference image."
        ),
    )

    parser.add_argument(
        "--single-camera-per-folder",
        type=int,
        default=1,
        help=(
            "Use COLMAP ImageReader.single_camera_per_folder. "
            "For TriGS nested camera folders, 1 is usually the right setting."
        ),
    )

    parser.add_argument("--max-num-features", type=int, default=12000,
                        help="SIFT features per image (upstream default 12000).")
    parser.add_argument("--sift-peak-threshold", type=float, default=0.0066667,
                        help="SIFT peak threshold (COLMAP default 0.00667); lower = more features in weak texture.")
    parser.add_argument("--sift-first-octave", type=int, default=-1,
                        help="SIFT first octave (COLMAP default -1 = upsampled).")

    parser.add_argument(
        "--single-camera",
        action="store_true",
        help=(
            "Share one set of intrinsics across all cameras (COLMAP "
            "ImageReader.single_camera). Use for identical camera models with "
            "identical settings: with one reference image per camera, separate "
            "per-camera intrinsics are poorly constrained."
        ),
    )

    parser.add_argument(
        "--camera-groups", type=str, default=None,
        help=(
            "JSON file with one camera model per group of folders (mixed lens "
            "types). Replaces --camera-model/--single-camera."
        ),
    )
    parser.add_argument(
        "--rig-config", type=str, default=None,
        help=(
            "COLMAP rig_configurator JSON with known relative poses, e.g. "
            "perspective views cut from a 360 camera. Kept fixed in the mapper."
        ),
    )

    parser.add_argument(
        "--force-colmap-name-frame",
        type=int,
        default=-1,
        help=(
            "Optional filename frame index to use in _colmap_ref/ref_images. "
            "Default -1 preserves --ref-frame. Usually leave this alone."
        ),
    )

    parser.add_argument(
        "--reference-json-name",
        type=str,
        default="reference_export.json",
        help="Output reference JSON name under data-dir.",
    )

    parser.add_argument(
        "--skip-model-analyzer",
        action="store_true",
        help="Skip colmap model_analyzer.",
    )

    args = parser.parse_args()

    data_dir = Path(args.data_dir).expanduser().resolve()
    images_dir = data_dir / "images"
    reference_source_dir = (
        Path(args.reference_images_dir).expanduser().resolve()
        if args.reference_images_dir
        else images_dir
    )

    work_dir = (
        Path(args.work_dir).expanduser().resolve()
        if args.work_dir
        else data_dir / "_colmap_ref"
    )
    ref_images_dir = work_dir / "ref_images"
    db_path = work_dir / "database.db"
    sparse_dir = work_dir / "sparse"
    dst_sparse0 = data_dir / "sparse" / "0"
    meta_json = data_dir / "sparse" / "scene_meta.json"
    reference_json = data_dir / args.reference_json_name

    if args.overwrite and work_dir.exists():
        shutil.rmtree(work_dir)

    if not images_dir.exists():
        raise FileNotFoundError(f"Missing images directory: {images_dir}")
    if not reference_source_dir.exists():
        raise FileNotFoundError(
            f"Missing reference images directory: {reference_source_dir}"
        )

    frame_paths = collect_frame_images(reference_source_dir, args.ref_frame)
    if not frame_paths:
        raise RuntimeError(
            f"No images found for reference frame {args.ref_frame} under "
            f"{reference_source_dir}"
        )

    print(
        f"[INFO] Found {len(frame_paths)} camera images for frame "
        f"{args.ref_frame} under {reference_source_dir}"
    )

    force_name_frame = None
    if args.force_colmap_name_frame >= 0:
        force_name_frame = args.force_colmap_name_frame

    rel_names = copy_reference_images_trigs_layout(
        frame_paths=frame_paths,
        dst_dir=ref_images_dir,
        ref_frame=args.ref_frame,
        force_name_frame=force_name_frame,
    )

    print("[INFO] Copied reference images in TriGS nested layout:")
    for cam in sorted(rel_names)[:20]:
        print(f"  {rel_names[cam]}")
    if len(rel_names) > 20:
        print(f"  ... {len(rel_names) - 20} more")

    work_dir.mkdir(parents=True, exist_ok=True)
    sparse_dir.mkdir(parents=True, exist_ok=True)

    if db_path.exists():
        db_path.unlink()

    if int(args.use_gpu) and not colmap_has_cuda():
        # macOS port: Homebrew COLMAP has no CUDA; GPU SIFT would fail.
        print("[WARN] COLMAP was built without GPU support; using CPU SIFT (--use-gpu 0).")
        args.use_gpu = 0

    groups = load_camera_groups(args.camera_groups, rel_names) if args.camera_groups else None
    for reader_flags in feature_extraction_runs(args, rel_names, work_dir, groups):
        run([
            "colmap", "feature_extractor",
            "--database_path", str(db_path),
            "--image_path", str(ref_images_dir),
            *reader_flags,
            opt("feature_extractor", "--FeatureExtraction.use_gpu", "--SiftExtraction.use_gpu"), str(args.use_gpu),
            "--SiftExtraction.max_num_features", str(args.max_num_features),
            "--SiftExtraction.peak_threshold", str(args.sift_peak_threshold),
            "--SiftExtraction.first_octave", str(args.sift_first_octave),
            "--SiftExtraction.estimate_affine_shape", "1",
            "--SiftExtraction.domain_size_pooling", "1",
        ])

    match_flags, mapper_flags = [], []
    if args.rig_config:
        run([
            "colmap", "rig_configurator",
            "--database_path", str(db_path),
            "--rig_config_path", str(Path(args.rig_config).expanduser().resolve()),
        ])
        mapper_flags += ["--Mapper.ba_refine_sensor_from_rig", "0"]
        # Views of one 360 camera share a centre: no baseline to match for.
        skip = "--FeatureMatching.skip_image_pairs_in_same_frame"
        if skip in colmap_options(f"{args.matcher}_matcher"):
            match_flags += [skip, "1"]
    constant_ids = constant_camera_ids(db_path, rel_names, groups)
    if constant_ids:
        flag = "--Mapper.constant_camera_list_path"
        if flag not in colmap_options("mapper"):
            raise RuntimeError(f"This COLMAP has no {flag}; cannot keep camera groups constant")
        constant_path = work_dir / "constant_cameras.txt"
        constant_path.write_text("".join(f"{i}\n" for i in constant_ids))
        mapper_flags += [flag, str(constant_path)]

    if args.matcher == "exhaustive":
        run([
            "colmap", "exhaustive_matcher",
            "--database_path", str(db_path),
            opt("exhaustive_matcher", "--FeatureMatching.use_gpu", "--SiftMatching.use_gpu"), str(args.use_gpu),
            opt("exhaustive_matcher", "--FeatureMatching.guided_matching", "--SiftMatching.guided_matching"), "1",
            "--SiftMatching.max_ratio", "0.75",
            "--SiftMatching.max_distance", "0.6",
            "--SiftMatching.cross_check", "1",
            *match_flags,
        ])
    else:
        run([
            "colmap", "sequential_matcher",
            "--database_path", str(db_path),
            opt("sequential_matcher", "--FeatureMatching.use_gpu", "--SiftMatching.use_gpu"), str(args.use_gpu),
            opt("sequential_matcher", "--FeatureMatching.guided_matching", "--SiftMatching.guided_matching"), "1",
            *match_flags,
        ])

    run([
        "colmap", "mapper",
        "--database_path", str(db_path),
        "--image_path", str(ref_images_dir),
        "--output_path", str(sparse_dir),
        "--Mapper.multiple_models", "0",
        "--Mapper.abs_pose_min_num_inliers", str(args.min_num_matches),
        "--Mapper.abs_pose_min_inlier_ratio", str(args.min_inlier_ratio),
        "--Mapper.tri_ignore_two_view_tracks", "0",
        "--Mapper.filter_max_reproj_error", "2.0",
        "--Mapper.filter_min_tri_angle", "2.5",
        *mapper_flags,
    ])

    model_path, rec = select_largest_sparse_model(sparse_dir)
    print(
        f"[INFO] Reference model: {len(rec.cameras)} cameras, "
        f"{len(rec.images)} images, {len(rec.points3D)} points"
    )
    if args.require_all_cameras and len(rec.images) != len(frame_paths):
        missing = len(frame_paths) - len(rec.images)
        raise RuntimeError(
            "Largest reference model is incomplete: "
            f"registered {len(rec.images)}/{len(frame_paths)} images "
            f"({missing} missing). Refusing to replace sparse/0 or "
            "reference_export.json."
        )

    # Do not touch the published model until SfM has completed and any
    # completeness requirement has passed. This makes --require-all-cameras a
    # real publication gate rather than deleting the prior model up front.
    if dst_sparse0.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Published sparse model already exists at {dst_sparse0}; "
                "use --overwrite after preserving it"
            )
        shutil.rmtree(dst_sparse0)
    dst_sparse0.mkdir(parents=True, exist_ok=True)
    for f in model_path.iterdir():
        shutil.copy2(f, dst_sparse0 / f.name)

    print(f"[INFO] Copied TriGS-compatible reference model to: {dst_sparse0}")

    scene_meta = export_scene_bounds(model_path, meta_json)
    export_reference_json(model_path, reference_json, scene_meta)

    verify_trigs_sparse_model(dst_sparse0, images_dir)

    if not args.skip_model_analyzer:
        print("\n" + "=" * 40)
        print("      COLMAP MODEL ANALYSIS")
        print("=" * 40)
        run([
            "colmap", "model_analyzer",
            "--path", str(model_path),
        ])


if __name__ == "__main__":
    main()
