"""Remote reconstruction stage: frames.zip -> trained gaussian splat.

Runs inside the vw-studio-worker image with VW_IN / VW_OUT set by
vw_stage.py. Pipeline:

    unzip frames.zip
    ns-process-data images (sequential matching — frames come from video)
    ns-train splatfacto    (preset args, unsupported flags auto-dropped)
    ns-export gaussian-splat

Outputs written to $VW_OUT:
    splat.ply     full-attribute 3DGS PLY
    summary.json  registered image count, durations, args actually used
    model.zip     training config + checkpoint (when --keep-checkpoint),
                  reused by remote ns-render walkthroughs in M2
    error.json    structured failure info (e.g. too_few_registered_images)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

# Hard floor for any valid reconstruction; per-job threshold is
# max(MIN_REGISTERED_IMAGES, frame_count * MIN_REGISTERED_RATIO).
MIN_REGISTERED_IMAGES = 10
MIN_REGISTERED_RATIO = 0.5

# Pretrained vocabulary tree for COLMAP's vocab_tree matcher. Downloaded
# once per worker run and cached at the static path below. Source:
# https://demuc.de/colmap/ — same file the official COLMAP wiki points at.
VOCAB_TREE_URL = "https://demuc.de/colmap/vocab_tree_flickr100K_words256K.bin"
VOCAB_TREE_PATH = Path("/tmp/vocab_tree_flickr100K_words256K.bin")


def vocab_tree_augment_and_remap(processed: Path, vocab_tree: Path) -> int:
    """Add vocab-tree matches to the existing COLMAP database, then re-map.

    Bypasses ``ns-process-data --matching-method vocab_tree`` because the
    nerfstudio CLI in this worker rejects ``--vocab-tree-path``. We hit
    ``colmap vocab_tree_matcher`` directly on the database sequential left
    behind, then ``retry_mapper`` (which now has more matches to chew on).
    """
    database = processed / "colmap" / "database.db"
    image_dir = processed / "images"
    if not (database.exists() and image_dir.exists()):
        print("[recon] vocab_tree: missing database or image dir, skipping.", flush=True)
        return 0
    print("[recon] augmenting database with vocab_tree matches", flush=True)
    # GPU SIFT matching: COLMAP's GPU path was previously failing silently in
    # the L4 container; defaulting to GPU now and letting the run fail loudly
    # if the install is still broken — cheaper to learn that than to keep
    # burning ~$1.50 per refine on L4-grade dollars for CPU SIFT.
    result = run([
        "colmap", "vocab_tree_matcher",
        "--database_path", str(database),
        "--VocabTreeMatching.vocab_tree_path", str(vocab_tree),
        # 100 nearest-neighbour images per query is the COLMAP default; bumping
        # higher catches more loop closures at proportional CPU cost.
        "--VocabTreeMatching.num_images", "100",
        "--SiftMatching.use_gpu", "0",
    ])
    if result.returncode != 0:
        print(f"[recon] vocab_tree_matcher exit={result.returncode}", flush=True)
        return 0
    # retry_mapper runs mapper 4 times with progressively-relaxed init
    # thresholds. With more matches in the database the init pair candidate
    # pool is wider, so one of those attempts should land a good model.
    return retry_mapper(processed)


def start_resource_heartbeat(interval: float = 60.0) -> None:
    """Log elapsed time, memory and CPU every minute, in a daemon thread.

    COLMAP prints plenty, but none of it says how close the container is to its
    memory limit, and that is the number that decides whether the thread count
    was too ambitious. A training run was OOMKilled on 17 Sep after 271 silent
    minutes; this is the same instrument, on the SfM side.
    """
    import threading

    started = time.monotonic()

    def read_memory() -> str:
        out = []
        try:
            used = int(Path("/sys/fs/cgroup/memory.current").read_text().strip())
            raw = Path("/sys/fs/cgroup/memory.max").read_text().strip()
            cap = None if raw == "max" else int(raw)
            out.append(f"cgroup {used/1e9:.1f}/{cap/1e9:.1f} GB ({used/cap:.0%})"
                       if cap else f"cgroup {used/1e9:.1f} GB")
        except Exception:  # noqa: BLE001
            pass
        try:
            info = dict((l.split(":")[0], int(l.split()[1]))
                        for l in Path("/proc/meminfo").read_text().splitlines() if ":" in l)
            out.append(f"avail {info['MemAvailable']/1e6:.1f} GB")
        except Exception:  # noqa: BLE001
            pass
        return " | ".join(out) or "memory unavailable"

    def tick() -> None:
        while True:
            time.sleep(interval)
            load = ""
            try:
                with open('/proc/loadavg') as handle:
                    load = f" | load {handle.read().split()[0]}"
            except Exception:  # noqa: BLE001
                pass
            print(f"[heartbeat] {(time.monotonic()-started)/60:.0f} min | "
                  f"{read_memory()}{load} | cpus {os.cpu_count()}", flush=True)

    threading.Thread(target=tick, daemon=True).start()


def colmap_camera_params(calibration_path, images_dir) -> str:
    """``fx,fy,cx,cy,k1,k2,p1,p2`` for COLMAP's OPENCV model, or "" if unknown.

    Scaled to the images COLMAP will actually read, because a calibration only
    means anything at the resolution it was measured at.
    """
    if not calibration_path:
        return ""
    try:
        calibration = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
        width, height = int(calibration["w"]), int(calibration["h"])
    except Exception as exc:  # noqa: BLE001 - a bad file must not stop the run
        print(f"[recon] calibration unreadable ({exc}); continuing without it", flush=True)
        return ""

    actual = None
    for image in sorted(images_dir.iterdir()):
        if image.suffix.lower() in (".jpg", ".jpeg", ".png"):
            try:
                from PIL import Image

                with Image.open(image) as handle:
                    actual = handle.size
            except Exception:  # noqa: BLE001
                actual = None
            break

    scale_x = scale_y = 1.0
    if actual and actual[0] and actual[1]:
        if abs(actual[0] / actual[1] - width / height) > 0.01:
            print(f"[recon] calibration is {width}x{height} but images are "
                  f"{actual[0]}x{actual[1]}; aspect differs, not scaling", flush=True)
            return ""
        scale_x, scale_y = actual[0] / width, actual[1] / height

    focal_x = float(calibration.get("fl_x", 0.0)) * scale_x
    if focal_x <= 0:
        return ""
    values = [
        focal_x,
        float(calibration.get("fl_y", calibration.get("fl_x", 0.0))) * scale_y,
        float(calibration.get("cx", width / 2)) * scale_x,
        float(calibration.get("cy", height / 2)) * scale_y,
        float(calibration.get("k1", 0.0)),
        float(calibration.get("k2", 0.0)),
        float(calibration.get("p1", 0.0)),
        float(calibration.get("p2", 0.0)),
    ]
    return ",".join(f"{v:.6f}" for v in values)


def ensure_vocab_tree() -> Path | None:
    """Download the pretrained vocab tree if it isn't already on disk.

    COLMAP 4.x: nothing to download. colmap_args() drops the path and COLMAP
    fetches its own (current-format) tree; the returned path is only a token
    that tells callers vocab-tree matching is available.
    """
    if colmap_is_modern():
        return VOCAB_TREE_PATH
    if VOCAB_TREE_PATH.exists() and VOCAB_TREE_PATH.stat().st_size > 1_000_000:
        return VOCAB_TREE_PATH
    try:
        print(f"[recon] downloading vocab tree from {VOCAB_TREE_URL}", flush=True)
        urllib.request.urlretrieve(VOCAB_TREE_URL, str(VOCAB_TREE_PATH))
        return VOCAB_TREE_PATH if VOCAB_TREE_PATH.exists() else None
    except Exception as exc:  # noqa: BLE001 - log + degrade gracefully
        print(f"[recon] vocab tree download failed: {exc}", flush=True)
        return None


# COLMAP 4 moved the generic extraction/matching options out of the SIFT
# namespace. Passing an unknown option is fatal, so every colmap command goes
# through colmap_args(), which rewrites the old names when (and only when) the
# installed COLMAP advertises the new ones. The same entrypoint therefore runs
# on the 3.9 image and the 4.x image.
_COLMAP4_RENAMES = {
    "--SiftExtraction.use_gpu": "--FeatureExtraction.use_gpu",
    "--SiftExtraction.num_threads": "--FeatureExtraction.num_threads",
    "--SiftExtraction.max_image_size": "--FeatureExtraction.max_image_size",
    "--SiftMatching.use_gpu": "--FeatureMatching.use_gpu",
    "--SiftMatching.num_threads": "--FeatureMatching.num_threads",
}
_COLMAP_MODERN: bool | None = None


def colmap_is_modern(help_text: str | None = None) -> bool:
    """True when COLMAP uses the 4.x option names (probed once)."""
    global _COLMAP_MODERN
    if help_text is not None:
        return "FeatureExtraction.use_gpu" in help_text
    if _COLMAP_MODERN is None:
        try:
            probe = subprocess.run(["colmap", "feature_extractor", "--help"], check=False,
                                   capture_output=True, text=True)
            _COLMAP_MODERN = "FeatureExtraction.use_gpu" in (probe.stdout or "") + (probe.stderr or "")
        except Exception:  # noqa: BLE001 - no colmap on PATH: keep legacy names
            _COLMAP_MODERN = False
    return _COLMAP_MODERN


def colmap_args(cmd: list[str], modern: bool | None = None) -> list[str]:
    """Rewrite a colmap command line for the installed COLMAP version.

    On 4.x the vocab-tree path is dropped as well: the flickr .bin we pin is
    the legacy FLANN format, which 4.x refuses to read, and with the option
    left empty COLMAP downloads the current tree for the feature type itself.
    """
    if not cmd or cmd[0] != "colmap":
        return cmd
    if modern is None:
        modern = colmap_is_modern()
    if not modern:
        return cmd
    out: list[str] = []
    skip_next = False
    for i, arg in enumerate(cmd):
        if skip_next:
            skip_next = False
            continue
        if arg in ("--VocabTreeMatching.vocab_tree_path", "--SequentialMatching.vocab_tree_path"):
            skip_next = i + 1 < len(cmd)
            continue
        out.append(_COLMAP4_RENAMES.get(arg, arg))
    return out


def run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    cmd = colmap_args(list(cmd))
    print(f"[recon] $ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, check=False, **kwargs)


# Bundle adjustment is where a large mapper run spends its time, and COLMAP's
# defaults are tuned for tens of images rather than thousands.
#
# Two things compound. Global BA fires whenever the model has grown by
# ``ba_global_*_ratio`` since the last one — 1.1, so every 10%, which over a
# 1100-image reconstruction is roughly twenty-five triggers, each on a larger
# problem than the last. And every trigger is not one solve: COLMAP re-runs the
# whole global BA up to ``ba_global_max_refinements`` times (default 5) while
# the change exceeds ``ba_global_max_refinement_change``. Two half-hour bundle
# adjustments back to back are that refinement loop, not two triggers.
#
# On top of that ``ba_global_function_tolerance`` defaults to 0, which disables
# Ceres' "the objective stopped improving" exit, so each solve grinds out all
# ``ba_global_max_num_iterations`` (50) whether or not it converged early.
#
# This is a real trade: fewer refinements and a looser tolerance mean the
# global solution is less thoroughly converged, and residual drift is a live
# question on these captures. The defaults below are chosen to cut the
# repeated work, not the first solve.
BA_DEFAULTS = {
    "max_refinements": 2,        # from 5 — the multiplier on every trigger
    "global_ratio": 1.3,         # from 1.1 — how often a trigger happens
    "global_freq": 500,          # COLMAP's default; exposed for symmetry
    "max_num_iterations": 30,    # from 50
    "function_tolerance": 1e-6,  # from 0 — let Ceres stop when it plateaus
    "use_gpu": False,            # cpu-upgrade has no GPU; a local box does
}

_MAPPER_BA_OPTIONS: list[str] = []
_MAPPER_HELP: str | None = None


def _mapper_help() -> str:
    """``colmap mapper --help``, probed once and remembered."""
    global _MAPPER_HELP
    if _MAPPER_HELP is None:
        try:
            probe = subprocess.run(["colmap", "mapper", "--help"], check=False,
                                   capture_output=True, text=True)
            _MAPPER_HELP = (probe.stdout or "") + (probe.stderr or "")
        except Exception:  # noqa: BLE001 - no colmap on PATH is not fatal here
            _MAPPER_HELP = ""
    return _MAPPER_HELP


def mapper_ba_options(help_text: str | None = None, **overrides) -> list[str]:
    """``--Mapper.*`` bundle-adjustment flags this COLMAP actually accepts.

    COLMAP 3.12 renamed the global-BA trigger from ``images`` to ``frames``
    when rigs arrived (``ba_global_images_ratio`` -> ``ba_global_frames_ratio``).
    The deployed worker image was built in July and the local build is 3.12, so
    neither name can be assumed. Passing one COLMAP does not know is fatal — it
    exits on an unrecognised option rather than ignoring it — so the help text
    decides, and anything absent from it is dropped rather than guessed at.
    """
    settings = {**BA_DEFAULTS, **overrides}
    text = _mapper_help() if help_text is None else help_text

    # (preferred name, older name) — the first one present in help wins.
    ratio = ("ba_global_frames_ratio", "ba_global_images_ratio")
    freq = ("ba_global_frames_freq", "ba_global_images_freq")

    def pick(names: tuple[str, ...]) -> str | None:
        return next((n for n in names if n in text), None)

    wanted: list[tuple[str | None, object]] = [
        ("ba_global_max_refinements", settings["max_refinements"]),
        (pick(ratio), settings["global_ratio"]),
        (pick(freq), settings["global_freq"]),
        ("ba_global_max_num_iterations", settings["max_num_iterations"]),
        ("ba_global_function_tolerance", settings["function_tolerance"]),
    ]
    if settings["use_gpu"]:
        wanted.append(("ba_use_gpu", 1))

    options: list[str] = []
    for name, value in wanted:
        if not name:
            continue
        if text and name not in text:
            print(f"[recon] mapper does not know --Mapper.{name}; skipping", flush=True)
            continue
        options += [f"--Mapper.{name}", str(value)]
    return options


def filter_supported_flags(train_args: list[str]) -> list[str]:
    """Drop --flag value pairs that the installed ns-train doesn't know."""
    help_text = ""
    probe = run(["ns-train", "splatfacto", "--help"], capture_output=True, text=True)
    if probe.returncode == 0:
        help_text = probe.stdout + probe.stderr
    if not help_text:
        return train_args
    # Value drift, not just flag drift: newer nerfstudio removed the 'none'
    # choice for --vis; tensorboard is the headless-safe choice everywhere.
    if "--vis" in train_args:
        index = train_args.index("--vis") + 1
        import re

        window = re.search(r"--vis\b(.{0,300})", help_text, re.DOTALL)
        choices = window.group(1) if window else ""
        if index < len(train_args) and train_args[index] == "none" and "none" not in choices:
            print("[recon] --vis none unsupported in this nerfstudio; using tensorboard", flush=True)
            train_args[index] = "tensorboard"
    kept: list[str] = []
    index = 0
    while index < len(train_args):
        arg = train_args[index]
        if arg.startswith("--") and arg not in help_text:
            print(f"[recon] dropping unsupported flag: {arg}", flush=True)
            index += 2 if index + 1 < len(train_args) and not train_args[index + 1].startswith("--") else 1
            continue
        kept.append(arg)
        index += 1
    return kept


def colmap_db_stats(processed_dir: Path) -> dict:
    """Keypoint/match telemetry from COLMAP's database — pinpoints WHERE SfM starves."""
    import sqlite3

    db_path = next(processed_dir.rglob("database.db"), None)
    if db_path is None:
        return {}
    try:
        con = sqlite3.connect(db_path)
        kp_count, kp_avg = con.execute("SELECT COUNT(*), AVG(rows) FROM keypoints").fetchone()
        match_pairs, match_avg = con.execute(
            "SELECT COUNT(*), AVG(rows) FROM matches WHERE rows > 0"
        ).fetchone()
        verified_pairs, verified_avg = con.execute(
            "SELECT COUNT(*), AVG(rows) FROM two_view_geometries WHERE rows > 0"
        ).fetchone()
        con.close()
        return {
            "images_with_keypoints": kp_count,
            "avg_keypoints": round(kp_avg or 0, 1),
            "raw_match_pairs": match_pairs,
            "avg_raw_matches": round(match_avg or 0, 1),
            "verified_pairs": verified_pairs,
            "avg_verified_matches": round(verified_avg or 0, 1),
        }
    except Exception as exc:  # noqa: BLE001
        return {"db_stats_error": str(exc)}


def smart_init_pair_candidates(
    database_path: Path, top_n: int = 4, frame_count: int = 0
) -> list[tuple[int, int, int]]:
    """Return top N (image_id1, image_id2, num_matches) init-pair candidates.

    v2 changes over the original heuristic:

    1. **config filter**. COLMAP's ``two_view_geometries.config`` tags each
       pair's geometric model:

       - 2 = CALIBRATED (Essential matrix)
       - 3 = UNCALIBRATED (Fundamental matrix)
       - 4 = PLANAR (homography only — rank-deficient, cannot bootstrap 3D)
       - 5 = PANORAMIC (pure rotation — zero baseline, cannot triangulate)
       - 6 = PLANAR_OR_PANORAMIC (ambiguous, treat as bad)

       v1 ignored config and likely fed mapper planar pairs from backyard
       grass/pavement. v2 takes only ``config IN (2, 3)``.

    2. **Region-spread instead of dedup-by-id**. v1 dedup'd on individual
       image_ids and accidentally walked down a sorted list within a single
       motion-rich region of the timeline (run logs showed picks
       (91,123)(89,121)(92,124)(86,120) — all within 6 seconds). v2 buckets
       picks by (min_id // region_size, max_id // region_size) and takes
       at most one pair per bucket, where region_size = frame_count // 4.
       Guarantees temporal diversity across the capture.

    pair_id encoding: ``pair_id = image_id1 * 2147483647 + image_id2`` per
    COLMAP's database.cc (kMaxNumImages).
    """
    import sqlite3

    if not database_path.exists():
        return []
    MAX_NUM_IMAGES = 2147483647
    try:
        con = sqlite3.connect(str(database_path))
        rows = con.execute(
            "SELECT pair_id, rows, config FROM two_view_geometries WHERE rows > 100"
        ).fetchall()
        con.close()
    except sqlite3.OperationalError as exc:
        print(f"[recon] smart picker DB read failed: {exc}", flush=True)
        return []

    # Diagnostic: which config tags dominate? Tells us at a glance whether
    # the scene is fundamentally planar/panoramic.
    config_counts: dict[int, int] = {}
    for _, _rows, config in rows:
        config_counts[config] = config_counts.get(config, 0) + 1
    print(f"[recon] two_view_geometries config distribution: {config_counts}", flush=True)

    scored = []
    for pair_id, num_matches, config in rows:
        # Filter rank-deficient geometries: planar and panoramic pairs cannot
        # produce a 3D init regardless of match count.
        if config not in (2, 3):
            continue
        id1 = pair_id // MAX_NUM_IMAGES
        id2 = pair_id % MAX_NUM_IMAGES
        if id1 == 0 or id2 == 0 or id1 == id2:
            continue
        temporal_gap = abs(id2 - id1)
        if temporal_gap < 30:
            continue
        scored.append((num_matches * temporal_gap, id1, id2, num_matches, temporal_gap))
    scored.sort(reverse=True)

    # Region-bucket so picks span the timeline. region_size = frame_count/4
    # gives 4 along-the-diagonal zones; pairs land in one of (region_a,
    # region_b) buckets and we keep at most one pair per bucket.
    region_size = max(1, (frame_count or 280) // 4)
    seen_buckets: set[tuple[int, int]] = set()
    out: list[tuple[int, int, int]] = []
    for _, id1, id2, num_matches, _gap in scored:
        bucket = (min(id1, id2) // region_size, max(id1, id2) // region_size)
        if bucket in seen_buckets:
            continue
        seen_buckets.add(bucket)
        out.append((id1, id2, num_matches))
        if len(out) >= top_n:
            break
    return out


def _count_model_images(model_dir: Path) -> int:
    if not (model_dir / "images.txt").exists():
        run([
            "colmap", "model_converter",
            "--input_path", str(model_dir),
            "--output_path", str(model_dir),
            "--output_type", "TXT",
        ], capture_output=True)
    images_txt = model_dir / "images.txt"
    if not images_txt.exists():
        return 0
    lines = [l for l in images_txt.read_text(encoding="utf-8", errors="replace").splitlines() if l and not l.startswith("#")]
    return len(lines) // 2


def retry_mapper(processed: Path) -> int:
    """Re-run ONLY the incremental mapper with relaxed initialization.

    COLMAP's mapper is non-deterministic: the same (healthy) match database
    produced 280/280 in one run and 2/280 in another — a degenerate RANSAC
    init pair kills the whole model. Re-mapping is ~2 min vs ~25 for a full
    matching pass, so try it (twice, progressively relaxed) before
    escalating to exhaustive matching.
    """
    database = processed / "colmap" / "database.db"
    image_dir = processed / "images"
    if not (database.exists() and image_dir.exists()):
        return 0
    best_count, best_model = 0, None

    # Smart init-pair candidates from the verified-pair table, ranked by
    # num_matches * temporal_distance. Better than COLMAP's heuristic for
    # walking captures because we explicitly require spatial baseline (via
    # temporal gap) AND filter out rank-deficient planar/panoramic pairs.
    image_count = len(list((processed / "images").glob("*"))) if (processed / "images").exists() else 0
    smart_pairs = smart_init_pair_candidates(database, top_n=4, frame_count=image_count)
    if smart_pairs:
        print(
            f"[recon] smart init pairs ({len(smart_pairs)}): "
            f"{[(a, b, m) for a, b, m in smart_pairs]}",
            flush=True,
        )

    # Threshold ladder applied to each attempt. Index = attempt number; we
    # only relax thresholds if the explicit pair still fails.
    thresholds = [
        ["--Mapper.init_min_tri_angle", "8", "--Mapper.init_min_num_inliers", "50"],
        ["--Mapper.init_min_tri_angle", "4", "--Mapper.init_min_num_inliers", "30",
         "--Mapper.abs_pose_min_num_inliers", "15"],
        ["--Mapper.init_min_tri_angle", "2", "--Mapper.init_min_num_inliers", "20",
         "--Mapper.abs_pose_min_num_inliers", "10"],
        ["--Mapper.init_min_tri_angle", "1.5", "--Mapper.init_min_num_inliers", "15",
         "--Mapper.abs_pose_min_num_inliers", "8"],
    ]

    attempts: list[list[str]] = []
    for idx, (id1, id2, _matches) in enumerate(smart_pairs):
        attempts.append(
            thresholds[min(idx, len(thresholds) - 1)]
            + ["--Mapper.init_image_id1", str(id1), "--Mapper.init_image_id2", str(id2)]
        )
    # If the DB has no good explicit candidates (e.g. all pairs too temporally
    # close), fall back to relaxed thresholds + many trials and let COLMAP pick.
    if not attempts:
        attempts = [t + ["--Mapper.init_num_trials", "2000"] for t in thresholds]
    for attempt, options in enumerate(attempts, start=1):
        out_dir = processed / "colmap" / f"sparse_retry{attempt}"
        out_dir.mkdir(parents=True, exist_ok=True)
        result = run([
            "colmap", "mapper",
            "--database_path", str(database),
            "--image_path", str(image_dir),
            "--output_path", str(out_dir),
            "--Mapper.multiple_models", "0",
            # The retries matter more than the first pass, not less: this loop
            # runs the mapper up to four times, and each one pays the same
            # global BA bill.
            *_MAPPER_BA_OPTIONS,
            *options,
        ])
        if result.returncode != 0:
            continue
        for model_dir in (d for d in out_dir.iterdir() if d.is_dir()):
            count = _count_model_images(model_dir)
            print(f"[recon] mapper retry {attempt}: model {model_dir.name} registered {count}", flush=True)
            if count > best_count:
                best_count, best_model = count, model_dir
        if best_count >= MIN_REGISTERED_IMAGES:
            break
    if best_model is None or best_count < MIN_REGISTERED_IMAGES:
        return 0
    regen = run([
        "ns-process-data", "images",
        "--data", str(image_dir),
        "--output-dir", str(processed),
        "--skip-colmap",
        "--skip-image-processing",
        "--colmap-model-path", str(best_model.relative_to(processed)),
    ])
    if regen.returncode != 0:
        return 0
    return count_registered_images(processed)


def _largest_sparse_model(processed: Path) -> Path | None:
    """The COLMAP sparse model with the most registered images.

    images.bin opens with a uint64 count, so this needs 8 bytes per candidate
    rather than a parse.
    """
    import struct

    best, best_count = None, -1
    for cameras in processed.rglob("cameras.bin"):
        folder = cameras.parent
        # COLMAP's dense stage keeps its own copy of the sparse model. Same
        # content, but picking it makes the chosen path depend on whether dense
        # ran, so prefer the sparse tree and stay predictable.
        if "dense" in folder.parts:
            continue
        images, points = folder / "images.bin", folder / "points3D.bin"
        if not (images.exists() and points.exists()):
            continue
        try:
            with open(images, "rb") as handle:
                count = struct.unpack("<Q", handle.read(8))[0]
        except (OSError, struct.error):
            continue
        if count > best_count:
            best, best_count = folder, count
    if best is not None:
        try:
            shown = best.relative_to(processed)
        except ValueError:
            shown = best
        print(f"[recon] sparse model {shown}: {best_count} registered images", flush=True)
    return best


_DISTORTION_KEYS = ("k1", "k2", "k3", "k4", "p1", "p2")


def prepare_training_size(processed: Path, width: int, height: int, quality: int = 95) -> dict:
    """Undistort and resize the training images to exactly ``width`` x ``height``.

    Why do it here instead of letting nerfstudio downscale:

    * nerfstudio only downscales by integer factors, and 1/2 (960x540) throws
      away more detail than memory requires.
    * Its own undistort crops to the valid ROI, which for our lens is
      1919x1079 — an odd size, off gsplat's 16-px tile grid.
    * The pinned CPU image cache rounds every frame up to a power of two:
      1920x1080 costs an 8 MiB block, 1536x864 (0.8x, 96x54 tiles) fits in
      4 MiB. Half the host RAM per frame for 80% of the linear resolution.

    The camera becomes PINHOLE with intrinsics re-expressed in the new size, so
    nerfstudio skips undistortion and trains on exactly these pixels. Poses are
    untouched: undistortion and scaling only change the intrinsics.
    """
    import cv2  # in the worker image via opencv (nerfstudio dependency)
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor

    transforms_path = processed / "transforms.json"
    data = json.loads(transforms_path.read_text(encoding="utf-8"))
    frames = data["frames"]
    if any(key in frame for frame in frames for key in ("fl_x", "w", "k1")):
        raise ValueError("per-frame intrinsics are not supported by --train-size")
    src_w, src_h = int(data["w"]), int(data["h"])
    K = np.array([[data["fl_x"], 0.0, data["cx"]], [0.0, data["fl_y"], data["cy"]], [0.0, 0.0, 1.0]])
    dist = np.array([float(data.get(k, 0.0)) for k in ("k1", "k2", "p1", "p2")]
                    + ([float(data["k3"])] if "k3" in data else []))
    distorted = data.get("camera_model", "OPENCV") != "PINHOLE" and bool(np.any(dist != 0))
    if data.get("camera_model") not in (None, "OPENCV", "PINHOLE"):
        raise ValueError(f"--train-size handles OPENCV/PINHOLE cameras, not {data.get('camera_model')}")

    if distorted:
        new_K, (rx, ry, rw, rh) = cv2.getOptimalNewCameraMatrix(K, dist, (src_w, src_h), 0)
        maps = cv2.initUndistortRectifyMap(K, dist, None, new_K, (src_w, src_h), cv2.CV_32FC1)
    else:
        new_K, (rx, ry, rw, rh), maps = K, (0, 0, src_w, src_h), None
    sx, sy = width / rw, height / rh

    def convert(frame: dict) -> None:
        path = processed / frame["file_path"]
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(path)
        if image.shape[1] != src_w or image.shape[0] != src_h:
            raise ValueError(f"{path.name} is {image.shape[1]}x{image.shape[0]}, transforms say {src_w}x{src_h}")
        if maps is not None:
            image = cv2.remap(image, maps[0], maps[1], cv2.INTER_LINEAR)
        image = image[ry:ry + rh, rx:rx + rw]
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, quality])

    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
        list(pool.map(convert, frames))

    data.update({
        "w": width, "h": height,
        "fl_x": float(new_K[0, 0]) * sx, "fl_y": float(new_K[1, 1]) * sy,
        "cx": (float(new_K[0, 2]) - rx) * sx, "cy": (float(new_K[1, 2]) - ry) * sy,
        "camera_model": "PINHOLE",
    })
    for key in _DISTORTION_KEYS:
        data.pop(key, None)
    transforms_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return {"frames": len(frames), "from": f"{src_w}x{src_h}", "roi": [rx, ry, rw, rh],
            "to": f"{width}x{height}", "fl_x": round(data["fl_x"], 2), "undistorted": distorted}


def count_registered_images(processed_dir: Path) -> int:
    transforms = processed_dir / "transforms.json"
    if not transforms.exists():
        return 0
    try:
        payload = json.loads(transforms.read_text(encoding="utf-8"))
        return len(payload.get("frames", []))
    except (OSError, json.JSONDecodeError):
        return 0


def fail(out_dir: Path, code: str, detail: str) -> int:
    print(f"[recon] FAILED: {code} — {detail}", flush=True)
    (out_dir / "error.json").write_text(
        json.dumps({"code": code, "detail": detail}, indent=2), encoding="utf-8"
    )
    return 1


def refine_mode_setup(
    in_dir: Path, processed: Path, train_out: Path
) -> tuple[Path, list[str]]:
    """Restore the base reconstruction's database/sparse model + train checkpoint.

    Reads model.zip (the base train output tree) and processed_min.zip (base
    colmap_database + sparse/*.bin + transforms.json + sparse_pc.ply) from
    VW_IN. Lays them out so the regular COLMAP + ns-train commands see them
    in the expected places. Returns the load-dir to pass to ns-train (the
    nerfstudio timestamp dir containing config.yml + nerfstudio_models/) and
    the list of new image filenames (so we know which to feature-extract).
    """
    bundle_processed = in_dir / "processed_min.zip"
    bundle_model = in_dir / "model.zip"
    if not bundle_processed.exists():
        raise RuntimeError(f"--refine-mode but processed_min.zip not in VW_IN ({in_dir})")
    if not bundle_model.exists():
        raise RuntimeError(f"--refine-mode but model.zip not in VW_IN ({in_dir})")

    # Restore the base reconstruction state into the standard processed/ layout
    # so subsequent COLMAP commands and ns-process-data see what they expect.
    base = Path("/tmp/recon/base_processed")
    base.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle_processed) as archive:
        archive.extractall(base)
    (processed / "colmap").mkdir(parents=True, exist_ok=True)
    (processed / "colmap" / "sparse" / "0").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(base / "colmap_database.db", processed / "colmap" / "database.db")
    for name in ("cameras.bin", "images.bin", "points3D.bin"):
        src = base / "sparse" / name
        if not src.exists():
            raise RuntimeError(
                f"refine bundle is missing sparse/{name} — base job was built "
                "before sparse-model archival; re-run the base in v2-compatible "
                "mode before refining."
            )
        shutil.copyfile(src, processed / "colmap" / "sparse" / "0" / name)

    # Identify NEW images = those in VW_IN/images/ that aren't yet in the
    # base database. Everything else gets skipped on feature_extractor (its
    # features are already cached).
    import sqlite3

    con = sqlite3.connect(str(processed / "colmap" / "database.db"))
    existing = {row[0] for row in con.execute("SELECT name FROM images").fetchall()}
    con.close()
    images_dir = Path("/tmp/recon/images")
    all_imgs = [p.name for p in sorted(images_dir.iterdir()) if p.suffix.lower() in (".jpg", ".png")]
    new_imgs = [name for name in all_imgs if name not in existing]
    print(f"[refine] base images: {len(existing)} | new images: {len(new_imgs)} | total on disk: {len(all_imgs)}", flush=True)

    # Find the experiment timestamp dir inside the unpacked model.zip — it's
    # the dir containing config.yml + nerfstudio_models/. ns-train --load-dir
    # wants this as its argument.
    base_train = Path("/tmp/recon/base_train")
    base_train.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle_model) as archive:
        archive.extractall(base_train)
    configs = sorted(base_train.rglob("config.yml"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not configs:
        raise RuntimeError("refine model.zip contains no config.yml")
    load_dir = configs[0].parent
    ckpts = list((load_dir / "nerfstudio_models").glob("*.ckpt")) if (load_dir / "nerfstudio_models").exists() else []
    if not ckpts:
        raise RuntimeError(f"no checkpoint .ckpt files found under {load_dir / 'nerfstudio_models'}")
    print(f"[refine] checkpoint load-dir: {load_dir} ({len(ckpts)} ckpts)", flush=True)
    return load_dir, new_imgs


def refine_register_new_images(
    processed: Path, new_imgs: list[str], vocab_tree: Path | None,
    out_dir: Path | None = None,
) -> int:
    """Add new images to the existing sparse reconstruction via image_registrator.

    Sequence:
      feature_extractor (only new images via --image_list_path)
        → sequential_matcher (within new images)
        → vocab_tree_matcher (new vs everything, finds cross-clip matches)
        → image_registrator (extends the base sparse model with new images)
        → bundle_adjuster (joint refinement)
        → ns-process-data --skip-colmap (regenerate transforms.json from final model)

    Returns the new total registered-image count, or 0 on hard failure.

    Passing out_dir triggers periodic database checkpointing — the augmented
    colmap_database is copied to out_dir/colmap_database.db after each
    expensive matcher pass so a mid-run cancellation preserves the work for
    the next attempt (the standard mode already does this; refine mode used
    to drop the floor on cancellation, which burned an entire run's worth of
    cost when the user had to abort).
    """
    def _checkpoint_db(label: str) -> None:
        if out_dir is None:
            return
        src = processed / "colmap" / "database.db"
        if not src.exists():
            return
        try:
            shutil.copyfile(src, out_dir / "colmap_database.db")
            print(f"[refine] db checkpoint after {label}: {src.stat().st_size // 1_000_000} MB", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[refine] db checkpoint failed after {label}: {exc}", flush=True)
    images_dir = Path("/tmp/recon/images")
    database = processed / "colmap" / "database.db"
    base_sparse = processed / "colmap" / "sparse" / "0"
    list_path = Path("/tmp/recon/new_image_list.txt")
    list_path.write_text("\n".join(new_imgs) + "\n", encoding="utf-8")

    # Feature extractor on new images only. single_camera so we share the
    # base run's intrinsics (the iPhone is the same camera — must match for
    # the registered images to share a camera_id with the base set).
    # GPU SIFT for all refine matchers. The L4 container's COLMAP CUDA path
    # was previously broken (silent degradation), so we hard-coded use_gpu=0.
    # Re-enabling because at L4 prices CPU SIFT cost ~$1.50/refine. Failures
    # here exit non-zero, which is loud + recoverable (worst case: revert).
    # Memory caps for cpu-upgrade (32 GB RAM). COLMAP CPU SIFT runs its own
    # thread pool (NOT OpenMP — OMP_NUM_THREADS has zero effect here), and
    # peak RAM is roughly num_threads * max_image_size_pixels * pyramid_factor.
    # With defaults (num_threads=-1=auto, max_image_size=3200), 8 vCPU * full
    # 1920x1080 SIFT = ~32-48 GB peak. Killed b2nzagaxb after 197s ($0.01).
    # 4 threads + 1920px cap brings extractor peak to ~8-12 GB, well under 32 GB.
    #
    # MATCHING is a different beast: per-thread RAM is just two keypoint sets
    # (~MB each), not full image pyramids. We can run matching at full 8 vCPU
    # without OOM risk. Cancelled 6a40b28b81727949c74c48bb at vocab-match
    # 387/1734 with 25s/image ⇒ 9 more hours projected; same workload at 8
    # threads should land in ~3 hours total.
    cpu_sift_caps = [
        "--SiftExtraction.num_threads", "4",
        "--SiftExtraction.max_image_size", "1920",
    ]
    cpu_match_caps = ["--SiftMatching.num_threads", "8"]
    fe = run([
        "colmap", "feature_extractor",
        "--database_path", str(database),
        "--image_path", str(images_dir),
        "--image_list_path", str(list_path),
        "--ImageReader.single_camera", "1",
        "--SiftExtraction.use_gpu", "0",
        *cpu_sift_caps,
    ])
    if fe.returncode != 0:
        print(f"[refine] feature_extractor failed: exit={fe.returncode}", flush=True)
        return 0
    _checkpoint_db("feature_extractor")

    # Sequential matcher within new images (cheap; catches adjacent-frame pairs).
    sm = run([
        "colmap", "sequential_matcher",
        "--database_path", str(database),
        "--SiftMatching.use_gpu", "0",
        *cpu_match_caps,
    ])
    if sm.returncode != 0:
        print(f"[refine] sequential_matcher failed: exit={sm.returncode}", flush=True)
    _checkpoint_db("sequential_matcher")

    # Vocab tree matcher: cross-matches new images against the whole database
    # (including the base set). This is where new + base get linked.
    # num_images=50 (down from 100): in refine the cross-clip job is "find
    # any sunny↔cloudy pairs that match"; 50 candidates per query is plenty
    # because sequential already covered within-clip pairs. Cuts vocab
    # matching wall time roughly in half.
    if vocab_tree is not None:
        vtm = run([
            "colmap", "vocab_tree_matcher",
            "--database_path", str(database),
            "--VocabTreeMatching.vocab_tree_path", str(vocab_tree),
            "--VocabTreeMatching.num_images", "50",
            "--SiftMatching.use_gpu", "0",
            *cpu_match_caps,
        ])
        if vtm.returncode != 0:
            print(f"[refine] vocab_tree_matcher failed: exit={vtm.returncode}", flush=True)
        _checkpoint_db("vocab_tree_matcher")

    # image_registrator extends the base sparse model with the new images.
    # Outputs cameras.bin/images.bin/points3D.bin into a new dir.
    registered = processed / "colmap" / "sparse" / "registered"
    registered.mkdir(parents=True, exist_ok=True)
    ir = run([
        "colmap", "image_registrator",
        "--database_path", str(database),
        "--input_path", str(base_sparse),
        "--output_path", str(registered),
    ])
    if ir.returncode != 0:
        return 0

    # Bundle adjuster refines the joint solution. Skip if it fails — the
    # unrefined model is still usable.
    run([
        "colmap", "bundle_adjuster",
        "--input_path", str(registered),
        "--output_path", str(registered),
    ])

    # Regen transforms.json from the registered model. ns-process-data with
    # --skip-colmap reads the model at --colmap-model-path and rewrites
    # transforms.json + sparse_pc.ply.
    regen = run([
        "ns-process-data", "images",
        "--data", str(images_dir),
        "--output-dir", str(processed),
        "--skip-colmap",
        "--skip-image-processing",
        "--colmap-model-path", str(registered.relative_to(processed)),
    ])
    if regen.returncode != 0:
        return 0
    return count_registered_images(processed)


def finish_export(
    args, out_dir: Path, processed: Path, train_out: Path, export: Path,
    timings: dict, frame_count: int, registered: int, matching_used: str,
) -> int:
    """Shared post-train flow: ns-export, copy outputs, archive bundles, summary."""
    configs = sorted(train_out.rglob("config.yml"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not configs:
        return fail(out_dir, "no_config", "no config.yml produced by training")
    started = time.monotonic()
    exported = run([
        "ns-export", "gaussian-splat",
        "--load-config", str(configs[0]),
        "--output-dir", str(export),
    ])
    timings["export_s"] = round(time.monotonic() - started, 1)
    if exported.returncode != 0:
        return fail(out_dir, "export_failed", f"ns-export exit {exported.returncode}")

    plys = sorted(export.rglob("*.ply"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not plys:
        return fail(out_dir, "no_ply", "ns-export produced no PLY")
    shutil.copyfile(plys[0], out_dir / "splat.ply")

    if args.keep_checkpoint:
        shutil.make_archive(str(out_dir / "model"), "zip", root_dir=str(train_out))
        with zipfile.ZipFile(out_dir / "processed_min.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for name in ("transforms.json", "sparse_pc.ply"):
                candidate = processed / name
                if candidate.exists():
                    archive.write(candidate, name)
            db_candidate = processed / "colmap" / "database.db"
            if db_candidate.exists():
                archive.write(db_candidate, "colmap_database.db")
            # See main() for why we archive sparse/*.bin.
            #
            # Chosen by REGISTERED IMAGE COUNT, not mtime. COLMAP's mapper emits
            # sparse/0, sparse/1, ... plus a directory per retry, and the newest
            # by mtime is routinely a small disconnected fragment rather than the
            # model ns-process-data actually built transforms.json from. The
            # 14 June backyard bundle shipped a 10-image, 2,325-point fragment
            # alongside 491 posed frames because of exactly that, which made its
            # visibility data unusable: COLMAP's gauge is arbitrary per model, so
            # tracks from one model say nothing about poses from another.
            # Registered-image count is the same criterion best_model used.
            final_sparse = _largest_sparse_model(processed)
            if final_sparse is not None:
                for name in ("cameras.bin", "images.bin", "points3D.bin"):
                    archive.write(final_sparse / name, f"sparse/{name}")
        print("[recon] checkpoint archived (model.zip + processed_min.zip)", flush=True)

    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "frames": frame_count,
                "registered_images": registered,
                "matching_method": matching_used,
                "train_args": json.loads(args.train_args),
                "timings": timings,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("[recon] complete", flush=True)
    return 0


def main() -> int:  # noqa: PLR0911, PLR0915
    # Cap OpenMP parallelism early so every subprocess we launch inherits it
    # — COLMAP feature extraction + matching are OpenMP-parallel and saturate
    # all 8 vCPU of cpu-upgrade by default, multiplying peak memory by 8x.
    # 4 threads is the sweet spot: still uses most of the box, much smaller
    # peak. Combined with --num-downscales 0 in ns-process-data this is the
    # cpu-upgrade OOM fix (see 6a3fc7875f9c8079e0fb703c).
    os.environ.setdefault("OMP_NUM_THREADS", "4")

    parser = argparse.ArgumentParser()
    parser.add_argument("--downscale", type=int, default=2)
    parser.add_argument("--train-args", default="[]", help="JSON list of ns-train args")
    parser.add_argument("--keep-checkpoint", action="store_true")
    parser.add_argument(
        "--train-size", default=None, metavar="WxH",
        help="--train-only: undistort and resize every training image to exactly WxH "
             "(e.g. 1536x864) and rewrite transforms.json as a PINHOLE camera, so "
             "nerfstudio trains at that size without its own undistort crop.",
    )
    # Lab knobs (also safe in prod): reduce vocab-tree candidates per query
    # and the SIFT image size cap. Defaults preserve historical behaviour.
    parser.add_argument(
        "--vocab-tree-num-images",
        type=int,
        default=50,
        help="VocabTreeMatching.num_images (lower = faster matching, fewer loop closures).",
    )
    parser.add_argument(
        "--sift-max-image-size",
        type=int,
        default=1280,
        help="SiftExtraction.max_image_size (lower = faster extract + fewer keypoints).",
    )
    parser.add_argument(
        "--sift-num-threads",
        type=int,
        default=4,
        help="SiftExtraction.num_threads. -1 uses every core; the default 4 was "
             "sized for uncapped features and is over-conservative once "
             "--sift-max-num-features is set.",
    )
    parser.add_argument(
        "--match-num-threads",
        type=int,
        default=8,
        help="SiftMatching.num_threads. -1 uses every core.",
    )
    parser.add_argument(
        "--sift-max-num-features",
        type=int,
        default=4096,
        help="SiftExtraction.max_num_features. 0 keeps COLMAP's default, which "
             "produced a median of 11,486 keypoints per image and matched poorly.",
    )
    parser.add_argument(
        "--calibration",
        default=None,
        help="Lens calibration JSON (fl_x/fl_y/cx/cy/w/h and optional k1,k2,p1,p2). "
             "Passed to COLMAP as ImageReader.camera_params; without it COLMAP "
             "guesses the focal and every pair verifies as UNCALIBRATED.",
    )
    parser.add_argument(
        "--ba-global-max-refinements",
        type=int,
        default=BA_DEFAULTS["max_refinements"],
        help="Mapper.ba_global_max_refinements. COLMAP's 5 re-solves the entire "
             "global BA up to five times per trigger; this is the single "
             "largest lever on mapper wall time.",
    )
    parser.add_argument(
        "--ba-global-ratio",
        type=float,
        default=BA_DEFAULTS["global_ratio"],
        help="Model growth that triggers a global BA. COLMAP's 1.1 fires every "
             "10%%, which over a thousand images is ~25 increasingly expensive "
             "triggers.",
    )
    parser.add_argument(
        "--ba-global-max-num-iterations",
        type=int,
        default=BA_DEFAULTS["max_num_iterations"],
    )
    parser.add_argument(
        "--ba-global-function-tolerance",
        type=float,
        default=BA_DEFAULTS["function_tolerance"],
        help="COLMAP's 0 disables Ceres' converged-early exit, so every solve "
             "runs its full iteration budget.",
    )
    parser.add_argument(
        "--ba-use-gpu",
        action="store_true",
        help="Mapper.ba_use_gpu. Worth it on a box with a GPU; cpu-upgrade has none.",
    )
    parser.add_argument(
        "--refine-mode",
        action="store_true",
        help=(
            "Refine an existing splat: VW_IN must contain model.zip + "
            "processed_min.zip from a base run. Skips full COLMAP, uses "
            "image_registrator + ns-train --load-dir."
        ),
    )
    parser.add_argument(
        "--sfm-only",
        action="store_true",
        help=(
            "Split-job mode, Job A: run COLMAP (feature extraction + matching + "
            "mapping) only. Writes processed_min.zip to $VW_OUT then exits. "
            "No ns-train is invoked. Used by the cpu-upgrade leg of split presets."
        ),
    )
    parser.add_argument(
        "--train-only",
        action="store_true",
        help=(
            "Split-job mode, Job B: skip ns-process-data/COLMAP entirely. "
            "Expects processed_min.zip (and model.zip for --refine-mode) already "
            "in $VW_IN via extra_repo_inputs. Runs ns-train + ns-export only."
        ),
    )
    args = parser.parse_args()
    start_resource_heartbeat()

    global _MAPPER_BA_OPTIONS
    _MAPPER_BA_OPTIONS = mapper_ba_options(
        max_refinements=args.ba_global_max_refinements,
        global_ratio=args.ba_global_ratio,
        max_num_iterations=args.ba_global_max_num_iterations,
        function_tolerance=args.ba_global_function_tolerance,
        use_gpu=args.ba_use_gpu,
    )
    print(f"[recon] mapper BA options: {' '.join(_MAPPER_BA_OPTIONS) or 'none'}", flush=True)

    in_dir = Path(os.environ["VW_IN"])
    out_dir = Path(os.environ["VW_OUT"])
    work = Path("/tmp/recon")
    images = work / "images"
    processed = work / "processed"
    train_out = work / "train"
    export = work / "export"
    for folder in (images, processed, train_out, export):
        folder.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}

    frames_zip = in_dir / "frames.zip"
    if not frames_zip.exists():
        return fail(out_dir, "missing_input", "frames.zip not found in stage inputs")
    with zipfile.ZipFile(frames_zip) as archive:
        archive.extractall(images)
    frame_count = len(list(images.rglob("*.png"))) + len(list(images.rglob("*.jpg")))
    print(f"[recon] {frame_count} frames extracted", flush=True)

    if args.sfm_only and args.train_only:
        return fail(out_dir, "bad_args", "--sfm-only and --train-only are mutually exclusive")

    if args.train_only:
        # ---- Split-job mode, Job B: training only ----
        # processed_min.zip arrives in VW_IN (via extra_repo_inputs from Job A).
        # model.zip is also in VW_IN when --refine-mode is set.
        processed_zip = in_dir / "processed_min.zip"
        if not processed_zip.exists():
            return fail(out_dir, "missing_input",
                        "--train-only requires processed_min.zip in $VW_IN (produced by Job A --sfm-only)")
        # Unpack processed dataset into the expected location.
        with zipfile.ZipFile(processed_zip) as archive:
            archive.extractall(processed)
        # Recreate the colmap/ layout that ns-train's nerfstudio-data dataparser expects.
        # processed_min.zip packs: transforms.json, sparse_pc.ply, colmap_database.db,
        # sparse/cameras.bin, sparse/images.bin, sparse/points3D.bin.
        # Move colmap_database.db and sparse/ to processed/colmap/ if they are at root.
        if (processed / "colmap_database.db").exists() and not (processed / "colmap" / "database.db").exists():
            (processed / "colmap").mkdir(parents=True, exist_ok=True)
            shutil.move(str(processed / "colmap_database.db"), str(processed / "colmap" / "database.db"))
        if (processed / "sparse").exists() and not (processed / "colmap" / "sparse").exists():
            shutil.move(str(processed / "sparse"), str(processed / "colmap" / "sparse"))
        # Move the just-extracted frames into processed/images/ so ns-train's
        # nerfstudio-data dataparser finds them via the "images/frame_XXX.jpg"
        # paths inside transforms.json. In standard mode ns-process-data did
        # this copy itself; in train-only ns-process-data never runs, so we
        # mirror its placement manually.
        processed_images = processed / "images"
        if not processed_images.exists() and images.exists():
            shutil.move(str(images), str(processed_images))
            images.mkdir(parents=True, exist_ok=True)
        print(f"[train-only] {frame_count} frames, dataset unpacked, images at {processed_images}", flush=True)
        if args.train_size:
            width, height = (int(v) for v in args.train_size.lower().split("x"))
            info = prepare_training_size(processed, width, height)
            print(f"[train-only] training set undistorted and resized: {info}", flush=True)

        load_dir: Path | None = None
        if args.refine_mode:
            # In refine+train-only, we need model.zip for --load-dir but skip
            # image_registrator (that was done in Job A --sfm-only --refine-mode).
            # processed_min.zip already contains the registered transforms.json.
            bundle_model = in_dir / "model.zip"
            if not bundle_model.exists():
                return fail(out_dir, "missing_input",
                            "--train-only --refine-mode requires model.zip in $VW_IN")
            base_train = Path("/tmp/recon/base_train")
            base_train.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(bundle_model) as archive:
                archive.extractall(base_train)
            configs = sorted(base_train.rglob("config.yml"),
                             key=lambda p: p.stat().st_mtime, reverse=True)
            if not configs:
                return fail(out_dir, "refine_setup_failed", "model.zip contains no config.yml")
            load_dir = configs[0].parent
            print(f"[train-only] checkpoint load-dir: {load_dir}", flush=True)

        registered = count_registered_images(processed)
        print(f"[train-only] registered images from dataset: {registered}/{frame_count}", flush=True)
        train_args = filter_supported_flags(json.loads(args.train_args))
        started = time.monotonic()
        train_cmd = [
            "ns-train", "splatfacto",
            "--data", str(processed),
            "--output-dir", str(train_out),
            *train_args,
            "nerfstudio-data",
            "--downscale-factor", str(args.downscale),
        ]
        if load_dir is not None:
            train_cmd.extend(["--load-dir", str(load_dir / "nerfstudio_models")])
        train = run(train_cmd)
        timings["train_s"] = round(time.monotonic() - started, 1)
        if train.returncode != 0:
            return fail(out_dir, "training_failed", f"ns-train (train-only) exit {train.returncode}")
        return finish_export(
            args, out_dir, processed, train_out, export, timings,
            frame_count=frame_count, registered=registered,
            matching_used="train-only (sfm from Job A)",
        )

    if args.refine_mode and not args.train_only:
        # Restore base state, register new images, regenerate transforms.json,
        # then either write processed_min.zip (--sfm-only) or jump straight to
        # training with --load-dir. Skips the standard ns-process-data +
        # retry_mapper + vocab-tree-fallback dance.
        started = time.monotonic()
        try:
            load_dir, new_imgs = refine_mode_setup(in_dir, processed, train_out)
        except Exception as exc:  # noqa: BLE001
            return fail(out_dir, "refine_setup_failed", str(exc))
        timings["refine_setup_s"] = round(time.monotonic() - started, 1)
        started = time.monotonic()
        vocab_tree_path = ensure_vocab_tree()
        registered = refine_register_new_images(
            processed, new_imgs, vocab_tree_path, out_dir=out_dir,
        )
        timings["refine_register_s"] = round(time.monotonic() - started, 1)
        if registered == 0:
            return fail(
                out_dir,
                "refine_registration_failed",
                "image_registrator could not add the new images to the base "
                "reconstruction. Common causes: lighting drift too large for "
                "SIFT matching, or new captures don't overlap the base scene.",
            )
        matching_used = "refine+image_registrator"
        print(f"[refine] joint registered images: {registered}/{frame_count}", flush=True)

        # Archive the augmented database immediately so a downstream failure
        # still leaves us with usable diagnostics.
        if (processed / "colmap" / "database.db").exists():
            try:
                shutil.copyfile(
                    processed / "colmap" / "database.db",
                    out_dir / "colmap_database.db",
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[refine] db archive failed: {exc}", flush=True)

        if args.sfm_only:
            # Split-job mode, Job A: SfM complete. Write processed_min.zip and exit.
            # Job B (--train-only --refine-mode) picks it up via extra_repo_inputs.
            print("[sfm-only] SfM complete (refine+image_registrator), writing processed_min.zip", flush=True)
            with zipfile.ZipFile(out_dir / "processed_min.zip", "w", zipfile.ZIP_DEFLATED) as archive:
                for name in ("transforms.json", "sparse_pc.ply"):
                    candidate = processed / name
                    if candidate.exists():
                        archive.write(candidate, name)
                db_candidate = processed / "colmap" / "database.db"
                if db_candidate.exists():
                    archive.write(db_candidate, "colmap_database.db")
                sparse_dirs = sorted(
                    {p.parent for p in processed.rglob("cameras.bin")},
                    key=lambda p: p.stat().st_mtime, reverse=True,
                )
                final_sparse = next(
                    (d for d in sparse_dirs
                     if (d / "images.bin").exists() and (d / "points3D.bin").exists()),
                    None,
                )
                if final_sparse is not None:
                    for name in ("cameras.bin", "images.bin", "points3D.bin"):
                        archive.write(final_sparse / name, f"sparse/{name}")
            (out_dir / "summary.json").write_text(
                json.dumps({"frames": frame_count, "registered_images": registered,
                            "matching_used": matching_used, "timings": timings}, indent=2),
                encoding="utf-8",
            )
            print("[sfm-only] complete", flush=True)
            return 0

        train_args = filter_supported_flags(json.loads(args.train_args))
        started = time.monotonic()
        train = run([
            "ns-train", "splatfacto",
            "--data", str(processed),
            "--output-dir", str(train_out),
            "--load-dir", str(load_dir / "nerfstudio_models"),
            *train_args,
            "nerfstudio-data",
            "--downscale-factor", str(args.downscale),
        ])
        timings["train_s"] = round(time.monotonic() - started, 1)
        if train.returncode != 0:
            return fail(out_dir, "training_failed", f"ns-train (resume) exit {train.returncode}")
        return finish_export(
            args, out_dir, processed, train_out, export, timings,
            frame_count=frame_count, registered=registered, matching_used=matching_used,
        )

    registered = 0
    matching_used = ""
    # Per-job minimum: 50% of the input frame count, or MIN_REGISTERED_IMAGES,
    # whichever is larger. Under-registered solves feed garbage geometry into
    # splatfacto and waste training compute; fail fast instead.
    min_registered = max(MIN_REGISTERED_IMAGES, int(round(frame_count * MIN_REGISTERED_RATIO)))
    print(f"[recon] registration target: {min_registered}/{frame_count} images", flush=True)

    # Sequential first (fast, right for video).
    if processed.exists():
        shutil.rmtree(processed)
    processed.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    # Direct COLMAP SfM (bypassing ns-process-data) — required to pass thread
    # and image-size caps that prevent OOMKill on cpu-upgrade. ns-process-data
    # internally invokes `colmap feature_extractor` with default num_threads
    # (= hardware concurrency = 8 vCPU) and default max_image_size (3200), and
    # doesn't expose --SiftExtraction.* flags. 8 threads × full-res SIFT pyramid
    # = ~28+ GB peak, exceeding cpu-upgrade's 32 GB on 500-frame stitched runs.
    # taskset -c 0-3 didn't help: std::thread::hardware_concurrency() returns
    # actual core count, not affinity mask, so threads still spawned and
    # allocated. We mirror the direct-COLMAP pattern from refine mode here.
    #
    # OOMKilled chain: 6a3fc7875f9c8079e0fb703c (ns-process-data default),
    # 6a42b7d15f9c8079e0fb9e25 (--num-downscales 0 added), 6a42bac381727949c74c57e9
    # (taskset added — didn't help). This rewrite is the proper fix.
    images_dir = processed / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    for img in images.iterdir():
        if img.suffix.lower() in (".jpg", ".png"):
            shutil.copy(img, images_dir / img.name)
    colmap_dir = processed / "colmap"
    colmap_dir.mkdir(parents=True, exist_ok=True)
    db_path = colmap_dir / "database.db"

    # 1. Feature extraction (capped threads + capped image size).
    #
    # camera_params is the difference between a calibrated and an uncalibrated
    # reconstruction, and omitting it is not a neutral default. Without it
    # COLMAP invents focal = 1.2 x max_dimension (2304 px on 1920-wide frames,
    # against ~890 measured for this phone) and sets prior_focal_length = 0. It
    # then verifies pairs through the fundamental matrix instead of the
    # essential matrix, because it does not trust the intrinsics.
    #
    # Measured on the 14 Sep cpu-upgrade run, which passed no params:
    #
    #   config 3 UNCALIBRATED  82.3%   config 2 CALIBRATED   0.0%
    #   median matches/pair       36   verified pairs        46%
    #
    # The same scene run locally WITH params (fx 948, prior_focal 1):
    #
    #   config 2 CALIBRATED    85.1%   median matches/pair    754
    #                                  verified pairs         83%
    #
    # Twenty times the matches per pair, and the calibrated path available at
    # all. So pass the params whenever a calibration is known.
    extractor = [
        "colmap", "feature_extractor",
        "--database_path", str(db_path),
        "--image_path", str(images_dir),
        "--ImageReader.single_camera", "1",
        "--ImageReader.camera_model", "OPENCV",
        "--SiftExtraction.use_gpu", "0",
        # -1 lets COLMAP use every core. The old hard 4 was sized against an
        # UNCAPPED feature count (median 11,486/image) where 8 threads on a
        # full-resolution pyramid peaked near 28 GB of cpu-upgrade's 32. With
        # max_num_features capped the per-thread footprint is far smaller, and
        # cpu-upgrade has 64 vCPU sitting idle. The heartbeat below is what
        # makes raising it safe to try.
        "--SiftExtraction.num_threads", str(args.sift_num_threads),
        "--SiftExtraction.max_image_size", str(args.sift_max_image_size),
    ]
    if args.sift_max_num_features:
        # That same run produced a median of 11,486 keypoints per image on
        # COLMAP's default cap. More keypoints is not more signal: it slows
        # matching and fills the descriptor space with low-contrast detections.
        # The local run capped at 4096, landed at a median of 4,939, and
        # matched far better.
        extractor += ["--SiftExtraction.max_num_features", str(args.sift_max_num_features)]
    camera_params = colmap_camera_params(args.calibration, images_dir)
    if camera_params:
        extractor += ["--ImageReader.camera_params", camera_params]
        print(f"[recon] COLMAP camera_params: {camera_params}", flush=True)
    else:
        print("[recon] WARNING: no camera_params — COLMAP will guess the focal "
              "length and verify pairs as UNCALIBRATED", flush=True)
    fe = run(extractor)
    if fe.returncode != 0:
        return fail(out_dir, "process_data_failed", f"feature_extractor exit {fe.returncode}")
    # Archive db immediately so a downstream failure still ships diagnostics.
    if db_path.exists():
        try:
            shutil.copyfile(db_path, out_dir / "colmap_database.db")
        except Exception as exc:  # noqa: BLE001
            print(f"[recon] early db archive failed: {exc}", flush=True)

    # 2. Sequential matching (matcher RAM per thread is small, full 8 threads).
    sm = run([
        "colmap", "sequential_matcher",
        "--database_path", str(db_path),
        "--SiftMatching.use_gpu", "0",
        "--SiftMatching.num_threads", str(args.match_num_threads),
    ])
    if sm.returncode != 0:
        return fail(out_dir, "process_data_failed", f"sequential_matcher exit {sm.returncode}")

    # 2b. Vocab-tree matching — ALWAYS, not just on threshold fail. Sequential
    # only pairs temporally-adjacent frames; vocab tree finds visually-similar
    # pairs anywhere in the timeline. Critical for stitched / multi-clip inputs
    # where temporally-adjacent frames at stitch boundaries aren't spatially
    # adjacent. Cost at 500 frames + num_images=50 + 8 threads ≈ 10-20 min;
    # restored ~30% registration on local-run-20260629-144053 (53% → likely
    # 80%+ if this had been on for that run).
    vocab_tree_path = ensure_vocab_tree()
    if vocab_tree_path is not None:
        vtm_started = time.monotonic()
        vtm = run([
            "colmap", "vocab_tree_matcher",
            "--database_path", str(db_path),
            "--VocabTreeMatching.vocab_tree_path", str(vocab_tree_path),
            "--VocabTreeMatching.num_images", str(args.vocab_tree_num_images),
            "--SiftMatching.use_gpu", "0",
            "--SiftMatching.num_threads", "8",
        ])
        timings["vocab_tree_match_s"] = round(time.monotonic() - vtm_started, 1)
        if vtm.returncode != 0:
            print(f"[recon] vocab_tree_matcher non-fatal failure: exit={vtm.returncode}", flush=True)

    # 3. Mapper. multiple_models stays ON, which is COLMAP's default and is
    # what makes the run survivable.
    #
    # This was 0, "to keep it simple". What it actually does is remove the
    # mapper's only recovery path: if initialisation picks a pair that cannot
    # be extended, the model stalls at two or three images and the mapper stops
    # rather than abandoning it and seeding again elsewhere. Measured on
    # backyard_134s_sunny.mp4 — 500 frames, median 11,486 keypoints each,
    # 9,429 verified pairs with >=15 inliers, a better match graph than the run
    # that worked — it registered 2/500 and failed the job.
    #
    # The June 14 run of the same footage went through ns-process-data, which
    # leaves the default on, and its project still holds the proof: sparse/0
    # with 487 images AND sparse/1 with 10. It hit the same dead initialisation
    # and simply started over.
    #
    # Allowing several models needs the right one picked afterwards, which is
    # what _largest_sparse_model does.
    sparse_root = colmap_dir / "sparse"
    sparse_root.mkdir(parents=True, exist_ok=True)
    mp = run([
        "colmap", "mapper",
        "--database_path", str(db_path),
        "--image_path", str(images_dir),
        "--output_path", str(sparse_root),
        *_MAPPER_BA_OPTIONS,
    ])
    if mp.returncode != 0:
        # Don't fail yet — retry_mapper below tries init-pair smart picks.
        print(f"[recon] initial mapper failed (exit {mp.returncode}); retry_mapper will try smart init pairs", flush=True)

    # 4. Convert COLMAP sparse model → transforms.json + sparse_pc.ply via
    # ns-process-data with --skip-colmap (its dataparser writer; we keep the
    # nerfstudio output format consistent with refine mode's regen step).
    # Not "colmap/sparse/0": with several models the biggest is often 1 or 2,
    # and pointing at 0 regardless would regenerate transforms.json from a
    # fragment while a complete model sat next to it.
    largest = _largest_sparse_model(processed)
    model_arg = str(largest.relative_to(processed)) if largest else "colmap/sparse/0"
    regen = run([
        "ns-process-data", "images",
        "--data", str(images_dir),
        "--output-dir", str(processed),
        "--skip-colmap",
        "--skip-image-processing",
        "--colmap-model-path", model_arg,
    ])
    timings["process_data_sequential_s"] = round(time.monotonic() - started, 1)
    if regen.returncode != 0 and mp.returncode != 0:
        return fail(out_dir, "process_data_failed", f"mapper exit {mp.returncode}, regen exit {regen.returncode}")
    registered = count_registered_images(processed)
    matching_used = "sequential"
    stats = colmap_db_stats(processed)
    print(f"[recon] registered images (sequential): {registered}/{frame_count}", flush=True)
    print(f"[recon] colmap db stats: {json.dumps(stats)}", flush=True)

    # Ship the COLMAP database to $VW_OUT immediately after matching so even
    # a downstream failure (mapper, training, export) returns the DB for
    # local audit. processed_min.zip later in the success path also includes
    # it, but this copy guarantees we get it on any failure mode.
    db_source = processed / "colmap" / "database.db"
    if db_source.exists():
        try:
            shutil.copyfile(db_source, out_dir / "colmap_database.db")
            print(f"[recon] database.db archived to out_dir ({db_source.stat().st_size // 1_000_000} MB)", flush=True)
        except Exception as exc:  # noqa: BLE001 - audit copy is best-effort
            print(f"[recon] database.db archive failed: {exc}", flush=True)

    # On low registration, retry JUST the mapper with relaxed init thresholds
    # (mapper non-determinism, see retry_mapper) before paying for more matches.
    if registered < min_registered:
        started = time.monotonic()
        retried = retry_mapper(processed)
        timings["mapper_retry_sequential_s"] = round(time.monotonic() - started, 1)
        if retried >= min_registered:
            registered = retried
            matching_used = "sequential+mapper-retry"
            print(f"[recon] registered images ({matching_used}): {registered}/{frame_count}", flush=True)

    # If retry_mapper still couldn't recover, augment the existing database
    # with vocab-tree matches (finds loop closures sequential misses) and try
    # mapper again. We invoke `colmap vocab_tree_matcher` directly because
    # ns-process-data's --vocab-tree-path flag doesn't exist in the worker's
    # nerfstudio version — calling colmap straight is version-stable.
    if registered < min_registered:
        vocab_tree_path = ensure_vocab_tree()
        if vocab_tree_path is not None:
            started = time.monotonic()
            vt_registered = vocab_tree_augment_and_remap(processed, vocab_tree_path)
            timings["vocab_tree_match_s"] = round(time.monotonic() - started, 1)
            if vt_registered >= min_registered:
                registered = vt_registered
                matching_used = "sequential+vocab_tree+mapper-retry"
                print(f"[recon] registered images ({matching_used}): {registered}/{frame_count}", flush=True)
            else:
                print(f"[recon] vocab_tree augmentation reached {vt_registered}, still under {min_registered}", flush=True)
            # Refresh the out_dir copy so the audit DB reflects vocab_tree
            # additions (config tags for new pairs are useful diagnostic data).
            if db_source.exists():
                try:
                    shutil.copyfile(db_source, out_dir / "colmap_database.db")
                except Exception:  # noqa: BLE001 - best-effort
                    pass

    if registered < min_registered:
        return fail(
            out_dir,
            "too_few_registered_images",
            f"COLMAP registered only {registered}/{frame_count} images "
            f"(need >= {min_registered} = {int(MIN_REGISTERED_RATIO * 100)}% of input). "
            "This usually means the scene is feature-poor for SfM. Capture tips: "
            "POINT AT TEXTURED SUBJECTS (plants, structures, brick, mulch — avoid grass, "
            "sky, plain pavement), WALK around them slowly with ~70% frame overlap, keep "
            "lighting consistent (cloudy beats sunny), avoid pure rotation pans and any "
            "shots through glass, water, or mirrors.",
        )

    if args.sfm_only:
        # Split-job mode, Job A: SfM complete. Write processed_min.zip and exit.
        # Job B (--train-only) picks up the dataset via extra_repo_inputs.
        print("[sfm-only] SfM complete, writing processed_min.zip", flush=True)
        with zipfile.ZipFile(out_dir / "processed_min.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for name in ("transforms.json", "sparse_pc.ply"):
                candidate = processed / name
                if candidate.exists():
                    archive.write(candidate, name)
            db_candidate = processed / "colmap" / "database.db"
            if db_candidate.exists():
                archive.write(db_candidate, "colmap_database.db")
            # By registered image count, not mtime — see _largest_sparse_model.
            # This is the copy that actually shipped the 14 June fragment.
            final_sparse = _largest_sparse_model(processed)
            if final_sparse is not None:
                for name in ("cameras.bin", "images.bin", "points3D.bin"):
                    archive.write(final_sparse / name, f"sparse/{name}")
        (out_dir / "summary.json").write_text(
            json.dumps({"frames": frame_count, "registered_images": registered,
                        "matching_used": matching_used, "timings": timings}, indent=2),
            encoding="utf-8",
        )
        print("[sfm-only] complete", flush=True)
        return 0

    train_args = filter_supported_flags(json.loads(args.train_args))
    started = time.monotonic()
    train = run([
        "ns-train", "splatfacto",
        "--data", str(processed),
        "--output-dir", str(train_out),
        *train_args,
        # Dataparser args go after the dataparser name in nerfstudio CLIs.
        "nerfstudio-data",
        "--downscale-factor", str(args.downscale),
    ])
    timings["train_s"] = round(time.monotonic() - started, 1)
    if train.returncode != 0:
        return fail(out_dir, "training_failed", f"ns-train exit {train.returncode}")

    return finish_export(
        args, out_dir, processed, train_out, export, timings,
        frame_count=frame_count, registered=registered, matching_used=matching_used,
    )


if __name__ == "__main__":
    sys.exit(main())
