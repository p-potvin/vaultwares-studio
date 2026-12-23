"""--train-size: undistort + resize to an exact size, keeping the geometry right.

The check that matters is not the file size but that a 3D point still lands
where the rewritten PINHOLE intrinsics say it does. Draw a dot where the
original OPENCV camera projects a point, convert, and find the dot again.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

ENTRYPOINT = Path(__file__).resolve().parents[1] / "docker" / "worker" / "recon_entrypoint.py"

# The 19 Sep COLMAP camera (iPhone 11 ultra-wide), shrunk 4x to keep the test fast.
S = 4
CAM = {"w": 1920 // S, "h": 1080 // S, "fl_x": 888.573682 / S, "fl_y": 888.399379 / S,
       "cx": 965.085623 / S, "cy": 541.743659 / S,
       "k1": 0.15, "k2": -0.05, "p1": 0.001, "p2": -0.001,  # exaggerated so the test can see it
       "camera_model": "OPENCV"}


def _load():
    spec = importlib.util.spec_from_file_location("recon_entrypoint_train_size", ENTRYPOINT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _project_opencv(point, cam):
    K = np.array([[cam["fl_x"], 0, cam["cx"]], [0, cam["fl_y"], cam["cy"]], [0, 0, 1.0]])
    dist = np.array([cam.get(k, 0.0) for k in ("k1", "k2", "p1", "p2")])
    pixels, _ = cv2.projectPoints(np.array([point], float), np.zeros(3), np.zeros(3), K, dist)
    return pixels[0, 0]


def _dataset(tmp_path, points):
    processed = tmp_path / "processed"
    (processed / "images").mkdir(parents=True)
    image = np.zeros((CAM["h"], CAM["w"], 3), np.uint8)
    for point in points:
        u, v = _project_opencv(point, CAM)
        cv2.circle(image, (int(round(u)), int(round(v))), 3, (255, 255, 255), -1, lineType=cv2.LINE_AA)
    cv2.imwrite(str(processed / "images" / "frame_00000.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 100])
    transforms = {**CAM, "frames": [{"file_path": "images/frame_00000.jpg",
                                     "transform_matrix": np.eye(4).tolist()}]}
    (processed / "transforms.json").write_text(json.dumps(transforms), encoding="utf-8")
    return processed


def _centroid_near(image, u, v, radius=8):
    gray = image.max(axis=2).astype(float)
    y0, x0 = int(v) - radius, int(u) - radius
    window = gray[max(0, y0):y0 + 2 * radius, max(0, x0):x0 + 2 * radius]
    ys, xs = np.nonzero(window > 64)
    weights = window[ys, xs]
    return x0 + (xs * weights).sum() / weights.sum(), y0 + (ys * weights).sum() / weights.sum()


def test_points_land_where_the_new_pinhole_camera_says(tmp_path):
    points = [(0.0, 0.0, 2.0), (0.8, 0.4, 2.0), (-0.9, -0.45, 2.0), (0.9, -0.45, 2.0)]
    processed = _dataset(tmp_path, points)
    info = _load().prepare_training_size(processed, 384, 216)

    out = json.loads((processed / "transforms.json").read_text(encoding="utf-8"))
    assert out["camera_model"] == "PINHOLE" and (out["w"], out["h"]) == (384, 216)
    assert not any(k in out for k in ("k1", "k2", "p1", "p2"))
    assert info["undistorted"] is True
    image = cv2.imread(str(processed / "images" / "frame_00000.jpg"))
    assert image.shape[:2] == (216, 384)
    for x, y, z in points:
        u = out["fl_x"] * x / z + out["cx"]
        v = out["fl_y"] * y / z + out["cy"]
        if not (8 <= u < 376 and 8 <= v < 208):
            continue  # cropped away by the undistort ROI
        cu, cv = _centroid_near(image, u, v)
        assert abs(cu - u) < 1.0 and abs(cv - v) < 1.0, (x, y, (cu, cv), (u, v))


def test_a_pinhole_camera_is_only_rescaled(tmp_path):
    processed = _dataset(tmp_path, [(0.0, 0.0, 2.0)])
    data = json.loads((processed / "transforms.json").read_text(encoding="utf-8"))
    for key in ("k1", "k2", "p1", "p2"):
        data[key] = 0.0
    (processed / "transforms.json").write_text(json.dumps(data), encoding="utf-8")
    info = _load().prepare_training_size(processed, 384, 216)
    out = json.loads((processed / "transforms.json").read_text(encoding="utf-8"))
    assert info["undistorted"] is False and info["roi"] == [0, 0, 480, 270]
    assert out["fl_x"] == pytest.approx(CAM["fl_x"] * 0.8)
    assert out["cx"] == pytest.approx(CAM["cx"] * 0.8)


def test_wrong_sized_source_images_are_refused(tmp_path):
    processed = _dataset(tmp_path, [(0.0, 0.0, 2.0)])
    cv2.imwrite(str(processed / "images" / "frame_00000.jpg"), np.zeros((100, 100, 3), np.uint8))
    with pytest.raises(ValueError, match="transforms say"):
        _load().prepare_training_size(processed, 384, 216)
