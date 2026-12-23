"""COLMAP 4 renamed the extraction/matching options; unknown options are fatal.

The entrypoint must run on both the 3.9 image and the 4.x image, so it rewrites
legacy names only when the installed COLMAP advertises the new ones, and drops
the legacy-format vocab tree path so COLMAP 4 fetches its own.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ENTRYPOINT = Path(__file__).resolve().parents[1] / "docker" / "worker" / "recon_entrypoint.py"


def _load():
    spec = importlib.util.spec_from_file_location("recon_entrypoint_colmap4", ENTRYPOINT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


LEGACY = [
    "colmap", "vocab_tree_matcher", "--database_path", "db",
    "--VocabTreeMatching.vocab_tree_path", "/tmp/vocab_tree_flickr100K_words256K.bin",
    "--VocabTreeMatching.num_images", "100",
    "--SiftMatching.use_gpu", "0", "--SiftMatching.num_threads", "8",
]


def test_colmap4_renames_options_and_drops_legacy_vocab_tree():
    module = _load()
    out = module.colmap_args(LEGACY, modern=True)
    assert out == ["colmap", "vocab_tree_matcher", "--database_path", "db",
                   "--VocabTreeMatching.num_images", "100",
                   "--FeatureMatching.use_gpu", "0", "--FeatureMatching.num_threads", "8"]


def test_extractor_options_move_but_sift_specific_ones_stay():
    module = _load()
    out = module.colmap_args(["colmap", "feature_extractor",
                              "--SiftExtraction.use_gpu", "0",
                              "--SiftExtraction.num_threads", "-1",
                              "--SiftExtraction.max_image_size", "1920",
                              "--SiftExtraction.max_num_features", "4096"], modern=True)
    assert out[2:] == ["--FeatureExtraction.use_gpu", "0", "--FeatureExtraction.num_threads", "-1",
                       "--FeatureExtraction.max_image_size", "1920",
                       "--SiftExtraction.max_num_features", "4096"]


def test_legacy_colmap_and_non_colmap_commands_are_untouched():
    module = _load()
    assert module.colmap_args(LEGACY, modern=False) == LEGACY
    ns = ["ns-train", "splatfacto", "--SiftMatching.use_gpu", "0"]
    assert module.colmap_args(ns, modern=True) == ns


def test_version_is_detected_from_help_text():
    module = _load()
    assert module.colmap_is_modern("  --FeatureExtraction.use_gpu arg (=1)")
    assert not module.colmap_is_modern("  --SiftExtraction.use_gpu arg (=1)")
