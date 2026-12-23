import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from vaultwares_studio.runners import HfJobsStageRunner, StageContext, CancelToken


def _fake_hub(files: dict[str, bytes], lfs: bool = False):
    """A stand-in HfApi over ``files``; counts real downloads."""
    import hashlib

    calls: list[str] = []

    def download(**kwargs):
        calls.append(kwargs["filename"])
        path = Path(kwargs["local_dir"]) / kwargs["filename"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(files[kwargs["filename"]])
        return str(path)

    def tree(repo, path_in_repo, repo_type, recursive):
        for name, data in files.items():
            if name.startswith(path_in_repo + "/"):
                sha = SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()) if lfs else None
                yield SimpleNamespace(path=name, size=len(data), lfs=sha)

    return SimpleNamespace(list_repo_tree=tree, hf_hub_download=download), calls


def _ctx(tmp_path, expected):
    return StageContext(job_dir=tmp_path, job_id="test", stage_key="reconstruction_sfm",
                        params={}, inputs=[], expected_outputs=expected, log=lambda m: None, cancel=CancelToken())


def test_downloader_preserves_nested_duplicate_names(tmp_path):
    prefix = "jobs/test/reconstruction_sfm"
    files = {f"{prefix}/out/summary.json": b"root",
             f"{prefix}/out/streaming/summary.json": b"nested",
             f"{prefix}/out/streaming/depth/a.npy": b"depth",
             f"{prefix}/out/streaming/confidence/a.npy": b"confidence"}
    api, _ = _fake_hub(files)
    expected = tmp_path / "summary.json"
    outputs = HfJobsStageRunner()._download_outputs(api, "test/repo", prefix, _ctx(tmp_path, [expected]))
    assert len(outputs) == 4
    assert expected.read_bytes() == b"root"
    root = tmp_path / "reconstruction_sfm/remote_out/streaming"
    assert (root / "summary.json").read_bytes() == b"nested"
    assert (root / "depth/a.npy").read_bytes() == b"depth"
    assert (root / "confidence/a.npy").read_bytes() == b"confidence"


def test_downloader_links_echoed_inputs_instead_of_downloading(tmp_path):
    """An out/ file identical to an uploaded input never crosses the network."""
    from vaultwares_studio import artifact_store

    frames = tmp_path / "staging" / "frames.zip"
    frames.parent.mkdir()
    frames.write_bytes(b"five hundred stills")
    artifact_store.adopt(frames)  # what the upload path does
    prefix = "jobs/test/reconstruction"
    files = {f"{prefix}/out/frames.zip": b"five hundred stills",
             f"{prefix}/out/splat.ply": b"new splat"}
    api, calls = _fake_hub(files, lfs=True)
    HfJobsStageRunner()._download_outputs(api, "test/repo", prefix, _ctx(tmp_path, []))
    assert calls == [f"{prefix}/out/splat.ply"]
    echoed = tmp_path / "reconstruction_sfm/remote_out/frames.zip"
    assert echoed.read_bytes() == b"five hundred stills"
    assert echoed.samefile(frames)  # a hard link: no second copy on disk


def test_downloader_skips_files_already_present(tmp_path):
    prefix = "jobs/test/reconstruction"
    files = {f"{prefix}/out/model.zip": b"checkpoint"}
    api, calls = _fake_hub(files, lfs=True)
    target = tmp_path / "model.zip"
    HfJobsStageRunner()._download_outputs(api, "test/repo", prefix, _ctx(tmp_path, [target]))
    assert len(calls) == 1
    HfJobsStageRunner()._download_outputs(api, "test/repo", prefix, _ctx(tmp_path, [target]))
    assert len(calls) == 1  # second recovery of the same job fetches nothing
    assert target.read_bytes() == b"checkpoint"


def test_fetch_refuses_bytes_that_do_not_match_the_hash(tmp_path):
    from vaultwares_studio import artifact_store

    prefix = "jobs/test/reconstruction"
    api, _ = _fake_hub({f"{prefix}/out/model.zip": b"checkpoint"})
    with pytest.raises(RuntimeError, match="sha256"):
        artifact_store.fetch(api, "r", f"{prefix}/out/model.zip", tmp_path / "model.zip",
                             size=10, sha256="0" * 64)
    assert not (tmp_path / "model.zip").exists()


@pytest.mark.parametrize("loop_enabled", [False, True])
def test_streaming_preserves_partial_outputs_on_failure(tmp_path, monkeypatch, loop_enabled):
    import sys
    import yaml
    import huggingface_hub
    from PIL import Image
    import vaultwares_studio.streaming_convert as converter
    path = Path(__file__).resolve().parents[1] / "docker/worker/da3_entrypoint.py"
    spec = importlib.util.spec_from_file_location("retention_da3", path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    monkeypatch.setattr(module, "STREAMING_DIR", tmp_path)
    monkeypatch.setitem(sys.modules, "streaming_convert", converter)
    source = tmp_path / "input.jpg"; Image.new("RGB", (192, 108)).save(source)
    weights = tmp_path / "cached"; weights.write_bytes(b"test")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a: str(weights))
    staged_salad = []
    def stage_salad(folder):
        staged_salad.append(folder)
        (folder / "dino_salad.ckpt").write_bytes(b"test checkpoint")
    monkeypatch.setattr(module, "stage_salad_checkpoint", stage_salad)
    def fake_run(command, cwd):
        output = Path(command[command.index("--output_dir") + 1])
        config = yaml.safe_load(Path(command[command.index("--config") + 1]).read_text())
        assert config["Model"]["save_depth_conf_result"] is True
        assert config["Model"]["save_debug_info"] is True
        assert config["Model"]["delete_temp_files"] is True
        assert config["Model"]["loop_enable"] is loop_enabled
        assert Path(config["Weights"]["SALAD"]).exists() is loop_enabled
        (output / "partial-depth.npz").write_bytes(b"partial")
        return SimpleNamespace(returncode=1)
    monkeypatch.setattr(module, "run_da3_streaming", fake_run)
    args = SimpleNamespace(stream_resolution="504x280", stream_chunk_size=80, stream_overlap=40,
                           stream_loop_closure=loop_enabled, da3_model="test/model", max_sfm_frames=80)
    work = tmp_path / "work"; work.mkdir()
    out = tmp_path / "out"; out.mkdir()
    result = module.run_stream_sfm(args, [source], work, tmp_path / "processed", out, {})
    assert result == 1
    assert (out / "streaming/partial-depth.npz").read_bytes() == b"partial"
    assert (out / "streaming/input_frames.json").exists()
    assert (out / "streaming/config.yaml").exists()
    assert not list(out.rglob("*.safetensors"))
    assert len(staged_salad) == int(loop_enabled)
