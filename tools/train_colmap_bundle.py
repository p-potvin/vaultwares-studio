"""Train a splat from a finished COLMAP SfM job's bundle, on HF Jobs.

The SfM job (tools/queue_colmap_sfm.py) left two things in the artifact
dataset: ``reconstruction_sfm/in/frames.zip`` and
``reconstruction_sfm/out/processed_min.zip``. This pulls both straight into
the training container (nothing is uploaded from here), runs the worker's
``recon_entrypoint.py --train-only`` leg, and imports the result as a new job
under the jobs root so the viewer can open it.

Prints the plan and stops unless ``--yes`` is given: the run is paid.

    .venv\\Scripts\\python.exe tools\\train_colmap_bundle.py \\
        --sfm-job colmap-merged1600-20260919 --iterations 64000 \\
        --cull-alpha 0.005 --image hf.co/spaces/clopeux/vw-studio-gs --yes
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from prepare_zerogpu_training import FLAVOR_RAM_GB, base_train_args, check_host_memory  # noqa: E402
from vaultwares_studio import pipeline  # noqa: E402
from vaultwares_studio.runners import CancelToken, StageContext  # noqa: E402
from vaultwares_studio.runners.hf_jobs import HfJobsConfig, HfJobsStageRunner  # noqa: E402

L4_ITERS_PER_MIN = 650.0  # measured on l4x1 (prepare_zerogpu_training.py)


def train_args(iterations: int, cull_alpha: float, extra: list[str]) -> list[str]:
    args = base_train_args(iterations)
    index = args.index("--pipeline.model.cull-alpha-thresh") + 1
    args[index] = str(cull_alpha)
    return args + extra


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sfm-job", required=True, help="artifact-dataset job id of the COLMAP SfM run")
    parser.add_argument("--frames", type=int, default=None, help="frame count (default: read from local transforms.json)")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--iterations", type=int, default=64_000)
    parser.add_argument("--cull-alpha", type=float, default=0.005)
    parser.add_argument("--train-size", default="1536x864",
                        help="undistort + resize every frame to WxH before training (default 1536x864: "
                             "0.8x, 96x54 gsplat tiles, 4 MiB pinned per frame). 'native' keeps 1920x1080.")
    parser.add_argument("--flavor", action="append", help="flavour chain in order (default: l4x1)")
    parser.add_argument("--image", default=None, help="worker image (default: data/remote_compute.json)")
    parser.add_argument("--extra-train-arg", action="append", default=[],
                        help="additional ns-train arg, e.g. --extra-train-arg=--pipeline.model.strategy --extra-train-arg=mcmc")
    parser.add_argument("--scheduling-timeout", type=float, default=600.0,
                        help="seconds to wait for a flavour to leave SCHEDULING before trying the next")
    parser.add_argument("--max-minutes", type=float, default=None, help="hard remote cap (default 2.5x estimate)")
    parser.add_argument("--allow-memory-risk", action="store_true")
    parser.add_argument("--yes", action="store_true", help="submit the paid job")
    args = parser.parse_args()

    frames = args.frames
    if frames is None:
        sfm_dir = pipeline.find_job_dir(args.sfm_job)
        transforms = sfm_dir / "reconstruction_sfm" / "remote_out" / "transforms.json" if sfm_dir else None
        if transforms is None or not transforms.exists():
            print("Pass --frames: no local transforms.json for that SfM job.", file=sys.stderr)
            return 1
        frames = len(json.loads(transforms.read_text(encoding="utf-8"))["frames"])

    flavors = args.flavor or ["l4x1"]
    if args.train_size == "native":
        train_w, train_h = args.width, args.height
    else:
        train_w, train_h = (int(v) for v in args.train_size.lower().split("x"))
    flavors = check_host_memory(frames, train_w, train_h, flavors, allow_over=args.allow_memory_risk)
    est_minutes = args.iterations / L4_ITERS_PER_MIN + 8  # + dataset load and export
    timeout_minutes = args.max_minutes or est_minutes * 2.5
    command_args = train_args(args.iterations, args.cull_alpha, args.extra_train_arg)
    config = HfJobsConfig.load()
    image = args.image or config.worker_image

    sfm_prefix = f"jobs/{args.sfm_job}/reconstruction_sfm"
    extra_inputs = [f"{sfm_prefix}/out/processed_min.zip", f"{sfm_prefix}/in/frames.zip"]
    # The image's own entrypoint predates --train-size; overlay the current one
    # (and the heartbeat wrapper, for a second real memory measurement) from a
    # small worker.zip instead of rebuilding the image.
    overlay = (
        "import os,sys,zipfile; "
        "zipfile.ZipFile(os.path.join(os.environ['VW_IN'],'worker.zip')).extractall('/opt/vw'); "
        "os.execv(sys.executable,[sys.executable,'/opt/vw/run_train_only_with_retention.py',*sys.argv[1:]])"
    )
    command = [
        "python", "-c", overlay,
        "python", "/opt/vw/recon_entrypoint.py", "--train-only",
        "--downscale", "1",
        "--train-args", json.dumps(command_args),
        "--keep-checkpoint",
    ]
    if args.train_size != "native":
        command += ["--train-size", f"{train_w}x{train_h}"]
    print(f"[train] {frames} frames, {args.iterations} iterations "
          f"({args.iterations / frames:.0f} per view), cull_alpha {args.cull_alpha}")
    print(f"[train] training size {train_w}x{train_h}")
    print(f"[train] image {image}")
    print(f"[train] flavours {flavors} (RAM {[FLAVOR_RAM_GB.get(f) for f in flavors]} GB)")
    print(f"[train] estimate ~{est_minutes:.0f} min on l4x1, hard cap {timeout_minutes:.0f} min")
    print(f"[train] inputs pulled on the Hub: {extra_inputs}")
    print(f"[train] ns-train args: {command_args}")
    if not args.yes:
        print("[train] dry run: add --yes to submit the paid job.")
        return 0

    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    job_id = f"{args.sfm_job.removesuffix('-' + args.sfm_job.rsplit('-', 1)[-1])}-train-{stamp}"
    manifest = pipeline.create_job_manifest(camera_prompt="")
    # create_job_manifest names the folder local-run-*; use a descriptive id.
    default_dir = Path(manifest.output_dir)
    job_dir = pipeline.JOBS_DIR / job_id
    default_dir.rename(job_dir)
    manifest.job_id = job_id
    manifest.output_dir = str(job_dir.resolve())
    manifest.source_video = ""
    manifest.metadata.update({"sfm_job": args.sfm_job, "train_args": command_args, "image": image})
    pipeline.save_job_manifest(manifest)

    worker_zip = job_dir / "staging" / "worker.zip"
    worker_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(worker_zip, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(ROOT / "docker" / "worker" / "recon_entrypoint.py", "recon_entrypoint.py")
        archive.write(ROOT / "tools" / "run_train_only_with_retention.py", "run_train_only_with_retention.py")
        archive.write(ROOT / "vaultwares_studio" / "camera_calibration.py", "camera_calibration.py")

    recon = job_dir / "reconstruction"
    remote_out = recon / "remote_out"
    splat_path = recon / "gsplat_export" / "splat.ply"
    ctx = StageContext(
        job_dir=job_dir, job_id=job_id, stage_key="reconstruction",
        params={
            "image": image, "image_has_hub": True, "flavor": flavors,
            "est_minutes": est_minutes, "timeout_seconds": int(timeout_minutes * 60),
            "command": command, "extra_repo_inputs": extra_inputs,
            "flavor_scheduling_timeout_seconds": args.scheduling_timeout,
        },
        inputs=[worker_zip],
        expected_outputs=[splat_path, recon / "summary.json", remote_out / "model.zip"],
        log=print, cancel=CancelToken(),
    )
    runner = HfJobsStageRunner(config=config, confirm_cost=lambda est: print(f"[train] approved: {est.summary()}") or True)
    result = runner.run(ctx)
    if result.metadata:
        pipeline.record_spend(manifest, "reconstruction", result.metadata)
    print(f"[train] {result.status}: {job_dir}")
    print(f"[train] next: python tools/recover_remote_recon.py --job {job_id}  (converts the splat for the viewer)")
    return 0 if result.status == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
