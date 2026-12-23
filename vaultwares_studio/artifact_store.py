"""Content-addressed store for the large files jobs pass back and forth.

Every HF job round-trips big archives: ``frames.zip`` goes up as an input, the
image-bearing ``processed_min.zip`` goes up for the training leg, and older
workers echoed both straight back into ``out/``. Without a store the downloader
fetches each of those again, once per job, even though the bytes are already on
disk.

The store keeps one copy of each blob under ``<jobs root>/_store/sha256/`` and
hard-links it into whichever job folders need it. Hard links cost no space and
need no bookkeeping: deleting a job folder leaves the store copy, and pruning
the store never breaks a job (the job keeps its own link to the same bytes).
When source and target sit on different volumes the link falls back to a copy.

HF reports a sha256 for every LFS/Xet file, so a remote output whose hash is
already in the store is linked locally instead of downloaded.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from pathlib import Path

_CHUNK = 8 * 1024 * 1024


def store_root() -> Path:
    # Read at call time so tests that redirect JOBS_DIR also redirect the store.
    from . import pipeline

    return Path(pipeline.JOBS_DIR) / "_store" / "sha256"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def blob_path(sha256: str) -> Path:
    return store_root() / sha256[:2] / sha256


def has(sha256: str) -> bool:
    return blob_path(sha256).is_file()


def _link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.samefile(source):
            return
        target.unlink()
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def adopt(path: Path, sha256: str | None = None) -> str:
    """Register an existing file with the store and return its hash.

    Link-only: a file on another volume than the store is left out rather than
    copied, since a second full copy is exactly what the store exists to avoid.
    """
    path = Path(path)
    sha256 = sha256 or sha256_file(path)
    blob = blob_path(sha256)
    if not blob.is_file():
        blob.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(path, blob)
        except OSError:
            pass
    return sha256


def materialize(sha256: str, target: Path) -> bool:
    """Place the stored blob at ``target``. False when the store lacks it."""
    blob = blob_path(sha256)
    if not blob.is_file():
        return False
    _link_or_copy(blob, Path(target))
    return True


def matches(path: Path, size: int | None, sha256: str | None) -> bool:
    """True when ``path`` already holds exactly these bytes."""
    path = Path(path)
    if not path.is_file():
        return False
    if size is not None and path.stat().st_size != size:
        return False
    if sha256 is None:
        # Without a hash, size alone is too weak for anything but tiny files.
        return False
    if blob_path(sha256).is_file() and path.samefile(blob_path(sha256)):
        return True
    return sha256_file(path) == sha256


def remote_out_files(api, repo: str, out_prefix: str) -> list[tuple[str, int | None, str | None]]:
    """(path, size, sha256) for every file under ``out_prefix`` in the dataset.

    sha256 is None for small non-LFS files (logs, json); those are cheap to
    re-download and are always fetched.
    """
    folder = out_prefix.rstrip("/")
    entries = []
    try:
        tree = list(api.list_repo_tree(repo, path_in_repo=folder, repo_type="dataset", recursive=True))
    except Exception as exc:  # noqa: BLE001
        # A job that uploaded nothing has no out/ folder at all; the hub
        # reports that as EntryNotFoundError. Anything else is a real error.
        if type(exc).__name__ == "EntryNotFoundError":
            return []
        raise
    for item in tree:
        size = getattr(item, "size", None)
        if size is None:  # a folder
            continue
        lfs = getattr(item, "lfs", None)
        sha = getattr(lfs, "sha256", None) if lfs is not None else None
        entries.append((item.path, size, sha))
    return entries


def fetch(api, repo: str, remote: str, target: Path, *, size: int | None, sha256: str | None) -> str:
    """Bring one remote dataset file to ``target`` as cheaply as possible.

    Returns how it got there: ``"present"``, ``"linked"`` or ``"downloaded"``.
    Downloads land on the target's own volume first, so nothing large is
    written to the system drive's temp folder and then copied across.
    """
    target = Path(target)
    if matches(target, size, sha256):
        if sha256:
            adopt(target, sha256)
        return "present"
    if sha256 and materialize(sha256, target):
        return "linked"

    landing = blob_path(sha256).parent if sha256 else target.parent
    landing.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".incoming-", dir=landing))
    try:
        local = Path(api.hf_hub_download(repo_id=repo, filename=remote, repo_type="dataset", local_dir=str(staging)))
        if sha256:
            actual = sha256_file(local)
            if actual != sha256:
                raise RuntimeError(f"{remote}: downloaded sha256 {actual[:12]} != expected {sha256[:12]}")
            os.replace(local, blob_path(sha256))
            _link_or_copy(blob_path(sha256), target)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                target.unlink()
            os.replace(local, target)  # staging sits in target.parent: same volume
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return "downloaded"
