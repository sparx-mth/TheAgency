"""Download PIGEON's detector pair explicitly, pinned and verified; inference never calls this.

Three artifacts land under ``--output`` (default ``~/models/objnav``), the
layout ``configs/pigeon_mp3d.json`` expects:

* ``yolov7-e6e.pt`` -- the YOLOv7-E6E release checkpoint PIGEON loads
  (``pigeon/eval/gpu_manager.py`` line 127; WongKinYiu/yolov7 release v0.1).
  The publisher lists no digest for it, so the SHA-256 pinned here is the one
  of the file as downloaded from the official release on 2026-12-07.
* ``yolov7/`` -- that repository's source tree at a pinned commit. The
  checkpoint is a pickled module: only this code can load it. It is
  **GPL-3.0** and is deliberately kept outside this repository; the backend
  (``core/mapping/detection/yolov7.py``) imports it from here at run time and
  copies none of it.
* ``owlv2-base-patch16-ensemble/`` -- the Hugging Face snapshot of
  ``google/owlv2-base-patch16-ensemble`` (Apache-2.0), safetensors only, every
  file checked against the publisher's hash.

Existing artifacts are verified, never overwritten; anything that does not
match its pin is refused and left in place for inspection.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

from sparx_agency.tasks.common.model_registry.download.http import HttpArtifactStore
from sparx_agency.tasks.common.model_registry.download.verify import locked, sha256_of
from sparx_agency.tasks.mapping.scene_graph.serve.provision_grounded_vlm import provision_model

YOLOV7_REPOSITORY = "https://github.com/WongKinYiu/yolov7.git"
YOLOV7_COMMIT = "a207844b1ce82d204ab36d87d496728d3d2348e7"
YOLOV7_LICENSE = "GPL-3.0"
YOLOV7_E6E = {
    "name": "yolov7-e6e.pt",
    "url": "https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-e6e.pt",
    "sha256": "b370120a414bf32b5d65fc808e5a32c8d9b3c63902d1bc41894fc9d86eccf9cb",
    "bytes": 304425133,
}
OWLV2 = {
    "repo_id": "google/owlv2-base-patch16-ensemble",
    "revision": "cfd3195ba4ea9592eec887ded089f4c08eff231d",
    "license": "apache-2.0",
}
SOURCE_DIRECTORY = "yolov7"
OWLV2_DIRECTORY = "owlv2-base-patch16-ensemble"


def provision_weights(output):
    """The YOLOv7-E6E checkpoint, downloaded once and checked against its pinned size and SHA-256."""
    path = Path(output).expanduser() / YOLOV7_E6E["name"]
    with locked(path):
        if not path.exists():
            HttpArtifactStore().download(str(YOLOV7_E6E["url"]), path)
        if (not path.is_file() or path.stat().st_size != YOLOV7_E6E["bytes"]
                or sha256_of(path) != YOLOV7_E6E["sha256"]):
            raise RuntimeError("Checkpoint does not match its pin; file retained for inspection: %s" % path)
        record = dict(YOLOV7_E6E, license=YOLOV7_LICENSE, loader_commit=YOLOV7_COMMIT)
        path.with_name("yolov7-e6e.source.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return path


def _git(directory, *arguments):
    result = subprocess.run(("git", "-C", str(directory)) + arguments, capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        raise RuntimeError("git %s failed in %s: %s" % (" ".join(arguments), directory, result.stderr.strip()))
    return result.stdout.strip()


def provision_source(output):
    """The YOLOv7 source tree at the pinned commit; an existing checkout must be that commit, unmodified."""
    directory = Path(output).expanduser() / SOURCE_DIRECTORY
    with locked(directory):
        if not directory.exists():
            directory.mkdir(parents=True)
            _git(directory, "init", "--quiet")
            _git(directory, "fetch", "--quiet", "--depth", "1", YOLOV7_REPOSITORY, YOLOV7_COMMIT)
            _git(directory, "checkout", "--quiet", "--detach", "FETCH_HEAD")
        if _git(directory, "rev-parse", "HEAD") != YOLOV7_COMMIT:
            raise RuntimeError("Refusing a YOLOv7 checkout at another commit: %s" % directory)
        if _git(directory, "status", "--porcelain", "--untracked-files=no"):
            raise RuntimeError("Refusing a modified YOLOv7 checkout: %s" % directory)
        record = {"repository": YOLOV7_REPOSITORY, "commit": YOLOV7_COMMIT, "license": YOLOV7_LICENSE,
                  "note": "imported at run time by the yolov7 detector backend; not part of this repository"}
        directory.with_name("yolov7.source.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return directory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path.home() / "models" / "objnav")
    parser.add_argument("--skip", action="append", default=[], choices=("weights", "source", "owlv2"),
                        help="Leave one artifact out (repeatable)")
    args = parser.parse_args(argv)
    if "weights" not in args.skip:
        print("Verified local checkpoint:", provision_weights(args.output), flush=True)
    if "source" not in args.skip:
        print("Verified YOLOv7 source (%s):" % YOLOV7_LICENSE, provision_source(args.output), flush=True)
    if "owlv2" not in args.skip:
        print("Provisioning %s ..." % OWLV2["repo_id"], flush=True)
        print("Verified local checkpoint:", provision_model(args.output / OWLV2_DIRECTORY, OWLV2), flush=True)


if __name__ == "__main__":
    main()
