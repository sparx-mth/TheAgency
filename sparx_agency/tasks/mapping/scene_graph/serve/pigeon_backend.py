"""The ``pigeon`` backend of the detection service: its configuration from the settings, and what identifies it.

Kept beside ``backends.py`` rather than in it: three artifacts make this
detector (the YOLOv7-E6E checkpoint, the YOLOv7 source tree that alone can
load it, and the OWLv2 snapshot), and all three go into the identity a client
pins for a run. The source tree is code, not weights, so it is identified by
the hashes of the Python files the backend imports from it.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from sparx_agency.tasks.common.model_registry.download.verify import sha256_of

#: The packages of the YOLOv7 source tree the backend imports (``core/mapping/detection/yolov7.py``).
_SOURCE_PACKAGES = ("models", "utils")


def pigeon_config(args):
    """The detector's configuration: both branches on one device and precision, PIGEON's gates from the settings."""
    from sparx_agency.core.mapping.detection.owlv2 import Owlv2Config
    from sparx_agency.core.mapping.detection.pigeon import PigeonDetectorConfig
    from sparx_agency.core.mapping.detection.yolov7 import Yolov7Config

    return PigeonDetectorConfig(
        yolov7=Yolov7Config(model_path=args.yolov7_model, repo_path=args.yolov7_repo, device=args.device,
                            conf_thresh=args.conf, iou_thresh=args.iou, imgsz=args.imgsz, dtype=args.dtype,
                            model_sha256=args.yolov7_sha256),
        owlv2=Owlv2Config(model_path=args.owlv2_model, device=args.device, conf_thresh=args.owlv2_conf,
                          dtype=args.dtype),
        multi_floor=args.pigeon_multi_floor, target_gate=args.pigeon_target_gate,
        stairs_gate=args.pigeon_stairs_gate)


def source_tree_identity(repository):
    """Hashes of the Python files of the YOLOv7 checkout's imported packages, and its provisioning record."""
    root = Path(repository).expanduser()
    files = sorted(path for package in _SOURCE_PACKAGES for path in (root / package).glob("*.py"))
    if not files:
        raise FileNotFoundError("YOLOv7 source tree missing: %s (see provision_pigeon.py)" % root)
    manifest = {str(path.relative_to(root)): sha256_of(path) for path in files}
    record = root.with_name(root.name + ".source.json")
    return {"checkpoint_sha256": hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
            "checkpoint_files": manifest,
            "checkpoint_source": (json.loads(record.read_text()) if record.is_file() else
                                  {"kind": "local checkout", "commit": "unverified"})}


def pigeon_identity(args, checkpoint_identity):
    """One digest over the checkpoint, the code that loads it and the OWLv2 snapshot; ``checkpoint_identity`` is the service's."""
    components = {"yolov7": checkpoint_identity(args.yolov7_model),
                  "yolov7_source": source_tree_identity(args.yolov7_repo),
                  "owlv2": checkpoint_identity(args.owlv2_model)}
    digest = hashlib.sha256(json.dumps(components, sort_keys=True).encode()).hexdigest()
    return {"checkpoint_sha256": digest, "components": components,
            "checkpoint_files": {name + "/" + file: value for name, info in components.items()
                                 for file, value in info["checkpoint_files"].items()}}
