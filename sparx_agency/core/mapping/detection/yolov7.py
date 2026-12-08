"""YOLOv7-E6E closed-set COCO detector, loaded and run the way PIGEON runs it (ROS-free).

A :class:`~sparx_agency.core.mapping.interfaces.detection_model.DetectionModel`
that reproduces ``pigeon/models/yolov7.py`` of ``pechpo/pigeon`` at ``4640ab7``
(the wrapper it inherited from VLFM) call for call:

* the checkpoint is loaded by the YOLOv7 authors' own ``attempt_load`` and
  wrapped in their ``TracedModel``, half precision on CUDA;
* a frame is squeezed to ``imgsz`` x ``int(0.7 * imgsz)`` (640 x 448) with
  ``INTER_AREA`` whatever its own shape, letterboxed, and run;
* class-aware NMS at the configured confidence and IoU;
* boxes are mapped back with ``scale_coords`` and divided by the frame size.

That last step is kept exactly as upstream has it, and it is not a faithful
inverse: ``scale_coords`` assumes an aspect-preserving letterbox, while the
squeeze is not one. On a 640 x 480 frame the heights are right and every box
is stretched about 7 % sideways around the image centre (up to ~23 px at the
border). Correcting it would no longer be PIGEON's detector.

The YOLOv7 source tree is **GPL-3.0** and is not part of this repository:
it is imported at run time from ``Yolov7Config.repo_path``
(``serve/provision_pigeon.py`` checks out the pinned commit) and none of it
is copied here. Its packages are the top-level names ``models`` and
``utils``, so a process that already imported another package under either
name cannot load this backend, and says so.

The checkpoint is a pickled module, so loading it executes it. Pin
``model_sha256`` (the ``pigeon`` preset does) and nothing else is unpickled.

``torch`` and the source tree are imported lazily, on the first use, so this
module imports in a GPU-free Python 3.8 environment.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence

import numpy as np

from sparx_agency.core.common.types.perception import Detection2D
from sparx_agency.core.mapping.detection.normalized_detection import (
    NormalizedDetection, normalized, to_detection2d)
from sparx_agency.core.mapping.detection.pigeon_classes import COCO_CLASSES
from sparx_agency.core.mapping.interfaces.detection_model import DetectionModel

_VALID_DTYPES = ("float16", "float32")
#: Upstream's input height as a share of its width (``pigeon/models/yolov7.py`` line 71).
_HEIGHT_RATIO = 0.7
#: The YOLOv7 source tree's packages, imported under these top-level names.
_SOURCE_PACKAGES = ("models", "utils")
_SOURCE_MODULES = ("models.experimental", "models.yolo", "utils.datasets", "utils.general", "utils.torch_utils")


@dataclass(frozen=True)
class Yolov7Config:
    """Configuration of :class:`Yolov7Detector`; the defaults are PIGEON's.

    Attributes:
        model_path: The ``yolov7-e6e.pt`` release checkpoint.
        repo_path: A checkout of ``WongKinYiu/yolov7``, the code that loads it.
        device: Torch device string; no fallback to another device.
        conf_thresh: NMS confidence threshold (upstream 0.25).
        iou_thresh: NMS IoU threshold, per class (upstream 0.45).
        imgsz: Network input width (upstream 640).
        dtype: ``float16`` on CUDA as upstream; ``float32`` is required on CPU.
        model_sha256: When set, the checkpoint must hash to it before it is
            unpickled.
    """

    model_path: str = "yolov7-e6e.pt"
    repo_path: str = "yolov7"
    device: str = "cuda:0"
    conf_thresh: float = 0.25
    iou_thresh: float = 0.45
    imgsz: int = 640
    dtype: str = "float16"
    model_sha256: Optional[str] = None

    def __post_init__(self) -> None:
        for name in ("model_path", "repo_path", "device"):
            if not str(getattr(self, name)).strip():
                raise ValueError("Yolov7Config.%s must be set" % name)
        for name in ("conf_thresh", "iou_thresh"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError("%s must be in [0, 1], got %r" % (name, value))
        if type(self.imgsz) is not int or self.imgsz <= 0:
            raise ValueError("imgsz must be a positive integer, got %r" % (self.imgsz,))
        if self.dtype not in _VALID_DTYPES:
            raise ValueError("dtype must be one of %s, got %r" % (_VALID_DTYPES, self.dtype))
        if self.device == "cpu" and self.dtype != "float32":
            raise ValueError("CPU YOLOv7 requires float32; no implicit dtype fallback")
        if self.model_sha256 is not None and len(str(self.model_sha256)) != 64:
            raise ValueError("model_sha256 must be a 64-character SHA-256 digest")


class Yolov7Detector(DetectionModel):
    """PIGEON's YOLOv7 wrapper behind the shared detector interface.

    ``set_prompts`` names the COCO classes to keep; a detection is kept when
    its class name *contains* one of them, upstream's rule
    (``pigeon/eval/gpu_manager.py`` lines 178-191), and carries the COCO name.
    """

    def __init__(self, config: Optional[Yolov7Config] = None) -> None:
        self.cfg = config or Yolov7Config()
        self._prompts: List[str] = []
        self._runtime = None

    @property
    def prompts(self) -> List[str]:
        return list(self._prompts)

    def set_prompts(self, prompts: Sequence[str]) -> None:
        cleaned = [str(p).strip() for p in prompts if str(p).strip()]
        if not cleaned:
            raise ValueError("set_prompts requires at least one non-empty prompt")
        self._prompts = cleaned

    def warmup(self) -> None:
        self._ensure_model()
        if self._prompts:
            self.predict(np.zeros((480, 640, 3), dtype=np.uint8))

    def detect(self, rgb: np.ndarray) -> List[Detection2D]:
        """The kept detections with upstream's pixel boxes, in NMS order (best score first)."""
        height, width = np.asarray(rgb).shape[:2]
        boxes = (to_detection2d(detection, width, height) for detection in self.predict(rgb))
        return [box for box in boxes if box is not None]

    def predict(self, rgb: np.ndarray) -> List[NormalizedDetection]:
        """Upstream's ``YOLOv7.predict`` and class filter: boxes as fractions of the frame, in NMS order."""
        if not self._prompts:
            raise RuntimeError("set_prompts() must be called before detect()")
        image = np.asarray(rgb)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or min(image.shape[:2]) == 0:
            raise ValueError("YOLOv7 expects non-empty HxWx3 uint8 RGB, got shape %s dtype %s"
                             % (image.shape, image.dtype))
        runtime = self._ensure_model()
        import cv2
        import torch

        size = runtime.image_size
        frame = cv2.resize(image, (size, int(size * _HEIGHT_RATIO)), interpolation=cv2.INTER_AREA)
        frame = runtime.letterbox(frame, new_shape=size)[0]
        tensor = torch.from_numpy(np.ascontiguousarray(frame.transpose(2, 0, 1))).to(runtime.device)
        tensor = tensor.half() if runtime.half else tensor.float()
        tensor /= 255.0
        tensor = tensor.unsqueeze(0)
        with torch.inference_mode():
            pred = runtime.model(tensor)[0]
            pred = runtime.non_max_suppression(pred, self.cfg.conf_thresh, self.cfg.iou_thresh,
                                               classes=None, agnostic=False)[0]
            pred[:, :4] = runtime.scale_coords(tensor.shape[2:], pred[:, :4], image.shape).round()
            pred[:, 0] /= image.shape[1]
            pred[:, 1] /= image.shape[0]
            pred[:, 2] /= image.shape[1]
            pred[:, 3] /= image.shape[0]
        boxes = pred[:, :4].detach().cpu().numpy().tolist()
        scores = pred[:, 4].detach().cpu().numpy().tolist()
        names = [COCO_CLASSES[int(index)] for index in pred[:, 5]]
        wanted = [prompt.lower() for prompt in self._prompts]
        return [normalized(name, score, box) for box, score, name in zip(boxes, scores, names)
                if any(prompt in name.lower() for prompt in wanted)]

    def preprocessing(self) -> Dict[str, object]:
        return {"input": "RGB uint8 HWC -> cv2 INTER_AREA to %dx%d -> YOLOv7 letterbox"
                         % (self.cfg.imgsz, int(self.cfg.imgsz * _HEIGHT_RATIO)),
                "nms": "class-aware, conf %.2f, IoU %.2f" % (self.cfg.conf_thresh, self.cfg.iou_thresh),
                "boxes": "scale_coords against the original frame (upstream's mapping), then the frame's fractions",
                "closed_set": "COCO-80 (YOLOv7)", "class_filter": "COCO name contains a prompt",
                "model": "attempt_load -> TracedModel, %s" % self.cfg.dtype}

    # -- loading -----------------------------------------------------------------------------------------------
    def _ensure_model(self):
        if self._runtime is not None:
            return self._runtime
        weights = Path(self.cfg.model_path).expanduser().resolve()
        repo = Path(self.cfg.repo_path).expanduser().resolve()
        if not weights.is_file():
            raise FileNotFoundError("YOLOv7 checkpoint missing: %s (no download; see serve/provision_pigeon.py)"
                                    % weights)
        if not all((repo / (name.replace(".", "/") + ".py")).is_file() for name in _SOURCE_MODULES):
            raise FileNotFoundError("YOLOv7 source tree missing or incomplete: %s (see serve/provision_pigeon.py)"
                                    % repo)
        if self.cfg.model_sha256 is not None and _sha256(weights) != self.cfg.model_sha256:
            raise ValueError("YOLOv7 checkpoint does not match its pinned SHA-256 and is not unpickled: %s" % weights)
        try:
            import torch
        except ImportError as exc:
            raise ImportError("YOLOv7 needs the separate detector environment; see serve/README.md") from exc
        if self.cfg.device != "cpu" and not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA is unavailable; no CPU fallback")
        source = _import_source(repo)
        device = torch.device(self.cfg.device)
        # Upstream's loader, minus its two side effects: a GitHub lookup for a "missing" file (it lower-cases the
        # path first) and torch's refusal, since 2.6, to unpickle a module without being told to.
        with _swapped(source.experimental, "attempt_download", lambda *args, **kwargs: None), \
                _swapped(source.experimental, "torch", _FullUnpickle(torch)):
            model = source.experimental.attempt_load(str(weights), map_location=device)
        if len(model.names) != len(COCO_CLASSES):
            raise ValueError("Expected a COCO-80 YOLOv7 checkpoint, got %d classes" % len(model.names))
        image_size = source.general.check_img_size(self.cfg.imgsz, s=int(model.stride.max()))
        with _scratch_directory():                      # TracedModel saves ``traced_model.pt`` into the cwd
            model = source.torch_utils.TracedModel(model, device, image_size)
        half = self.cfg.dtype == "float16"
        if half:
            model.half()
        self._runtime = SimpleNamespace(
            model=model, device=device, half=half, image_size=int(image_size), letterbox=source.datasets.letterbox,
            non_max_suppression=source.general.non_max_suppression, scale_coords=source.general.scale_coords)
        return self._runtime


class _FullUnpickle:
    """``torch`` as upstream's loader sees it: ``load`` unpickles the whole module, as the checkpoint requires."""

    def __init__(self, torch) -> None:
        self._torch = torch

    def __getattr__(self, name):
        return getattr(self._torch, name)

    def load(self, *args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return self._torch.load(*args, **kwargs)


@contextlib.contextmanager
def _swapped(owner, name: str, value):
    """``owner.name`` is ``value`` inside the block and what it was after it."""
    previous = getattr(owner, name)
    setattr(owner, name, value)
    try:
        yield
    finally:
        setattr(owner, name, previous)


@contextlib.contextmanager
def _scratch_directory():
    """A throwaway working directory for the block. Process-wide: models are loaded before requests are served."""
    previous = os.getcwd()
    with tempfile.TemporaryDirectory(prefix="yolov7-trace-") as scratch:
        os.chdir(scratch)
        try:
            yield
        finally:
            os.chdir(previous)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _module_root(module) -> Path:
    locations = list(getattr(module, "__path__", ())) or [getattr(module, "__file__", None) or ""]
    return Path(locations[0]).resolve()


def _import_source(repo: Path):
    """The YOLOv7 modules upstream's wrapper uses, imported from ``repo`` and from nowhere else."""
    for name in _SOURCE_PACKAGES:
        loaded = sys.modules.get(name)
        if loaded is not None and repo not in _module_root(loaded).parents:
            raise ImportError("Another top-level package %r is already imported (%s); the YOLOv7 source tree needs "
                              "that name. Run this detector in its own process." % (name, _module_root(loaded)))
    root = str(repo)
    sys.path.insert(0, root)
    try:
        # Plain imports, in ``_SOURCE_MODULES``' order: the scan that keeps ``core`` off the simulator cannot follow a computed one.
        import models.experimental as experimental
        import models.yolo as yolo
        import utils.datasets as datasets
        import utils.general as general
        import utils.torch_utils as torch_utils
    except ImportError as exc:
        raise ImportError("The YOLOv7 source tree could not be imported; install its requirements "
                          "(serve/requirements-pigeon.txt): %s" % exc) from exc
    finally:
        sys.path.remove(root)
    modules = dict(zip(_SOURCE_MODULES, (experimental, yolo, datasets, general, torch_utils)))
    for name, module in modules.items():
        if repo not in _module_root(module).parents:
            raise ImportError("%s was imported from %s, not from %s" % (name, _module_root(module), root))
    return SimpleNamespace(experimental=modules["models.experimental"], datasets=modules["utils.datasets"],
                           general=modules["utils.general"], torch_utils=modules["utils.torch_utils"])
