"""Selectable YOLO / grounded detection and BLIP-2 service; lazy model imports.

Threaded requests share one serialized detector. GET /health returns model,
device, classes, metadata and frames_served. POST /detect accepts JPEG bytes
and returns w, h, ms, detections, classes and metadata, captured atomically
with inference. Metadata identifies checkpoint bytes, configuration and
library versions. POST /set_classes changes the vocabulary explicitly.
POST /detect/recheck (backends that offer it: ``pigeon``) re-detects one class
on a frame at a caller-given threshold without changing the prompts in force.

Use --device cpu for a CPU detector while Habitat owns the rendering GPU.
The default is the local yolov8x-worldv2.pt checkpoint in the working directory.
A missing checkpoint or unavailable requested device fails at startup; there
is no checkpoint substitution or CPU fallback. --selftest needs no model.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import resource
import time
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from sparx_agency.core.common.types.perception import Detection2D
from sparx_agency.core.mapping.interfaces.detection_model import DetectionModel
from sparx_agency.tasks.mapping.scene_graph.serve.backends import (
    build_detector, refresh_vocabulary_metadata)
from sparx_agency.tasks.mapping.scene_graph.serve.detector_args import parse_args
from sparx_agency.tasks.mapping.scene_graph.serve.contract import (
    DetectionWire,
    decode_frame,
    detections_to_json,
)

_TAG = "[scene-graph-detect]"
_SCOPED_BACKENDS = ("yolo_world", "grounding_dino", "dfine", "closed_open", "pigeon", "ascent")


class _ServerContext:
    """Mutable state shared by the request handlers across server threads.

    ``lock`` serialises everything that touches the model -- inference and
    re-prompting -- because there is one detector on one GPU. The server is
    threaded so a second client is never refused; the lock is what keeps the
    model itself single-writer.
    """

    def __init__(self, detector: DetectionModel, model_name: str, device: str,
                 classes: Sequence[str], metadata: Optional[Dict[str, Any]] = None) -> None:
        self.detector = detector
        self.model_name = model_name
        self.device = device
        self.classes: List[str] = list(classes)
        self.active_classes = list(classes)
        self.metadata = dict(metadata or {})
        self.frames_served = 0
        self.lock = threading.Lock()


def _wire_from_core(dets: Sequence[Detection2D]) -> List[DetectionWire]:
    """Convert core :class:`Detection2D` results to wire dataclasses."""
    return [
        DetectionWire(
            cls=d.label,
            conf=float(d.score),
            xyxy=tuple(float(v) for v in d.bbox_xyxy),
        )
        for d in dets
    ]


class _DetectionHandler(BaseHTTPRequestHandler):
    """Request handler; the bound :class:`_ServerContext` is ``self.server.ctx``."""

    protocol_version = "HTTP/1.1"

    # ── plumbing ─────────────────────────────────────────────────────
    def log_message(self, fmt: str, *log_args: Any) -> None:
        print("%s %s" % (_TAG, fmt % log_args))

    def _send_json(self, obj: Dict[str, Any], status: int = 200) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", 0))
        return self.rfile.read(length) if length > 0 else b""

    # ── routes ───────────────────────────────────────────────────────
    def do_GET(self) -> None:  # noqa: N802 - http.server API
        if self.path != "/health":
            self._send_json({"ok": False, "error": "unknown path %s" % self.path}, 404)
            return
        ctx = self.server.ctx  # type: ignore[attr-defined]
        with ctx.lock:
            payload = {"ok": True, "model": ctx.model_name, "device": ctx.device,
                       "classes": list(ctx.classes), "metadata": dict(ctx.metadata),
                       "frames_served": ctx.frames_served, "scoped_prompts": ctx.metadata.get("backend") in _SCOPED_BACKENDS,
                       "recheck": hasattr(ctx.detector, "recheck")}
        self._send_json(payload)

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        try:
            if self.path in ("/detect", "/detect/scoped"):
                self._handle_detect()
            elif self.path == "/detect/recheck":
                self._handle_recheck()
            elif self.path == "/set_classes":
                self._handle_set_classes()
            else:
                self._send_json(
                    {"ok": False, "error": "unknown path %s" % self.path}, 404)
        except ValueError as exc:                      # bad request data
            self._send_json({"ok": False, "error": str(exc)}, 400)
        except Exception as exc:                       # inference/server fault
            print("%s ERROR %s: %s" % (_TAG, self.path, exc))
            self._send_json({"ok": False, "error": str(exc)}, 500)

    def _handle_detect(self) -> None:
        ctx = self.server.ctx  # type: ignore[attr-defined]
        body = self._read_body()
        ascent = ctx.metadata.get('backend') == 'ascent'
        decoded = decode_frame(body, ascent=ascent)
        rgb = decoded if ascent else np.ascontiguousarray(decoded[:, :, ::-1])
        t0 = time.perf_counter()
        with ctx.lock:
            classes = list(ctx.classes)
            scoped = self.path == "/detect/scoped"
            if scoped:
                if ctx.metadata.get("backend") not in _SCOPED_BACKENDS:
                    raise ValueError("This detector backend does not support request-scoped prediction")
                classes = json.loads(self.headers.get("X-Detection-Classes", "null"))
                if (not isinstance(classes, list) or not classes or
                        any(not isinstance(c, str) or c not in ctx.classes for c in classes)
                        or len(set(classes)) != len(classes)):
                    raise ValueError("Expected a nonempty, unique subset of the configured vocabulary")
            # The prompt selection, forward pass and class echo are one transaction. Another episode
            # (or a fixed-vocabulary client) cannot change the meaning of a class index mid-frame.
            if classes != ctx.active_classes:
                ctx.detector.set_prompts(classes)
                ctx.active_classes = list(classes)
            dets = ctx.detector.detect(rgb)
            default_classes = list(ctx.classes)
            metadata = dict(ctx.metadata)
            diagnostics = (deepcopy(ctx.detector.diagnostics())
                           if hasattr(ctx.detector, "diagnostics") else {})
            ctx.frames_served += 1
        self._send_json({
            "w": int(rgb.shape[1]), "h": int(rgb.shape[0]),
            "ms": float((time.perf_counter() - t0) * 1000.0),
            "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
            "classes": classes, "metadata": metadata,
            **({"server_classes": default_classes} if scoped else {}),
            "detections": detections_to_json(_wire_from_core(dets)),
            "diagnostics": diagnostics,
            "request_sha256": hashlib.sha256(body).hexdigest(),
        })

    def _handle_recheck(self) -> None:
        """One class re-detected on a stored frame at the caller's threshold (the ``pigeon`` backend's pre-STOP check).

        Headers: ``X-Detection-Classes`` (a JSON list of exactly one class of
        the vocabulary) and ``X-Detection-Threshold`` (a number in [0, 1]).
        The boxes come back as unrounded pixels (fraction times frame size)
        and the prompts in force for ``/detect`` are not changed.
        """
        ctx = self.server.ctx  # type: ignore[attr-defined]
        body = self._read_body()
        bgr = decode_frame(body)
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        height, width = int(bgr.shape[0]), int(bgr.shape[1])
        classes = json.loads(self.headers.get("X-Detection-Classes", "null"))
        try:
            threshold = float(self.headers.get("X-Detection-Threshold", ""))
        except ValueError:
            raise ValueError("Expected X-Detection-Threshold, a number in [0, 1]")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("Expected X-Detection-Threshold, a number in [0, 1]")
        t0 = time.perf_counter()
        with ctx.lock:
            if not hasattr(ctx.detector, "recheck"):
                raise ValueError("This detector backend offers no recheck")
            if (not isinstance(classes, list) or len(classes) != 1 or not isinstance(classes[0], str)
                    or classes[0] not in ctx.classes):
                raise ValueError("Expected exactly one class of the configured vocabulary")
            found = ctx.detector.recheck(rgb, classes[0], threshold)
            default_classes, metadata = list(ctx.classes), dict(ctx.metadata)
        wires = [DetectionWire(cls=d.label, conf=float(d.score),
                               xyxy=(d.xyxy[0] * width, d.xyxy[1] * height, d.xyxy[2] * width, d.xyxy[3] * height))
                 for d in found]
        self._send_json({
            "w": width, "h": height, "ms": float((time.perf_counter() - t0) * 1000.0),
            "classes": classes, "threshold": threshold, "metadata": metadata, "server_classes": default_classes,
            "detections": detections_to_json(wires), "request_sha256": hashlib.sha256(body).hexdigest(),
        })

    def _handle_set_classes(self) -> None:
        ctx = self.server.ctx  # type: ignore[attr-defined]
        try:
            body = json.loads(self._read_body().decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("set_classes body is not JSON: %s" % exc)
        classes = body.get("classes") if isinstance(body, dict) else None
        if not isinstance(classes, list) or not classes:
            raise ValueError('set_classes expects {"classes": [<non-empty list>]}')
        cleaned = [str(c).strip() for c in classes if str(c).strip()]
        if not cleaned:
            raise ValueError("set_classes: every class string was empty")
        with ctx.lock:                                 # never mid-detect
            ctx.detector.set_prompts(cleaned)          # re-prompts a loaded model
            ctx.classes = cleaned
            ctx.active_classes = list(cleaned)
            ctx.metadata = refresh_vocabulary_metadata(ctx.detector, ctx.metadata)
        print("%s vocabulary set to %d classes" % (_TAG, len(cleaned)))
        self._send_json({"ok": True, "classes": cleaned})


def _make_server(ctx: _ServerContext, host: str, port: int) -> ThreadingHTTPServer:
    """Threaded connections, serialized inference, one detector instance."""
    server = ThreadingHTTPServer((host, port), _DetectionHandler)
    server.daemon_threads = True
    server.ctx = ctx  # type: ignore[attr-defined]
    return server


# ── startup (the torch-touching side; all heavy imports live in here) ────────
def _build_real_detector(args: argparse.Namespace):
    """Fail at startup, rather than serving a substituted or half-loaded model."""
    print("%s warm-loading %s on %s ..." % (_TAG, args.backend, args.device))
    try:
        result = build_detector(args, _parse_classes(args.classes))
    except Exception as exc:
        raise SystemExit("%s [fatal] %s: %s" % (_TAG, args.backend, exc)) from exc
    print("%s model ready" % _TAG)
    return result


def _parse_classes(spec: str) -> List[str]:
    """Split the ``--classes`` comma list; empty spec means the default vocab."""
    classes = [c.strip() for c in spec.split(",") if c.strip()]
    if not classes:
        raise SystemExit("%s [fatal] --classes parsed to an empty list" % _TAG)
    return classes




def main() -> None:
    args = parse_args()
    if args.selftest:
        from sparx_agency.tasks.mapping.scene_graph.serve.selftest import run_selftest
        run_selftest()
        return
    detector, metadata = _build_real_detector(args)
    ctx = _ServerContext(detector, model_name=Path(args.model).name,
                         device=args.device, classes=_parse_classes(args.classes),
                         metadata=metadata)
    server = _make_server(ctx, args.host, args.port)
    print("%s serving on %s:%d  conf>=%.2f  vocab=%d"
          % (_TAG, args.host, args.port, args.conf, len(ctx.classes)))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("%s shutting down" % _TAG)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
