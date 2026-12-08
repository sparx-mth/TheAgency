"""Smoke test of the PIGEON perception chain over the live services: detect -> segment -> mask filter.

One target class per frame, the way the PIGEON closing asks
(``/detect/scoped`` through the benchmark's own
:class:`~sparx_agency.tasks.planning.objnav_benchmark_runtime.services.http_detector.HttpDetector`),
the returned boxes to the segmentation service
(:class:`~...services.http_segmenter.HttpSegmenter`), and each mask through
the object memory's own filter (``pointcloud_fusion.extraction``: 5 erosions,
at least 100 pixels, at least 100 of them and a quarter inside the trusted
depth range). It runs where the policy runs -- no torch -- against services
started from ``configs/pigeon_mp3d.json`` and ``segmentation_server.py``:

    python -m sparx_agency.tasks.mapping.scene_graph.serve.smoke_pigeon \\
        --frames frames.npz --detector-url http://127.0.0.1:18100 --segmenter-url http://127.0.0.1:18101

``frames.npz`` holds ``rgb`` ``(N, H, W, 3)`` uint8, optionally ``depth_m``
``(N, H, W)`` float32 metres (NaN or inf where there is no reading; without
it the depth-range part of the filter is skipped), and ``meta``, a JSON
string with ``frames`` (one ``{"category": ...}`` per frame) and
``max_depth_m`` / ``min_depth_m``. A plumbing check, never a benchmark result.
"""
from __future__ import annotations

import argparse
import collections
import json
from typing import Any, Dict

import numpy as np

from sparx_agency.core.mapping.detection.pigeon_classes import detector_class
from sparx_agency.core.mapping.objects.pointcloud_fusion.extraction import depth_supported, erode
from sparx_agency.core.mapping.objects.pointcloud_fusion.settings import FusionSettings
from sparx_agency.tasks.planning.objnav_benchmark_runtime.services.http_detector import HttpDetector
from sparx_agency.tasks.planning.objnav_benchmark_runtime.services.http_segmenter import HttpSegmenter


def _in_range(depth, meta, settings):
    """The pixels inside the trusted depth range, as ``closing/pigeon_frame.frame_cloud`` marks them."""
    low, high = float(meta["min_depth_m"]), float(meta["max_depth_m"])
    measured = np.isfinite(depth) & (depth > low) & (depth < high)
    return measured & (depth <= settings.out_of_range_fraction * high)


def run_smoke(args) -> Dict[str, Any]:
    """Run the chain over the requested frames; returns the record ``main`` prints and writes."""
    data = np.load(args.frames)
    rgb, meta = data["rgb"], json.loads(str(data["meta"]))
    depth = data["depth_m"] if "depth_m" in data.files else None
    settings = FusionSettings()
    probe = HttpDetector(args.detector_url, (), timeout_s=args.timeout)
    health = probe.session.get(probe.url + "/health", timeout=args.timeout).json()
    vocabulary = tuple(health["classes"])
    detector = HttpDetector(args.detector_url, vocabulary, timeout_s=args.timeout, expected_backend="pigeon",
                            episode_scoped=True)
    identity = detector.health()
    segmenter = HttpSegmenter(args.segmenter_url, timeout_s=args.timeout)
    segmenter_identity = segmenter.health()
    indices = args.frame or list(range(len(rgb)))
    rows, totals, timings = [], collections.Counter(), collections.defaultdict(list)
    for index in indices:
        category = meta["frames"][index]["category"]
        prompt = detector_class(category) if detector_class(category) in vocabulary else category
        detector.set_episode_prompts((prompt,))
        detections = detector.detect(rgb[index])
        timings["detector_ms"].append(float(detector.last_inference_ms))
        masks = segmenter.segment(rgb[index], [d.xyxy for d in detections]) if detections else []
        if detections:
            timings["segmenter_ms"].append(float(segmenter.last_inference_ms))
        in_range = None if depth is None else _in_range(depth[index], meta, settings)
        boxes = []
        for detection, mask in zip(detections, masks):
            if mask.dtype != bool or mask.shape != rgb[index].shape[:2]:
                raise AssertionError("mask is not a boolean HxW array: %s %s" % (mask.dtype, mask.shape))
            eroded = erode(mask, settings.erosion_iterations)
            trusted = eroded if in_range is None else depth_supported(eroded, in_range, settings)
            if in_range is None and int(eroded.sum()) < settings.min_in_range_pixels:
                trusted = None
            totals["masks_kept" if trusted is not None else "masks_dropped"] += 1
            boxes.append({"class": detection.cls, "score": round(float(detection.conf), 4),
                          "xyxy": [int(v) for v in detection.xyxy], "mask_px": int(mask.sum()),
                          "eroded_px": int(eroded.sum()), "kept_px": None if trusted is None else int(trusted.sum())})
        totals["frames"] += 1
        totals["detections"] += len(detections)
        totals["frames_with_detections"] += bool(detections)
        rows.append({"frame": int(index), "category": category, "prompt": prompt, "boxes": boxes,
                     "diagnostics": {k: v for k, v in detector.last_diagnostics.items() if k != "request_sha256"}})
    metadata = identity["metadata"]
    return {"smoke": "pigeon detect -> segment -> mask filter", "benchmark_result": False,
            "detector": {"backend": metadata["backend"], "model": identity["model"], "device": identity["device"],
                         "checkpoint_sha256": metadata["checkpoint_sha256"], "packages": metadata["packages"],
                         "config": metadata["detector_config"], "vocabulary": list(vocabulary)},
            "segmenter": {"model": segmenter_identity["model"], "device": segmenter_identity["device"],
                          "checkpoint_sha256": segmenter_identity["metadata"]["checkpoint_sha256"]},
            "filter": {"erosion_iterations": settings.erosion_iterations, "min_pixels": settings.min_in_range_pixels,
                       "min_in_range_ratio": settings.min_in_range_ratio,
                       "out_of_range_fraction": settings.out_of_range_fraction, "depth": depth is not None},
            "totals": dict(totals), "median_ms": {k: float(np.median(v)) for k, v in timings.items()}, "frames": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", required=True, help="npz of frames (see the module docstring)")
    parser.add_argument("--detector-url", required=True)
    parser.add_argument("--segmenter-url", required=True)
    parser.add_argument("--frame", type=int, action="append", help="Frame index to run (repeatable; default all)")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--output", help="Write the full JSON record here")
    args = parser.parse_args()
    record = run_smoke(args)
    if args.output:
        with open(args.output, "w") as handle:
            json.dump(record, handle, indent=1)
    print(json.dumps({k: v for k, v in record.items() if k != "frames"}, indent=1))
    for row in record["frames"]:
        if row["boxes"]:
            print("frame %3d %-18s %s" % (row["frame"], row["prompt"], json.dumps(row["boxes"])))


if __name__ == "__main__":
    main()
