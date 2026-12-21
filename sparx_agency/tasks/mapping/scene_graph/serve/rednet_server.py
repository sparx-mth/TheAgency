"""Isolated ASCENT RGB-D service. Only the serving interpreter loads model code."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import resource
import sys
import threading
import time

from . import rednet_contract as wire
from .backends import _configure_runtime
from .provision_rednet import FILENAME, PLACES, STAIR_CLASS, TAXONOMY, read_places, read_receipt, verify_checkout, verify_weights


def _loader(repo):
    if any(name == "RedNet" or name.startswith("RedNet.") for name in sys.modules):
        raise ImportError("RedNet already loaded; use an isolated service")
    sys.path.insert(0, str(repo))
    try:
        from RedNet import RedNet_model, utils
    finally:
        sys.path.remove(str(repo))
    for module in (RedNet_model, utils):
        if Path(module.__file__).resolve() != repo / (module.__name__.replace(".", "/") + ".py"):
            raise ImportError("RedNet loader is not from the pinned tree")
    return RedNet_model


def build_rednet(args):
    approved = read_receipt(args.receipt)
    root = args.receipt.expanduser().parent
    path = root / FILENAME
    verify_weights(path, approved)
    repo = verify_checkout(root / "ascent")
    if args.device != "cpu" and (not re.fullmatch("cuda:[0-9]+", args.device) or not args.allow_shared_gpu):
        raise ValueError("RedNet CUDA requires explicit cuda:N and GPU sharing consent")
    _configure_runtime(args)
    import torch
    import torchvision
    if (torch.__version__.split("+")[0], torchvision.__version__.split("+")[0]) != ("2.1.0", "0.16.0"):
        raise ValueError("RedNet requires torch 2.1.0 and torchvision 0.16.0")
    device = torch.device(args.device)
    # This verified wrapper owns resize, normalization, softmax, threshold and one-based labels.
    model = _loader(repo).load_rednet(device, ckpt=str(path), resize=True, stabilize=False).float().eval()
    verify_weights(path, approved)

    def infer(rgb, depth):
        with torch.inference_mode():
            labels = model(torch.as_tensor(rgb.copy(), device=device)[None],
                           torch.as_tensor(depth.copy(), device=device)[None, :, :, None])
            return (labels[0] == STAIR_CLASS).cpu().numpy()

    meta = wire.metadata(approved)
    meta.update(torch=torch.__version__, torchvision=torchvision.__version__, threads=torch.get_num_threads(),
                allow_shared_gpu=args.allow_shared_gpu)
    return infer, meta


def build_places(root, device):
    approved = read_places(root)
    weights = root / PLACES
    verify_weights(weights, approved)
    labels = [line.split() for line in (root / TAXONOMY).read_text().splitlines()]
    if len(labels) != 365 or any(int(row[1]) != i or not row[0].startswith("/") for i, row in enumerate(labels)):
        raise ValueError("invalid Places365 label order")
    import torch
    from torchvision import models, transforms
    model = models.resnet50(weights=None, num_classes=365)
    state = torch.load(weights, map_location="cpu")["state_dict"]
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)
    model = model.to(device).float().eval()
    prepare = transforms.Compose([transforms.ToPILImage(), transforms.Resize((256, 256)),
                                  transforms.CenterCrop(224), transforms.ToTensor(),
                                  transforms.Normalize((.485, .456, .406), (.229, .224, .225))])

    def classify(rgb):
        with torch.inference_mode():
            indices = model(prepare(rgb)[None].to(device))[0].topk(5).indices.tolist()
            return [labels[i][0][3:] for i in indices]

    return classify, approved


class RedNetContext:
    def __init__(self, infer, device, metadata, scene=None):
        self.infer, self.scene = infer, scene
        self.identity = dict(model=FILENAME, device=device, metadata=metadata)
        self.lock = threading.Lock()
        self.frames = 0

    def respond(self, path, body):
        rgb, depth = wire.parse(body)
        started = time.perf_counter()
        result = {k: body[k] for k in wire.ECHO}
        with self.lock:
            if path == "/stairs":
                result["stairs_u8_b64"] = wire.encode_mask(self.infer(rgb, depth), depth.shape)
            elif path == "/scene" and self.scene is not None:
                result["top5"] = self.scene(rgb)
            else:
                raise ValueError("endpoint not enabled")
            self.frames += 1
            result.update(self.identity)
        return dict(result, ms=1000 * (time.perf_counter() - started),
                    peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send(self, data, status=200):
        encoded = json.dumps(data, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self):
        if self.path != "/health":
            self._send({"ok": False}, 404)
            return
        ctx = self.server.ctx
        with ctx.lock:
            health = dict(ctx.identity, ok=True, frames_served=ctx.frames)
        self._send(health)

    def do_POST(self):
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 4_000_000:
                self.close_connection = True
                raise ValueError("invalid content length")
            body = json.loads(self.rfile.read(size))
            result = self.server.ctx.respond(self.path, body)
        except ValueError as exc:
            self._send(dict(ok=False, error=str(exc)), 400)
        except (RuntimeError, OSError) as exc:
            self.log_error("inference error: %s", exc)
            self._send(dict(ok=False, error="inference error"), 500)
        else:
            self._send(result)


def _make_server(ctx, host, port):
    server = ThreadingHTTPServer((host, port), _Handler)
    server.daemon_threads = True
    server.ctx = ctx
    return server


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18117)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--allow-shared-gpu", action="store_true")
    parser.add_argument("--places365", action="store_true")
    args = parser.parse_args(argv)
    infer, meta = build_rednet(args)
    scene = None
    if args.places365:
        scene, meta["scene"] = build_places(args.receipt.expanduser().parent, args.device)
    with _make_server(RedNetContext(infer, args.device, meta, scene), args.host, args.port) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
