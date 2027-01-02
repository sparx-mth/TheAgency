"""Serve ASCENT's own model classes from as few processes as possible.

The release starts six servers in tmux, each with its own CUDA context, spread
over two GPUs. On one card that context overhead matters, so this loads the same classes, with the
same constructor defaults and payload handling, into one process and serves the
same routes. One thread per model keeps every model serial, as the release's
client lockfiles do, while different models run concurrently.

Run with the ASCENT checkout as the working directory:

    python -m ...ascent_official.host --port 13181 --models blip2itm,dfine
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np

# rednet and places365 are in-process models in the release; one shared copy saves their VRAM in every worker.
MODELS = ("qwen2_5", "blip2itm", "mobile_sam", "gdino", "ram", "dfine", "rednet", "places365")


def pack(array):
    """Lossless JSON form of an array."""
    array = np.ascontiguousarray(array)
    return {"dtype": array.dtype.str, "shape": array.shape, "data": base64.b64encode(array.tobytes()).decode()}


def unpack(payload):
    data = bytearray(base64.b64decode(payload["data"]))
    return np.frombuffer(data, dtype=payload["dtype"]).reshape(payload["shape"])


def keep_qwen_tables_on_cpu(model, candidates=256):
    """Move Qwen's token table and output head, 2.1 GiB, out of VRAM without changing what it answers.

    The table is a lookup. The head is only read for the last position, and generation is greedy, so only the
    winning token matters: an int8 copy ranks the vocabulary, then the best ``candidates`` and every token seen
    so far (the ones the repetition penalty rescales) are scored from the full-precision rows. All other logits
    are -inf. A plain float32 product reads four times the memory and was the slowest part of a step.
    """
    import torch

    seen = []

    class HostTable(torch.nn.Module):
        def __init__(self, weight):
            super().__init__()
            self.table = weight.detach().cpu()  # not a parameter, so model.device stays the GPU

        def forward(self, ids):
            host = ids.cpu()
            if host.shape[1] > 1:
                seen.clear()  # a new prompt
            seen.append(host.flatten())
            return torch.nn.functional.embedding(host, self.table).to(ids.device)

    class HostHead(torch.nn.Module):
        def __init__(self, weight):
            super().__init__()
            self.table = weight.detach().float().cpu()
            linear = torch.nn.Linear(self.table.shape[1], self.table.shape[0], bias=False)
            linear.weight.data = self.table
            self.ranker = torch.ao.quantization.quantize_dynamic(
                torch.nn.Sequential(linear), {torch.nn.Linear}, dtype=torch.qint8)

        def forward(self, hidden):
            last = hidden[:, -1].float().cpu()
            if last.shape[0] != 1:
                raise ValueError("The CPU head scores one sequence at a time")
            ids = torch.cat([self.ranker(last)[0].topk(candidates).indices, *seen]).unique()
            logits = torch.full((self.table.shape[0],), float("-inf"))
            logits[ids] = self.table[ids] @ last[0]
            return logits[None, None].to(hidden.dtype).to(hidden.device)

    model.set_input_embeddings(HostTable(model.get_input_embeddings().weight))
    model.lm_head = HostHead(model.lm_head.weight)
    torch.cuda.empty_cache()



def build(name, qwen_seed):
    """Return ``payload -> response`` for one route, as the release's server does."""
    from model_api.server_wrapper_out import bool_arr_to_str, str_to_image

    if name == "qwen2_5":
        from model_api.qwen25_out import QWen2_5
        model = QWen2_5(seed=qwen_seed)
        keep_qwen_tables_on_cpu(model.model)
        return lambda p: {"response": model.chat(p["txt"])}
    if name in ("rednet", "places365"):
        return build_policy_model(name)
    if name == "blip2itm":
        from model_api.blip2itm_out import BLIP2ITM
        model = BLIP2ITM()
        return lambda p: {"response": getattr(model, p.get("method", "cosine"))(str_to_image(p["image"]), p["txt"])}
    if name == "mobile_sam":
        from model_api.sam_out import MobileSAM
        model = MobileSAM(sam_checkpoint="pretrained_weights/mobile_sam.pt")
        return lambda p: {"cropped_mask": bool_arr_to_str(model.segment_bbox(str_to_image(p["image"]), p["bbox"]))}
    if name == "gdino":
        from model_api.grounding_dino_out import GroundingDINO
        model = GroundingDINO()
        return lambda p: model.predict(str_to_image(p["image"]), caption=p["caption"]).to_json()
    if name == "ram":
        from model_api.ram_out import RAM
        model = RAM()
        return lambda p: model.predict(str_to_image(p["image"]))
    from model_api.dfine_out import DFine
    model = DFine("third_party/D-FINE/configs/dfine/objects365/dfine_hgnetv2_x_obj2coco.yml",
                  "pretrained_weights/dfine_x_obj2coco.pth", device="cuda")
    return lambda p: model.predict(str_to_image(p["image"])).to_json()


def build_policy_model(name):
    import torch
    from ascent import utils

    device = torch.device("cuda")
    if name == "rednet":
        model = utils.load_rednet_model(model_path="pretrained_weights/rednet_semmap_mp3d_40.pth", device=device)

        def segment(p):
            rgb, depth = (torch.from_numpy(unpack(p[k])).to(device) for k in ("rgb", "depth"))
            with torch.no_grad():
                # The policy casts the class map to uint8 itself; doing it here moves a quarter of the bytes.
                return pack(model(rgb.float(), depth).cpu().numpy().astype(np.uint8))
        return segment
    model = utils.load_place365_model(arch="resnet50", device=device)

    def classify(p):
        with torch.no_grad():
            return pack(model(torch.from_numpy(unpack(p["image"])).to(device)).cpu().numpy())
    return classify


def main():
    import os
    import sys

    sys.path[:0] = [os.path.join(os.getcwd(), p) for p in (
        "", "third_party/GroundingDINO", "third_party/MobileSAM", "third_party/vlfm",
        "third_party/frontier_exploration", "third_party/depth_camera_filtering")]
    import torch
    from flask import Flask, jsonify, request

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    names = args.models.split(",")
    if set(names) - set(MODELS):
        raise SystemExit("Unknown model in --models: %s" % args.models)

    handlers = {}
    for name in names:
        # One long-lived thread per model: serial like the release, and cuDNN keeps its per-thread state.
        # On Flask's per-request threads a 1 ms ResNet-50 forward took 38 ms.
        handlers[name] = (build(name, args.seed), ThreadPoolExecutor(max_workers=1))
        print("loaded %s, %.0f MiB reserved" % (name, torch.cuda.memory_reserved() / 2**20), flush=True)
    # Qwen's set_seed makes cuDNN deterministic. In the release that stays inside Qwen's own server process.
    torch.backends.cudnn.deterministic = False

    app = Flask(__name__)
    stats = {name: {"calls": 0, "errors": 0, "busy_s": 0.0} for name in names}

    def run(name, payload):
        handler = handlers[name][0]
        start = time.monotonic()
        try:
            response = handler(payload)
        except torch.cuda.OutOfMemoryError:
            # Release the cache and retry once, then fail loudly.
            stats[name]["errors"] += 1
            torch.cuda.empty_cache()
            response = handler(payload)
        if name == "qwen2_5":
            torch.cuda.empty_cache()  # the long-prompt KV cache; the card has no room to keep it
        stats[name]["calls"] += 1
        stats[name]["busy_s"] += time.monotonic() - start
        return response

    @app.route("/health")
    def health():
        return jsonify({"models": names, "stats": stats,
                        "allocated_mib": torch.cuda.memory_allocated() / 2**20,
                        "reserved_mib": torch.cuda.memory_reserved() / 2**20})

    @app.route("/<name>", methods=["POST"])
    def serve(name):
        return jsonify(handlers[name][1].submit(run, name, request.json).result())

    import logging
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    print("serving %s on %d" % (args.models, args.port), flush=True)
    app.run(host="127.0.0.1", port=args.port, threaded=True)


if __name__ == "__main__":
    main()
