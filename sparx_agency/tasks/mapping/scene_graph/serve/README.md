# Selectable open-vocabulary detector service

**YOLO-World X-v2 (`yolov8x-worldv2.pt`) is the default**, selected by the user
after the development comparison. `--backend llmdet` selects
the official pretrained **LLMDet Swin-L**, not a newly trained detector. Both
implement the same RGB → `Detection2D` interface and the existing JPEG HTTP
contract. No navigation, frontier, camera-control or STOP algorithm is replaced.
YOLO S/L remain explicit checkpoint overrides. The default change does not
change confidence thresholds or add fusion/reasoning from the reviewed papers.

For ObjectNav `--agent rpt`, YOLO-World and standalone Grounding DINO expose `POST /detect/scoped`:
the JPEG body is unchanged, and `X-Detection-Classes` is a JSON list drawn
from the server's configured classes. Prompt selection, inference and the
class echo are serialized together, so parallel episodes cannot exchange
class indices. `/health` advertises `scoped_prompts` and the stable server
vocabulary; `/detect` still predicts the whole configured vocabulary for
`--agent rpt_room_llm`. Use each comparison arm's `--print-vocabulary`.

## Optional grounded visual verification

The [Grounding DINO + BLIP-2 runbook](GROUNDED_VLM.md) adds `grounded_vlm`
(DINO + BLIP-2, no YOLO) and `hybrid` (all three), with one `backend` field in
[`configs/gibson_perception.json`](configs/gibson_perception.json). That file, the
no-config default above and every Gibson entrypoint's `--detector-backend` all
select `yolo_world`: YOLO only is the object-detection pipeline for now, and the
VLM modes are opt-in until their stair verification is revisited.
Grounding DINO Base and BLIP-2 FLAN-T5 XL use pinned, verified local snapshots.
Verification is experimental, defaults to all classes and never replaces depth,
floor-transition or multi-view safety checks. Its evidence is recorded per frame.

## Selection review — 2026-09-15

Here *open vocabulary* means localizing category names supplied as text. Unknown
object discovery, closed-set detection and single referring-expression grounding
are not interchangeable evidence. There is no defensible universal SOTA winner.

| Candidate / primary source | Relevant evidence (authors' results, not ours) | Availability, cost and suitability |
|---|---|---|
| [SAM 3](https://arxiv.org/abs/2511.16719), [official code](https://github.com/facebookresearch/sam3) | Revised paper Table 1: LVIS **53.6 box AP**, COCO **56.4**, very strong concept discrimination/negative examples. SA-Co concept F1 is NOT LVIS AP. | Released 860M-parameter checkpoint, but [manual access gate](https://huggingface.co/facebook/sam3) returned HTTP 401 here. Approximately 3.44 GB FP32 parameters alone, not total VRAM. Authors report **30 ms/image on H200**, not on this laptop or for 54 independent category prompts. Custom [SAM license](https://github.com/facebookresearch/sam3/blob/main/LICENSE), including redistribution and restricted-end-use terms; not Apache. Needs approved checkpoint access before it can be evaluated here. |
| [SAM 3.1](https://github.com/facebookresearch/sam3/blob/main/RELEASE_SAM3p1.md), March 2026 | Object Multiplex improves **video multi-object tracking**; ~7× at 128 objects on H100. | Not evidence of a 7× still-image category detector or improved ObjectNav accuracy. Same gated checkpoint family. Official runtime requires Python ≥3.12, PyTorch ≥2.7, CUDA ≥12.6. No verified 8 GB full-vocabulary memory figure. |
| [DINO-X Pro](https://github.com/IDEA-Research/DINO-X-API), [paper](https://arxiv.org/abs/2411.14347) | LVIS minival **59.8 AP / 63.3 rare**, full val **52.4 / 56.5 rare**; COCO **56.0**. Grounding DINO 1.5/1.6 Pro are older API alternatives. | Official repository supplies API examples, **not these Pro weights**. Apache example code does not license hosted weights. Requires DeepDataSpace access/token, quotas and remote image transfer; service latency and local VRAM not established. No paid calls or data uploads were made. |
| [WeDetect-L](https://github.com/WeChatCV/WeDetect), [paper](https://arxiv.org/abs/2512.12309), CVPR 2026 | Table 1: LVIS minival **55.0 / 51.1 rare**, full val **49.4 / 43.3 rare**; COCO **54.5**. 490M vision parameters, 1280² input, reported **6 FPS** (hardware not specified in that table). | Public [weights](https://huggingface.co/fushh7/WeDetect), GPLv3 code **and weights**, official standalone PyTorch deployment available June 2026. ~1.96 GB FP32 vision parameters alone, plus text tower/activations. **Released detector requires Chinese class names**. Stronger published LVIS result than LLMDet, but not demonstrated with our arbitrary English vocabulary. An audited translation/prompt-mapping evaluation remains necessary; English was not silently sent to this model. |
| **[LLMDet-L](https://github.com/iSEE-Laboratory/LLMDet), [paper](https://arxiv.org/abs/2501.18954)** | Official model zoo: LVIS minival **51.1 / 45.1 rare**, full val **42.0 / 31.6 rare**; chunk-80 protocol **52.4 / 44.3**, **43.2 / 32.8** respectively. | Public official [Transformers checkpoint](https://huggingface.co/iSEE-Laboratory/llmdet_large), Apache-2.0 code/weights. ~343M parameters / 1.37 GB FP32 parameter storage; actual peak is larger. No authoritative latency for this HF implementation/host: measured locally below. Native English, exact category scoring, offline CPU support. **Selected runnable candidate**, not claimed superior to SAM 3 or WeDetect on their protocols. |
| [OWLv2-L](https://github.com/google-research/scenic/tree/main/scenic/projects/owl_vit) | Official README highlights **44.6 LVIS rare AP**. Self-training, LVIS-base fine-tuning and weight-ensemble checkpoints have different results and supervision. | Apache-2.0 code/weights; Transformers implementation available. Strong rare-category option. Do not call LVIS-base+ensemble evaluation fully unseen-category training. Latency plots precompute text and use particular checkpoints/resolutions; no measured host latency here. |
| [YOLOE](https://github.com/THU-MIG/yoloe), ICCV 2025 | Text-prompt YOLOE-v8-S: **27.9 fixed AP / 22.3 rare** on LVIS minival. Published +3.5 AP over Worldv2-S with Objects365+GoldG training. | Released weights; Ultralytics-derived AGPL/commercial licensing must be reviewed. **305.8 FPS** is T4 **TensorRT**, not PyTorch HTTP latency. Credible efficient upgrade, not the strongest accuracy candidate. |
| [YOLO-World](https://github.com/AILab-CVC/YOLO-World) / [Ultralytics implementation](https://docs.ultralytics.com/models/yolo-world/) | Existing `yolov8s-worldv2.pt` baseline; larger L did not establish a navigation gain in the five previously inspected Gibson development episodes. | Current Ultralytics implementation/weights have AGPL-3.0/commercial terms. Preserve explicit S/L checkpoint identity; do not equate all paper YOLO-World variants with the Ultralytics v2 release. This pipeline's actual CPU baseline is measured, not inferred from TensorRT FPS. |
| [NVIDIA LocateAnything-3B](https://huggingface.co/nvidia/LocateAnything-3B), [May 2026 paper](https://arxiv.org/abs/2605.27365) | Strong dense/general grounding, parallel box decoding. Reports box F1/IoU and boxes/sec; these are not directly comparable to AP or calibrated detection scores. | Public 3.83B-parameter BF16 checkpoint (~7.66 GB parameters alone), **academic/non-profit research only**. Official 4K batch-4 A100 probe: **11.71 GB** peak reserved with sparse attention, **35.12 GB** with dense masks. Not an 8 GB co-resident renderer deployment; no unapproved quantization or smaller-model substitution. |

Also checked [OV-DEIM](https://github.com/wleilei/OV-DEIM) (March 2026): L reports
35.9 fixed AP / 36.8 rare at 640 on its LVIS protocol, Apache code but **CC-BY-NC
weights**; it does not displace the accuracy candidates above. Original Grounding
DINO/MM-GDINO remain useful mature baselines; the selected LLMDet is their
caption-supervised successor, not the API-only Pro model.

### Comparability and unresolved risks

* LVIS **minival vs full val**, fixed AP vs standard AP, all-category vs novel
  category evaluation, mask vs box metrics, and prompt chunk sizes must be kept
  separate. The large minival/full-val gaps above are not transcription errors.
* LLMDet adds **GroundingCap-1M caption supervision** to MM-GDINO pretraining;
  WeDetect uses ~20M samples (15M self-collected); OWLv2 uses web self-training;
  SAM 3 uses a much larger concept/mask data engine. These are not controlled
  architectural comparisons. COCO training exposure also differs; “zero-shot
  transfer” does not guarantee every queried category was absent from pretraining.
* Small-object success on RoboTHOR is not established by aggregate AP or rare AP.
  Native resize resolutions/backbones differ. We measure visible small boxes
  separately and leave detector misses distinct from the known downward-camera
  policy issue. No evidence here warrants removing multi-view confirmation.
* LLMDet's shipped HF processor uses **800 / 1333**, whereas a published large
  model comparison uses 1000 / 1560. Our operating point is recorded explicitly;
  these measurements are **not** a reproduction of paper AP.

## Setup (separate model environment)

Do not install Torch/Transformers into the lightweight `.venv`. Provision a
dedicated Python ≥3.10 environment with matching Torch/torchvision wheels for the
device. On this machine an isolated overlay can reuse the existing Torch install
read-only, without modifying `navdp` or the other simulators:

```bash
"$HOME/miniconda3/envs/navdp/bin/python" -m venv --system-site-packages "$HOME/.venvs/objnav-detector"
DETECT_PY="$HOME/.venvs/objnav-detector/bin/python"
"$DETECT_PY" -m pip install -r sparx_agency/tasks/mapping/scene_graph/serve/requirements-llmdet.txt
"$DETECT_PY" -m sparx_agency.tasks.mapping.scene_graph.serve.provision_llmdet \
  --output "$HOME/models/objnav/llmdet-large"
```

The explicit provisioning command pins `iSEE-Laboratory/llmdet_large` revision
`bec37f296f05b22f6c6b39bc05a6c611239f4e31`, verifies the publisher's weight SHA-256,
and writes `source.json`. Existing directories are not overwritten. Inference is
**local-files-only**, safetensors-only, no remote code, no implicit downloads.
Transformers 5.17.0 / hub 1.8.0 / safetensors 0.8.0 / tokenizers 0.23.2 passed
the dependency vulnerability check on the review date. Other inherited packages
still require their own deployment security review.

**Do not bypass our checkpoint loader.** The stock Transformers 5.17.0
MM-GDINO loader (also inspected in 5.10.0) incorrectly ties distinct LLMDet
decoder stages: 35 saved tensors were silently substituted despite an empty
loading-error report. `llmdet_loading.py` corrects only the alias map, retains
the upstream architecture/forward, and checks all 42 saved decoder tensors
against the actual loaded values. The six heads remain distinct. This fix and
the verification count are included in service provenance. It is not training,
a detector redesign, or a modification to installed Transformers files.

YOLO-World also uses Ultralytics' OpenAI CLIP ViT-B/32 text encoder. Provision
its auxiliary weights in the model environment in advance (on this host they
are in `$HOME/.cache/clip/ViT-B-32.pt`); Ultralytics can otherwise download them
while setting classes. The strict safetensors/offline guarantee above applies
to **LLMDet**; the legacy YOLO auxiliary-loader behavior is unchanged.

## Run and rollback

Obtain `VOCAB` from the simulator adapter's `--print-vocabulary` (same order for
both models). Do not change another mission's `/set_classes`. Use separate ports:

With no `--model`, the YOLO service uses `yolov8x-worldv2.pt` in its working
directory. Provision that local file first; a missing X checkpoint fails instead
of downloading or selecting S/L. On this machine the verified download is in
`$HOME/models/objnav/`; from the repo root, a local gitignored symlink enables
the default invocation:

```bash
ln -s "$HOME/models/objnav/yolov8x-worldv2.pt" yolov8x-worldv2.pt
```

Alternatively pass `--model "$HOME/models/objnav/yolov8x-worldv2.pt"`.
The [official X-v2 release](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8x-worldv2.pt)
and its SHA-256 are recorded in the evaluation report. LLMDet still requires
both `--backend llmdet` and an explicit `--model` directory and `--conf` value.

```bash
# Low emission floor for calibration and existing door processing, NOT STOP confidence.
CUDA_VISIBLE_DEVICES="" "$DETECT_PY" -m sparx_agency.tasks.mapping.scene_graph.serve.detection_server \
  --device cpu --host 127.0.0.1 --port 18095 --conf 0.05 --torch-threads 4 --classes "$VOCAB"

CUDA_VISIBLE_DEVICES="" "$DETECT_PY" -m sparx_agency.tasks.mapping.scene_graph.serve.detection_server \
  --backend llmdet --model "$HOME/models/objnav/llmdet-large" --device cpu \
  --host 127.0.0.1 --port 18096 --conf 0.05 --torch-threads 4 --classes "$VOCAB"

# Explicit S rollback: use instead of the default service above.
CUDA_VISIBLE_DEVICES="" "$DETECT_PY" -m sparx_agency.tasks.mapping.scene_graph.serve.detection_server \
  --backend yolo_world --model yolov8s-worldv2.pt --device cpu \
  --host 127.0.0.1 --port 18095 --conf 0.05 --torch-threads 4 --classes "$VOCAB"
```

Point the adapter at the desired `--detector-url`. Set the independently
calibrated downstream **`RPTSettings.detection_confidence`** through its
`--policy-config` JSON. Do not remap LLMDet confidence onto YOLO's score scale.
Keep the service emission floor ≤ both object and door thresholds; existing
adapters check this. Door thresholds are **not calibrated by the target-only
study**. `HttpDetector(..., expected_backend="llmdet")` adds an optional strict
endpoint-type check. Normal clients also pin complete health/inference identity.

The RGB contract is unchanged: client RGB → OpenCV BGR/JPEG90 → server RGB →
PIL processor RGB/resize/ImageNet normalization. LLMDet boxes are normalized
CXCYWH → original-image XYXY, clipped and integer-truncated. Labels come from
exact category token spans, not arbitrary decoded fragments. More than 256 BERT
tokens causes deterministic caption chunking; a single overlong label fails.
Backend, checkpoint files, source revision, actual preprocessing/captions,
configuration, wire codec and package versions are returned atomically.

For GPU inference pass `--device cuda:0` (also the legacy CLI default; always
pass `--device cpu` in simulator launches). The service refuses a card with
>512 MiB resident use **before CUDA context creation**, and caps the allocator
at 70%. This conservative check is not a scheduler or a guarantee against a
concurrent launch. **Do not co-launch with simulator rendering**. OOM/device
errors fail rather than switching model, precision or device.

The verified model fits the tested GPU budget with **explicit FP16**; FP32
exceeded the 70% allocator budget. FP16 is not selected automatically. Use a
dedicated GPU host or stop the simulator before this isolated profile:

```bash
"$DETECT_PY" -m sparx_agency.tasks.mapping.scene_graph.serve.profile_detector \
  --manifest "$HOME/objnav_detector_dev/train_capture/manifest.json" \
  --output "$HOME/objnav_detector_dev/llmdet-cuda-fp16.json" \
  --backend llmdet --model "$HOME/models/objnav/llmdet-large" \
  --device cuda:0 --dtype float16 --conf 0.05 --torch-threads 4
```

`profile_detector` uses a fresh real HTTP server and the ObjectNav HTTP client,
records cold start and CUDA allocator peaks, and releases the model on exit.
Failures are recorded, not replaced with a successful weaker configuration.

## ASCENT's MP3D detector pair

`--backend ascent` loads the **original GitHub release files**, not the Hugging Face detector conversions used in earlier runs.
[ASCENT's weight table](https://github.com/Zeying-Gong/ascent/blob/8f7bbf906c8433a47c4d2c46a268cd1258c4057c/README.md#L131-L142) links the D-FINE asset directly. For GroundingDINO it names the file and links the project; the [pinned project's installation command](https://github.com/IDEA-Research/GroundingDINO/blob/856dde20aee659246248e20734ef9ba5214f5e44/README.md#L182-L187) selects the GitHub asset below.
ASCENT does not publish hashes or the authors' transfer logs. The SHA-256 values below were measured on the official downloads. GroundingDINO's [other published raw `.pth` mirror](https://huggingface.co/ShilongLiu/GroundingDINO/blob/a94c9b567a2a374598f05c584e96798a170c56fb/groundingdino_swint_ogc.pth) has the same LFS SHA-256 and length (693,997,677 bytes); it is **not** a download source here.

| Original file and download source | SHA-256 | Native model config (ASCENT submodule revision) |
|---|---|---|
| [dfine_x_obj2coco.pth](https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_x_obj2coco.pth) | `39361855c21f8c4757a9bb777a7ff134ae8aa110d0db67a374f081e44c2ce04b` | `configs/dfine/objects365/dfine_hgnetv2_x_obj2coco.yml` (`d6694750`) |
| [groundingdino_swint_ogc.pth](https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth) | `3b3ca2563c77c69f651d7bd133e97139c186df06231157a64c507099c52bc799` | `groundingdino/config/GroundingDINO_SwinT_OGC.py` (`856dde20`) |

**Weights only:** run `python -m sparx_agency.tasks.mapping.scene_graph.serve.provision_ascent --weights-only` from the repo root with the project interpreter (no Torch needed). It installs both under `$MODELS/native-vision/` (`MODELS` defaults to `~/models/objnav`); `--output` overrides `MODELS`, and `--model dfine` or `--model grounding_dino` selects just one. Each `.source.json` records URL, byte length, hash, and model/config revision. A valid file without a receipt is fetched again from the specified URL. A conflicting file or receipt is refused, not silently replaced.

**For inference**, omit `--weights-only` to provision the pinned `dfine/` and `grounding/` source trees and GroundingDINO's `bert-base-uncased/` tokenizer/bootstrap. Only this auxiliary BERT bundle comes from the Hub; all learned detector parameters, including DINO's text encoder, are loaded from the `.pth` releases. Nothing is downloaded by the service.

Use a separate native environment (`ASCENT_PY`, default `$MODELS/native-vision/env-ascent/bin/python`). Install device-appropriate PyTorch 2.1.0/torchvision 0.16.0 there, then `requirements-ascent.txt`, and run the full provisioner with that interpreter. For CUDA, build GroundingDINO's extension **in its provisioned `grounding/` checkout** with `"$ASCENT_PY" setup.py build_ext --inplace` and a matching CUDA toolkit; CPU inference does not require the extension. `DETECT_PY` still serves MobileSAM. The [preset](../../../planning/objnav_benchmark_runtime/presets/README.md#source-and-parity) checks the source records and raw weight hashes from the live service, not just its name or caption.

## RedNet for visual floor comparisons

Only the MP3D multi-floor treatments need this service. Use an isolated Python 3.9 interpreter
with device-compatible torch 2.1.0 and torchvision 0.16.0, then install `requirements-rednet.txt`.
Obtain `rednet_semmap_mp3d_40.pth` from the authors' [weight table](https://github.com/Zeying-Gong/ascent/blob/8f7bbf906c8433a47c4d2c46a268cd1258c4057c/README.md#L131-L149).
The table does **not** supply a digest. Obtain independent approval of the original SHA-256 before provisioning;
neither a service response nor a hash calculated from untrusted bytes is an approval. Use a clean local ASCENT
checkout at `8f7bbf906c8433a47c4d2c46a268cd1258c4057c`. From the repository root:

```bash
python -m sparx_agency.tasks.mapping.scene_graph.serve.provision_rednet \
  --root "$MODELS" --checkout "$ASCENT_CHECKOUT" --weights "$REDNET_WEIGHTS" \
  --expected-sha256 "$APPROVED_REDNET_SHA256"
```

This installs the checkout, weights and `rednet_semmap_mp3d_40.source.json` under `$MODELS/native-vision`.
For a room comparison, initialize the pinned `third_party/places365` submodule in the source checkout
and add `--places-weights "$PLACES_WEIGHTS" --places-expected-sha256 "$APPROVED_PLACES_SHA256"`
for `resnet50_places365.pth.tar`. The provisioner checks the submodule and pins the label file separately.
The floor-table conversion uses openpyxl in `REDNET_PY` before evaluation, not in the policy process.

The launcher starts one shared service or verifies a running one, and stops only its own child.
`REDNET_PY` defaults to the ASCENT interpreter. Defaults: `REDNET_DEVICE=cpu`, `REDNET_THREADS=4`,
`REDNET_PORT=18117`. CUDA needs `cuda:N` on the selected GPU, explicit shared-GPU consent, automatic GPU
planning and a full `REDNET_VRAM_MIB` reservation. The service does no downloads. `GET /health` and a
synthetic `POST /stairs` (also `/scene` when enabled) must match the approved identities at startup.
The wire protocol hashes the step, shape and exact RGB8 and normalized little-endian float32 depth bytes.

## PIGEON's detector pair (`--backend pigeon`)

The perception front end of *PIGEON* (arXiv 2511.13207, `pechpo/pigeon` at
`4640ab7`), added 2026-12-07 for the PIGEON closing and selected only by
[`configs/pigeon_mp3d.json`](configs/pigeon_mp3d.json); every other backend
and default is unchanged. One request names one target class
(`POST /detect/scoped`); the backend (`core/mapping/detection/pigeon.py`):

* asks under upstream's class name (`sofa` -> `couch`; `chest of drawers` ->
  `chest_of_drawers`, verbatim) and routes a COCO name to **YOLOv7-E6E**
  (NMS confidence 0.25, IoU 0.45) and anything else to **OWLv2
  base-patch16-ensemble** (threshold 0.20, no NMS);
* adds upstream's `staircases` co-query to every OWLv2 pass while
  `pigeon_multi_floor` is on (a box takes its best query's label, so it takes
  boxes away from the target); its boxes are returned only to a client that
  asked for stairs; nearby stair proposals merge in frame fractions **before** the gate,
  while overlapping target proposals remain separate;
* returns boxes scoring at least `pigeon_target_gate` (0.30 on MP3D;
  `staircases`: `pigeon_stairs_gate`, 0.15; 0 for HM3D's "no gate"), ordered
  by top edge, as integer pixels by upstream's rounding rule.

```bash
"$DETECT_PY" -m pip install --no-deps -r sparx_agency/tasks/mapping/scene_graph/serve/requirements-pigeon.txt
"$DETECT_PY" -m sparx_agency.tasks.mapping.scene_graph.serve.provision_pigeon --output "${MODELS:-$HOME/models/objnav}"
"$DETECT_PY" -m sparx_agency.tasks.mapping.scene_graph.serve.detection_server \
  --config sparx_agency/tasks/mapping/scene_graph/serve/configs/pigeon_mp3d.json --classes "$VOCAB"
```

Half precision makes it a GPU backend (float16 on CPU is refused); beside a
simulator on the same card it needs the explicit `--allow-shared-gpu`. Both
models take about 2.8 GB. Things to know before trusting a number:

* **YOLOv7's source tree is GPL-3.0.** The checkpoint is a pickled module that
  only that code can load. It is provisioned beside the weights, imported at
  run time and never copied into this repository. The checkpoint is unpickled
  only after its SHA-256 matches `yolov7_sha256`.
* **Upstream's YOLOv7 boxes are stretched about 7 % sideways** around the
  image centre (a non-uniform resize undone as if it were a letterbox). The
  backend reproduces this on purpose; correcting it is not PIGEON's detector.
* **transformers release.** Upstream pins 4.49. The preprocessing is written
  out here (4.49 pads with gray, 5.x with black) and the backend runs on both.
  On 4.49 every stage is bit-identical to upstream's own wrappers (228 MP3D
  frames). On 5.17 YOLOv7 still is; OWLv2 is the same function with different
  half-precision rounding (the two releases agree to 1e-5 in float32): 204 to
  226 of 228 frames, depending on the query list, return the same labels in
  the same order, and single scores move by up to 0.14. After the 0.30 gate
  the number of target boxes differed in 1 frame of 228.
* **JPEG transport.** Upstream's detectors see the simulator's frame; this
  service sees it after JPEG 90. On either release that changes the number of
  gated target boxes in 19 of 228 frames (3 of YOLOv7's 72, 16 of OWLv2's
  156): more than the transformers release does.

`smoke_pigeon.py` drives the chain detect -> segment -> mask filter through
the benchmark's own clients against the live services.

## The segmentation service (box-prompted Segment Anything)

`segmentation_server.py` is the detector's sibling for the ObjectNav
`segmentation` setting (2026-10-12): `POST /segment` takes the detector
protocol's JPEG frame (base64) plus the boxes to segment and returns one
lossless PNG mask per box **in box order**, so the client lines masks up with
its detections by position (`segmentation_contract.py`; the runtime client is
`objnav_benchmark_runtime/services/http_segmenter.HttpSegmenter`). It is a
**separate process on its own port** on purpose: the detector service pins
its identity per run and every client refuses drift, so a segmenter inside
it would have changed that identity for every run, segmentation on or off.
It serves `core/mapping/segmentation/SamPromptedSegmenter` (ultralytics
`SAM`; the checkpoint picks the variant) and runs in the same torch venv:

```bash
# MobileSAM: ~0.3 s per 640 x 480 frame on four CPU threads; sam2.1_t.pt is the stronger small model (~0.6 s).
CUDA_VISIBLE_DEVICES="" "$DETECT_PY" -m sparx_agency.tasks.mapping.scene_graph.serve.segmentation_server \
  --model "$HOME/models/objnav/mobile_sam.pt" --device cpu --host 127.0.0.1 --port 18096 --torch-threads 4
curl -s http://127.0.0.1:18096/health      # "backend": "sam", checkpoint_sha256, segmenter_config, packages
```

No checkpoint is downloaded: provision `mobile_sam.pt` / `sam2.1_t.pt` from
the ultralytics assets release (`ultralytics.utils.downloads.attempt_download_asset`)
into `$HOME/models/objnav/` first; a missing file fails at startup. The same
GPU rule as the detector applies (`--device cuda:N` refuses a card with
>512 MiB resident unless `--allow-shared-gpu`; never beside simulator
rendering). `/health` and every `/segment` reply carry the checkpoint hash,
configuration, preprocessing, wire codec and package versions atomically; the
client pins them for the run. The frame is the SAME JPEG bytes the detector
sees, so the mask is drawn on the image the boxes were drawn on. Tests:
`tests/test_segmentation_service.py` (the real server with a fake model,
through the real client; no torch).

## Reproduce the development comparison

To reproduce the historical **S** baseline, run the explicit S rollback command
above; to compare **X**, use the default service. Every result pins the actual
checkpoint, so the default change cannot silently relabel the previous S runs.

`capture_detector_dev` is an optional training-data collector, **not** a new
navigation adapter. Requires the already provisioned reference AI2-THOR build
and its own simulator environment. It downloads no licensed scene assets.

```bash
DISPLAY=:1 __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia \
  "$HOME/miniconda3/envs/ai2thor/bin/python" -m sparx_agency.tasks.mapping.scene_graph.serve.capture_detector_dev \
  --episodes "$HOME/datasets/objectnav/robothor" --output "$HOME/objnav_detector_dev/train_capture" \
  --detector-url http://127.0.0.1:18094

python -m sparx_agency.tasks.mapping.scene_graph.serve.compare_detectors \
  --manifest "$HOME/objnav_detector_dev/train_capture/manifest.json" \
  --url http://127.0.0.1:18095 --output "$HOME/objnav_detector_dev/yolo.json"
python -m sparx_agency.tasks.mapping.scene_graph.serve.compare_detectors \
  --manifest "$HOME/objnav_detector_dev/train_capture/manifest.json" \
  --url http://127.0.0.1:18096 --output "$HOME/objnav_detector_dev/llmdet.json"
```

The recorded dataset is small and explicitly developmental: first distinct
training starts, six fixed bearings, level/downward views; layouts 1/2 calibrate,
layouts 3/4 measure. Calibration maximizes **F0.5** on a declared 0.10–0.80 grid
after the **unchanged** shared suppression. Both current 0.35 and independently
selected thresholds are reported. Matching is score-ordered one-to-one IoU≥0.5;
visible-mask boxes <4 mask pixels are ignored; small means box area <32² in the
original 640×480 frame. This is **not AP**, an exhaustive benchmark, or held-out
ObjectNav performance. Occlusion can make visible-mask boxes differ from the
amodal boxes a detector predicts. Keep raw predictions, manifest and hashes.

See [measured results and limitations](DETECTOR_EVALUATION_20260915.md).

### Bounded real-action pipeline smoke

This infrastructure branch deliberately contains no RoboTHOR adapter. Use the
already provisioned adapter checkout via `PYTHONPATH`, leaving its files and
branch untouched. `ROOT` below is this shared detector checkout; `ADAPTER_ROOT`
is the existing RoboTHOR checkout. CPU services must already be running with the
adapter's vocabulary. Repeat for YOLO at its current 0.35 threshold.

```bash
ROOT="$PWD"
DISPLAY=:1 __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia \
PYTHONPATH="$ADAPTER_ROOT" "$HOME/miniconda3/envs/ai2thor/bin/python" \
  "$ROOT/sparx_agency/tasks/mapping/scene_graph/serve/smoke_detector_pipeline.py" \
  --episodes "$HOME/datasets/objectnav/robothor" --scene FloorPlan_Train3_1 \
  --url http://127.0.0.1:18096 --backend llmdet --confidence 0.60 --steps 12 \
  --output "$HOME/objnav_detector_dev/llmdet-smoke.json"
```

This runs the existing HeadlessObjNavAgent, scene graph, RPT*, weighted A* and
actual Unity actions. Room-language responses are an **explicit deterministic
fixture**, not a real LLM; this avoids letting a cold LLM take the rendering
GPU. Visibility metadata is read only after decisions for false-STOP scoring.
The method never receives instance masks/goal positions. These short checks
are plumbing/confirmation diagnostics, not navigation success-rate estimates.

## Lightweight validation

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest \
  sparx_agency/core/mapping/detection/tests sparx_agency/tasks/mapping/scene_graph/tests \
  sparx_agency/tasks/planning/objnav_benchmark_runtime/tests -q
.venv/bin/python -m sparx_agency.tasks.mapping.scene_graph.serve.detection_server --selftest
```

The IDE may flag the **intentional optional imports** in the model/provisioning/
simulator modules; use the appropriate interpreter, not a Torch install into
the core environment. Tests verify that importing/constructing either backend
does not import model packages.
