#!/usr/bin/env bash
# One-click MP3D ObjectNav benchmark: data check (the public episodes fetched if absent), services up, preflight,
# one process per scene over the published split, the aggregate, services down.
# Visual RPT defaults to --preset ascent (external VLM); --detector-backend yolo_world restores legacy defaults.
#
#   mp3d/run_benchmark.sh                                   # the full published val split (2,195 episodes / 11 scenes / 21 categories), lean records
#   mp3d/run_benchmark.sh --jobs 6                          # ... six scenes at once (give Ollama OLLAMA_NUM_PARALLEL slots)
#   mp3d/run_benchmark.sh --jobs max                        # ... as many scenes at once as the card and the cores hold
#   mp3d/run_benchmark.sh --scene 2azQ1b91cZZ --limit 1     # one episode of one scene
#   mp3d/run_benchmark.sh --scene 2azQ1b91cZZ --limit 3 --record  # three recorded episodes (video + HUD) of one scene
#   mp3d/run_benchmark.sh --smoke                           # the minimal cover: one published episode per scene, categories balanced
#   mp3d/run_benchmark.sh --limit 2 --record                # the first two published episodes of every scene, recorded
#   mp3d/run_benchmark.sh --limit 2 --record --save-frames  # ... plus every dashboard frame as a JPEG still (frames/)
#   mp3d/run_benchmark.sh --record-log-only --shard-episodes 10 --jobs 8
#                                                           # every episode's step log (steps.jsonl: pose, action, the method's
#                                                           # snapshot per decision), trajectory.csv and map journal, NO video:
#                                                           # what single_storey_failures.py reads; a video is re-made by replay
#   mp3d/run_benchmark.sh --category toilet --limit 3       # the published toilet episodes, three per scene
#   mp3d/run_benchmark.sh --episode-ids-file cases.json --record --jobs 2
#   mp3d/run_benchmark.sh --episode-ids-file cases.json --jobs 3 --stall-minutes 30   # kill a scene child silent for 30 min
#                                                           # exactly the JSON list's <scene>/<index> episodes (a re-run of chosen cases)
#   mp3d/run_benchmark.sh --output runs/mp3d_v1_val_X       # continue an interrupted campaign there (finished scenes are kept)
#   mp3d/run_benchmark.sh --output runs/X --resume-accepting-changes kinematics evaluation source_sha256 gpu_plan
#                                                           # ... after a harness-only fix: the scenes that continue may differ in the self-check and provenance
#   mp3d/run_benchmark.sh --preflight                       # data + services + configuration check, no episode
#   mp3d/run_benchmark.sh --status runs/mp3d_v1_val_X       # the live progress of a campaign (or of one scene's directory)
#   mp3d/run_benchmark.sh --agent falcon-yolo --smoke       # the FALCON + YOLO + closing baseline (no LLM)
#   mp3d/run_benchmark.sh --preset ascent --scene 2azQ1b91cZZ --episode-ids 2azQ1b91cZZ/000077 --allow-shared-gpu
#                                                           # ASCENT perception and closing; ascent-legacy-closing changes only closing
#   --preset ascent-multifloor[-shadow]                     # opt-in observed stair control or nonmoving recommendations
#   mp3d/run_benchmark.sh --preset pigeon --scene 2azQ1b91cZZ --limit 1
#                                                           # PIGEON's perception, object memory, verification and STOP
#                                                           # under this method's own exploration: the pigeon detector
#                                                           # backend (YOLOv7-E6E + OWLv2), MobileSAM and the pigeon
#                                                           # closing (../presets/README.md); --preset pigeon-legacy-closing
#                                                           # is the ablation with the legacy closing on the same perception
#   mp3d/run_benchmark.sh --perception ground-truth --jobs 6
#                                                           # the perception UPPER BOUND: habitat-sim's semantic sensor in place of
#                                                           # YOLO-World and SAM (boxes, labels, instance masks from the .house
#                                                           # annotations, goals by mpcat40 class: ground_truth/mp3d_categories.py),
#                                                           # the method otherwise unchanged; output runs/gt_oracle_mp3d_2195ep_<stamp>;
#                                                           # non-publishable. No detector or segmenter is started.
#   mp3d/run_benchmark.sh --shard-episodes 10 --jobs 14 --llm-servers 3 --jobs-file runs/X_support/jobs
#                                                           # every scene cut into shards of <=10 episodes (one process each, no scene
#                                                           # becomes the tail), at most 14 at once (the jobs file overrides it live;
#                                                           # 0 drains), a shard starting only while VRAM stays under VRAM_CAP (0.88)
#                                                           # with HABITAT_VRAM_MIB to spare, dealt over 3 native Ollama servers on
#                                                           # consecutive ports from LLM_BASE_URL's
#
# The whole split runs as mp3d/campaign.py: one mp3d.run process per scene (or per shard, --shard-episodes), each
# writing its own complete results directory under the output root, then one aggregate (campaign_summary.json) over
# the scenes that finished. A scene that dies costs one scene, and --output <root> resumes the rest. --scene runs
# mp3d.run directly.
#
# The protocol is habitat-lab's objectnav_mp3d (mp3d/protocol.py, every number transcribed): 500 actions, 0.25 m /
# 30 degree actions, 640x480 RGB-D at HFOV 79 degrees and 0.88 m, depth 0.5-5.0 m, agent 0.18 m / 0.88 m, no sliding,
# success = STOP within 0.1 m geodesic of a published goal view point, measured on the navmesh habitat-sim recomputes
# for this agent (the one habitat-lab's evaluator runs on; VALIDATE_STARTS checks it against the publisher's own
# geodesics). The services (GPU plan, VLM, detector and segmenter, FFmpeg) are configured by
# benchmark_services.sh, shared with gibson/ and hm3d/, so the method's
# services are provisioned the same way on every benchmark. The detector port defaults to 18093 here (18092 HM3D,
# 18095 Gibson): the tables differ, and a detector is pinned to the vocabulary it was started with.
#
# Data: the episodes (objectnav_mp3d_v1, public) are fetched by mp3d/assets.py when absent; the scenes (mp3d_habitat.zip,
# licensed by Matterport) must be installed by the licence holder -- the launcher checks them and says what is missing.
#
# Environment (defaults for the development laptop; the rest is in benchmark_services.sh and mp3d/README.md):
#   MP3D_EPISODES_DIR    the split directory holding <split>.json.gz and content/      default $DATA/objectnav/mp3d/v1/<split>
#   MP3D_SCENES_DIR      habitat-lab's data/scene_datasets/, holding mp3d/<scene>/      default $DATA/scene_datasets
#   HAB_PY               the habitat-sim interpreter; falls back to ~/miniconda3/envs/{habitat,objnav-habitat}/bin/python
#   VALIDATE_STARTS=1    measure every start's shortest path before its scene runs and check it against the publisher's
#                        own geodesic (99% within 1 mm, or the scene refuses to run: the navmesh check)   default 1
#   EXCLUDE_UNREACHABLE  1: drop, and record, an episode whose goal view points are unreachable instead of stopping   default 0
#   SPLIT                val (the benchmark); train / val_mini are development splits and are labelled subsets   default val
#   OLLAMA_NUM_PARALLEL  requests a native Ollama serves at once (default 1, independent of the number of
#                        renderers in the GPU plan) unless set here; each slot is its own KV cache          default 1
#   HABITAT_VRAM_MIB     one habitat-sim renderer's VRAM, for the GPU plan and --jobs max (gpu_plan.py's default is
#                        1536; --jobs max sizes at 1000 unless set) and the sharded pool's start gate (1400 unset).
#   VRAM_CAP             the share of the card a sharded campaign fills to before it stops starting shards   default 0.88
set -euo pipefail

usage() { sed -n '2,/^set -euo pipefail/{ /^#/p; }' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

# -- where things are ---------------------------------------------------------------------
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="${OBJNAV_REPO:-$(cd -- "$HERE/../../../../.." && pwd)}"
DETECTOR_PORT="${DETECTOR_PORT:-18093}"            # before the shared defaults: MP3D's own port, see above
source "$HERE/../benchmark_services.sh"
REQUESTED_BACKEND="${DETECTOR_BACKEND:-}"
objnav_services_defaults
# The shared default names ~/miniconda3/envs/habitat; this workstation's habitat-sim 0.2.4 environment is objnav-habitat.
if [[ ! -x "$HAB_PY" ]]; then
  for candidate in "$HOME/miniconda3/envs/objnav-habitat/bin/python" "$HOME/miniconda3/envs/habitat/bin/python"; do
    [[ -x "$candidate" ]] && { HAB_PY="$candidate"; break; }
  done
fi
MP3D_SCENES_DIR="${MP3D_SCENES_DIR:-$DATA/scene_datasets}"
SPLIT="${SPLIT:-val}"
VALIDATE_STARTS="${VALIDATE_STARTS:-1}"
EXCLUDE_UNREACHABLE="${EXCLUDE_UNREACHABLE:-0}"
RUN_MODULE=sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.run
CAMPAIGN_MODULE=sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.campaign
ASSETS_MODULE=sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.assets
PROGRESS_MODULE=sparx_agency.tasks.planning.objnav_benchmark_runtime.progress
POOL_MODULE=sparx_agency.tasks.planning.objnav_benchmark_runtime.scene_pool   # the pool is dataset-agnostic

# -- the command line -----------------------------------------------------------------------
EPISODE_FILE="" VERSION="v1" OUTPUT="" SCENE="" LIMIT="" SMOKE=0 RECORD=0 RECORD_LOG=0 PREFLIGHT=0 STATUS="" LEAN=1 CATEGORY="" AGENT="rpt" JOBS=1 SCENES=() EXTRA=() ACCEPT=() STALL_MINUTES=""
SHARD_EPISODES="" JOBS_FILE="" LLM_SERVERS=1 PRESET="" CUSTOM_POLICY=0 POLICY_PATH="" CLUSTERING=""
REDNET_REQUESTED=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --preset) PRESET="$2"; shift 2 ;;                          # a named method preset: its policy config and the services it needs (../presets/)
    --allow-shared-gpu) ALLOW_SHARED_GPU=1; shift ;;
    --shard-episodes) SHARD_EPISODES="$2"; shift 2 ;;         # campaign: shards of at most N episodes, one process each
    --jobs-file) JOBS_FILE="$2"; shift 2 ;;                    # campaign: a file whose integer overrides --jobs live
    --llm-servers) LLM_SERVERS="$2"; shift 2 ;;                # sharded campaign: native Ollama servers to deal shards over
    --version) VERSION="$2"; shift 2 ;;
    --output) OUTPUT="$2"; shift 2 ;;
    --agent) AGENT="$2"; EXTRA+=(--agent "$2"); shift 2 ;;   # rpt (default) or falcon-yolo: the baseline needs no LLM
    --detector-backend) REQUESTED_BACKEND="$2"; shift 2 ;;
    --detector-backend=*) REQUESTED_BACKEND="${1#*=}"; shift ;;
    --policy-config) CUSTOM_POLICY=1; POLICY_PATH="$2"; shift 2 ;;
    --policy-config=*) CUSTOM_POLICY=1; POLICY_PATH="${1#*=}"; shift ;;
    --clustering-block) CLUSTERING="$2"; EXTRA+=("$1" "$2"); shift 2 ;;
    --clustering-block=*) CLUSTERING="${1#*=}"; EXTRA+=("$1"); shift ;;
    --rednet-url) REDNET_REQUESTED=1; REDNET_URL="$2"; shift 2 ;;
    --rednet-url=*) REDNET_REQUESTED=1; REDNET_URL="${1#*=}"; shift ;;
    --rednet-timeout-s) REDNET_REQUESTED=1; REDNET_TIMEOUT_S="$2"; shift 2 ;;
    --rednet-timeout-s=*) REDNET_REQUESTED=1; REDNET_TIMEOUT_S="${1#*=}"; shift ;;
    --rednet-receipt) REDNET_REQUESTED=1; REDNET_RECEIPT="$2"; shift 2 ;;
    --rednet-receipt=*) REDNET_REQUESTED=1; REDNET_RECEIPT="${1#*=}"; shift ;;
    --rednet-device) REDNET_REQUESTED=1; REDNET_DEVICE="$2"; shift 2 ;;
    --rednet-device=*) REDNET_REQUESTED=1; REDNET_DEVICE="${1#*=}"; shift ;;
    --ascent-priors-dir) REDNET_REQUESTED=1; ASCENT_PRIORS_DIR="$2"; shift 2 ;;
    --ascent-priors-dir=*) REDNET_REQUESTED=1; ASCENT_PRIORS_DIR="${1#*=}"; shift ;;
    --perception) PERCEPTION="$2"; shift 2 ;;                  # service (default) or ground-truth: benchmark_services.sh PERCEPTION
    --standard-inputs) echo "Use mp3d.run --standard-inputs --detector-backend grounding_dino with a separately served detector (mp3d/README.md)." >&2; exit 2 ;;
    --ground-truth-min-pixels) GT_MIN_PIXELS="$2"; shift 2 ;;  # the oracle's resolution floor (benchmark_services.sh GT_MIN_PIXELS)
    --ground-truth-on-object-m) GT_ON_OBJECT_M="$2"; shift 2 ;; # the oracle's on-object filter (benchmark_services.sh GT_ON_OBJECT_M)
    --scene) SCENE="$2"; shift 2 ;;                            # one scene, run directly by mp3d.run
    --scenes) shift; while [[ $# -gt 0 && "$1" != --* ]]; do SCENES+=("$1"); shift; done ;;   # a subset of the campaign's scenes
    --resume-accepting-changes) ACCEPT=("$1"); shift; while [[ $# -gt 0 && "$1" != --* ]]; do ACCEPT+=("$1"); shift; done ;;
                                                           # a resume's alone (mp3d.run refuses it otherwise): never the preflight's
    --limit) LIMIT="$2"; shift 2 ;;                            # episodes (per scene, in the campaign)
    --jobs) JOBS="$2"; shift 2 ;;                              # scenes at once (campaign only); "max" = what the card and the cores hold
    --smoke) SMOKE=1; shift ;;
    --episode-ids-file) EPISODE_FILE="$2"; shift 2 ;;          # campaign: a JSON list of <scene>/<index> ids, one process per scene
    --stall-minutes) STALL_MINUTES="$2"; shift 2 ;;            # campaign (--jobs > 1): kill a scene child silent for this long (campaign.py)
    --category) CATEGORY="$2"; EXTRA+=(--category "$2"); shift 2 ;;   # forwarded; also names the default output directory
    --record) RECORD=1; shift ;;
    --record-log-only) RECORD_LOG=1; shift ;;                 # every episode's step log, trajectory and map journal; no video, no FFmpeg
    --full-records) LEAN=0; shift ;;
    --preflight) PREFLIGHT=1; shift ;;
    --status) STATUS="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) EXTRA+=("$1"); shift ;;            # forwarded to mp3d.run verbatim (e.g. --shuffle, --episode-ids ..., --video-fps 10)
  esac
done

if [[ -n "$STATUS" ]]; then
  # A campaign root holds one directory per scene; a scene (or a --scene run) holds progress.json itself;
  # a sharded campaign's root holds shard_plan.json, and campaign_status folds its shards into one screen.
  if [[ -f "$STATUS/progress.json" ]]; then exec "$HAB_PY" -m "$PROGRESS_MODULE" "$STATUS"; fi
  if [[ -f "$STATUS/shard_plan.json" ]]; then
    STATUS_ROOT="$(realpath "$STATUS")"
    (cd "$REPO" && "$HAB_PY" -m sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.campaign_status "$STATUS_ROOT")
  else
    FOUND=0
    for scene_dir in "$STATUS"/*/; do
      [[ -f "$scene_dir/progress.json" ]] || continue
      FOUND=1; printf '%s: ' "$(basename "$scene_dir")"; "$HAB_PY" -m "$PROGRESS_MODULE" "$scene_dir" || true
    done
    [[ "$FOUND" == 1 ]] || echo "no progress.json under $STATUS yet"
  fi
  [[ -f "$STATUS/campaign_summary.json" ]] && "$HAB_PY" -c 'import json,sys; r=json.load(open(sys.argv[1])); o=r["overall"]; print("campaign: %d episodes in %d scene(s)%s | SR %.3f SPL %.3f SoftSPL %.3f | complete split: %s" % (r["episodes"], r["scenes_with_rows"], " (%d without rows)" % len(r["scenes_without_rows"]) if r["scenes_without_rows"] else "", o["success_rate"], o["spl"], o["soft_spl"], r["complete"]))' "$STATUS/campaign_summary.json"
  exit 0
fi

cd "$REPO"
say() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
die() { say "ERROR: $*" >&2; exit 1; }

case "$VERSION" in v1) SCENE_ROOT=mp3d; PUBLISHED_SCENES=11; PUBLISHED_EPISODES=2195 ;; *) die "--version must be v1 (the one published MP3D ObjectNav dataset)" ;; esac
# -- a named preset: one policy config and the services it runs on (../presets/README.md) --------------------------
DETECTOR_BACKEND="${REQUESTED_BACKEND:-$DETECTOR_BACKEND}"
if [[ "$CUSTOM_POLICY" == 1 ]]; then
  [[ -f "$POLICY_PATH" ]] || die "missing policy config: $POLICY_PATH"
  POLICY_PATH="$(realpath "$POLICY_PATH")"
  if [[ -n "$PRESET" && "$POLICY_PATH" != "$(realpath -m "$HERE/../presets/$PRESET.json")" ]]; then
    die "--preset disagrees with --policy-config"
  fi
  for name in ascent-multifloor ascent-multifloor-shadow; do
    if [[ "$POLICY_PATH" == "$(realpath "$HERE/../presets/$name.json")" ]]; then PRESET="$name"; fi
  done
  if [[ -z "$PRESET" ]]; then
    VISUAL_MODE="$("$HAB_PY" -c 'import json,sys;print(json.load(open(sys.argv[1])).get("visual_multifloor",{}).get("mode","off"))' "$POLICY_PATH")"
    if [[ "$VISUAL_MODE" != off ]]; then
      [[ "$REQUESTED_BACKEND" == ascent ]] || die "custom visual_multifloor requires --detector-backend ascent"
      PRESET=ascent-multifloor
    else
      EXTRA+=(--policy-config "$POLICY_PATH")
    fi
  fi
fi
if [[ -z "$PRESET" && "$CUSTOM_POLICY" == 0 && "$AGENT" == rpt && "$PERCEPTION" == service && "${REQUESTED_BACKEND:-ascent}" == ascent ]]; then
  PRESET=ascent
fi
if [[ -n "$PRESET" ]]; then
  PRESET_FILE="$HERE/../presets/$PRESET.json"
  if [[ "$CUSTOM_POLICY" == 1 ]]; then PRESET_FILE="$POLICY_PATH"; fi
  [[ -f "$PRESET_FILE" ]] || die "--preset $PRESET: no policy config at $PRESET_FILE (see $HERE/../presets/README.md)"
  [[ "$PERCEPTION" == service && "$AGENT" == rpt ]] || die "--preset $PRESET requires --agent rpt --perception service"
  [[ "$LLM_SERVERS" == 1 ]] || die "--preset $PRESET shares one VLM service; use --llm-servers 1"
  OLLAMA_MODE=external
  case "$PRESET" in
    ascent|ascent-legacy-closing|ascent-multifloor|ascent-multifloor-shadow)
      [[ -z "$REQUESTED_BACKEND" || "$REQUESTED_BACKEND" == ascent ]] || die "--preset $PRESET requires the ASCENT backend"
      # MP3D fixed698 profile: same VLM for frontier scoring and instance verification.
      export LLM_MODEL="${LLM_MODEL:-qwen3-vl:8b-instruct}"
      export LLM_NUM_CTX="${LLM_NUM_CTX:-${OLLAMA_CONTEXT_LENGTH:-8192}}"
      DETECTOR_BACKEND=ascent; SEGMENTATION=1; OPEN_BACKEND=grounding_dino
      DFINE_CONF=0.80; DETECTOR_CONF=0.40
      DFINE_MODEL="${DFINE_MODEL:-$MODELS/native-vision/dfine_x_obj2coco.pth}"
      OPEN_MODEL="${OPEN_MODEL:-$MODELS/native-vision/groundingdino_swint_ogc.pth}" ;;
    pigeon|pigeon-legacy-closing)
      # PIGEON's detector pair and MobileSAM masks; the two presets differ in the closing alone.
      DETECTOR_BACKEND=pigeon; SEGMENTATION=1
      # The PIGEON closing's verifier shows the model up to six camera frames in one request (four views before a
      # STOP; two maps and four views when the agent stagnates). At about 1040 tokens a 640x480 frame for
      # qwen2.5vl that overflows the frontier scorer's 4096-token window (measured 2026-12-07: 4307 tokens for
      # four views, refused by the server), so the presets ask for 8192 unless the operator set a window. Both
      # presets take it, so that the ablation's frontier VLM is configured like the method's.
      export LLM_NUM_CTX="${LLM_NUM_CTX:-8192}" ;;
    *) die "--preset $PRESET has a policy config but no service rule here; add one beside pigeon" ;;
  esac
  EXTRA+=(--policy-config "$PRESET_FILE")
  if [[ "$PRESET" == ascent-multifloor* ]]; then
    REDNET_PRIORS="$("$HAB_PY" - "$PRESET_FILE" "$CLUSTERING" <<'PY'
import json, sys
config = json.load(open(sys.argv[1]))
partition = config.get("frontier_lifecycle", {}).get("partition")
if not partition or sys.argv[2] not in ("", partition):
    sys.exit("visual_multifloor requires a matching pinned partition")
print(config["visual_multifloor"].get("priors", "none"))
PY
)" || die "invalid visual_multifloor policy"
    [[ "$REDNET_PRIORS" != none || -z "${ASCENT_PRIORS_DIR:-}" ]] || die "prior-free runs do not take --ascent-priors-dir"
    objnav_rednet_defaults
  fi
fi
[[ "$REDNET_REQUESTED" == 0 || "$OBJNAV_REDNET" == 1 ]] || die "RedNet flags require a visual_multifloor preset"
MP3D_EPISODES_DIR="${MP3D_EPISODES_DIR:-$DATA/objectnav/mp3d/$VERSION/$SPLIT}"
[[ -z "$SCENE" || -z "$EPISODE_FILE" ]] || die "--scene takes --episode-ids ID ...; --episode-ids-file is for campaigns only"
[[ -x "$HAB_PY" ]] || die "Habitat interpreter not found at $HAB_PY (set HAB_PY; see mp3d/README.md section 1)"
[[ "$PERCEPTION" == service || "$PERCEPTION" == ground-truth ]] || die "--perception must be service or ground-truth"
if [[ "$PERCEPTION" == service ]]; then
  [[ -x "$DETECT_PY" ]] || die "detector interpreter not found at $DETECT_PY (set DETECT_PY; see mp3d/README.md section 1)"
  if [[ "$DETECTOR_BACKEND" == yolo_world || ( "$DETECTOR_BACKEND" == closed_open && "$OPEN_BACKEND" == yolo_world && -z "$OPEN_MODEL" ) ]]; then
    [[ -f "$YOLO_WEIGHTS" ]] || die "no YOLO-World weights at $YOLO_WEIGHTS (set YOLO_WEIGHTS or MODELS)"
  fi
  [[ "$SEGMENTATION" == 0 || -f "$SAM_WEIGHTS" ]] || die "SEGMENTATION=1 but no SAM weights at $SAM_WEIGHTS (set SAM_WEIGHTS)"
fi
# -- the data: the public episodes are fetched when absent; the licensed scenes are checked and named when absent ------
if [[ ! -f "$MP3D_EPISODES_DIR/$SPLIT.json.gz" ]]; then
  if [[ "$MP3D_EPISODES_DIR" == "$DATA/objectnav/mp3d/$VERSION/$SPLIT" ]]; then
    say "no $SPLIT.json.gz under $MP3D_EPISODES_DIR: fetching the public objectnav_mp3d_$VERSION episodes (173 MB, no credentials)"
    "$HAB_PY" -m "$ASSETS_MODULE" --version "$VERSION" --split "$SPLIT" --data-root "$DATA" --fetch-episodes \
      || die "could not fetch the episodes; see mp3d/README.md section 1.2"
  else
    die "no $SPLIT.json.gz under $MP3D_EPISODES_DIR (set MP3D_EPISODES_DIR to the split directory, or unset it and the launcher fetches the public release under $DATA; mp3d/README.md section 1.2)"
  fi
fi
[[ -d "$MP3D_SCENES_DIR/$SCENE_ROOT" ]] || die "no Matterport3D scenes at $MP3D_SCENES_DIR/$SCENE_ROOT (set MP3D_SCENES_DIR to habitat-lab's scene_datasets/; the scenes are licensed -- $HAB_PY -m $ASSETS_MODULE --instructions)"
if [[ "$PERCEPTION" == ground-truth ]]; then
  # The publisher's scene dataset config registers each _semantic.ply to its .glb (809 bytes, public); fetched once.
  "$HAB_PY" -m "$ASSETS_MODULE" --version "$VERSION" --scenes-dir "$MP3D_SCENES_DIR" --fetch-semantic-config \
    || die "could not install mp3d.scene_dataset_config.json under $MP3D_SCENES_DIR/$SCENE_ROOT (mp3d/README.md, ground-truth perception)"
fi
if [[ "$SPLIT" == val && -z "$SCENE" ]]; then
  asset_check=$(mktemp "${TMPDIR:-/tmp}/mp3d_assets_check.XXXXXXXX")
  "$HAB_PY" -m "$ASSETS_MODULE" --version "$VERSION" --episodes-dir "$MP3D_EPISODES_DIR" --scenes-dir "$MP3D_SCENES_DIR" --check > "$asset_check" \
    || { "$HAB_PY" -c 'import json,sys; r=json.load(open(sys.argv[1])); [print("  " + p) for p in r["problems"]]' "$asset_check"; rm -f "$asset_check"; die "the MP3D $SPLIT installation is incomplete (above); $HAB_PY -m $ASSETS_MODULE --instructions"; }
  rm -f "$asset_check"
fi
[[ "$SMOKE" == 0 || -z "$LIMIT" ]] || die "--smoke chooses one episode per scene itself; it takes no --limit"
[[ "$SMOKE" == 0 || -z "$SCENE" ]] || die "--smoke is a campaign over scenes; use --scene X --limit 1 for one scene"
if [[ "$JOBS" == max ]]; then
  # What the machine holds: one renderer's VRAM per child after the reserve, one core per child, never more than scenes.
  [[ -z "$SCENE" ]] || die "--jobs max runs scenes of a campaign at once; a --scene run is one process"
  CAMPAIGN_SCENES=$PUBLISHED_SCENES; [[ ${#SCENES[@]} -gt 0 ]] && CAMPAIGN_SCENES=${#SCENES[@]}
  # HM3D sizes this at 400 MiB per renderer (measured there); Matterport meshes are two to three times larger
  # (18-117 MB of basis-compressed glb against HM3D val's 14-76 MB), so until an MP3D renderer is measured the
  # sizing stays conservative. Set HABITAT_VRAM_MIB to what nvidia-smi shows for one mp3d.run process.
  JOBS="$(HABITAT_VRAM_MIB="${HABITAT_VRAM_MIB:-1000}" "$HAB_PY" -m "$POOL_MODULE" --scenes "$CAMPAIGN_SCENES" --gpu-device "$GPU_DEVICE" --explain)" \
    || die "could not size --jobs max (nvidia-smi?); pass a number"
fi
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || die "--jobs must be a positive integer or max"
[[ "$JOBS" == 1 || -z "$SCENE" ]] || die "--jobs runs scenes of a campaign at once; a --scene run is one process"
[[ -z "$SHARD_EPISODES" || "$SHARD_EPISODES" =~ ^[1-9][0-9]*$ ]] || die "--shard-episodes must be a positive integer"
[[ -z "$SHARD_EPISODES" || ( -z "$SCENE" && "$SMOKE" == 0 && -z "$LIMIT" && -z "$EPISODE_FILE" ) ]] \
  || die "--shard-episodes runs every episode of the campaign's scenes: no --scene, --smoke, --limit or --episode-ids-file"
[[ "$LLM_SERVERS" =~ ^[1-9][0-9]*$ ]] || die "--llm-servers must be a positive integer"
[[ "$LLM_SERVERS" == 1 || ( -n "$SHARD_EPISODES" && "$OLLAMA_MODE" == native ) ]] \
  || die "--llm-servers N deals shards over native servers the launcher starts: it needs --shard-episodes and OLLAMA_MODE=native"
[[ -z "$JOBS_FILE" || -n "$SHARD_EPISODES" ]] || die "--jobs-file sizes a sharded campaign's pool: it needs --shard-episodes"
if [[ "$JOBS" -gt 1 ]]; then
  # Each child owns a renderer; the VLM server and its fixed request slots are shared.
  HABITAT_RENDERERS="$JOBS"
fi
if [[ -z "$OUTPUT" ]]; then
  STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
  TAG="${CATEGORY:+${CATEGORY}_}"
  [[ "$OBJNAV_REDNET" == 1 ]] && TAG="${PRESET}_${TAG}"
  [[ "$AGENT" != rpt ]] && TAG="${AGENT}_${TAG}"
  if [[ "$PERCEPTION" == ground-truth ]]; then
    # The oracle's directories say what they are at a glance, and the full split by its episode count.
    if [[ -n "$SCENE" ]]; then OUTPUT="$RUNS_ROOT/gt_oracle_mp3d_${VERSION}_${SCENE}_${TAG}${STAMP}"
    elif [[ "$SMOKE" == 1 ]]; then OUTPUT="$RUNS_ROOT/gt_oracle_mp3d_${VERSION}_${SPLIT}_smoke_${TAG}${STAMP}"
    elif [[ -n "$LIMIT" || ${#SCENES[@]} -gt 0 || -n "$CATEGORY" || "$SPLIT" != val ]]; then OUTPUT="$RUNS_ROOT/gt_oracle_mp3d_${VERSION}_${SPLIT}_${TAG}${LIMIT:+${LIMIT}per-scene_}${STAMP}"
    else OUTPUT="$RUNS_ROOT/gt_oracle_mp3d_${PUBLISHED_EPISODES}ep_${STAMP}"; fi
  elif [[ -n "$SCENE" ]]; then OUTPUT="$RUNS_ROOT/mp3d_${VERSION}_${SCENE}_${TAG}${STAMP}"
  elif [[ "$SMOKE" == 1 ]]; then OUTPUT="$RUNS_ROOT/mp3d_${VERSION}_${SPLIT}_smoke_${TAG}${STAMP}"
  elif [[ -n "$LIMIT" ]]; then OUTPUT="$RUNS_ROOT/mp3d_${VERSION}_${SPLIT}_${TAG}${LIMIT}per-scene_${STAMP}"
  else OUTPUT="$RUNS_ROOT/mp3d_${VERSION}_${SPLIT}_${TAG}${STAMP}"; fi
fi
# The campaign root holds one directory per scene and the service files beside them (files only: a stray
# subdirectory would read as a scene without rows); a --scene run owns its directory like hm3d.run does.
SERVICE_DIR="$OUTPUT"
if [[ "$OBJNAV_REDNET" == 1 && -d "$OUTPUT" && -n "$(ls -A "$OUTPUT")" ]]; then
  [[ -f "$OUTPUT/preflight.json" ]] || die "use a fresh visual_multifloor output root"
  "$HAB_PY" - "$OUTPUT/preflight.json" "$PRESET_FILE" <<'PY' || die "different treatment: use a fresh output root"
import json, sys
previous = json.load(open(sys.argv[1]))["configuration"]["method"]["visual_multifloor"]
requested = json.load(open(sys.argv[2]))["visual_multifloor"]
for key, default in (("mode", "off"), ("strategy", "terminal"), ("priors", "none"), ("allow_return", False)):
    if requested.get(key, default) != previous[key]:
        sys.exit(1)
PY
  export OBJNAV_VISUAL_PREFLIGHT="$OUTPUT/preflight.json"
fi
mkdir -p "$SERVICE_DIR"
LOG="$SERVICE_DIR/run.log"
say "repo $REPO" | tee -a "$LOG"
say "output $OUTPUT" | tee -a "$LOG"
say "MP3D $VERSION $SPLIT: episodes $MP3D_EPISODES_DIR, scenes $MP3D_SCENES_DIR/$SCENE_ROOT" | tee -a "$LOG"
[[ "$PERCEPTION" == ground-truth ]] && say "PERCEPTION UPPER BOUND: ground-truth boxes, labels and instance masks from habitat-sim's semantic sensor; YOLO-World and SAM are bypassed; the method is otherwise unchanged; non-publishable" | tee -a "$LOG"
git --no-pager rev-parse HEAD > "$SERVICE_DIR/source-commit.txt" 2>/dev/null || true
git --no-pager diff --no-ext-diff > "$SERVICE_DIR/source-changes.diff" 2>/dev/null || true

# -- the services: GPU plan, renderer, Ollama, the detector with the MP3D vocabulary, segmenter, FFmpeg -------------
objnav_services_up
source "$HERE/benchmark_dispatch.sh"
