#!/usr/bin/env bash
# Build only on the target. No package installs, downloads or simulator launch.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$here/../../../../.."
python=${N1_PYTHON:-$HOME/miniconda3/envs/internnav/bin/python}
ck=${INTERNNAV_HOME:-$HOME/trt/internnav/code}/checkpoints/InternVLA-N1-DualVLN
engines=${N1_ENGINE_DIR:-$here/../../vlas/internvla_n1/trt/engines/nvidiageforcertx_sm89}
work=$HOME/trt/internnav/4090
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset INTERNVLA_N1_4BIT
python3 "$here/check_gpu_free.py" --voice-budget 4090-cold
test -s "$ck/model.safetensors.index.json" || { echo "Missing checkpoint: $ck" >&2; exit 1; }
mkdir -p "$work" "$engines"
module=sparx_agency.tasks.planning.vlas.internvla_n1.trt
optimizer=("$python" -m sparx_agency.tasks.common.trt_optimizer)
adapter=(--adapter-module "$module.adapter" --adapter internvla_n1_s1)
"${optimizer[@]}" inspect | tee "$work/inspect.txt"
"${optimizer[@]}" "${adapter[@]}" plan --ckpt "$ck" --max-depth 1 --out "$work/plan.json"
"${optimizer[@]}" "${adapter[@]}" export --ckpt "$ck" --out-dir "$engines/onnx"
"$python" -m "$module.validate_parity" --ckpt "$ck" --onnx-dir "$engines/onnx"
"${optimizer[@]}" "${adapter[@]}" bench --ckpt "$ck" --onnx-dir "$engines/onnx" \
    --engine-dir "$engines" --report-dir "$work" --plan "$work/plan.json" --scenarios 16
test -s "$engines/selected.json" || { echo 'No passing engine selection' >&2; exit 1; }
