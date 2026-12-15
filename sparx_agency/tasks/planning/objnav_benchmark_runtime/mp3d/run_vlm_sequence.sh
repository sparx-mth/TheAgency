#!/usr/bin/env bash
# --detach starts/resumes the complete three-model sequence; --status and --stop are read/control operations.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../../.."
exec "$HOME/miniconda3/envs/objnav-habitat/bin/python" -u -m \
  sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.vlm_sequence "$@"
