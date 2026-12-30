#!/usr/bin/env bash
# Rebuild the ZSON map from the code and open it at http://localhost:5180
# Usage: run.sh [port]
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
port="${1:-5180}"

if [ ! -d "$here/node_modules/likec4" ]; then
  npm ci --prefix "$here" --no-fund --no-audit
fi
(cd "$repo" && python3 -m sparx_agency.tools.architecture_map.generate)
exec "$here/node_modules/.bin/likec4" start "$here/model" --listen 127.0.0.1 --port "$port"
