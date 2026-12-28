#!/usr/bin/env bash
# Stop the managed Flare process or Orbit group, retaining the prepared core.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh stop
exec "$launcher_python" -EBs tools/service.py stop "$@"
