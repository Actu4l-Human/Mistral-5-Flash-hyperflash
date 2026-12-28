#!/usr/bin/env bash
# Serve the configured Hyperflare core.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh start
exec "$launcher_python" -EBs tools/service.py start "$@"
