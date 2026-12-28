#!/usr/bin/env bash
# Install project-local tools only. Agent installation and pairing stay operator-controlled.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh
[[ $# == 0 || ( $# == 1 && $1 == --runtime-only ) ]] || die 'usage: model/setup.sh [--runtime-only]'
[[ $STACK_RELEASE == 0.8.0 && $(uname -sm) == 'Linux aarch64' ]] || die 'requires Linux ARM64 and Flare 0.8.0'
[[ $FLARE_BIN == "$STACK_TOOLS/flare-$STACK_RELEASE/flare" ]] || die 'unset FLARE_BIN to install managed tools'
mkdir -p -- "$STACK_TOOLS"
[[ -O $STACK_TOOLS && ! -L $STACK_TOOLS && $(stat -c %a "$STACK_TOOLS") == 700 ]] || die 'tools directory must be private (mode 700)'
if [[ ! -e $FLARE_BIN ]]; then
  [[ $HF_HUB_OFFLINE != 1 ]] || die 'cannot install Flare offline'
  tmp=$(mktemp -d "$STACK_TOOLS/.release-XXXXXXXX")
  trap 'rm -rf -- "$tmp"' EXIT
  curl --fail --silent --show-error --location --proto '=https' --proto-redir '=https' \
    "https://github.com/NVIDIA/hyperflare-inference/releases/download/v$STACK_RELEASE/flare-linux-arm64.tgz" -o "$tmp/flare.tgz"
  echo "9d862689009e7e6e60942f734ea4f3d4123cadeedc5d33c2795777a3c617d50e  $tmp/flare.tgz" | sha256sum -c -
  tar -xzf "$tmp/flare.tgz" -C "$tmp" flare/flare
  mv -T "$tmp/flare" "${FLARE_BIN%/*}"
fi
echo "e1e1d1af44686f1b0ff7c3a75a5fd33b19fa412766805b3fa1c8d5e32aea9ea0  $FLARE_BIN" | sha256sum -c -
"$FLARE_BIN" --version
[[ ${1:-} != --runtime-only ]] || exit 0
env -i PATH=/usr/bin:/bin STACK_TOOLS="$STACK_TOOLS" CUDA_HOME="${CUDA_HOME:-}" \
  HF_HUB_OFFLINE="$HF_HUB_OFFLINE" "$launcher_python" -EBs tools/toolchain.py "$exporter_component"
checkout="$STACK_TOOLS/$exporter_component"
if [[ ! -e $checkout/.venv ]]; then ln -s venv "$checkout/.venv"; fi
[[ $checkout/.venv -ef $checkout/venv ]] || die 'unexpected Orbit virtual environment'
"$checkout/.venv/bin/ignition" export "$orbit_alias" --help >/dev/null
printf 'Agent configuration on this host:\n[preparation]\ncheckout = "%s"\n' "$checkout"
printf 'Prepend %s to the agent service PATH.\n' "${FLARE_BIN%/*}"
