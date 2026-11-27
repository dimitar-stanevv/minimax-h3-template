#!/usr/bin/env bash
# One-shot setup for an EXISTING RunPod pod (any CUDA / PyTorch image), with no
# Docker build. Everything — ComfyUI, its venv, models — lands under /workspace,
# so it survives on the network volume.
#
#   git clone <this repo> /workspace/minimax-h3-template
#   cd /workspace/minimax-h3-template && ./bootstrap.sh

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

if ! command -v git >/dev/null || ! python3 -c "import venv, ensurepip" >/dev/null 2>&1; then
  echo "[h3] installing git + python3-venv"
  apt-get update -qq && apt-get install -y -qq git python3-venv >/dev/null
fi

# Load ./.env if present (variables already set in the pod config still win).
if [[ -f .env ]]; then
  echo "[h3] loading .env"
  while IFS='=' read -r key value; do
    [[ -z "$key" || "$key" == \#* ]] && continue
    [[ -z "${!key:-}" ]] && export "$key=$value"
  done < .env
fi

exec bash ./scripts/start.sh "$@"
