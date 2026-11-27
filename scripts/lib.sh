#!/usr/bin/env bash
# Shared config + helpers. Sourced by every shell script in this folder.
# shellcheck shell=bash

set -euo pipefail

# ---------------------------------------------------------------- logging ---
if [[ -t 1 ]]; then
  _C_RESET=$'\033[0m'; _C_BLUE=$'\033[1;34m'; _C_YEL=$'\033[1;33m'
  _C_RED=$'\033[1;31m'; _C_GRN=$'\033[1;32m'; _C_DIM=$'\033[2m'
else
  _C_RESET=''; _C_BLUE=''; _C_YEL=''; _C_RED=''; _C_GRN=''; _C_DIM=''
fi

log()  { printf '%s[h3]%s %s\n' "$_C_BLUE" "$_C_RESET" "$*"; }
ok()   { printf '%s[h3]%s %s\n' "$_C_GRN"  "$_C_RESET" "$*"; }
dim()  { printf '%s     %s%s\n' "$_C_DIM"  "$*" "$_C_RESET"; }
warn() { printf '%s[h3] WARN%s %s\n' "$_C_YEL" "$_C_RESET" "$*" >&2; }
die()  { printf '%s[h3] ERROR%s %s\n' "$_C_RED" "$_C_RESET" "$*" >&2; exit 1; }
step() { printf '\n%s==>%s %s\n' "$_C_BLUE" "$_C_RESET" "$*"; }

# ------------------------------------------------------------- repo paths ---
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REPO_DIR

# --------------------------------------------------------------- settings ---
# COMFY_SRC   where the ComfyUI *code* lives.
# COMFY_DATA  where models / outputs / workflows / custom_nodes live. On RunPod
#             this must sit on the network volume so it survives pod restarts.
# Same directory in the bootstrap flow; different in the Docker flow (code baked
# into the image, data on the volume).
COMFY_SRC="${COMFY_SRC:-/workspace/ComfyUI}"
COMFY_DATA="${COMFY_DATA:-$COMFY_SRC}"
VENV_DIR="${VENV_DIR:-$COMFY_SRC/venv}"

COMFYUI_REPO="${COMFYUI_REPO:-https://github.com/comfyanonymous/ComfyUI.git}"
# A pinned release, not master: a silent jump to a new ComfyUI is how a working
# pod breaks. MiniMax H3 image-to-video needs 0.30.0 or newer.
COMFYUI_REF="${COMFYUI_REF:-v0.46.3}"
MIN_COMFYUI_VERSION="0.30.0"

# Empty = pick a wheel index from the driver's CUDA version at install time.
TORCH_INDEX_URL="${TORCH_INDEX_URL:-}"

# Which MiniMax H3 files to fetch. See scripts/download_models.py --list.
H3_DIT="${H3_DIT:-pruned_int8_convrot}"
H3_TEXT_ENCODER="${H3_TEXT_ENCODER:-nvfp4_awq}"
H3_VAE="${H3_VAE:-int8_convrot}"
H3_TURBO="${H3_TURBO:-8step}"

# Size the bundled first-frame workflow renders at (input aspect ratio kept).
H3_MEGAPIXELS="${H3_MEGAPIXELS:-0.4}"

INSTALL_MANAGER="${INSTALL_MANAGER:-1}"
COMFY_PORT="${COMFY_PORT:-8188}"
COMFY_EXTRA_ARGS="${COMFY_EXTRA_ARGS:-}"

export COMFY_SRC COMFY_DATA VENV_DIR COMFYUI_REPO COMFYUI_REF MIN_COMFYUI_VERSION
export TORCH_INDEX_URL H3_DIT H3_TEXT_ENCODER H3_VAE H3_TURBO H3_MEGAPIXELS
export INSTALL_MANAGER COMFY_PORT COMFY_EXTRA_ARGS

# ----------------------------------------------------------- global volume ---
# A RunPod GLOBAL volume is object storage: no file locks, no atomic rename, no
# chmod, eventual consistency. It is good for files written once and read many
# times, and nothing else. When one is mounted (at /workspace-global by default)
# only these live on it:
#   $H3_GLOBAL_DIR/models   MiniMax files + your LoRAs (downloaded on local disk
#                           first, then copied over once — no renames, no locks)
#   $H3_GLOBAL_DIR/output   finished videos, copied from the local output folder
#                           by sync_outputs.py once each file stops changing
# Everything that needs a real file system — custom nodes (git), caches, the
# workflow sidebar, inputs, download staging — stays in COMFY_DATA on /workspace.
#
# H3_GLOBAL_DIR=auto (default)  use /workspace-global/minimax-h3 if mounted
# H3_GLOBAL_DIR=/some/path      use that folder
# H3_GLOBAL_DIR=off             never; models + outputs stay in COMFY_DATA
GLOBAL_MOUNT="${GLOBAL_MOUNT:-/workspace-global}"
H3_GLOBAL_DIR="${H3_GLOBAL_DIR:-auto}"
if [[ "$H3_GLOBAL_DIR" == "auto" ]]; then
  if grep -qs " ${GLOBAL_MOUNT} " /proc/mounts; then
    H3_GLOBAL_DIR="$GLOBAL_MOUNT/minimax-h3"
  else
    H3_GLOBAL_DIR=""
  fi
elif [[ "$H3_GLOBAL_DIR" == "off" ]]; then
  H3_GLOBAL_DIR=""
fi

if [[ -n "$H3_GLOBAL_DIR" ]]; then
  H3_MODELS_DIR="$H3_GLOBAL_DIR/models"
  H3_OUTPUT_SYNC_DIR="$H3_GLOBAL_DIR/output"
  # Downloads land on local disk and are copied over: needs room for the
  # largest single file (21 GB with the defaults).
  H3_STAGING_DIR="$COMFY_DATA/.h3-staging"
else
  H3_MODELS_DIR="$COMFY_DATA/models"
  H3_OUTPUT_SYNC_DIR=""
  H3_STAGING_DIR=""   # stage next to the final file; rename is atomic there
fi
export H3_GLOBAL_DIR H3_MODELS_DIR H3_OUTPUT_SYNC_DIR H3_STAGING_DIR

# Keep every cache on the network volume. RunPod's container disk is small; a
# torch wheel plus pip's cache will fill it and the install dies halfway.
export HF_HOME="${HF_HOME:-$COMFY_DATA/.cache/huggingface}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$COMFY_DATA/.cache/pip}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$COMFY_DATA/.cache}"

# ---------------------------------------------------------------- helpers ---
vpython() {
  if [[ -x "$VENV_DIR/bin/python" ]]; then
    "$VENV_DIR/bin/python" "$@"
  else
    python3 "$@"
  fi
}

vpip() { vpython -m pip "$@"; }

have() { command -v "$1" >/dev/null 2>&1; }

# Highest CUDA version this host's driver supports, e.g. "12.8". Empty if no GPU.
driver_cuda_version() {
  nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: *\([0-9]*\.[0-9]*\).*/\1/p' | head -1
}

# Pick a torch wheel index the driver can actually run. PyPI's default torch
# tracks the newest CUDA, so a host whose driver is one release behind fails
# with "The NVIDIA driver on your system is too old". RTX 5090 (Blackwell)
# needs cu128 or newer.
torch_index_for_driver() {
  local v="${1:-}" major minor
  [[ -z "$v" ]] && { echo "https://download.pytorch.org/whl/cu128"; return; }
  major="${v%%.*}"; minor="${v##*.}"
  if   (( major >= 13 )); then echo "https://download.pytorch.org/whl/cu130"
  elif (( major == 12 && minor >= 8 )); then echo "https://download.pytorch.org/whl/cu128"
  elif (( major == 12 && minor >= 6 )); then echo "https://download.pytorch.org/whl/cu126"
  else echo "https://download.pytorch.org/whl/cu124"; fi
}

# "0.46.3" from ComfyUI's comfyui_version.py, empty if unknown.
comfyui_version() {
  sed -n 's/^__version__ *= *"\(.*\)"/\1/p' "$COMFY_SRC/comfyui_version.py" 2>/dev/null | head -1
}

# version_lt 0.29.1 0.30.0 → true
version_lt() {
  [[ "$1" != "$2" ]] && [[ "$(printf '%s\n%s\n' "$1" "$2" | sort -V | head -1)" == "$1" ]]
}

check_gpu() {
  if ! have nvidia-smi; then
    warn "nvidia-smi not found — is this a GPU pod? ComfyUI would fall back to CPU."
    return
  fi
  local name mem
  name="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
  mem="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)"
  if [[ ! "$mem" =~ ^[0-9]+$ ]]; then
    # A MIG slice (e.g. "RTX PRO 6000 MIG 48GB") answers "[Insufficient
    # Permissions]" here: the container may not query the parent card. Ask torch,
    # which sees the slice's own memory.
    mem="$(vpython -c 'import torch; print(torch.cuda.mem_get_info()[1] // 2**20)' 2>/dev/null | tail -1)"
    name="${name} (MIG slice)"
  fi
  if [[ ! "$mem" =~ ^[0-9]+$ ]]; then
    dim "GPU: ${name} (VRAM not reported)"
    return
  fi
  dim "GPU: ${name} (${mem} MiB)"
  if (( mem < 30000 )); then
    warn "${mem} MiB VRAM. The default files are a 21 GB video model plus a 15.7 GB"
    warn "text encoder; ComfyUI swaps them, but under 32 GB expect heavy offloading."
  fi
}
