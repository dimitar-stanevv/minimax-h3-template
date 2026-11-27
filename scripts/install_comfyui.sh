#!/usr/bin/env bash
# Install ComfyUI + its Python environment. Idempotent: safe on every start.

source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

step "ComfyUI code — $COMFY_SRC"

if [[ -d "$COMFY_SRC/.git" ]]; then
  # Not updated by default: a silent pull on every start is how a working pod
  # breaks one morning. UPDATE_COMFYUI=1 moves it to COMFYUI_REF.
  if [[ "${UPDATE_COMFYUI:-0}" == "1" ]]; then
    log "UPDATE_COMFYUI=1 — moving to $COMFYUI_REF"
    git -C "$COMFY_SRC" fetch --depth 1 origin "$COMFYUI_REF"
    git -C "$COMFY_SRC" checkout -q FETCH_HEAD
  else
    dim "already cloned at $(git -C "$COMFY_SRC" describe --tags --always 2>/dev/null) (UPDATE_COMFYUI=1 to move to $COMFYUI_REF)"
  fi
elif [[ -f "$COMFY_SRC/main.py" ]]; then
  dim "found a non-git ComfyUI install, leaving it alone"
else
  log "cloning ComfyUI $COMFYUI_REF"
  mkdir -p "$(dirname "$COMFY_SRC")"
  if ! git clone --depth 1 --branch "$COMFYUI_REF" "$COMFYUI_REPO" "$COMFY_SRC" 2>/dev/null; then
    # COMFYUI_REF was probably a commit SHA, which --branch will not take.
    git clone "$COMFYUI_REPO" "$COMFY_SRC"
    git -C "$COMFY_SRC" checkout -q "$COMFYUI_REF"
  fi
fi
[[ -f "$COMFY_SRC/main.py" ]] || die "no main.py in $COMFY_SRC — ComfyUI install looks broken"

VER="$(comfyui_version)"
if [[ -n "$VER" ]] && version_lt "$VER" "$MIN_COMFYUI_VERSION"; then
  warn "ComfyUI $VER is older than $MIN_COMFYUI_VERSION — the MiniMax H3 nodes are missing."
  warn "Restart with UPDATE_COMFYUI=1 (moves to $COMFYUI_REF)."
fi

step "Python environment — $VENV_DIR"

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  log "creating venv"
  python3 -m venv "$VENV_DIR"
fi
vpip install --quiet --upgrade pip wheel

if ! vpython -c "import torch" 2>/dev/null; then
  INDEX="$TORCH_INDEX_URL"
  if [[ -z "$INDEX" ]]; then
    INDEX="$(torch_index_for_driver "$(driver_cuda_version)")"
  fi
  log "installing torch from $INDEX (the slow part, ~5 min)"
  # No torchaudio: ComfyUI 0.46 never imports it (audio is decoded by its own
  # VAE nodes), and its newest CUDA 13 build (2.11) no longer matches torch —
  # the cu130 index pairs torch 2.14 with torchaudio 2.11.
  vpip install torch torchvision --index-url "$INDEX"
else
  dim "torch $(vpython -c 'import torch;print(torch.__version__)') already present"
fi

log "installing ComfyUI requirements"
vpip install --quiet -r "$COMFY_SRC/requirements.txt"

# huggingface_hub 1.x with hf_xet: Xet-accelerated model downloads, and the
# Storage Bucket API (download_bucket_files) used for private LoRA buckets.
log "installing download helpers"
vpip install --quiet --upgrade "huggingface_hub[hf_xet]>=1.8"
vpython -c "from huggingface_hub import download_bucket_files" \
  || die "huggingface_hub has no Storage Bucket support — LoRAs from buckets would fail"

ok "ComfyUI $(comfyui_version) + Python environment ready"
