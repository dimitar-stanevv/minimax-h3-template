#!/usr/bin/env bash
# Container / pod entrypoint: provision, then hand the process over to ComfyUI.
# Models are downloaded BEFORE ComfyUI starts on purpose: ComfyUI caches its
# model lists at startup, so a file that lands later does not show up in the
# loader dropdowns until a restart.

source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

# RunPod convention: if the pod was launched with an SSH key, wire it up.
if [[ -n "${PUBLIC_KEY:-}" ]] && [[ -d /etc/ssh ]]; then
  mkdir -p /root/.ssh && chmod 700 /root/.ssh
  grep -qxF "$PUBLIC_KEY" /root/.ssh/authorized_keys 2>/dev/null \
    || echo "$PUBLIC_KEY" >> /root/.ssh/authorized_keys
  chmod 600 /root/.ssh/authorized_keys
  ssh-keygen -A >/dev/null 2>&1 || true
  service ssh start >/dev/null 2>&1 || /usr/sbin/sshd 2>/dev/null || true
fi

if [[ "${SKIP_PROVISION:-0}" != "1" ]]; then
  bash "$REPO_DIR/scripts/provision.sh"
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

PY="python3"
[[ -x "$VENV_DIR/bin/python" ]] && PY="$VENV_DIR/bin/python"

EXTRA_ARGS=()
if [[ -n "${COMFY_EXTRA_ARGS// /}" ]]; then
  read -r -a EXTRA_ARGS <<< "$COMFY_EXTRA_ARGS"
fi

# --- torch / CUDA preflight -------------------------------------------------
# A torch wheel built for a newer CUDA than the host driver fails with "The
# NVIDIA driver on your system is too old". Catch it now rather than at the
# first sampler run, and repair it when the venv is writable.
if TORCH_INFO="$("$PY" -c 'import torch; print("torch", torch.__version__, "cuda", torch.version.cuda); assert torch.cuda.is_available()' 2>&1)"; then
  dim "$(printf '%s' "$TORCH_INFO" | head -1) — CUDA available"
else
  warn "torch cannot use this GPU:"
  printf '%s\n' "$TORCH_INFO" | tail -3 | sed 's/^/     /' >&2
  DRIVER_CUDA="$(driver_cuda_version)"
  FIX_INDEX="${TORCH_INDEX_URL:-$(torch_index_for_driver "$DRIVER_CUDA")}"
  if [[ "${AUTO_FIX_TORCH:-1}" == "1" && -w "$VENV_DIR" ]]; then
    warn "driver supports CUDA ${DRIVER_CUDA:-unknown} — reinstalling torch from $FIX_INDEX"
    "$PY" -m pip install --quiet --force-reinstall torch torchvision torchaudio --index-url "$FIX_INDEX" \
      || die "torch reinstall failed"
    "$PY" -c 'import torch; assert torch.cuda.is_available()' \
      || die "torch still cannot see the GPU after reinstall"
    ok "torch repaired for CUDA ${DRIVER_CUDA}"
  else
    die "driver supports CUDA ${DRIVER_CUDA:-unknown}; rebuild with --build-arg TORCH_INDEX_URL=$FIX_INDEX"
  fi
fi

# ComfyUI only turns on comfy-kitchen's fast CUDA kernels with a CUDA 13 torch.
# Say so plainly, with the one fix that works: a host whose driver is new enough.
TORCH_CUDA_MAJOR="$("$PY" -c 'import torch; print((torch.version.cuda or "0").split(".")[0])' 2>/dev/null || echo 0)"
if (( TORCH_CUDA_MAJOR < 13 )); then
  DRIVER_CUDA="$(driver_cuda_version)"
  warn "torch is a CUDA ${TORCH_CUDA_MAJOR}.x build (host driver supports CUDA ${DRIVER_CUDA:-unknown}):"
  warn "ComfyUI's fast int8 / FP4 kernels stay OFF and generation is much slower."
  warn "Deploy on a host with CUDA 13.0+ (RunPod deploy page → filter: CUDA version)."
fi

# --- global volume ----------------------------------------------------------
# Models are read straight from the global volume. Videos are written locally
# and copied over by sync_outputs.py once finished (see lib.sh for why).
if [[ -n "$H3_GLOBAL_DIR" ]]; then
  mkdir -p "$H3_MODELS_DIR" "$H3_OUTPUT_SYNC_DIR" "$COMFY_DATA/output"
  EXTRA_ARGS+=(--models-directory "$H3_MODELS_DIR")
  dim "global volume: models from $H3_MODELS_DIR, videos copied to $H3_OUTPUT_SYNC_DIR"
  "$PY" "$REPO_DIR/scripts/sync_outputs.py" "$COMFY_DATA/output" "$H3_OUTPUT_SYNC_DIR" &
fi
if have findmnt; then
  dim "/workspace is $(findmnt -no FSTYPE,SOURCE --target /workspace 2>/dev/null | head -1)"
fi

printf '\n'
ok "starting ComfyUI on port $COMFY_PORT"
if [[ -n "${RUNPOD_POD_ID:-}" ]]; then
  dim "open  https://${RUNPOD_POD_ID}-${COMFY_PORT}.proxy.runpod.net"
else
  dim "open  http://localhost:${COMFY_PORT}"
fi
dim "workflow sidebar → \"MiniMax H3 - first frame to video\""
printf '\n'

cd "$COMFY_SRC"
exec "$PY" main.py \
  --listen 0.0.0.0 \
  --port "$COMFY_PORT" \
  --base-directory "$COMFY_DATA" \
  --disable-auto-launch \
  "${EXTRA_ARGS[@]}"
