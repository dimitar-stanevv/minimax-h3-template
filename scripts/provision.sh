#!/usr/bin/env bash
# Bring a pod from empty to ready-to-generate. Idempotent — runs on every start,
# and everything already on the network volume is skipped.

source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

START_TS=$SECONDS

printf '\n%s┌─ MiniMax H3 first frame → video — provisioning ─┐%s\n' "$_C_BLUE" "$_C_RESET"
dim "code      $COMFY_SRC"
dim "data      $COMFY_DATA"
dim "model     dit=$H3_DIT  text=$H3_TEXT_ENCODER  vae=$H3_VAE  turbo=$H3_TURBO"
LORA_VARS="$(env | grep -cE '^LORA[0-9]+=.+' || true)"
dim "loras     ${LORA_VARS} set"

check_gpu

if [[ "${SKIP_COMFY_INSTALL:-0}" != "1" ]]; then
  bash "$REPO_DIR/scripts/install_comfyui.sh"
else
  dim "SKIP_COMFY_INSTALL=1 — using the ComfyUI baked into this image ($(comfyui_version))"
fi

step "Data directories — $COMFY_DATA"
mkdir -p \
  "$COMFY_DATA/models/diffusion_models" \
  "$COMFY_DATA/models/text_encoders" \
  "$COMFY_DATA/models/vae" \
  "$COMFY_DATA/models/loras" \
  "$COMFY_DATA/custom_nodes" \
  "$COMFY_DATA/input" \
  "$COMFY_DATA/output" \
  "$COMFY_DATA/user/default/workflows"
dim "ok"

if [[ "$INSTALL_MANAGER" == "1" ]]; then
  step "ComfyUI-Manager"
  MANAGER_DIR="$COMFY_DATA/custom_nodes/ComfyUI-Manager"
  if [[ -d "$MANAGER_DIR/.git" ]]; then
    dim "already installed"
  else
    git clone --depth 1 https://github.com/Comfy-Org/ComfyUI-Manager.git "$MANAGER_DIR" \
      || warn "ComfyUI-Manager clone failed — continuing without it"
  fi
  if [[ -f "$MANAGER_DIR/requirements.txt" ]]; then
    vpip install --quiet -r "$MANAGER_DIR/requirements.txt" || warn "Manager requirements failed"
  fi
fi

step "Models + your LoRAs"
vpython "$REPO_DIR/scripts/download_models.py" "$COMFY_DATA"

step "Workflows"
FORCE_FLAG=()
[[ "${FORCE_WORKFLOWS:-0}" == "1" ]] && FORCE_FLAG=(--force)
vpython "$REPO_DIR/scripts/install_workflows.py" "$REPO_DIR/workflows" "$COMFY_DATA" "${FORCE_FLAG[@]}"

printf '\n'
ok "provisioning finished in $((SECONDS - START_TS))s"
