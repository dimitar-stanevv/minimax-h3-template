# MiniMax H3 first-frame-to-video on ComfyUI — RunPod template image.
#
# The image carries ComfyUI + its Python environment (slow to install, identical
# on every pod). It deliberately carries NO model files: the ~42 GB of MiniMax
# H3 weights and your LoRAs land on the network volume on first boot and are
# reused by every later pod.

ARG CUDA_IMAGE=nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04
FROM ${CUDA_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    COMFY_SRC=/opt/ComfyUI \
    COMFY_DATA=/workspace/ComfyUI \
    VENV_DIR=/opt/venv \
    SKIP_COMFY_INSTALL=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-dev build-essential \
        git curl ca-certificates \
        openssh-server \
        ffmpeg libgl1 libglib2.0-0 \
        tini \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /run/sshd

WORKDIR /opt/minimax-h3-template

# Scripts first, so editing docs or workflows does not rebuild the ComfyUI layer.
COPY scripts/ ./scripts/

ARG COMFYUI_REF=v0.46.3
# Pinned: there is no GPU at build time, so the driver-based pick cannot run.
# cu128 runs on every CUDA 12.8+ driver, RTX 5090 (Blackwell) included;
# start.sh reinstalls a matching wheel if a host turns out to be older.
ARG TORCH_INDEX_URL="https://download.pytorch.org/whl/cu128"
# The build has no /workspace volume: keep pip's cache inside the layer's tmp.
RUN COMFY_DATA=/tmp/build COMFYUI_REF="${COMFYUI_REF}" TORCH_INDEX_URL="${TORCH_INDEX_URL}" \
    bash ./scripts/install_comfyui.sh \
    && rm -rf /tmp/build

COPY . .

EXPOSE 8188 22

# tini reaps the ComfyUI child cleanly when RunPod stops the pod. -s: RunPod does
# not always run the entrypoint as PID 1, and tini then warns unless it is a subreaper.
ENTRYPOINT ["/usr/bin/tini", "-s", "--"]
CMD ["bash", "/opt/minimax-h3-template/scripts/start.sh"]
