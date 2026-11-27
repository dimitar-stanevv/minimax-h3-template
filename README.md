# minimax-h3-template

RunPod + ComfyUI template for **[MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)** first frame → video, with sound. It's built for an **RTX 5090** and a **network volume** or a **global volume**, and it loads your own LoRAs from environment variables (`LORA1`, `LORA2`, …), private Hugging Face buckets included.

Start a pod and open ComfyUI. In the workflow sidebar, the **"MiniMax H3 - first frame to video"** workflow is already pointed at the downloaded models, and your LoRAs are already wired in.

---

> [!WARNING]
> **Read the license before you run this.** The [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) (2 Aug 2026) grants rights only *outside* its "Excluded Territories": **the European Union, the United Kingdom, South Korea and the United States**. Section V.4 forbids using, reproducing or displaying the model *or its outputs* outside the territory where the license applies. People and companies in those regions are told to apply for a licence at [platform.minimax.io/h3-license](https://platform.minimax.io/h3-license). Commercial users with more than US$20M in yearly revenue need written permission, and products have to show "MiniMax H3". This template only downloads the official files. Whether you may run them is between you and MiniMax.

---

## What a pod does on boot

1. **Checks the GPU and torch.** If the host driver is older than the torch wheel, it reinstalls a torch that matches the driver.
2. **Downloads the MiniMax H3 files** (~42 GB) to the network volume. A file that is already there at the right size is skipped, so only the first pod on a volume waits.
3. **Downloads your LoRAs** from `LORA1`, `LORA2`, … the same way.
4. **Builds the workflow** from ComfyUI's official [MiniMax H3 I2V template](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_minimax_h3_i2v.json), with three changes:
   - **The video size follows your first frame.** The official template renders a fixed 1:1 640×640, which squashes any photo that isn't square. Here the photo's aspect ratio is kept at `H3_MEGAPIXELS` (0.4 by default).
   - **The loaders point at the files you downloaded.**
   - **Everything is on the canvas.** The official template hides the pipeline inside one subgraph node; here it's unpacked, so every loader, switch and sampler setting is visible.
   - **LoRA slots.** Four green *LoRA slot* nodes (`H3_LORA_SLOTS`) sit between the model loader and everything that uses the model, so they apply with turbo on and off. All start at **strength 0, which means off**, and the dropdowns list every LoRA you downloaded. Pick per run.
5. **Starts ComfyUI** on port 8188. Models download *before* ComfyUI starts because ComfyUI only scans its model folders at startup.

The official template is also installed, unchanged, as *"MiniMax H3 - official I2V template"*.

## The files (defaults = the official template)

| What | File | Size | Folder |
|---|---|---|---|
| Video model (first/last frame) | `minimax_h3_fl2va_pruned_int8_convrot.safetensors` | 21.0 GB | `diffusion_models` |
| Text encoder (Qwen3-VL 32B, FP4) | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | 15.7 GB | `text_encoders` |
| Video VAE | `minimax_h3_video_vae_int8_convrot.safetensors` | 2.8 GB | `vae` |
| Audio VAE | `minimax_h3_audio_vae_fp32.safetensors` | 0.6 GB | `vae` |
| Turbo LoRA, 8 steps | `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` | 2.0 GB | `loras` |

Sources: [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) and [lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo). For other variants, set `H3_DIT`, `H3_TEXT_ENCODER`, `H3_VAE` or `H3_TURBO`; `scripts/download_models.py --list` shows every option.

**Why these files fit a 5090.** The card has 32 GB of VRAM. The video model and the text encoder don't fit at the same time, but they're never needed at the same time: ComfyUI encodes the prompt, moves the text encoder off the GPU and loads the video model. The FP4 text encoder runs natively on Blackwell (RTX 50xx) cards. Pick a pod with at least ~64 GB of system RAM so the model that's off the GPU has somewhere to wait.

---

## Setup

### 1. Push this repo to GitHub, let Actions build the image

On every push to `main`, `.github/workflows/build.yml` builds the image and publishes `ghcr.io/dimitar-stanevv/minimax-h3-template:latest`. The torch install is the slow part of the first build; later builds reuse the cached layers. Then:

- GitHub → your profile → **Packages** → `minimax-h3-template` → **Package settings** → **Change visibility → Public**. If you'd rather keep it private, add a GHCR username and token as RunPod **Container Registry Credentials** and select them in the template.

Don't build locally on Apple Silicon. `--platform linux/amd64` runs under emulation and takes about an hour.

### 2. Create the network volume

RunPod → **Storage → New Network Volume**:

- **Datacenter:** one that has RTX 5090s. A volume ties every pod to its datacenter, so check 5090 availability there first.
- **Size: 100 GB.** That's ~42 GB of MiniMax files, your LoRAs, outputs and caches, plus room for a second model variant. 75 GB works if you stick to the defaults.

### 3. Store your Hugging Face token as a secret

RunPod → **Secrets → Create Secret**, name `hf_token`, value = a Hugging Face token that can **read your private bucket**. A fine-grained token with read access to that bucket is the safest choice.

### 4. Create the template

RunPod → **My Templates → New Template**:

| Field | Value |
|---|---|
| Template type | Pod |
| Container image | `ghcr.io/dimitar-stanevv/minimax-h3-template:latest` |
| Container disk | 30 GB |
| Volume mount path | `/workspace` |
| Expose HTTP ports | `8188` |
| Expose TCP ports | `22` (optional, SSH) |
| Environment variables | see below |

```
HF_TOKEN={{ RUNPOD_SECRET_hf_token }}
LORA1=hf://buckets/<you>/<bucket>/my-style.safetensors
LORA2=hf://buckets/<you>/<bucket>/my-character.safetensors
LORA2_STRENGTH=0.8
```

### 5. Deploy

**Pods → Deploy** → pick the network volume → **RTX 5090** → your template.

> **Filter for CUDA 13.0 or newer.** In the deploy page's filters, set **CUDA version** to 13.0+. The image ships a CUDA 13 build of PyTorch, because ComfyUI only turns on its fast int8 / FP4 kernels with one, and otherwise warns that "performance will be terrible". On an older host the pod still starts: it reinstalls a CUDA 12.8 build (a few extra minutes on every boot) and runs much slower.

In the pod's logs, the first boot shows the ~42 GB download, and every later pod skips it. When the log says `starting ComfyUI`, click **Connect → HTTP 8188** (that's `https://<POD_ID>-8188.proxy.runpod.net`).

To change LoRAs, edit the variables on the pod (**Edit Pod**) or on the template, then restart. Files that are already downloaded are kept.

---

## Global volume instead of a network volume

A RunPod [global volume](https://docs.runpod.io/storage/globalvolume.md) isn't tied to a datacenter, so you can grab an RTX 5090 wherever one is free and still find your models there. Under the hood it's object storage, not a real file system: no file locks, no atomic renames, no permission changes, and changes may take a moment to show up on other pods. The template handles this. When a global volume is mounted at **`/workspace-global`**, only files that are written once go there:

| On the global volume (`/workspace-global/minimax-h3/`) | On the pod's own `/workspace` disk |
|---|---|
| `models/`: MiniMax files + your LoRAs | ComfyUI-Manager (a git clone), pip/HF caches |
| `output/`: finished videos | the workflow sidebar, input images |
| | download staging, ComfyUI's own output folder |

- **Downloads** land on the local disk first and are copied onto the global volume in one pass, with no renames and no locks. A copy that's cut short has the wrong size, and the next boot replaces it.
- **Videos** are written locally, because the MP4 writer jumps back to patch the file header, which object storage handles badly. A background loop copies each video to `output/` on the global volume once it has stopped changing (about 15–35 s after it finishes). Nothing is ever deleted there.

### Steps

1. **Storage → + New volume → Storage type: Global volume.** Give it a name. There's no size or datacenter to choose.
2. In your template, set **Volume disk** to **50 GB** and keep **Volume mount path** at `/workspace`. That's the pod's own local disk, and it has to hold the largest file (21 GB) while it's being copied over.
3. **Pods → Deploy** → an **RTX 5090** in any datacenter → your template → **Storage → + Add volume** → pick the global volume → set its mount path to **`/workspace-global`**.
4. Same environment variables as before. The pod log should say `global    /workspace-global/minimax-h3`. The first pod downloads the ~42 GB; later pods in any datacenter find the files already there.

> **Mount it at `/workspace-global`, not `/workspace`.** If the global volume sits at `/workspace`, the git clone, the caches and the staging folder all end up on object storage, which is exactly what RunPod advises against. The log line `/workspace is <type>` shows what's mounted there.

Things to know:
- **Load speed.** Models are read from the global volume each time a pod starts. RunPod publishes no speed figures, so time your first generation before relying on it.
- **Older videos.** Videos made on other pods are on the global volume, but ComfyUI's output list on a new pod starts empty. Find them in `/workspace-global/minimax-h3/output/` over SSH, or in Jupyter if your pod has it.
- **Cost.** Storage is billed per GB stored, plus requests: reads are $0.0005 and writes $0.005 per 1,000. If your RunPod balance reaches $0, the global volume is deleted after 15 days.
- **Different path.** To use another location, set `H3_GLOBAL_DIR=/some/path`. `H3_GLOBAL_DIR=off` ignores a mounted global volume.

---

## LoRAs

Use one variable per LoRA, as many as you like. Gaps are fine (`LORA1`, `LORA3`, `LORA10`), and they're applied in number order.

| Variable | Meaning |
|---|---|
| `LORA<n>` | Link to the file (forms below) |
| `LORA<n>_STRENGTH` | Optional. When set, this LoRA is pre-loaded into a slot at that strength. Without it, every slot starts off. |
| `LORA<n>_NAME` | File name to save it as. The default is taken from the link. |

These link forms are understood:

```
hf://buckets/<owner>/<bucket>/<path/file.safetensors>               ← Storage Bucket (private OK)
https://huggingface.co/buckets/<owner>/<bucket>/<path/file.safetensors>
https://huggingface.co/<owner>/<repo>/resolve/main/<file.safetensors>  ← model repo (private OK)
https://anything-else.example/file.safetensors                      ← plain download
```

Bucket files are fetched with `huggingface_hub`'s `download_bucket_files` (Xet transfer), authenticated with `HF_TOKEN`. **The token is only ever sent to Hugging Face.** A plain `https://` link to any other host is downloaded without it, and query strings (signed URLs) are never printed in the logs.

To stop using a LoRA, remove its variable and restart. The file stays on the volume but is no longer wired in. To delete it, remove it from `/workspace/ComfyUI/models/loras/`.

If a LoRA doesn't show up, the boot log names the reason: **access denied** (the token can't read the bucket), **not found** (wrong path), or two LoRAs **would save under the same name** (set `LORA<n>_NAME`).

---

## Generating

1. Open **MiniMax H3 - first frame to video** from the workflow sidebar.
2. **Load Image**: your first frame.
3. Set these on the canvas:
   - **MiniMax H3 Image To Video → prompt**: describe motion, camera and sound. H3 generates audio in the same pass, so an `Audio:` line in the prompt is used.
   - **Float (duration)**: seconds, at 24 fps. It snaps to the model's 17k+5 frame grid.
   - **Boolean (Enable Lightning LoRA)**: true = the turbo LoRA at **8 steps** instead of 20. It's much faster, at a small quality cost.
   - **LoRA slots** (green, under the model loader): pick a LoRA and raise its strength (0.6–1.0 is a good start). Leave unused slots at 0. For more than four, copy a slot and wire it into the chain.
4. Optional: wire a second **Load Image** into **last_frame** to make the video end on a given frame.
5. **Run.** The MP4, sound included, lands in `/workspace/ComfyUI/output/video/`.

For a larger video, raise `H3_MEGAPIXELS` (for example `0.6`, or `0.98` for ~1344×768 at 16:9) and restart, or edit the **ImageScaleToTotalPixels** node. Larger sizes and longer durations need more VRAM and time. Find the limit on your card with short clips first.

> The generated workflow is **rebuilt on every boot** so it follows your `LORA<n>` variables. Save your own edits under a different name (Workflow → Save As).

---

## All settings

Full list with comments: [`.env.example`](.env.example).

| Variable | Default | |
|---|---|---|
| `HF_TOKEN` | — | Needed for private buckets/repos. Use a RunPod secret. |
| `LORA<n>`, `_STRENGTH`, `_NAME` | — | Your LoRAs, see above |
| `H3_DIT` | `pruned_int8_convrot` | Video model variant |
| `H3_TEXT_ENCODER` | `nvfp4_awq` | Text encoder variant |
| `H3_VAE` | `int8_convrot` | Video VAE variant |
| `H3_TURBO` | `8step` | `8step`, `4step` or `none` |
| `H3_MEGAPIXELS` | `0.4` | Output size; the aspect ratio follows the first frame |
| `H3_LORA_SLOTS` | `4` | LoRA slot nodes in the workflow, all off by default |
| `COMFY_EXTRA_ARGS` | — | Extra ComfyUI flags, e.g. `--reserve-vram 2` |
| `INSTALL_MANAGER` | `1` | Install ComfyUI-Manager |
| `H3_GLOBAL_DIR` | `auto` | Models + finished videos on a global volume at `/workspace-global`; a path, or `off` |
| `SKIP_PROVISION` | `0` | `1` = skip every check and download, start ComfyUI immediately |
| `FORCE_WORKFLOWS` | `0` | `1` = also re-copy the official reference template |
| `COMFY_DATA` | `/workspace/ComfyUI` | Models, outputs, workflows. Must be on the volume. |

## Without building an image

On any running RunPod pod with a CUDA image and the network volume:

```bash
git clone https://github.com/dimitar-stanevv/minimax-h3-template.git /workspace/minimax-h3-template
```

```bash
cd /workspace/minimax-h3-template && cp .env.example .env && nano .env && ./bootstrap.sh
```

This installs ComfyUI (`COMFYUI_REF`, `v0.46.3` by default) and its venv on the volume too. The first run is slower; later runs reuse everything.

Already have an older ComfyUI at `/workspace/ComfyUI`? The bootstrap flow leaves it alone and warns if it's older than 0.30.0, the first release with MiniMax H3 nodes. Add `UPDATE_COMFYUI=1` once to move it to `COMFYUI_REF`. The image flow isn't affected, because its ComfyUI lives in the image.

## Layout

```
Dockerfile                    the RunPod image (ComfyUI + venv, no models)
.github/workflows/build.yml   builds it on GitHub Actions → GHCR
bootstrap.sh                  no-Docker setup on an existing pod
scripts/
  start.sh                    entrypoint: provision, torch preflight, exec ComfyUI
  provision.sh                idempotent boot steps
  install_comfyui.sh          ComfyUI + venv + torch + huggingface_hub
  download_models.py          MiniMax files + LORA<n> downloads, size-checked
  install_workflows.py        builds the first-frame workflow from the official one
  sync_outputs.py             copies finished videos to a global volume
  selftest.py                 offline checks (make check)
workflows/
  video_minimax_h3_i2v.upstream.json   ComfyUI's official template, pinned copy
```

`make check` runs the offline tests: link parsing, LoRA variables, and the workflow rewrite with link-integrity checks.

## When something goes wrong

- **A LoRA or model is "missing" in the workflow, but the file is on the volume.** ComfyUI only scans its model folders at startup. Restart the pod, or use ComfyUI-Manager → Restart. Refresh isn't enough.
- **`The NVIDIA driver on your system is too old`.** `start.sh` reinstalls a matching torch automatically. If that fails, rebuild with `--build-arg TORCH_INDEX_URL=…cu126`.
- **Out of memory on longer or larger videos.** Lower `H3_MEGAPIXELS` or the duration, or add `COMFY_EXTRA_ARGS=--reserve-vram 2`.
- **The official template changed upstream.** The workflow is built from the pinned copy in `workflows/`, so an upstream change can't break a running setup. To take a newer one, replace that file and run `make check`.

## Credits

[MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) by MiniMax, under the MiniMax H3 Community License. ComfyUI repackaging and the I2V template by [Comfy-Org](https://huggingface.co/Comfy-Org/MiniMax-H3). Turbo LoRA by [lightx2v](https://huggingface.co/lightx2v/Minimax-h3-Turbo).
