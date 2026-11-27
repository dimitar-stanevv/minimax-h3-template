#!/usr/bin/env python3
"""
Fetch everything the MiniMax H3 first-frame-to-video workflow needs, plus your
own LoRAs, onto the network volume.

  * MiniMax H3 files come from Comfy-Org/MiniMax-H3 (and lightx2v for the
    8-step turbo LoRA), picked by H3_DIT / H3_TEXT_ENCODER / H3_VAE / H3_TURBO.
  * Your LoRAs come from LORA1, LORA2, ... (any number, any gaps). Each value
    is a link; see parse_source() for every form that is understood.
      LORA<n>_NAME       optional file name to save it as
      LORA<n>_STRENGTH   optional strength for the workflow (default 1.0)

Every file is skipped when it is already on the volume at the right size, so a
second pod on the same volume starts in seconds. Downloads go to a staging
folder on the same disk and are moved into place only when complete.

At the end a manifest of the LoRAs is written to <comfy_data>/.h3-loras.json;
install_workflows.py wires those into the bundled workflow.

Usage:  download_models.py <comfy_data_dir>
        download_models.py --list
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------- catalogue ---
COMFY_REPO = "Comfy-Org/MiniMax-H3"

# key -> (repo, path in repo). The I2V template's defaults are marked (*).
DIT = {
    "pruned_int8_convrot": (COMFY_REPO, "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors"),  # (*) 21.0 GB
    "pruned_fp8_scaled": (COMFY_REPO, "diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors"),
    "pruned_w6a8": (COMFY_REPO, "diffusion_models/minimax_h3_fl2va_pruned_w6a8.safetensors"),
    "pruned_bf16": (COMFY_REPO, "diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors"),
    "int8_convrot": (COMFY_REPO, "diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors"),
    "bf16": (COMFY_REPO, "diffusion_models/minimax_h3_fl2va_bf16.safetensors"),
}
TEXT_ENCODER = {
    "nvfp4_awq": (COMFY_REPO, "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),  # (*) 15.7 GB
    "int8_convrot": (COMFY_REPO, "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"),
    "bf16": (COMFY_REPO, "text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors"),
}
VIDEO_VAE = {
    "int8_convrot": (COMFY_REPO, "vae/minimax_h3_video_vae_int8_convrot.safetensors"),  # (*) 2.8 GB
    "fp16": (COMFY_REPO, "vae/minimax_h3_video_vae_fp16.safetensors"),
}
AUDIO_VAE = (COMFY_REPO, "vae/minimax_h3_audio_vae_fp32.safetensors")  # 0.6 GB, always
TURBO = {
    "8step": ("lightx2v/Minimax-h3-Turbo", "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"),  # (*) 2.0 GB
    "4step": (COMFY_REPO, "loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"),
    "none": None,
}
SAMPLE_IMAGE = (
    "https://raw.githubusercontent.com/Comfy-Org/workflow_templates/main/input/"
    "transparent_rgb_gaming_mouse.png"
)

HF_HOSTS = {"huggingface.co", "hf.co"}


# ----------------------------------------------------------------- logging ---
def human(n: float | None) -> str:
    if n is None:
        return "unknown size"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1000 or unit == "TB":
            return f"{n:.1f} {unit}"
        n /= 1000
    return f"{n:.1f} TB"


def log(msg: str) -> None:
    print(f"\033[1;34m[h3]\033[0m {msg}", flush=True)


def dim(msg: str) -> None:
    print(f"\033[2m     {msg}\033[0m", flush=True)


def warn(msg: str) -> None:
    print(f"\033[1;33m[h3] WARN\033[0m {msg}", file=sys.stderr, flush=True)


def die(msg: str) -> None:
    print(f"\033[1;31m[h3] ERROR\033[0m {msg}", file=sys.stderr, flush=True)
    raise SystemExit(1)


def token() -> str | None:
    return os.environ.get("HF_TOKEN") or None


# ----------------------------------------------------------------- sources ---
@dataclass
class Source:
    kind: str  # "repo" | "bucket" | "http"
    display: str  # safe to print: never carries a query string or a token
    repo_id: str = ""
    repo_type: str = "model"
    revision: str | None = None
    path: str = ""  # path inside the repo / bucket
    url: str = ""  # http only

    @property
    def basename(self) -> str:
        tail = self.path if self.kind != "http" else urllib.parse.urlparse(self.url).path
        return urllib.parse.unquote(tail.rstrip("/").rsplit("/", 1)[-1])


def parse_source(value: str) -> Source:
    """Understands, for a LoRA link:

    hf://buckets/<owner>/<bucket>/<path>                 HF Storage Bucket
    https://huggingface.co/buckets/<owner>/<bucket>/<path>   (also .../resolve|blob|tree/<path>)
    hf://<owner>/<repo>/<path>                           HF model repo, main branch
    https://huggingface.co/<owner>/<repo>/resolve/<rev>/<path>   (blob/ too; datasets/ too)
    any other https:// link                              plain download, no HF token sent
    """
    v = value.strip()
    if v.startswith("hf://"):
        rest = v[len("hf://"):].strip("/")
        if rest.startswith("buckets/"):
            parts = rest.split("/", 3)
            if len(parts) < 4:
                die(f"bucket link needs a file path: {v}")
            _, owner, bucket, path = parts
            return Source("bucket", v, repo_id=f"{owner}/{bucket}", path=path)
        repo_type = "model"
        for prefix, rtype in (("datasets/", "dataset"), ("spaces/", "space")):
            if rest.startswith(prefix):
                rest, repo_type = rest[len(prefix):], rtype
        parts = rest.split("/", 2)
        if len(parts) < 3:
            die(f"hf:// link needs owner/repo/path: {v}")
        owner, repo, path = parts
        return Source("repo", v, repo_id=f"{owner}/{repo}", repo_type=repo_type, path=path)

    u = urllib.parse.urlparse(v)
    if u.scheme not in ("http", "https"):
        die(f"not a link I can download: {v!r}")
    host = (u.hostname or "").lower()
    display = f"{u.scheme}://{u.netloc}{u.path}"  # drop ?query (may hold signed tokens)
    segs = [urllib.parse.unquote(s) for s in u.path.strip("/").split("/") if s]

    if host in HF_HOSTS and segs:
        if segs[0] == "buckets":
            if len(segs) < 4:
                die(f"bucket link needs a file path: {display}")
            owner, bucket, rest = segs[1], segs[2], segs[3:]
            if rest and rest[0] in ("resolve", "blob", "tree", "raw"):
                rest = rest[1:]
            if not rest:
                die(f"bucket link needs a file path: {display}")
            return Source("bucket", display, repo_id=f"{owner}/{bucket}", path="/".join(rest))
        repo_type = "model"
        if segs[0] in ("datasets", "spaces"):
            repo_type = segs[0][:-1]
            segs = segs[1:]
        if len(segs) >= 5 and segs[2] in ("resolve", "blob", "raw"):
            return Source(
                "repo", display, repo_id=f"{segs[0]}/{segs[1]}", repo_type=repo_type,
                revision=segs[3], path="/".join(segs[4:]),
            )
        die(f"unrecognised Hugging Face link (expected .../resolve/<branch>/<file>): {display}")

    return Source("http", display, url=v)


# ---------------------------------------------------------------- download ---
def remote_size(src: Source) -> int | None:
    try:
        if src.kind == "repo":
            from huggingface_hub import get_hf_file_metadata, hf_hub_url

            url = hf_hub_url(src.repo_id, src.path, repo_type=src.repo_type, revision=src.revision)
            return get_hf_file_metadata(url, token=token()).size
        if src.kind == "bucket":
            # Not get_bucket_file_metadata(): in huggingface_hub 1.8 its .size is
            # the Content-Length of a HEAD reply (1168 bytes for a 155 MB LoRA,
            # measured 2026-11-27), which made every download fail its size check.
            # The bucket listing carries the real file size.
            from huggingface_hub import get_bucket_paths_info

            for info in get_bucket_paths_info(src.repo_id, [src.path], token=token()):
                if info.path == src.path:
                    return info.size
            die(f"{src.display}: not found in bucket {src.repo_id}. Check the path.")
        req = urllib.request.Request(src.url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as r:
            n = r.headers.get("Content-Length")
            return int(n) if n else None
    except ImportError:
        die("this huggingface_hub has no Storage Bucket support — run: pip install -U 'huggingface_hub[hf_xet]'")
    except Exception as exc:  # noqa: BLE001 — report and let the download itself decide
        msg = str(exc).splitlines()[0][:200]
        if any(code in msg for code in ("401", "403")):
            die(
                f"{src.display}: access denied ({msg}). Set HF_TOKEN to a token that can "
                "read this repo/bucket."
            )
        if "404" in msg or "not found" in msg.lower():
            die(f"{src.display}: not found ({msg}). Check the link.")
        warn(f"could not read the size of {src.display}: {msg}")
        return None


def staging_root() -> Path | None:
    """Local folder to download into before copying onto a global volume.
    None = stage next to the final file (a network volume, where rename is atomic)."""
    value = os.environ.get("H3_STAGING_DIR", "").strip()
    return Path(value) if value else None


def place(got: Path, final: Path, copy_over: bool) -> None:
    """Move a finished download into place.

    copy_over=True is the global-volume path: object storage has no atomic
    rename and refuses chmod — and shutil.move across file systems uses copy2,
    which copies permission bits and fails there. So: plain byte copy straight
    to the final name, then delete the local copy. A copy cut short leaves a
    file of the wrong size, which the next boot's size check replaces.
    """
    if copy_over:
        with open(got, "rb") as fsrc, open(final, "wb") as fdst:
            shutil.copyfileobj(fsrc, fdst, length=64 * 1024 * 1024)
        got.unlink()
    else:
        os.replace(got, final)


def fetch(src: Source, final: Path) -> None:
    """Download src to final. Skips when present at the right size."""
    final.parent.mkdir(parents=True, exist_ok=True)
    expected = remote_size(src)

    if final.exists():
        actual = final.stat().st_size
        if expected is None or actual == expected:
            dim(f"{final.name} already on the volume ({human(actual)})")
            return
        warn(f"{final.name} is {human(actual)}, source says {human(expected)} — downloading again")
        final.unlink()

    root = staging_root()
    stage = (root / final.parent.name) if root else (final.parent / ".h3-staging")
    stage.mkdir(parents=True, exist_ok=True)

    if expected:
        # A global volume grows by itself; the local staging disk is what can run out.
        free = shutil.disk_usage(stage).free
        if free < expected * 1.1:
            where = ("the pod's local /workspace disk (template: Volume disk)" if root
                     else "the RunPod network volume")
            die(f"only {human(free)} free, need ~{human(expected * 1.1)} for {final.name}. Grow {where}.")

    log(f"downloading {final.name} ({human(expected)}) from {src.display}")
    if root:
        dim(f"staging on local disk, then copying to {final.parent}")
    try:
        if src.kind == "repo":
            from huggingface_hub import hf_hub_download

            got = Path(
                hf_hub_download(
                    repo_id=src.repo_id, filename=src.path, repo_type=src.repo_type,
                    revision=src.revision, local_dir=str(stage), token=token(),
                )
            )
        elif src.kind == "bucket":
            from huggingface_hub import download_bucket_files

            got = stage / final.name
            download_bucket_files(
                src.repo_id, [(src.path, str(got))], raise_on_missing_files=True, token=token()
            )
        else:
            got = stage / (final.name + ".part")
            http_download(src.url, got)
        place(got, final, copy_over=root is not None)
    finally:
        shutil.rmtree(stage, ignore_errors=True)

    actual = final.stat().st_size
    if expected and actual != expected:
        final.unlink()
        die(f"{final.name} finished at {human(actual)} but should be {human(expected)}")
    log(f"{final.name} ready ({human(actual)})")


def http_download(url: str, dest: Path) -> None:
    # Deliberately no Authorization header: HF_TOKEN must never leave Hugging Face.
    req = urllib.request.Request(url, headers={"User-Agent": "minimax-h3-template"})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f, length=16 * 1024 * 1024)


# ------------------------------------------------------------------- LoRAs ---
SAFE_NAME = re.compile(r"^[A-Za-z0-9._\- ()\[\]+]+$")


def user_loras() -> list[dict]:
    found = []
    for key, value in os.environ.items():
        m = re.fullmatch(r"LORA(\d+)", key)
        if m and value.strip():
            found.append((int(m.group(1)), value))
    found.sort()

    out, names = [], {}
    for idx, value in found:
        src = parse_source(value)
        name = (os.environ.get(f"LORA{idx}_NAME") or src.basename).strip()
        if not name:
            die(f"LORA{idx}: cannot tell a file name from the link — set LORA{idx}_NAME")
        if "/" in name or name.startswith(".") or not SAFE_NAME.match(name):
            die(f"LORA{idx}: unsafe file name {name!r} — set LORA{idx}_NAME to a plain file name")
        if not name.lower().endswith((".safetensors", ".pt", ".ckpt", ".bin")):
            name += ".safetensors"
        if name in names:
            die(f"LORA{idx} and LORA{names[name]} would both save as {name} — set LORA{idx}_NAME")
        names[name] = idx
        raw = os.environ.get(f"LORA{idx}_STRENGTH", "1.0")
        try:
            strength = float(raw)
        except ValueError:
            die(f"LORA{idx}_STRENGTH must be a number, got {raw!r}")
        out.append({"index": idx, "source": src, "file": name, "strength": strength})
    return out


# -------------------------------------------------------------------- main ---
def pick(table: dict, key: str, var: str):
    if key not in table:
        die(f"{var}={key!r} is not one of: {', '.join(table)}")
    return table[key]


def list_options() -> None:
    for var, table in (("H3_DIT", DIT), ("H3_TEXT_ENCODER", TEXT_ENCODER),
                       ("H3_VAE", VIDEO_VAE), ("H3_TURBO", TURBO)):
        print(f"{var}:")
        for k, v in table.items():
            print(f"  {k:<22} {v[1] if v else '(no turbo LoRA)'}")
        print()


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("--list", "-l"):
        list_options()
        return 0
    data = Path(argv[0])
    # On a global volume (see lib.sh) the models live there, not under data.
    models = Path(os.environ.get("H3_MODELS_DIR") or data / "models")
    dim(f"models → {models}")

    if not token():
        dim("no HF_TOKEN set — fine for the public MiniMax files, required for a private bucket")

    log("MiniMax H3 files")
    plan = [
        (pick(DIT, os.environ.get("H3_DIT", "pruned_int8_convrot"), "H3_DIT"), "diffusion_models"),
        (pick(TEXT_ENCODER, os.environ.get("H3_TEXT_ENCODER", "nvfp4_awq"), "H3_TEXT_ENCODER"), "text_encoders"),
        (pick(VIDEO_VAE, os.environ.get("H3_VAE", "int8_convrot"), "H3_VAE"), "vae"),
        (AUDIO_VAE, "vae"),
    ]
    turbo = pick(TURBO, os.environ.get("H3_TURBO", "8step"), "H3_TURBO")
    if turbo:
        plan.append((turbo, "loras"))
    for (repo, path), folder in plan:
        src = Source("repo", f"{repo}/{path}", repo_id=repo, path=path)
        fetch(src, models / folder / Path(path).name)

    loras = user_loras()
    if loras:
        log(f"your LoRAs ({len(loras)})")
        for lora in loras:
            fetch(lora["source"], models / "loras" / lora["file"])
    else:
        dim("no LORA1, LORA2, ... set — skipping custom LoRAs")

    manifest = [{"index": l["index"], "file": l["file"], "strength": l["strength"]} for l in loras]
    (data / ".h3-loras.json").write_text(json.dumps(manifest, indent=2))

    sample = data / "input" / Path(urllib.parse.urlparse(SAMPLE_IMAGE).path).name
    if not sample.exists():
        try:
            sample.parent.mkdir(parents=True, exist_ok=True)
            http_download(SAMPLE_IMAGE, sample)
        except Exception as exc:  # noqa: BLE001 — only the demo image
            warn(f"could not fetch the sample image ({exc}); load your own first frame")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
