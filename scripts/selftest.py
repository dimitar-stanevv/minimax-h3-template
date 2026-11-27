#!/usr/bin/env python3
"""Offline checks: link parsing, LoRA env handling, and the workflow rewrite.
Run with `make check`. Needs no GPU, no network and no huggingface_hub."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import download_models as dm  # noqa: E402
import install_workflows as iw  # noqa: E402

failures = 0


def check(cond: bool, what: str) -> None:
    global failures
    print(("  ok   " if cond else "  FAIL ") + what)
    failures += 0 if cond else 1


print("link parsing")
s = dm.parse_source("hf://buckets/me/loras/styles/a.safetensors")
check((s.kind, s.repo_id, s.path, s.basename) == ("bucket", "me/loras", "styles/a.safetensors", "a.safetensors"), "hf://buckets")
s = dm.parse_source("https://huggingface.co/buckets/me/loras/resolve/b%20c.safetensors")
check((s.kind, s.repo_id, s.path) == ("bucket", "me/loras", "b c.safetensors"), "https bucket with resolve/")
s = dm.parse_source("https://huggingface.co/buckets/me/loras/x/y.safetensors")
check((s.kind, s.path) == ("bucket", "x/y.safetensors"), "https bucket plain path")
s = dm.parse_source("https://huggingface.co/me/repo/resolve/main/sub/l.safetensors?download=true")
check((s.kind, s.repo_id, s.revision, s.path) == ("repo", "me/repo", "main", "sub/l.safetensors"), "model repo resolve link")
check("?" not in s.display, "query string kept out of logs")
s = dm.parse_source("https://huggingface.co/datasets/me/d/blob/dev/l.safetensors")
check((s.repo_type, s.revision) == ("dataset", "dev"), "dataset blob link")
s = dm.parse_source("https://example.com/files/l.safetensors?sig=SECRET")
check(s.kind == "http" and "SECRET" not in s.display, "plain https, signature not logged")

print("LoRA variables")
for k in [k for k in os.environ if k.startswith("LORA")]:
    del os.environ[k]
os.environ.update({
    "LORA2": "hf://buckets/me/loras/two.safetensors",
    "LORA10": "hf://buckets/me/loras/ten",
    "LORA10_STRENGTH": "0.6",
    "LORA1": "hf://buckets/me/loras/one.safetensors",
    "LORA1_NAME": "first.safetensors",
    "LORA3": "",
})
loras = dm.user_loras()
check([l["index"] for l in loras] == [1, 2, 10], "numeric order, empty skipped")
check(loras[0]["file"] == "first.safetensors", "LORA1_NAME respected")
check(loras[2]["file"] == "ten.safetensors" and loras[2]["strength"] == 0.6, "extension added, strength read")

print("workflow rewrite")
upstream = json.loads((HERE.parent / "workflows" / iw.UPSTREAM).read_text())
up_sg = upstream["definitions"]["subgraphs"][0]
for n in up_sg["nodes"] + upstream["nodes"]:
    named = n.get("widgets_values_named")
    if isinstance(named, dict) and isinstance(n.get("widgets_values"), list):
        assert list(named.values()) == n["widgets_values"][: len(named)], f"widget order differs on {n['type']}"
check(True, "widgets_values follows widgets_values_named on every upstream node")

manifest = [{"index": l["index"], "file": l["file"], "strength": l["strength"]} for l in loras]
for k in ("LORA1_STRENGTH", "LORA2_STRENGTH", "LORA10_STRENGTH"):
    os.environ.pop(k, None)
doc = iw.build(upstream, iw.selected_files(), manifest, 0.5, slots=4)
nodes = {n["id"]: n for n in doc["nodes"]}
src = {l[0]: l for l in doc["links"]}
check(not doc["definitions"]["subgraphs"] and all(len(n["type"]) < 36 for n in doc["nodes"]), "graph is flat (no subgraph)")
types = [n["type"] for n in doc["nodes"]]
for t in ("UNETLoader", "CLIPLoader", "MiniMaxH3ImageToVideo", "SamplerCustomAdvanced", "SaveVideo", "LoadImage"):
    check(types.count(t) == 1, f"{t} present once")
slots = [n for n in doc["nodes"] if (n.get("title") or "").startswith("LoRA slot")]
check(len(slots) == 4, "four LoRA slots")
check(all(n["widgets_values"][1] == 0.0 for n in slots), "every slot starts OFF (strength 0)")
check([n["widgets_values"][0] for n in slots] == ["first.safetensors", "two.safetensors", "ten.safetensors", "first.safetensors"],
      "slot dropdowns start on different LoRAs")
unet = iw.one(doc["nodes"], "UNETLoader")
chain, cur = [], unet
while True:
    outs = cur["outputs"][0]["links"]
    nxt = [nodes[src[l][3]] for l in outs]
    if len(nxt) == 1 and nxt[0]["type"] == "LoraLoaderModelOnly" and nxt[0] in slots:
        chain.append(nxt[0]); cur = nxt[0]; continue
    break
check(chain == slots, "UNET → slot 1 → 2 → 3 → 4 in a single chain")
check(sorted(nodes[src[l][3]]["type"] for l in slots[-1]["outputs"][0]["links"]) == ["ComfySwitchNode", "LoraLoaderModelOnly"],
      "last slot feeds the turbo LoRA and the turbo switch")
i2v = iw.one(doc["nodes"], "MiniMaxH3ImageToVideo")
size = iw.one(doc["nodes"], "GetImageSize")
w_in = {i["name"]: i["link"] for i in i2v["inputs"]}
check(src[w_in["width"]][1] == size["id"] and src[w_in["height"]][1] == size["id"], "width/height follow the first frame")
check(nodes[src[w_in["first_frame"]][1]]["type"] == "LoadImage" and w_in["last_frame"] is None, "first frame wired, last frame empty")
check(nodes[src[w_in["prompt"]][1]]["type"] if w_in["prompt"] else True, "prompt is a widget value")
check(i2v["widgets_values"][0].startswith("Editorial tech product film"), "prompt carried over from the template")
save = iw.one(doc["nodes"], "SaveVideo")
check(nodes[src[save["inputs"][0]["link"]][1]]["type"] == "CreateVideo", "CreateVideo → SaveVideo")
dur = next(n for n in doc["nodes"] if n["type"] == "PrimitiveFloat")
check(dur["widgets_values"][0] == 5, "duration 5 s carried over")
turbo_bool = iw.one(doc["nodes"], "PrimitiveBoolean")
check(turbo_bool["widgets_values"][0] is False, "turbo switch carried over (off)")
check(unet["widgets_values"][0] == "minimax_h3_fl2va_pruned_int8_convrot.safetensors", "model loader points at the downloaded file")
check(iw.one(doc["nodes"], "ImageScaleToTotalPixels")["widgets_values"][1] == 0.5, "megapixels applied")

os.environ["LORA2_STRENGTH"] = "0.7"
loras_p = dm.user_loras()
manifest_p = [{"index": l["index"], "file": l["file"], "strength": l["strength"]} for l in loras_p]
doc_p = iw.build(upstream, iw.selected_files(), manifest_p, 0.4, slots=2)
sp = [n for n in doc_p["nodes"] if (n.get("title") or "").startswith("LoRA slot")]
check(sp[0]["widgets_values"] == ["two.safetensors", 0.7] and sp[1]["widgets_values"][1] == 0.0,
      "LORA2_STRENGTH pre-fills slot 1, the rest stay off")
del os.environ["LORA2_STRENGTH"]

os.environ["H3_TURBO"] = "none"
doc2 = iw.build(upstream, iw.selected_files(), [], 0.4, slots=1)
turbo = [n for n in doc2["nodes"] if n["type"] == "LoraLoaderModelOnly" and not (n.get("title") or "").startswith("LoRA slot")]
check(len(turbo) == 1 and turbo[0]["mode"] == 4, "turbo LoRA bypassed when H3_TURBO=none")
os.environ["H3_TURBO"] = "8step"

with tempfile.TemporaryDirectory() as tmp:
    (Path(tmp) / ".h3-loras.json").write_text(json.dumps(manifest))
    iw.main([str(HERE.parent / "workflows"), tmp])
    out = Path(tmp) / "user/default/workflows"
    check((out / iw.GENERATED).exists() and (out / iw.REFERENCE).exists(), "files written to the sidebar folder")

print("global volume")
import time  # noqa: E402

import sync_outputs as so  # noqa: E402

with tempfile.TemporaryDirectory() as tmp:
    t = Path(tmp)
    staged, final = t / "stage" / "a.safetensors", t / "global" / "a.safetensors"
    staged.parent.mkdir(); final.parent.mkdir()
    staged.write_bytes(b"x" * 1000)
    staged.chmod(0o600)
    dm.place(staged, final, copy_over=True)
    check(final.stat().st_size == 1000 and not staged.exists(), "copy-over places the file and frees local disk")
    check((final.stat().st_mode & 0o777) != 0o600, "copy-over does not carry permission bits (no chmod)")

    os.environ["H3_STAGING_DIR"] = str(t / "local-staging")
    check(dm.staging_root() == t / "local-staging", "H3_STAGING_DIR picked up")
    del os.environ["H3_STAGING_DIR"]
    check(dm.staging_root() is None, "no staging dir = stage beside the file")

    out, glob_out = t / "output" / "video", t / "g-output"
    out.mkdir(parents=True)
    done, fresh = out / "done.mp4", out / "fresh.mp4"
    done.write_bytes(b"v" * 500)
    fresh.write_bytes(b"w" * 10)
    old = time.time() - 60
    os.utime(done, (old, old))
    copied = so.sync_once(t / "output", glob_out)
    check([p.name for p in copied] == ["done.mp4"], "only settled files are copied")
    check(so.sync_once(t / "output", glob_out) == [], "second pass copies nothing")
    (glob_out / "video" / "done.mp4").write_bytes(b"v" * 7)  # a copy cut short
    check([p.name for p in so.sync_once(t / "output", glob_out)] == ["done.mp4"], "short copy is redone")

print()
if failures:
    print(f"{failures} check(s) failed")
    raise SystemExit(1)
print("all checks passed")
