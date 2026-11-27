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
manifest = [{"index": l["index"], "file": l["file"], "strength": l["strength"]} for l in loras]
doc = iw.build(upstream, iw.selected_files(), manifest, 0.5)
sg = doc["definitions"]["subgraphs"][0]
user = [n for n in sg["nodes"] if (n.get("title") or "").startswith("Your LoRA")]
check(len(user) == 3, "three LoRA nodes inserted")
check([n["widgets_values"][0] for n in user] == ["first.safetensors", "two.safetensors", "ten.safetensors"], "LoRA files in order")
by_id = {n["id"]: n for n in sg["nodes"]}
unet = iw.one(sg["nodes"], "UNETLoader")
first = [l for l in sg["links"] if l["origin_id"] == unet["id"]]
check(len(first) == 1 and by_id[first[0]["target_id"]] is user[0], "UNET feeds only the first LoRA")
tail = [l for l in sg["links"] if l["origin_id"] == user[-1]["id"]]
check(sorted(by_id[l["target_id"]]["type"] for l in tail) == ["ComfySwitchNode", "LoraLoaderModelOnly"], "last LoRA feeds turbo LoRA + switch")
ids = [n["id"] for n in sg["nodes"]] + [n["id"] for n in doc["nodes"]]
check(len(ids) == len(set(ids)), "node ids unique")
size = iw.one(doc["nodes"], "GetImageSize")
wrapper = next(n for n in doc["nodes"] if n["type"] == sg["id"])
w_links = {i["name"]: i["link"] for i in wrapper["inputs"]}
src = {l[0]: l[1] for l in doc["links"]}
check(src[w_links["width"]] == size["id"] and src[w_links["height"]] == size["id"], "width/height follow the first frame")
check(iw.one(doc["nodes"], "ImageScaleToTotalPixels")["widgets_values"][1] == 0.5, "megapixels applied")

os.environ["H3_TURBO"] = "none"
doc2 = iw.build(upstream, iw.selected_files(), [], 0.4)
sg2 = doc2["definitions"]["subgraphs"][0]
check(iw.one(sg2["nodes"], "LoraLoaderModelOnly")["mode"] == 4, "turbo LoRA bypassed when H3_TURBO=none")
os.environ["H3_TURBO"] = "8step"

with tempfile.TemporaryDirectory() as tmp:
    (Path(tmp) / ".h3-loras.json").write_text(json.dumps(manifest))
    iw.main([str(HERE.parent / "workflows"), tmp])
    out = Path(tmp) / "user/default/workflows"
    check((out / iw.GENERATED).exists() and (out / iw.REFERENCE).exists(), "files written to the sidebar folder")

print()
if failures:
    print(f"{failures} check(s) failed")
    raise SystemExit(1)
print("all checks passed")
