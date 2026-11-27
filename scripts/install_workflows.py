#!/usr/bin/env python3
"""
Build the first-frame-to-video workflow from ComfyUI's official MiniMax H3 I2V
template and put it in ComfyUI's workflow sidebar.

Changes made to the official graph (nothing else is touched):

  1. Output size follows your first frame. The template sizes the video with a
     fixed 1:1 ResolutionSelector; for first-frame work that squashes any
     non-square photo. Here the loaded image goes through
     ImageScaleToTotalPixels (H3_MEGAPIXELS) -> GetImageSize -> width/height,
     so the video keeps the photo's aspect ratio. The selector stays in the
     graph, unwired, if you want it back.
  2. The loader widgets point at the files H3_DIT / H3_TEXT_ENCODER / H3_VAE /
     H3_TURBO actually downloaded.
  3. One LoraLoaderModelOnly per LORA<n>, chained between the model loader and
     everything that uses the model — so your LoRAs apply with turbo mode on
     and off. Strength comes from LORA<n>_STRENGTH; change it inside the
     "Image to Video (MiniMax H3)" subgraph.

The generated file is rewritten on every boot (it has to follow your LORA<n>
variables). Save your own edits under another name. The untouched official
template is installed next to it as a reference, once.

Usage: install_workflows.py <repo_workflows_dir> <comfy_data_dir> [--force]
"""

from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

UPSTREAM = "video_minimax_h3_i2v.upstream.json"
GENERATED = "MiniMax H3 - first frame to video.json"
REFERENCE = "MiniMax H3 - official I2V template.json"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import download_models as dm  # noqa: E402


def log(msg: str) -> None:
    print(f"\033[1;34m[h3]\033[0m {msg}", flush=True)


def dim(msg: str) -> None:
    print(f"\033[2m     {msg}\033[0m", flush=True)


def die(msg: str) -> None:
    print(f"\033[1;31m[h3] ERROR\033[0m {msg}", file=sys.stderr, flush=True)
    raise SystemExit(1)


# ------------------------------------------------------------ graph helpers ---
def by_type(nodes: list[dict], ntype: str) -> list[dict]:
    return [n for n in nodes if n.get("type") == ntype]


def one(nodes: list[dict], ntype: str) -> dict:
    found = by_type(nodes, ntype)
    if len(found) != 1:
        die(f"expected one {ntype} node in the official template, found {len(found)} — "
            "the template changed upstream; update workflows/" + UPSTREAM)
    return found[0]


def set_widget(node: dict, index: int, name: str, value) -> None:
    node["widgets_values"][index] = value
    if isinstance(node.get("widgets_values_named"), dict):
        node["widgets_values_named"][name] = value


def top_link(doc: dict, link_id: int) -> list:
    for link in doc["links"]:
        if link[0] == link_id:
            return link
    die(f"top-level link {link_id} not found")
    return []


# -------------------------------------------------------------- transforms ---
def follow_first_frame(doc: dict, megapixels: float) -> None:
    nodes = doc["nodes"]
    load = one(nodes, "LoadImage")
    scale = one(nodes, "ImageScaleToTotalPixels")
    size = one(nodes, "GetImageSize")
    selector = one(nodes, "ResolutionSelector")
    wrapper = next(n for n in nodes if n["type"] == SUBGRAPH_ID)

    # LoadImage.IMAGE -> ImageScaleToTotalPixels.image
    doc["last_link_id"] += 1
    lid = doc["last_link_id"]
    doc["links"].append([lid, load["id"], 0, scale["id"], 0, "IMAGE"])
    load["outputs"][0]["links"].append(lid)
    scale["inputs"][0]["link"] = lid
    scale["widgets_values"][1] = megapixels

    # selector.width/height -> wrapper  becomes  GetImageSize.width/height -> wrapper
    for slot in (0, 1):
        for link_id in list(selector["outputs"][slot]["links"] or []):
            link = top_link(doc, link_id)
            link[1], link[2] = size["id"], slot
            size["outputs"][slot]["links"] = (size["outputs"][slot]["links"] or []) + [link_id]
        selector["outputs"][slot]["links"] = []
    selector["title"] = "Resolution Selector (unused — size follows the first frame)"
    assert wrapper  # wiring above targets it; asserted for a clear failure if renamed


def retarget_models(doc: dict, sg: dict, files: dict) -> None:
    wrapper = next(n for n in doc["nodes"] if n["type"] == SUBGRAPH_ID)
    named = wrapper.get("widgets_values_named") or {}
    order = list(named.keys())
    for key, value in files.items():
        if key in named and value:
            set_widget(wrapper, order.index(key), key, value)
    # Keep the inner nodes' own values in step, for anyone reading the subgraph.
    inner = {"unet_name": "UNETLoader", "clip_name": "CLIPLoader"}
    for key, ntype in inner.items():
        if files.get(key):
            for n in by_type(sg["nodes"], ntype):
                n["widgets_values"][0] = files[key]
    if not files.get("lora_name"):
        # H3_TURBO=none: the turbo LoRA file is absent, and ComfyUI validates every
        # input of the model switch, even the branch turbo_mode=off never runs.
        # Bypassed, the node passes the model straight through.
        one(sg["nodes"], "LoraLoaderModelOnly")["mode"] = 4


def chain_loras(doc: dict, sg: dict, loras: list[dict]) -> None:
    if not loras:
        return
    nodes, links = sg["nodes"], sg["links"]
    unet = one(nodes, "UNETLoader")
    consumers = list(unet["outputs"][0]["links"])  # turbo LoRA + model switch

    state = sg.setdefault("state", {})
    next_node = max(state.get("lastNodeId", 0), doc.get("last_node_id", 0), *(n["id"] for n in nodes))
    next_link = max(state.get("lastLinkId", 0), doc.get("last_link_id", 0), *(l["id"] for l in links))

    x, y = unet["pos"][0], unet["pos"][1] - 160 * len(loras) - 40
    prev_node, prev_links = unet, []
    for i, lora in enumerate(loras):
        next_node += 1
        next_link += 1
        links.append({
            "id": next_link, "origin_id": prev_node["id"], "origin_slot": 0,
            "target_id": next_node, "target_slot": 0, "type": "MODEL",
        })
        if prev_node is unet:
            prev_links = [next_link]
        else:
            prev_node["outputs"][0]["links"] = [next_link]
        node = {
            "id": next_node,
            "type": "LoraLoaderModelOnly",
            "pos": [x, y + 160 * i],
            "size": [640, 130],
            "flags": {},
            "order": 0,
            "mode": 0,
            "title": f"Your LoRA {lora['index']} (LORA{lora['index']})",
            "inputs": [
                {"localized_name": "model", "name": "model", "type": "MODEL", "link": next_link},
                {"localized_name": "lora_name", "name": "lora_name", "type": "COMBO",
                 "widget": {"name": "lora_name"}, "link": None},
                {"localized_name": "strength_model", "name": "strength_model", "type": "FLOAT",
                 "widget": {"name": "strength_model"}, "link": None},
            ],
            "outputs": [{"localized_name": "MODEL", "name": "MODEL", "type": "MODEL", "links": []}],
            "properties": {"cnr_id": "comfy-core", "Node name for S&R": "LoraLoaderModelOnly"},
            "widgets_values": [lora["file"], lora["strength"]],
            "color": "#232", "bgcolor": "#353",
        }
        nodes.append(node)
        prev_node = node

    unet["outputs"][0]["links"] = prev_links
    # The old consumers now hang off the last LoRA.
    for link in links:
        if link["id"] in consumers:
            link["origin_id"], link["origin_slot"] = prev_node["id"], 0
    prev_node["outputs"][0]["links"] = consumers

    state["lastNodeId"], state["lastLinkId"] = next_node, next_link
    doc["last_node_id"] = max(doc.get("last_node_id", 0), next_node)
    doc["last_link_id"] = max(doc.get("last_link_id", 0), next_link)


def add_note(doc: dict, loras: list[dict], files: dict, megapixels: float) -> None:
    lines = [
        "## This pod's setup",
        "",
        f"- Video size follows the **first frame**, scaled to ~{megapixels} MP "
        "(`ImageScaleToTotalPixels`; env `H3_MEGAPIXELS`).",
        f"- Model files: `{files['unet_name']}`, `{files['clip_name']}`, `{files['vae_name']}`.",
        "- Turbo: " + (f"`{files['lora_name']}` downloaded — switch **turbo_mode** on for "
                       "8-step generations." if files.get("lora_name") else "not downloaded (`H3_TURBO=none`)."),
        "",
    ]
    if loras:
        lines.append("**Your LoRAs** (inside the *Image to Video (MiniMax H3)* subgraph, green nodes):")
        lines.append("")
        for l in loras:
            lines.append(f"- LORA{l['index']}: `{l['file']}` at strength {l['strength']}")
    else:
        lines.append("No `LORA1`, `LORA2`, … variables set, so no extra LoRAs are wired in.")
    lines += ["", "This file is rebuilt on every boot. Save your edits under a different name."]
    doc["last_node_id"] += 1
    doc["nodes"].append({
        "id": doc["last_node_id"], "type": "MarkdownNote", "pos": [-1300, 4300],
        "size": [520, 300], "flags": {}, "order": 0, "mode": 0, "inputs": [], "outputs": [],
        "title": "Note: this pod", "properties": {}, "widgets_values": ["\n".join(lines)],
        "color": "#232", "bgcolor": "#353",
    })


# ------------------------------------------------------------------ checks ---
def check_links(doc: dict, sg: dict) -> None:
    """Every link must be listed on both ends — a mismatch loads as a broken graph."""
    node_by_id = {n["id"]: n for n in sg["nodes"]}
    for l in sg["links"]:
        o, t = node_by_id.get(l["origin_id"]), node_by_id.get(l["target_id"])
        if o is not None:
            assert l["id"] in (o["outputs"][l["origin_slot"]]["links"] or []), f"subgraph link {l['id']} origin"
        if t is not None:
            assert t["inputs"][l["target_slot"]]["link"] == l["id"], f"subgraph link {l['id']} target"
    top = {n["id"]: n for n in doc["nodes"]}
    for lid, oid, oslot, tid, tslot, _ in doc["links"]:
        assert lid in (top[oid]["outputs"][oslot]["links"] or []), f"top link {lid} origin"
        assert top[tid]["inputs"][tslot]["link"] == lid, f"top link {lid} target"
    for n in sg["nodes"]:
        for slot, out in enumerate(n.get("outputs", [])):
            for lid in out.get("links") or []:
                assert any(l["id"] == lid and l["origin_id"] == n["id"] and l["origin_slot"] == slot
                           for l in sg["links"]), f"node {n['id']} output {slot} lists unknown link {lid}"


# -------------------------------------------------------------------- main ---
SUBGRAPH_ID = ""


def build(upstream: dict, files: dict, loras: list[dict], megapixels: float) -> dict:
    global SUBGRAPH_ID
    doc = copy.deepcopy(upstream)
    subgraphs = doc.get("definitions", {}).get("subgraphs", [])
    if len(subgraphs) != 1:
        die("the official template no longer has exactly one subgraph — update workflows/" + UPSTREAM)
    sg = subgraphs[0]
    SUBGRAPH_ID = sg["id"]
    follow_first_frame(doc, megapixels)
    retarget_models(doc, sg, files)
    chain_loras(doc, sg, loras)
    add_note(doc, loras, files, megapixels)
    check_links(doc, sg)
    return doc


def selected_files() -> dict:
    env = os.environ.get
    turbo = dm.TURBO[env("H3_TURBO", "8step")]
    return {
        "unet_name": Path(dm.DIT[env("H3_DIT", "pruned_int8_convrot")][1]).name,
        "clip_name": Path(dm.TEXT_ENCODER[env("H3_TEXT_ENCODER", "nvfp4_awq")][1]).name,
        "vae_name": Path(dm.VIDEO_VAE[env("H3_VAE", "int8_convrot")][1]).name,
        "vae_name_1": Path(dm.AUDIO_VAE[1]).name,
        "lora_name": Path(turbo[1]).name if turbo else "",
    }


def main(argv: list[str]) -> int:
    force = "--force" in argv
    argv = [a for a in argv if a != "--force"]
    if len(argv) != 2:
        print(__doc__)
        return 1
    src_dir, data = Path(argv[0]), Path(argv[1])
    dst = data / "user" / "default" / "workflows"
    dst.mkdir(parents=True, exist_ok=True)

    manifest = data / ".h3-loras.json"
    loras = json.loads(manifest.read_text()) if manifest.exists() else []
    try:
        megapixels = float(os.environ.get("H3_MEGAPIXELS", "0.4"))
    except ValueError:
        die("H3_MEGAPIXELS must be a number, e.g. 0.4")

    upstream = json.loads((src_dir / UPSTREAM).read_text())
    doc = build(upstream, selected_files(), loras, megapixels)
    (dst / GENERATED).write_text(json.dumps(doc, indent=2, ensure_ascii=False))
    log(f"workflow ready: {GENERATED}")
    for l in loras:
        dim(f"LORA{l['index']} → {l['file']} @ {l['strength']}")

    ref = dst / REFERENCE
    if force or not ref.exists():
        ref.write_text(json.dumps(upstream, indent=2, ensure_ascii=False))
        dim(f"official template installed as {REFERENCE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
