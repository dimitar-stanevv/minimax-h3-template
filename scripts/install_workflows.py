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
  3. FLAT graph: the official template hides everything inside one subgraph
     node. Here that subgraph is unpacked onto the canvas, so every node —
     loaders, turbo switch, sampler — is visible and editable.
  4. H3_LORA_SLOTS (default 4) LoRA slots: LoraLoaderModelOnly nodes chained
     between the model loader and everything that uses the model, so they apply
     with turbo on and off. Every slot starts at strength 0 = OFF (ComfyUI skips
     a LoRA at strength 0 without even reading the file). Per generation: pick
     a LoRA in the slot's dropdown and raise its strength. Need more? Copy a
     slot. LORA<n>_STRENGTH, when set, pre-fills slot n with that LoRA at that
     strength.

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

SLOT_COLOR, SLOT_BG = "#232", "#353"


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


def set_widget(node: dict, name: str, value) -> None:
    """Set a widget by name. widgets_values follows widgets_values_named's order
    (true for every node in the official template; checked in selftest)."""
    named = node.get("widgets_values_named")
    if not isinstance(named, dict) or name not in named:
        die(f"node {node['id']} ({node['type']}) has no widget {name!r}")
    node["widgets_values"][list(named).index(name)] = value
    named[name] = value


def top_link(doc: dict, link_id: int) -> list:
    for link in doc["links"]:
        if link[0] == link_id:
            return link
    die(f"top-level link {link_id} not found")
    return []


def wrapper_of(doc: dict, sg: dict) -> dict:
    return next(n for n in doc["nodes"] if n["type"] == sg["id"])


# -------------------------------------------------------------- transforms ---
def follow_first_frame(doc: dict, megapixels: float) -> None:
    nodes = doc["nodes"]
    load = one(nodes, "LoadImage")
    scale = one(nodes, "ImageScaleToTotalPixels")
    size = one(nodes, "GetImageSize")
    selector = one(nodes, "ResolutionSelector")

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


def retarget_models(doc: dict, sg: dict, files: dict) -> None:
    wrapper = wrapper_of(doc, sg)
    named = wrapper.get("widgets_values_named") or {}
    for key, value in files.items():
        if key in named and value:
            set_widget(wrapper, key, value)
    if not files.get("lora_name"):
        # H3_TURBO=none: the turbo LoRA file is absent, and ComfyUI validates every
        # input of the model switch, even the branch turbo_mode=off never runs.
        # Bypassed, the node passes the model straight through.
        one(sg["nodes"], "LoraLoaderModelOnly")["mode"] = 4


def flatten(doc: dict, sg: dict) -> None:
    """Unpack the single subgraph onto the canvas, like ComfyUI's own "Unpack".

    Subgraph inputs (origin -10) become either real links from whatever fed the
    wrapper node, or plain widget values copied from the wrapper. The subgraph
    output (target -20) is reconnected to whatever the wrapper fed.
    """
    wrapper = wrapper_of(doc, sg)
    w_inputs = {i["name"]: i for i in wrapper["inputs"]}
    w_named = wrapper.get("widgets_values_named") or {}
    inner = {n["id"]: n for n in sg["nodes"]}

    top_ids = {n["id"] for n in doc["nodes"]}
    if top_ids & set(inner):
        die("node ids of the subgraph collide with top-level ones — update the flattener")
    top_link_ids = {l[0] for l in doc["links"]}
    if top_link_ids & {l["id"] for l in sg["links"]}:
        die("link ids of the subgraph collide with top-level ones — update the flattener")

    next_link = max(top_link_ids | {l["id"] for l in sg["links"]} | {doc.get("last_link_id", 0)})
    new_links: list[list] = []
    dropped_top: set[int] = set()

    for l in sg["links"]:
        if l["origin_id"] == -10:  # from a subgraph input
            name = sg["inputs"][l["origin_slot"]]["name"]
            target = inner[l["target_id"]]
            tin = target["inputs"][l["target_slot"]]
            feeder = w_inputs.get(name, {}).get("link")
            if feeder is not None:
                src = top_link(doc, feeder)
                dropped_top.add(feeder)
                next_link += 1
                new_links.append([next_link, src[1], src[2], target["id"], l["target_slot"], l["type"]])
                out = next(n for n in doc["nodes"] if n["id"] == src[1])["outputs"][src[2]]
                out["links"] = (out["links"] or []) + [next_link]
                tin["link"] = next_link
            else:
                tin["link"] = None
                if tin.get("widget") and name in w_named:
                    set_widget(target, tin["widget"]["name"], w_named[name])
        elif l["target_id"] == -20:  # to the subgraph output
            for out_link in list(wrapper["outputs"][l["target_slot"]]["links"] or []):
                dst = top_link(doc, out_link)
                dropped_top.add(out_link)
                next_link += 1
                new_links.append([next_link, l["origin_id"], l["origin_slot"], dst[3], dst[4], l["type"]])
                consumer = next(n for n in doc["nodes"] if n["id"] == dst[3])
                consumer["inputs"][dst[4]]["link"] = next_link
                out = inner[l["origin_id"]]["outputs"][l["origin_slot"]]
                out["links"] = [x for x in (out["links"] or []) if x != l["id"]] + [next_link]
        else:
            new_links.append([l["id"], l["origin_id"], l["origin_slot"], l["target_id"], l["target_slot"], l["type"]])

    # Drop the wrapper and its links; scrub the dropped ids from top-level outputs.
    doc["nodes"] = [n for n in doc["nodes"] if n is not wrapper]
    doc["links"] = [l for l in doc["links"] if l[0] not in dropped_top] + new_links
    for n in doc["nodes"]:
        for out in n.get("outputs", []):
            if out.get("links"):
                out["links"] = [x for x in out["links"] if x not in dropped_top]

    # Place the unpacked nodes below the existing ones.
    bottom = max(n["pos"][1] + n["size"][1] for n in doc["nodes"])
    top_left = min(n["pos"][0] for n in doc["nodes"])
    sg_left = min(min(n["pos"][0] for n in sg["nodes"]), *(g["bounding"][0] for g in sg["groups"]))
    sg_top = min(min(n["pos"][1] for n in sg["nodes"]), *(g["bounding"][1] for g in sg["groups"]))
    dx, dy = top_left - sg_left, bottom + 200 - sg_top
    for n in sg["nodes"]:
        n["pos"] = [n["pos"][0] + dx, n["pos"][1] + dy]
        doc["nodes"].append(n)
    for g in sg["groups"]:
        b = g["bounding"]
        # Group ids in the official file are already unique across both levels.
        doc["groups"].append(dict(g, bounding=[b[0] + dx, b[1] + dy, b[2], b[3]]))
    gids = [g.get("id") for g in doc["groups"]]
    if len(gids) != len(set(gids)):
        die("group ids collide after unpacking — update the flattener")

    doc["definitions"]["subgraphs"] = []
    doc["last_node_id"] = max(n["id"] for n in doc["nodes"])
    doc["last_link_id"] = max(l[0] for l in doc["links"])


def add_lora_slots(doc: dict, loras: list[dict], slots: int, fallback_file: str) -> list[dict]:
    """Chain `slots` LoraLoaderModelOnly nodes after the model loader, all OFF
    (strength 0) unless LORA<n>_STRENGTH pre-fills one. Returns the slot nodes."""
    if slots <= 0:
        return []
    nodes, links = doc["nodes"], doc["links"]
    unet = one(nodes, "UNETLoader")
    consumers = list(unet["outputs"][0]["links"])  # turbo LoRA + model switch

    # Slot i defaults to your i-th LoRA, so each dropdown starts on a different
    # file; strength 0 unless LORA<n>_STRENGTH was given explicitly.
    files = [l["file"] for l in loras] or [fallback_file]
    preset = {l["index"]: l for l in loras if f"LORA{l['index']}_STRENGTH" in os.environ}
    chosen = []
    for i in range(slots):
        chosen.append({"file": files[i % len(files)], "strength": 0.0})
    for i, l in enumerate(sorted(preset.values(), key=lambda x: x["index"])):
        if i < slots:
            chosen[i] = {"file": l["file"], "strength": l["strength"]}

    x, y = unet["pos"][0], unet["pos"][1] + unet["size"][1] + 60
    prev, made = unet, []
    for i, c in enumerate(chosen, start=1):
        doc["last_node_id"] += 1
        doc["last_link_id"] += 1
        nid, lid = doc["last_node_id"], doc["last_link_id"]
        links.append([lid, prev["id"], 0, nid, 0, "MODEL"])
        prev["outputs"][0]["links"] = (prev["outputs"][0]["links"] if prev is not unet else []) + [lid]
        node = {
            "id": nid,
            "type": "LoraLoaderModelOnly",
            "pos": [x, y + 180 * (i - 1)],
            "size": [640, 130],
            "flags": {},
            "order": 0,
            "mode": 0,
            "title": f"LoRA slot {i} — pick a LoRA, strength 0 = off",
            "inputs": [
                {"localized_name": "model", "name": "model", "type": "MODEL", "link": lid},
                {"localized_name": "lora_name", "name": "lora_name", "type": "COMBO",
                 "widget": {"name": "lora_name"}, "link": None},
                {"localized_name": "strength_model", "name": "strength_model", "type": "FLOAT",
                 "widget": {"name": "strength_model"}, "link": None},
            ],
            "outputs": [{"localized_name": "MODEL", "name": "MODEL", "type": "MODEL", "links": []}],
            "properties": {"cnr_id": "comfy-core", "Node name for S&R": "LoraLoaderModelOnly"},
            "widgets_values": [c["file"], c["strength"]],
            "widgets_values_named": {"lora_name": c["file"], "strength_model": c["strength"]},
            "color": SLOT_COLOR, "bgcolor": SLOT_BG,
        }
        nodes.append(node)
        made.append(node)
        prev = node

    # The old consumers now hang off the last slot.
    for link in links:
        if link[0] in consumers:
            link[1], link[2] = prev["id"], 0
    prev["outputs"][0]["links"] = consumers

    # Make room: push everything below the loader down by the slots' height.
    shift = 180 * slots + 60
    for n in nodes:
        if n not in made and n["pos"][1] > unet["pos"][1] and abs(n["pos"][0] - x) < 700:
            n["pos"] = [n["pos"][0], n["pos"][1] + shift]
    for g in doc["groups"]:
        b = g["bounding"]
        if b[0] <= x <= b[0] + b[2] and b[1] <= unet["pos"][1] <= b[1] + b[3]:
            g["bounding"] = [b[0], b[1], b[2], b[3] + shift]
    return made


def add_note(doc: dict, loras: list[dict], files: dict, megapixels: float, slots: int) -> None:
    lines = [
        "## This pod's setup",
        "",
        f"- Video size follows the **first frame**, scaled to ~{megapixels} MP "
        "(`ImageScaleToTotalPixels`; env `H3_MEGAPIXELS`).",
        "- **Turbo**: set the *Boolean (Enable Lightning LoRA)* node to true for 8 steps "
        "instead of 20." if files.get("lora_name") else "- Turbo LoRA not downloaded (`H3_TURBO=none`).",
        "- **Duration**: the *Float (duration)* node, in seconds (24 fps).",
        "",
        f"**LoRAs**: the {slots} green *LoRA slot* nodes under the model loader. "
        "All start at **strength 0 = off**. Per run: pick a LoRA in the dropdown and raise "
        "its strength. Need more? Copy a slot and wire it into the chain.",
    ]
    if loras:
        lines += ["", "On this pod: " + ", ".join(f"`{l['file']}`" for l in loras)]
    lines += ["", "This file is rebuilt on every boot. Save your edits under a different name."]
    unet = one(doc["nodes"], "UNETLoader")
    doc["last_node_id"] += 1
    doc["nodes"].append({
        "id": doc["last_node_id"], "type": "MarkdownNote",
        "pos": [unet["pos"][0] - 600, unet["pos"][1]],
        "size": [560, 420], "flags": {}, "order": 0, "mode": 0, "inputs": [], "outputs": [],
        "title": "Note: this pod", "properties": {}, "widgets_values": ["\n".join(lines)],
        "color": SLOT_COLOR, "bgcolor": SLOT_BG,
    })


# ------------------------------------------------------------------ checks ---
def check_links(doc: dict) -> None:
    """Every link must be listed on both ends — a mismatch loads as a broken graph."""
    nodes = {n["id"]: n for n in doc["nodes"]}
    ids = [l[0] for l in doc["links"]]
    assert len(ids) == len(set(ids)), "duplicate link ids"
    for lid, oid, oslot, tid, tslot, _ in doc["links"]:
        assert oid in nodes and tid in nodes, f"link {lid} points at a missing node"
        assert lid in (nodes[oid]["outputs"][oslot]["links"] or []), f"link {lid} origin"
        assert nodes[tid]["inputs"][tslot]["link"] == lid, f"link {lid} target"
    known = set(ids)
    for n in doc["nodes"]:
        for out in n.get("outputs", []):
            for lid in out.get("links") or []:
                assert lid in known, f"node {n['id']} lists unknown link {lid}"
        for inp in n.get("inputs", []):
            assert inp.get("link") is None or inp["link"] in known, f"node {n['id']} input {inp['name']} → unknown link"
    assert not doc["definitions"]["subgraphs"], "subgraph left behind"
    assert all(not isinstance(n["type"], str) or len(n["type"]) < 36 for n in doc["nodes"]), "subgraph node left behind"


# -------------------------------------------------------------------- main ---
def build(upstream: dict, files: dict, loras: list[dict], megapixels: float, slots: int = 4) -> dict:
    doc = copy.deepcopy(upstream)
    subgraphs = doc.get("definitions", {}).get("subgraphs", [])
    if len(subgraphs) != 1:
        die("the official template no longer has exactly one subgraph — update workflows/" + UPSTREAM)
    sg = subgraphs[0]
    follow_first_frame(doc, megapixels)
    retarget_models(doc, sg, files)
    flatten(doc, sg)
    add_lora_slots(doc, loras, slots, files.get("lora_name") or files["unet_name"])
    add_note(doc, loras, files, megapixels, slots)
    check_links(doc)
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
        slots = int(os.environ.get("H3_LORA_SLOTS", "4"))
    except ValueError:
        die("H3_MEGAPIXELS must be a number (e.g. 0.4) and H3_LORA_SLOTS a whole number")

    upstream = json.loads((src_dir / UPSTREAM).read_text())
    doc = build(upstream, selected_files(), loras, megapixels, slots)
    (dst / GENERATED).write_text(json.dumps(doc, indent=2, ensure_ascii=False))
    log(f"workflow ready: {GENERATED} ({slots} LoRA slots, all off unless LORA<n>_STRENGTH is set)")
    if loras:
        dim("LoRAs in the dropdowns: " + ", ".join(l["file"] for l in loras))

    ref = dst / REFERENCE
    if force or not ref.exists():
        ref.write_text(json.dumps(upstream, indent=2, ensure_ascii=False))
        dim(f"official template installed as {REFERENCE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
