"""Optional AI restore through a ComfyUI server.

The workflow is an API-format export ("Export (API)" in ComfyUI). The app only
changes a few things in it: the image fed to the LoadImage node, the resize
step in front of the model (set to an exact size), the sampler seed, and, if the
workflow has one, the on/off switch between a fast few-step mode and the full one
(for example "Enable 4steps LoRA?"). Everything else, prompt included, comes from
the workflow file.

An optional second workflow (COMFYUI_WORKFLOW_BEST) can run Best quality on another
model, for example Qwen Image 2.1; Fast then runs the main workflow in its fast mode.
"""
import asyncio
import io
import json
import logging
import os
import random
import re
import time
import uuid
from pathlib import Path

import httpx
import websockets
from PIL import Image

URL = (os.environ.get("COMFYUI_URL") or "").rstrip("/")
WORKFLOW = Path(os.environ.get("COMFYUI_WORKFLOW") or "/config/comfyui-workflow.json")
BEST_WORKFLOW = Path(os.environ.get("COMFYUI_WORKFLOW_BEST") or "/config/comfyui-workflow-best.json")
TIMEOUT = float(os.environ.get("COMFYUI_TIMEOUT", "900"))

# Resize nodes that pick their own output size; replaced with an exact resize
AUTO_RESIZE = {"FluxKontextImageScale", "ImageScaleToTotalPixels", "ImageScaleToMaxDimension"}
OUTPUT_NODES = {"SaveImage", "SaveImageAdvanced", "PreviewImage"}
SAMPLERS = {"KSampler", "KSamplerAdvanced", "SamplerCustom", "SamplerCustomAdvanced"}
SEEDS = SAMPLERS | {"RandomNoise"}
MULTIPLE = 16  # the model works in 16-pixel steps
# text encoders that round the picture to 32-pixel steps themselves (Qwen Image 2.1)
ENCODERS_32 = {"TextEncodeQwenImage21"}
MEGAPIXELS = float(os.environ.get("COMFYUI_MEGAPIXELS", "1.0"))
QUALITIES = ("fast", "best")
log = logging.getLogger("portrait.comfy")


class ComfyError(RuntimeError):
    pass


def enabled():
    return bool(URL) and WORKFLOW.exists()


def model_size(w, h, quality=None):
    """Size the model works at: about MEGAPIXELS, multiples of 16 (32 for a workflow whose
    encoder rounds to 32, so it doesn't resize the picture again), as close as possible
    to the card's shape and never wider (the extra height is trimmed afterwards).
    Qwen Image Edit keeps the picture faithful near 1 MP and starts redrawing it when
    asked for much more."""
    target = MEGAPIXELS * 1_000_000
    step = quality_info().get("multiple", {}).get(quality) or MULTIPLE
    best = None
    for mw in range(512, 2560, step):
        mh = -(-mw * h // w)            # at least the card's height for this width
        mh = -(-mh // step) * step
        if abs(mw * mh - target) > 0.1 * target:
            continue
        err = mh / mw - h / w            # extra height to trim, as a share
        if best is None or err < best[0]:
            best = (err, mw, mh)
    return best[1], best[2]


def _text_input(wf, inputs, keys, seen):
    """(inputs, key) of the literal text behind one of keys, following text links back
    through plain text nodes, switches and previews (as in an exported subgraph)."""
    for key in keys:
        value = inputs.get(key)
        if isinstance(value, str):
            return inputs, key
        if _link(value, wf) and value[0] not in seen:
            seen.add(value[0])
            node = wf[value[0]]["inputs"]
            if wf[value[0]]["class_type"] == "ComfySwitchNode" and _link(node.get("switch"), wf):
                on = wf[node["switch"][0]]["inputs"].get("value")
                branch = ("on_true" if on else "on_false",) if isinstance(on, bool) else ()
                found = _text_input(wf, node, branch, seen)
            else:
                found = _text_input(wf, node, ("value", "text", "prompt", "string", "source"), seen)
            if found:
                return found
    return None


def _prompt_node(wf, link, side="positive"):
    """The text input feeding a sampler input, following conditioning links back. A node
    with both texts (Text Encode Qwen Image 2.1) gives its negative_prompt to the
    negative side."""
    seen = set()
    while isinstance(link, list) and link[0] in wf and link[0] not in seen:
        seen.add(link[0])
        inputs = wf[link[0]]["inputs"]
        keys = ("negative_prompt",) if side == "negative" and "negative_prompt" in inputs else ("prompt", "text")
        hit = _text_input(wf, inputs, keys, set(seen))
        if hit:
            return hit
        if any(k in inputs for k in keys):
            return None
        link = inputs.get("conditioning")
    return None


def set_prompts(wf, positive, negative):
    """Replace the workflow's own prompt (what to make, and what to avoid). A workflow
    without a negative text (CFG 1) just gets the positive one."""
    samplers = [n for n in wf.values() if n["class_type"] in SAMPLERS]
    found = False
    for s in samplers:
        for side, text in (("positive", positive), ("negative", negative)):
            hit = _prompt_node(wf, s["inputs"].get(side), side)
            if hit:
                hit[0][hit[1]] = text
                found = found or side == "positive"
    if not found:
        raise ComfyError("Could not find the prompt in the ComfyUI workflow.")


def _link(value, wf):
    return isinstance(value, list) and len(value) == 2 and value[0] in wf


def speed_switch(wf):
    """(node id, whether "on" is the fast mode) for the switch between the fast and the
    full mode, or None.

    The switch is a PrimitiveBoolean feeding the switch input of ComfySwitchNode nodes, one
    of which chooses the sampler's steps; the side with fewer steps is the fast one. The
    other switches on it (the LoRA, CFG) follow along."""
    for sampler in (n for n in wf.values() if n["class_type"] in SAMPLERS):
        steps = sampler["inputs"].get("steps")
        if not _link(steps, wf):
            continue
        node = wf[steps[0]]
        if node["class_type"] != "ComfySwitchNode" or not _link(node["inputs"].get("switch"), wf):
            continue
        flag = node["inputs"]["switch"][0]
        if wf[flag]["class_type"] == "PrimitiveBoolean":
            on, off = (_value(node["inputs"].get(k), wf) for k in ("on_true", "on_false"))
            if isinstance(on, int) and isinstance(off, int) and on != off:
                return flag, on < off
    return None


def _value(value, wf, seen=()):
    """A literal input, following plain number nodes and switches; None if unknown."""
    if not _link(value, wf) or value[0] in seen:
        return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None
    node = wf[value[0]]
    seen = (*seen, value[0])
    if node["class_type"] in ("PrimitiveInt", "PrimitiveFloat", "PrimitiveNode"):
        return _value(node["inputs"].get("value"), wf, seen)
    if node["class_type"] == "ComfySwitchNode" and _link(node["inputs"].get("switch"), wf):
        on = wf[node["inputs"]["switch"][0]]["inputs"].get("value")
        if isinstance(on, bool):
            return _value(node["inputs"].get("on_true" if on else "on_false"), wf, seen)
    return None


def set_quality(wf, quality):
    """Switch the workflow to the fast or the full mode; no-op if it has no switch."""
    found = speed_switch(wf)
    if found and quality in QUALITIES:
        flag, on_is_fast = found
        wf[flag]["inputs"]["value"] = (quality == "fast") == on_is_fast


def _steps(wf):
    for n in wf.values():
        if n["class_type"] in SAMPLERS:
            steps = _value(n["inputs"].get("steps"), wf)
            if steps:
                return steps
    return None


def best_file():
    """The separate Best quality workflow, or None if there isn't one."""
    return BEST_WORKFLOW if BEST_WORKFLOW.is_file() else None


def workflow_for(quality):
    """The workflow file a job of this quality runs."""
    return best_file() if quality == "best" and best_file() else WORKFLOW


LOADERS = {"UNETLoader": "unet_name", "UnetLoaderGGUF": "unet_name", "CheckpointLoaderSimple": "ckpt_name"}
# parts of a model file name that say how it is stored, not which model it is
_STORAGE = re.compile(r"^(image|edit|int[48]|fp(8|16|32)|bf16|nf4|convrot|scaled|e4m3fn|e5m2|gguf|q\d.*)$")


def model_name(wf):
    """A short name for the model a workflow loads ("Qwen 2511" for
    qwen_image_edit_2511_int8_convrot.safetensors), or None."""
    for n in wf.values():
        key = LOADERS.get(n["class_type"])
        name = n["inputs"].get(key) if key else None
        if isinstance(name, str):
            stem = re.sub(r"\.(safetensors|gguf|ckpt|pt|pth|bin)$", "", name.rsplit("/", 1)[-1], flags=re.I)
            parts = [w for w in re.split(r"[_\-\s]+", stem) if w and not _STORAGE.match(w.lower())]
            if parts:
                return " ".join(w[0].upper() + w[1:] for w in parts[:2])
    return None


def _labels(fast_wf, best_wf):
    """What the page calls each quality: the model's name, "HQ" added to Best when both
    run the same model; Fast / Best quality when the name is unknown."""
    fast, best = model_name(fast_wf), model_name(best_wf)
    if not fast or not best:
        return {"fast": "Fast", "best": "Best quality"}
    return {"fast": fast, "best": best + " HQ" if best == fast else best}


def _multiple(wf):
    return 32 if any(n["class_type"] in ENCODERS_32 for n in wf.values()) else MULTIPLE


_info = {"mtime": None, "value": None}


def _mtime(path):
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def quality_info():
    """{"default": "fast"|"best"|None, "steps": {"fast": n, "best": n} or {None: n},
    "multiple": the same keys, pixel step of each, "labels": {"fast": name, "best": name}
    when there is a choice} for the workflow files as they are now; read again whenever
    a file changes.

    With a Best workflow, Fast is the main workflow (in its fast mode, if it has a
    switch) and Best is the Best workflow as it is; the main file's switch, if any, gives
    the starting choice, else Fast."""
    try:
        mtime = (str(WORKFLOW), _mtime(WORKFLOW), str(BEST_WORKFLOW), _mtime(BEST_WORKFLOW))
        if _info["mtime"] != mtime:
            wf = json.loads(WORKFLOW.read_text())
            found = speed_switch(wf)
            default = None
            if found:
                flag, on_is_fast = found
                default = "fast" if bool(wf[flag]["inputs"].get("value")) == on_is_fast else "best"
            if best_file():
                best = json.loads(BEST_WORKFLOW.read_text())
                set_quality(wf, "fast")
                value = {"default": default or "fast", "steps": {"fast": _steps(wf), "best": _steps(best)},
                         "multiple": {"fast": _multiple(wf), "best": _multiple(best)},
                         "labels": _labels(wf, best)}
            elif found:
                steps = {}
                for q in QUALITIES:
                    set_quality(wf, q)
                    steps[q] = _steps(wf)
                value = {"default": default, "steps": steps,
                         "multiple": {q: _multiple(wf) for q in QUALITIES}, "labels": _labels(wf, wf)}
            else:
                value = {"default": None, "steps": {None: _steps(wf)}, "multiple": {None: _multiple(wf)}}
            _info.update(mtime=mtime, value=value)
        return _info["value"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {"default": None, "steps": {None: None}, "multiple": {}}


def pick_quality(asked):
    """The quality to run with: what was asked, if the workflow can switch; else None."""
    info = quality_info()
    if info["default"] is None:
        return None
    return asked if asked in QUALITIES else info["default"]


def label_for(quality):
    return quality_info().get("labels", {}).get(quality)


def steps_for(quality):
    steps = quality_info()["steps"]
    return steps.get(quality) or steps.get(None)


def _prepare(image_name, size, prompts=None, quality=None):
    path = workflow_for(quality)
    wf = json.loads(path.read_text())
    if prompts:
        set_prompts(wf, *prompts)
    if path == WORKFLOW:
        set_quality(wf, quality)  # the Best workflow runs as it is
    loaders = [k for k, n in wf.items() if n["class_type"] == "LoadImage"]
    if len(loaders) != 1:
        raise ComfyError("The workflow must have exactly one Load Image node.")
    wf[loaders[0]]["inputs"]["image"] = image_name
    for node in wf.values():
        if node["class_type"] in AUTO_RESIZE:
            src = node["inputs"].get("image")
            node["class_type"] = "ImageScale"
            node["inputs"] = {"image": src, "upscale_method": "lanczos",
                              "width": size[0], "height": size[1], "crop": "disabled"}
        elif node["class_type"] in SEEDS:
            key = "noise_seed" if "noise_seed" in node["inputs"] else "seed"
            if not isinstance(node["inputs"].get(key), list):
                node["inputs"][key] = random.randrange(2**50)
    outputs = [k for k, n in wf.items() if n["class_type"] in OUTPUT_NODES]
    if not outputs:
        raise ComfyError("The workflow has no Save Image node.")
    samplers = {k for k, n in wf.items() if n["class_type"] in SAMPLERS}
    return wf, outputs, samplers


async def restore(picture: Image.Image, size, on_progress=lambda p: None, prompts=None,
                  quality=None) -> Image.Image:
    """Send picture through the workflow; return the result at exactly `size`.

    on_progress gets {"phase": queued|loading|steps|finishing, "step", "steps"}.
    prompts, if given, is (positive, negative) and replaces the workflow's own.
    quality "fast" or "best" flips the workflow's speed switch, if it has one, or runs the
    Best workflow for "best" when there is one.
    """
    buf = io.BytesIO()
    picture.save(buf, "PNG")
    name = f"portrait_{uuid.uuid4().hex[:12]}.png"
    client_id = uuid.uuid4().hex
    progress = {"phase": "queued", "step": 0, "steps": 0}
    async with httpx.AsyncClient(base_url=URL, timeout=60) as http:
        try:
            r = await http.post("/upload/image", files={"image": (name, buf.getvalue(), "image/png")},
                                data={"overwrite": "true"})
            r.raise_for_status()
            uploaded = r.json()
            image_ref = f"{uploaded['subfolder']}/{uploaded['name']}" if uploaded.get("subfolder") else uploaded["name"]
            wf, outputs, samplers = _prepare(image_ref, size, prompts, quality)
            listener = asyncio.create_task(_listen(client_id, samplers, progress, on_progress))
            r = await http.post("/prompt", json={"prompt": wf, "client_id": client_id})
        except httpx.HTTPError as e:
            log.warning("cannot reach ComfyUI at %s: %r", URL, e)
            raise ComfyError("Cannot reach ComfyUI. Check that it is running, then try again.")
        try:
            if r.status_code != 200:
                detail = r.json().get("error", {}).get("message", r.text[:200]) if r.headers.get("content-type", "").startswith("application/json") else r.text[:200]
                raise ComfyError(f"ComfyUI rejected the workflow: {detail}")
            prompt_id = r.json()["prompt_id"]
            try:
                return await _wait(http, prompt_id, outputs, size, progress, on_progress)
            except (asyncio.CancelledError, ComfyError):
                await _cancel(http, prompt_id)
                raise
            except httpx.HTTPError as e:
                log.warning("lost ComfyUI at %s: %r", URL, e)
                raise ComfyError("Lost the connection to ComfyUI. Check that it is running, then try again.")
        finally:
            listener.cancel()


async def _listen(client_id, samplers, progress, on_progress):
    """Follow ComfyUI's live events for the sampler's step counter (best effort)."""
    ws_url = URL.replace("http://", "ws://", 1).replace("https://", "wss://", 1) + f"/ws?clientId={client_id}"
    try:
        async with websockets.connect(ws_url, max_size=None) as ws:
            async for raw in ws:
                if not isinstance(raw, str):
                    continue  # preview images
                msg = json.loads(raw)
                data = msg.get("data") or {}
                if msg.get("type") == "execution_start":
                    progress.update(phase="loading")
                elif msg.get("type") == "progress" and (not samplers or str(data.get("node")) in samplers
                                                        or str(data.get("node", "")).split(":")[-1] in
                                                        {s.split(":")[-1] for s in samplers}):
                    value, steps = data.get("value", 0), data.get("max", 0)
                    progress.update(phase="finishing" if steps and value >= steps else "steps",
                                    step=value, steps=steps)
                else:
                    continue
                on_progress(dict(progress))
    except (OSError, websockets.WebSocketException, ValueError):
        pass


async def _cancel(http, prompt_id):
    """Drop the job from ComfyUI's queue, or stop it if it is already running."""
    try:
        await http.post("/queue", json={"delete": [prompt_id]})
        q = (await http.get("/queue")).json()
        if any(item[1] == prompt_id for item in q.get("queue_running", [])):
            await http.post("/interrupt", json={"prompt_id": prompt_id})
    except (httpx.HTTPError, ValueError):
        pass


async def _wait(http, prompt_id, outputs, size, progress, on_progress):
    start = time.monotonic()
    while time.monotonic() - start < TIMEOUT:
        await asyncio.sleep(2)
        hist = (await http.get(f"/history/{prompt_id}")).json().get(prompt_id)
        if not hist:
            q = (await http.get("/queue")).json()
            running = any(item[1] == prompt_id for item in q.get("queue_running", []))
            if running and progress["phase"] == "queued":
                progress["phase"] = "loading"
            on_progress(dict(progress))
            continue
        status = hist.get("status", {})
        if status.get("status_str") == "error":
            msgs = [m[1].get("exception_message", "") for m in status.get("messages", []) if m[0] == "execution_error"]
            msg = msgs[0].strip() if msgs else "unknown error"
            if "out of memory" in msg.lower():
                raise ComfyError("ComfyUI ran out of GPU memory. Another program may be using the graphics card.")
            raise ComfyError("ComfyUI failed: " + msg.splitlines()[0][:200])
        for key in outputs:
            images = hist.get("outputs", {}).get(key, {}).get("images", [])
            if images:
                img = images[0]
                r = await http.get("/view", params={"filename": img["filename"],
                                                    "subfolder": img.get("subfolder", ""),
                                                    "type": img.get("type", "output")})
                r.raise_for_status()
                out = Image.open(io.BytesIO(r.content)).convert("RGB")
                return out if out.size == size else out.resize(size, Image.LANCZOS)
        if status.get("completed"):
            raise ComfyError("ComfyUI finished without producing an image.")
    raise ComfyError(f"ComfyUI took longer than {int(TIMEOUT)} s.")


async def free():
    """Ask ComfyUI to unload its models so other programs get the GPU back."""
    try:
        async with httpx.AsyncClient(base_url=URL, timeout=30) as http:
            await http.post("/free", json={"unload_models": True, "free_memory": True})
    except httpx.HTTPError:
        pass


async def vram_free():
    """Free GPU memory in bytes as ComfyUI sees it, or None if unknown."""
    try:
        async with httpx.AsyncClient(base_url=URL, timeout=10) as http:
            return (await http.get("/system_stats")).json()["devices"][0]["vram_free"]
    except (httpx.HTTPError, KeyError, IndexError, ValueError):
        return None
