"""Optional AI restore through a ComfyUI server.

The workflow is an API-format export ("Export (API)" in ComfyUI). The app only
changes a few things in it: the image fed to the LoadImage node, the resize
step in front of the model (set to an exact size), the sampler seed, and, if the
workflow has one, the on/off switch between a fast few-step mode and the full one
(for example "Enable 4steps LoRA?"). Everything else, prompt included, comes from
the workflow file.
"""
import asyncio
import io
import json
import logging
import os
import random
import time
import uuid
from pathlib import Path

import httpx
import websockets
from PIL import Image

URL = (os.environ.get("COMFYUI_URL") or "").rstrip("/")
WORKFLOW = Path(os.environ.get("COMFYUI_WORKFLOW") or "/config/comfyui-workflow.json")
TIMEOUT = float(os.environ.get("COMFYUI_TIMEOUT", "900"))

# Resize nodes that pick their own output size; replaced with an exact resize
AUTO_RESIZE = {"FluxKontextImageScale", "ImageScaleToTotalPixels", "ImageScaleToMaxDimension"}
OUTPUT_NODES = {"SaveImage", "SaveImageAdvanced", "PreviewImage"}
SAMPLERS = {"KSampler", "KSamplerAdvanced", "SamplerCustom", "SamplerCustomAdvanced"}
SEEDS = SAMPLERS | {"RandomNoise"}
MULTIPLE = 16  # the model works in 16-pixel steps
MEGAPIXELS = float(os.environ.get("COMFYUI_MEGAPIXELS", "1.0"))
QUALITIES = ("fast", "best")
log = logging.getLogger("portrait.comfy")


class ComfyError(RuntimeError):
    pass


def enabled():
    return bool(URL) and WORKFLOW.exists()


def model_size(w, h):
    """Size the model works at: about MEGAPIXELS, multiples of 16, as close as possible
    to the card's shape and never wider (the extra height is trimmed afterwards).
    Qwen Image Edit keeps the picture faithful near 1 MP and starts redrawing it when
    asked for much more."""
    target = MEGAPIXELS * 1_000_000
    best = None
    for mw in range(MULTIPLE * 32, MULTIPLE * 160, MULTIPLE):
        mh = -(-mw * h // w)            # at least the card's height for this width
        mh = -(-mh // MULTIPLE) * MULTIPLE
        if abs(mw * mh - target) > 0.1 * target:
            continue
        err = mh / mw - h / w            # extra height to trim, as a share
        if best is None or err < best[0]:
            best = (err, mw, mh)
    return best[1], best[2]


def _prompt_node(wf, link):
    """The text node feeding a sampler input, following conditioning links back."""
    seen = set()
    while isinstance(link, list) and link[0] in wf and link[0] not in seen:
        seen.add(link[0])
        inputs = wf[link[0]]["inputs"]
        for key in ("prompt", "text"):
            if isinstance(inputs.get(key), str):
                return inputs, key
        link = inputs.get("conditioning")
    return None


def set_prompts(wf, positive, negative):
    """Replace the workflow's own prompt (what to make, and what to avoid)."""
    samplers = [n for n in wf.values() if n["class_type"] in SAMPLERS]
    found = False
    for s in samplers:
        for side, text in (("positive", positive), ("negative", negative)):
            hit = _prompt_node(wf, s["inputs"].get(side))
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


_info = {"mtime": None, "value": None}


def quality_info():
    """{"default": "fast"|"best"|None, "steps": {"fast": n, "best": n} or {None: n}} for
    the workflow file as it is now; read again whenever the file changes."""
    try:
        mtime = (str(WORKFLOW), WORKFLOW.stat().st_mtime)
        if _info["mtime"] != mtime:
            wf = json.loads(WORKFLOW.read_text())
            found = speed_switch(wf)
            if found:
                flag, on_is_fast = found
                on = bool(wf[flag]["inputs"].get("value"))
                steps = {}
                for q in QUALITIES:
                    set_quality(wf, q)
                    steps[q] = _steps(wf)
                value = {"default": "fast" if on == on_is_fast else "best", "steps": steps}
            else:
                value = {"default": None, "steps": {None: _steps(wf)}}
            _info.update(mtime=mtime, value=value)
        return _info["value"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {"default": None, "steps": {None: None}}


def pick_quality(asked):
    """The quality to run with: what was asked, if the workflow can switch; else None."""
    info = quality_info()
    if info["default"] is None:
        return None
    return asked if asked in QUALITIES else info["default"]


def steps_for(quality):
    steps = quality_info()["steps"]
    return steps.get(quality) or steps.get(None)


def _prepare(image_name, size, prompts=None, quality=None):
    wf = json.loads(WORKFLOW.read_text())
    if prompts:
        set_prompts(wf, *prompts)
    set_quality(wf, quality)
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
    quality "fast" or "best" flips the workflow's speed switch, if it has one.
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
