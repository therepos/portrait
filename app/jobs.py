"""Job queues: AI work (restores and cartoon stickers) runs one at a time on the GPU;
plain sticker cut-outs run in a second, quick queue on the CPU, and AI work sent to
OpenRouter in a third queue that never touches the GPU. Progress and results are kept
on disk.

Uploaded restores wait (state "waiting") until the person starts them; only
"queued" items run. A paused GPU service stays paused across back-to-back AI jobs
and is handed back when the queue runs empty.
"""
import asyncio
import json
import logging
import time

from PIL import Image

from . import card, comfy, gpu, keys, openrouter, sticker, store

log = logging.getLogger("portrait.jobs")
STATS = store.DATA_DIR / "stats.json"

_wake = asyncio.Event()       # AI queue
_cpu_wake = asyncio.Event()   # cut-out queue
_cloud_wake = asyncio.Event()  # OpenRouter queue
_running: dict = {}      # item id -> asyncio task of the restore in progress
_lease = None            # GPU pause held while the queue is busy
# seconds, refined as restores run; "step.fast" and the like are kept per quality, as
# the fast mode loads another model part and runs each step quicker
_stats = {"load": 60.0, "step": 7.0, "finish": 15.0, "pause": 20.0, "cloud": 60.0}
CLOUD = "openrouter"  # the quality value of a job sent to OpenRouter


def _load_stats():
    try:
        _stats.update(json.loads(STATS.read_text()))
    except (OSError, ValueError):
        pass


def _stat(key, quality=None):
    return _stats.get(f"{key}.{quality}", _stats[key]) if quality else _stats[key]


def _learn(key, seconds, quality=None):
    if quality:
        key = f"{key}.{quality}"
    _stats[key] = round(0.6 * _stats.get(key, _stats[key.split(".")[0]]) + 0.4 * seconds, 2)
    try:
        STATS.parent.mkdir(parents=True, exist_ok=True)
        STATS.write_text(json.dumps(_stats))
    except OSError:
        pass


def typical(quality=None, steps=None):
    """Rough seconds for one AI job from start to finish."""
    if quality == CLOUD:
        return _stats["cloud"]
    steps = steps or comfy.steps_for(quality) or 40
    return _stat("load", quality) + steps * _stat("step", quality) + _stat("finish", quality)


def estimate(item):
    """Rough seconds left for one item."""
    p = item.get("progress") or {}
    q = item.get("quality")
    steps = p.get("steps") or item.get("steps") or comfy.steps_for(q) or 40
    phase = item["state"] if item["state"] in ("queued", "pausing") else p.get("phase", "queued")
    since = time.time() - p.get("phase_started", time.time())
    if q == CLOUD and phase not in ("queued", "cutting"):
        return max(5, _stats["cloud"] - since)
    if phase == "cutting":
        return 5
    if phase == "steps":
        rate = p.get("step_rate") or _stat("step", q)
        return (steps - p.get("step", 0)) * rate + _stat("finish", q)
    if phase == "finishing":
        return max(3, _stat("finish", q) - since)
    if phase == "loading":
        return max(5, _stat("load", q) - since) + steps * _stat("step", q) + _stat("finish", q)
    left = typical(q, steps)
    if phase == "pausing":
        left += max(3, _stats["pause"] - since)
    return left


def uses_ai(item):
    return item["kind"] == "restore" or (item["kind"] == "sticker" and
                                         (item.get("mode") == "cartoon" or bool(item.get("polish"))))


def on_cloud(item):
    return uses_ai(item) and item.get("quality") == CLOUD


def on_gpu(item):
    return uses_ai(item) and not on_cloud(item)


def lane(item):
    """Which queue runs the item: "gpu", "cloud" or "cpu"."""
    return "cloud" if on_cloud(item) else "gpu" if on_gpu(item) else "cpu"


def with_eta(items):
    """Add eta_seconds to unfinished items, counting the queue ahead of each."""
    out = {}
    for queue, cost in (("gpu", estimate), ("cloud", estimate), ("cpu", lambda i: 10.0)):
        ahead = 0.0
        for i in store.all_items():
            if i["state"] not in store.FINAL and i["state"] != store.WAITING and lane(i) == queue:
                own = cost(i)
                out[i["id"]] = round(ahead + own)
                ahead += own
    for i in items:
        if i["id"] in out:
            i["eta_seconds"] = out[i["id"]]
    return items


def submit(item):
    if on_cloud(item):
        item["steps"] = None
        item.setdefault("model", item.get("cloud_model"))
    elif on_gpu(item):
        item["quality"] = comfy.pick_quality(item.get("quality"))
        item["steps"] = comfy.steps_for(item["quality"])
        item["model"] = comfy.label_for(item["quality"])  # as named when it ran
    item["state"] = "queued"
    store.save(item)
    {"gpu": _wake, "cloud": _cloud_wake, "cpu": _cpu_wake}[lane(item)].set()


async def cancel(item_id):
    task = _running.get(item_id)
    if task:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
    else:
        try:
            item = store.load(item_id)
        except KeyError:
            return
        if item["state"] not in store.FINAL and item["state"] != store.WAITING:
            item["state"] = "cancelled"
            store.save(item)


def _set(item, **fields):
    item.update(fields)
    store.save(item)


async def _ensure_gpu(item):
    """Make room on the GPU if needed; returns False if the item can't run."""
    global _lease
    free = await comfy.vram_free()
    if free is None or free >= gpu.NEED_GB * 2**30:
        return True
    await comfy.free()  # ComfyUI may just be holding models from an earlier job
    await asyncio.sleep(2)
    free = await comfy.vram_free() or free
    if free >= gpu.NEED_GB * 2**30 or _lease:
        return True  # with a pause already held, there is nothing more to free
    if not gpu.enabled() or not await gpu.active_units():
        _set(item, state="error", error=f"Not enough free GPU memory ({free / 2**30:.1f} GB free, "
                                        f"about {gpu.NEED_GB:g} GB needed).")
        return False
    if not item.get("allow_pause"):
        _set(item, state="error", error="The graphics card is busy and pausing it was not allowed.")
        return False
    _set(item, state="pausing", progress={"phase": "pausing", "phase_started": time.time()})
    started = time.monotonic()
    pausing = asyncio.ensure_future(gpu.pause())
    try:
        _lease = await asyncio.shield(pausing)
    except asyncio.CancelledError:  # cancelled mid-pause: still collect the lease to give it back
        try:
            _lease = await pausing
        except gpu.PauseError:
            pass
        raise
    await gpu.wait_for_vram(comfy.vram_free)
    _learn("pause", time.monotonic() - started)
    return True


async def _cloud(item, picture, size, prompts, resolution):
    """Run one AI job on OpenRouter with the owner's key; no GPU involved."""
    _set(item, state="running", progress={"phase": "cloud", "phase_started": time.time()})
    started = time.monotonic()
    prompt, avoid = prompts or (openrouter.RESTORE_PROMPT, "")
    result = await openrouter.edit(keys.get(item["owner"], "openrouter"), item.get("cloud_model"),
                                   picture, prompt, size, avoid, resolution)
    _learn("cloud", time.monotonic() - started)
    item["model"] = openrouter.cached_name(item.get("cloud_model"), item.get("model"))  # as named when it ran
    return result


async def _ai(item, picture, size, prompts=None, resolution="1K"):
    """Run one AI job, on OpenRouter or on ComfyUI; None if the GPU couldn't be made free."""
    if on_cloud(item):
        return await _cloud(item, picture, size, prompts, resolution)
    return await _comfy(item, picture, size, prompts)


async def _comfy(item, picture, size, prompts=None):
    """Run one AI job with live progress; None if the GPU couldn't be made free."""
    if not await _ensure_gpu(item):
        return None
    _set(item, state="running", progress={"phase": "queued", "phase_started": time.time()})
    marks = {"loading": None, "steps": None, "finishing": None, "last_step": (0, None)}

    def on_progress(p):
        now = time.time()
        prog = item.get("progress") or {}
        if p["phase"] != prog.get("phase"):
            marks[p["phase"]] = now
            prog = {"phase_started": now}
        prog.update(p)
        step, at = marks["last_step"]
        if p["phase"] == "steps" and p.get("step", 0) > step:
            if at:
                rate = (now - at) / (p["step"] - step)
                prog["step_rate"] = round(0.7 * prog.get("step_rate", rate) + 0.3 * rate, 2)
            marks["last_step"] = (p["step"], now)
        _set(item, progress=prog)

    q = item.get("quality")
    result = await comfy.restore(picture, size, on_progress, prompts, q)
    if marks["loading"] and marks["steps"]:
        _learn("load", marks["steps"] - marks["loading"], q)
    if item["progress"].get("step_rate"):
        _learn("step", item["progress"]["step_rate"], q)
    if marks["finishing"]:
        _learn("finish", time.time() - marks["finishing"], q)
    return result


async def _restore(item):
    source = store.get_image(item, "source.png")
    target = tuple(item["target_size"])
    if on_cloud(item):  # the model picks its own working size; the result is fitted to the target
        started = time.time()
        picture = source.copy()
        picture.thumbnail((2048, 2048), Image.LANCZOS)
        result = await _ai(item, picture, target, resolution="2K")
        store.put_image(item, "result.png", result)
        store.put_thumb(item, result)
        _set(item, state="done", seconds=round(time.time() - started), progress=None)
        return
    size = comfy.model_size(*target, item.get("quality"))
    # the model's shape at target width; the extra rows at the bottom are trimmed
    fit = (target[0], round(target[0] * size[1] / size[0]))
    send = size if source.width >= size[0] else source.size
    picture = source.resize(send, Image.LANCZOS) if send != source.size else source

    started = time.time()
    result = await _comfy(item, picture, size)
    if result is None:
        return
    result = result.resize(fit, Image.LANCZOS).crop((0, 0, *target))
    store.put_image(item, "result.png", result)
    store.put_thumb(item, result)
    _set(item, state="done", seconds=round(time.time() - started), progress=None)


def finish_sticker(item, cut):
    """Keep the cut-out and make the sticker from it (also used to switch the outline)."""
    store.put_image(item, "cut.png", cut)
    store.put_bytes(item, "sticker.webp", sticker.to_webp(sticker.compose(cut, item.get("border", True))))


async def _sticker(item):
    started = time.time()
    source = store.get_image(item, "source.png")
    if item.get("mode") == "cartoon":
        size = comfy.model_size(*source.size, item.get("quality"))
        picture = source.resize(size, Image.LANCZOS) if source.width >= size[0] else source
        drawn = await _ai(item, picture, size, (item["prompt"], item.get("avoid", "")))
        if drawn is None:
            return
        store.put_image(item, "drawn.png", drawn)
        _set(item, progress={"phase": "cutting", "phase_started": time.time()})
        cut = await asyncio.to_thread(sticker.cut_white, drawn)
    elif item.get("polish"):  # a cartoon redrawn crisp by the AI first, then cut out as usual
        size = comfy.model_size(*source.size, item.get("quality"))
        picture = source.resize(size, Image.LANCZOS) if source.width >= size[0] else source
        drawn = await _ai(item, picture, size, (item["prompt"], item.get("avoid", "")))
        if drawn is None:
            return
        store.put_image(item, "drawn.png", drawn)
        _set(item, progress={"phase": "cutting", "phase_started": time.time()})
        cut = await asyncio.to_thread(sticker.cut_out, drawn)
    else:
        _set(item, state="running", progress={"phase": "cutting", "phase_started": time.time()})
        cut = await asyncio.to_thread(sticker.cut_out, source)
    await asyncio.to_thread(finish_sticker, item, cut)
    _set(item, state="done", seconds=round(time.time() - started), progress=None)


async def _run(item):
    try:
        await (_restore(item) if item["kind"] == "restore" else _sticker(item))
    except asyncio.CancelledError:
        _set(item, state="cancelled", progress=None)
    except (comfy.ComfyError, openrouter.OpenRouterError, gpu.PauseError, sticker.StickerError,
            card.NoFaceError) as e:
        _set(item, state="error", error=str(e), progress=None)
    except Exception as e:
        log.exception("%s %s failed", item["kind"], item["id"])
        what = "Restore" if item["kind"] == "restore" else "Sticker"
        _set(item, state="error", error=f"{what} failed ({e.__class__.__name__}).", progress=None)


async def _release_gpu():
    global _lease
    if _lease:
        await comfy.free()
        await gpu.resume(_lease)
        _lease = None


async def _queue(name, wake):
    """Run queued items of one queue, oldest first, one at a time."""
    gpu_queue = name == "gpu"
    while True:
        queue = [i for i in store.all_items() if i["state"] == "queued" and lane(i) == name]
        if not queue:
            if gpu_queue:
                await _release_gpu()
            wake.clear()
            await wake.wait()
            continue
        item = queue[0]
        task = asyncio.create_task(_run(item))
        _running[item["id"]] = task
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:  # app shutting down: put it back in the queue for next start
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            try:
                _set(store.load(item["id"]), state="queued", progress=None)
            except KeyError:
                pass
            if gpu_queue:
                await _release_gpu()
            raise
        finally:
            _running.pop(item["id"], None)


async def worker():
    _load_stats()
    for item in store.all_items():  # restart: run anything that was queued or interrupted
        if item["state"] not in store.FINAL and item["state"] != store.WAITING:
            submit(item)
    await asyncio.gather(_queue("gpu", _wake), _queue("cpu", _cpu_wake), _queue("cloud", _cloud_wake))


async def cleanup():
    while True:
        for item in store.expired():
            log.info("deleting expired item %s", item["id"])
            store.delete(item["id"])
        for item_id in store.orphans():
            store.delete(item_id)
        await asyncio.sleep(3600)
