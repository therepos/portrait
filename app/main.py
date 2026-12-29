"""Web app: restore photos with AI, frame them, make stickers; history per account or browser."""
import asyncio
import hashlib
import io
import logging
import os
import re
import secrets
import shutil
import uuid
import zipfile
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import asdict, astuple, dataclass
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response

from . import auth, card, comfy, fonts, gpu, jobs, keys, openrouter, sticker, store

STATIC = Path(__file__).resolve().parent / "static"
SAVE_DIR = Path(os.environ["SAVE_DIR"]) if os.environ.get("SAVE_DIR") else None
MAX_PHOTOS = int(os.environ.get("MAX_PHOTOS", "20"))   # portrait photos kept in memory
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "40"))
RESTORE_MAX_SIDE = 2048  # restored photos are at most this big on the long side
MAX_QUEUED = int(os.environ.get("MAX_QUEUED", "5"))  # unfinished restores one person may have
COOKIE = "portrait_owner"

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app):
    tasks = [asyncio.create_task(jobs.worker()), asyncio.create_task(jobs.cleanup())]
    yield
    for t in tasks:  # the worker hands a paused GPU service back as it stops
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


app = FastAPI(title="Portrait: restore, frame and stickers", lifespan=lifespan)
_photos: "OrderedDict[str, dict]" = OrderedDict()  # portrait session id -> photo, face


PUBLIC = {"/login", "/api/login", "/healthz"}


def _user_owner(username):
    return "u" + hashlib.sha256(username.encode()).hexdigest()[:32]


@app.middleware("http")
async def owner_and_login(request: Request, call_next):
    """Who owns the history: the signed-in account, or else this browser (random id in a cookie)."""
    browser = request.cookies.get(COOKIE)
    if not browser or not browser.isalnum():
        browser = secrets.token_hex(16)
        request.state.new_browser = browser
    request.state.browser = browser
    request.state.owner = browser
    request.state.user = None
    if auth.setup_needed() and request.url.path != "/healthz":
        if request.url.path.startswith("/api/"):
            return JSONResponse({"detail": "Sign-in is not set up on this server."}, 503)
        return FileResponse(STATIC / "setup.html", status_code=503)
    if auth.enabled():
        user = auth.session_user(request.cookies.get(auth.COOKIE))
        if user:
            request.state.user = user
            request.state.owner = _user_owner(user)
        elif request.url.path not in PUBLIC:
            if request.url.path.startswith("/api/"):
                return JSONResponse({"detail": "Please sign in."}, 401)
            return RedirectResponse("login", 303)
    response = await call_next(request)
    if getattr(request.state, "new_browser", None):
        response.set_cookie(COOKIE, browser, max_age=10 * 365 * 86400, httponly=True, samesite="lax")
    return response


def _https(request):
    return request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"


def _address(request):
    return (request.headers.get("cf-connecting-ip") or request.headers.get("x-forwarded-for", "").split(",")[0].strip()
            or (request.client.host if request.client else "?"))


@app.get("/login")
def login_page():
    if not auth.enabled():
        return RedirectResponse("./", 303)
    return FileResponse(STATIC / "login.html")


@app.post("/api/login")
async def login(request: Request, username: str = Form(""), password: str = Form("")):
    if not auth.enabled():
        return {"ok": True}
    ok = await auth.check(_address(request), username, password)
    if ok is None:
        raise HTTPException(429, "Too many wrong tries. Wait 15 minutes and try again.")
    if not ok:
        raise HTTPException(401, "Wrong username or password.")
    owner = _user_owner(username)
    for item in store.all_items():  # bring this browser's earlier history into the account
        if item["owner"] == request.state.browser:
            item["owner"] = owner
            store.save(item)
    keys.move(request.state.browser, owner)
    value, max_age = auth.make_session(username)
    response = JSONResponse({"ok": True})
    response.set_cookie(auth.COOKIE, value, max_age=max_age, httponly=True, samesite="lax", secure=_https(request))
    return response


@app.post("/api/password")
async def change_password(request: Request):
    """Change the sign-in password. Other browsers are signed out; this one gets a new session."""
    if not auth.enabled():
        raise HTTPException(400, "Sign-in is off on this server, so there is no password to change.")
    try:
        body = await request.json()
    except ValueError:
        body = None
    body = body if isinstance(body, dict) else {}
    current, new = body.get("current"), body.get("new")
    if not isinstance(current, str) or not isinstance(new, str):
        raise HTTPException(400, "Enter your current password and a new one.")
    try:
        ok = await auth.change_password(_address(request), current, new)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if ok is None:
        raise HTTPException(429, "Too many wrong tries. Wait 15 minutes and try again.")
    if not ok:
        raise HTTPException(403, "Your current password isn't right.")
    value, max_age = auth.make_session(request.state.user)
    response = JSONResponse({"ok": True})
    response.set_cookie(auth.COOKIE, value, max_age=max_age, httponly=True, samesite="lax", secure=_https(request))
    return response


@app.post("/api/logout")
def logout():
    response = JSONResponse({"ok": True})
    response.delete_cookie(auth.COOKIE)
    return response


def _owner(request):
    return request.state.owner


def _item(request, item_id):
    try:
        return store.owned(item_id, _owner(request))
    except KeyError:
        raise HTTPException(404, "Not found. It may have expired.")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/healthz")
def healthz():
    return {"ok": True}


def _qualities():
    """The Fast / Best quality choice, if the workflow has a switch for it."""
    if not comfy.enabled():
        return None
    info = comfy.quality_info()
    if info["default"] is None:
        return None
    return {"default": info["default"], "steps": info["steps"], "labels": info["labels"],
            "seconds": {q: round(jobs.typical(q)) for q in comfy.QUALITIES}}


def _cloud_key(request):
    """The account's OpenRouter key, or None."""
    return keys.get(_owner(request), "openrouter")


def _can_ai(request):
    return comfy.enabled() or _cloud_key(request) is not None


@app.get("/api/config")
def config(request: Request):
    can_ai = _can_ai(request)
    return {"can_save": SAVE_DIR is not None, "can_restore": can_ai, "can_local": comfy.enabled(),
            "can_pause": gpu.enabled(), "can_cutout": sticker.available(),
            "can_cartoon": sticker.available() and can_ai,
            "quality": _qualities(), "openrouter": _cloud_public(request),
            "auth": auth.enabled(), "user": request.state.user}


async def _read_upload(photo: UploadFile):
    data = await photo.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"Photo is over {MAX_UPLOAD_MB} MB.")
    try:
        return await run_in_threadpool(card.load_photo, data)
    except Exception:
        raise HTTPException(400, "Could not read that file as a photo.")


def _queue_limit(request, adding=1):
    waiting = [i for i in store.for_owner(_owner(request))
               if i["state"] in (store.WAITING, "queued", "pausing", "running")]
    if len(waiting) + adding > MAX_QUEUED:
        raise HTTPException(429, f"You already have {len(waiting)} pictures waiting. "
                                 "Add more when some have finished, or remove ones you don't need.")


async def _pause_check(allow_pause):
    """None if a restore can go ahead, else a 409 reply asking to pause a service."""
    if allow_pause or jobs._lease or not comfy.enabled():
        return None
    if any(i.get("allow_pause") for i in store.all_items() if i["state"] in ("queued", "pausing", "running")):
        return None  # a restore already allowed to pause is ahead; this one runs in the same batch
    free = await comfy.vram_free()
    if free is None or free >= gpu.NEED_GB * 2**30:
        return None
    units = await gpu.active_units()
    if not units:
        return None  # nothing to pause; the queue reports if it really doesn't fit
    return JSONResponse({"needs_pause": True, "units": units, "free_gb": round(free / 2**30, 1),
                         "need_gb": gpu.NEED_GB}, 409)


def _thumb_of_source(item, im):
    t = im.convert("RGB")
    t.thumbnail((store.THUMB, store.THUMB))
    t.save(store.path(item, "source_thumb.jpg"), "JPEG", quality=80)


# ---- history ---------------------------------------------------------------

def _public(item):
    keep = ("id", "kind", "created", "state", "error", "name", "seconds", "progress", "eta_seconds",
            "target_size", "origin", "mode", "style", "border", "polish", "quality", "model")
    return {k: item[k] for k in keep if k in item}


@app.get("/api/items")
def list_items(request: Request):
    items = jobs.with_eta(store.for_owner(_owner(request)))
    return {"items": [_public(i) for i in items], "keep_days": store.keep_days(_owner(request)) or 0}


@app.get("/api/history/keep")
def keep(request: Request):
    """How long this account's pictures are kept, in days (0: until deleted), and the choices."""
    now = store.keep_days(_owner(request)) or 0
    days = sorted({d for d in (*store.KEEP_DAYS, now, store.RETENTION_DAYS) if d})
    return {"days": now, "choices": [*days, 0]}


@app.put("/api/history/keep")
async def set_keep(request: Request):
    """Its own address, so an open page saving its other settings can't bring back an old
    choice. Asks first when pictures would be deleted now."""
    body = await request.json()
    days = body.get("days")
    if isinstance(days, bool) or days not in keep(request)["choices"]:
        raise HTTPException(400, "Pick one of the times in the list.")
    owner = _owner(request)
    gone = store.older_than(owner, days or None)
    if gone and body.get("delete") is not True:
        return JSONResponse({"needs_ok": True, "count": len(gone)}, 409)
    store.put_settings(owner, {**store.get_settings(owner), "keep_days": days})
    for item in gone:
        store.delete(item["id"])
    return keep(request)


@app.get("/api/items/{item_id}/thumb")
def item_thumb(request: Request, item_id: str):
    item = _item(request, item_id)
    if item["kind"] == "sticker" and item["state"] == "done" and store.path(item, "sticker.webp").exists():
        return FileResponse(store.path(item, "sticker.webp"), media_type="image/webp",
                            headers={"Cache-Control": "no-cache"})
    for name in ("thumb.jpg", "source_thumb.jpg"):
        if store.path(item, name).exists():
            return FileResponse(store.path(item, name), headers={"Cache-Control": "no-cache"})
    raise HTTPException(404, "No picture yet.")


@app.get("/api/items/{item_id}/source")
def item_source(request: Request, item_id: str):
    """The picture a restore or sticker is made from, at full size (shown while it is being made)."""
    item = _item(request, item_id)
    if not store.path(item, "source.png").exists():
        raise HTTPException(404, "No picture.")
    return FileResponse(store.path(item, "source.png"), headers={"Cache-Control": "private, max-age=3600"})


def _stem(item):
    return re.sub(r"[^\w-]+", "-", (item.get("name") or item["kind"]).rsplit(".", 1)[0]).strip("-") or item["kind"]


def _download_name(item):
    stem = _stem(item)
    if item["kind"] == "sticker":
        return f"{stem}-sticker-{item['id'][:6]}.webp"
    return f"{stem}.png" if item["kind"] == "card" else f"{stem}-restored.png"


FILES = {"restore": ("result.png", "image/png"), "card": ("card.png", "image/png"),
         "sticker": ("sticker.webp", "image/webp")}


@app.get("/api/items/{item_id}/file")
def item_file(request: Request, item_id: str):
    item = _item(request, item_id)
    name, media = FILES[item["kind"]]
    if item["state"] != "done" or not store.path(item, name).exists():
        raise HTTPException(409, "Not ready yet.")
    return FileResponse(store.path(item, name), media_type=media, filename=_download_name(item))


@app.post("/api/items/{item_id}/cancel")
async def cancel_item(request: Request, item_id: str):
    _item(request, item_id)
    await jobs.cancel(item_id)
    return _public(store.load(item_id))


@app.delete("/api/items/{item_id}")
async def delete_item(request: Request, item_id: str):
    _item(request, item_id)
    await jobs.cancel(item_id)
    store.delete(item_id)
    return {"deleted": item_id}


# ---- restore tab -----------------------------------------------------------

def _restore_target(w, h):
    """Restored size: the photo's shape and its own size, capped at RESTORE_MAX_SIDE
    but never smaller than what the model produces."""
    mw, mh = comfy.model_size(w, h)
    long_side = max(max(mw, mh), min(max(w, h), RESTORE_MAX_SIDE))
    s = long_side / max(w, h)
    return [round(w * s), round(h * s)]


def _quality(value):
    return value if value in (*comfy.QUALITIES, jobs.CLOUD) else None


def _ai_check(request, quality, what="AI restore"):
    """Raise unless the chosen kind of AI can run for this account; returns the extra item
    fields an OpenRouter job needs."""
    if quality == jobs.CLOUD:
        if _cloud_key(request) is None:
            raise HTTPException(400, "Add your OpenRouter API key in Settings first.")
        s = store.get_settings(_owner(request))
        model = s["openrouter_model"] or openrouter.DEFAULT_MODEL
        return {"cloud_model": model, "model": openrouter.cached_name(model, s["openrouter_model_name"]
                                                                     if s["openrouter_model"] else "")}
    if not comfy.enabled():
        raise HTTPException(400, f"{what} is not set up on this server. You can pick OpenRouter in Settings "
                                 "if you have an OpenRouter API key.")
    return {}


def _restores(request, *states):
    return [i for i in store.for_owner(_owner(request)) if i["kind"] == "restore" and i["state"] in states]


def _one_restore(request):
    if _restores(request, "queued", "pausing", "running"):
        raise HTTPException(409, "A photo is being restored. Wait for it to finish, or cancel it.")


@app.post("/api/restores")
async def add_restore(request: Request, photo: UploadFile = File(...)):
    """Add a photo to restore. It waits until the person starts it, and takes the place of
    one still waiting: photos are restored one at a time."""
    if not _can_ai(request):
        raise HTTPException(400, "AI restore is not set up on this server.")
    _one_restore(request)
    im = await _read_upload(photo)
    replaced = _restores(request, store.WAITING)
    item = store.create(_owner(request), "restore", publish=False, state=store.WAITING,
                        name=photo.filename or "photo", target_size=_restore_target(*im.size), origin="upload")
    await run_in_threadpool(store.put_image, item, "source.png", im)
    await run_in_threadpool(_thumb_of_source, item, im)
    store.save(item)
    for old in replaced:
        store.delete(old["id"])
    return _public(item)


async def _copy_restore(request, it):
    """A new waiting restore of the same photo, so a finished one can be redone another way."""
    item = store.create(_owner(request), "restore", publish=False, state=store.WAITING, name=it.get("name"),
                        target_size=it["target_size"], origin=it.get("origin", "upload"))
    store.path(item, "source.png").parent.mkdir(parents=True, exist_ok=True)
    for name in ("source.png", "source_thumb.jpg"):
        await run_in_threadpool(shutil.copyfile, store.path(it, name), store.path(item, name))
    store.save(item)
    return item


@app.post("/api/restores/{item_id}/start")
async def start_restore(request: Request, item_id: str, quality: str = Form(""), allow_pause: bool = Form(False)):
    """Start one restore; each account has one going at a time.

    A waiting photo starts; a failed or cancelled one is tried again; a finished one is
    restored again as a new item, keeping the first result."""
    it = _item(request, item_id)
    if it["kind"] != "restore":
        raise HTTPException(400, "Only photos can be restored.")
    quality = _quality(quality)
    extra = _ai_check(request, quality)
    _one_restore(request)
    _queue_limit(request, it["state"] != store.WAITING)
    ask = None if quality == jobs.CLOUD else await _pause_check(allow_pause)
    if ask:
        return ask
    _one_restore(request)  # the check above took a moment
    if it["state"] == "done":
        it = await _copy_restore(request, it)
    for key in ("error", "model", "cloud_model"):
        it.pop(key, None)
    it.update(allow_pause=allow_pause, progress=None, quality=quality, **extra)
    jobs.submit(it)
    return _public(it)


# ---- frame tab -------------------------------------------------------------

def _get(photo_id):
    if photo_id not in _photos:
        raise HTTPException(404, "Photo expired, please upload it again.")
    _photos.move_to_end(photo_id)
    return _photos[photo_id]


def _session(im, name, face=None):
    try:
        face = face or card.find_face(im)
    except card.NoFaceError as e:
        raise HTTPException(422, str(e))
    photo_id = uuid.uuid4().hex
    _photos[photo_id] = {"photo": im, "face": face, "name": name}
    while len(_photos) > MAX_PHOTOS:
        _photos.popitem(last=False)
    return {"id": photo_id, "name": name}


@app.post("/api/photo")
async def upload(photo: UploadFile = File(...)):
    im = await _read_upload(photo)
    return await run_in_threadpool(_session, im, photo.filename or "photo")


@app.post("/api/photo/from-item")
async def photo_from_item(request: Request, item: str = Form(...)):
    """Open a finished restore, or a framed photo with the framing it was made with ("edit")."""
    it = _item(request, item)
    if it["kind"] == "card":
        if not it.get("edit"):
            raise HTTPException(409, "This one was made before framed photos could be opened again. Pick its photo instead.")
        im = await run_in_threadpool(store.get_image, it, "source.jpg")
        opened = await run_in_threadpool(_session, im, it["photo"], card.Face(*it["face"]))
        return {**opened, "edit": it["edit"]}
    if it["kind"] != "restore" or it["state"] != "done":
        raise HTTPException(409, "That restore isn't finished.")
    im = await run_in_threadpool(store.get_image, it, "result.png")
    return await run_in_threadpool(_session, im, it.get("name") or "photo")


@dataclass
class Frame:
    id: str
    layout: str
    width: int
    height: int
    caption: bool
    date: str
    name: str
    font: str
    zoom: float
    dx: int
    dy: int


def frame_form(id: str = Form(...), layout: str = Form("card"), width: int = Form(0), height: int = Form(0),
               caption: bool = Form(True), date: str = Form(""), name: str = Form(""), font: str = Form("builtin"),
               zoom: float = Form(1.0), dx: int = Form(0), dy: int = Form(0)):
    return Frame(id, layout, width, height, caption, date, name, font, min(max(zoom, 0.5), 2.5), dx, dy)


def _render(f: Frame):
    entry = _get(f.id)
    layout = card.resolve(f.layout, f.width, f.height)
    caption = (f.date, f.name, f.font) if f.caption else None
    im, dx, dy = card.render(entry["photo"], entry["face"], layout, f.zoom, f.dx, f.dy, caption)
    return im, dx, dy, layout


@app.post("/api/card")
async def make_card(f: Frame = Depends(frame_form), preview: bool = Form(False)):
    """Preview. X-Dx/X-Dy report the shift actually used, after stopping at the photo's edges;
    X-Origin is where the face is anchored (fractions of width and height)."""
    im, dx, dy, layout = await run_in_threadpool(_render, f)
    data, kind = (card.to_jpeg(im), "image/jpeg") if preview else (card.to_png(im), "image/png")
    return Response(data, media_type=kind, headers={
        "Cache-Control": "no-store", "X-Dx": str(dx), "X-Dy": str(dy), "X-Width": str(layout.width),
        "X-Origin": f"{layout.face_cx},{layout.eye_y}"})


def _file_stem(f: Frame):
    """Download name: the first word of the caption name, else the photo's name."""
    if f.caption and f.name.split():
        stem = re.sub(r"[^\w-]", "", f.name.split()[0].lower())
        if stem:
            return stem
    photo = _photos.get(f.id, {}).get("name") or "photo"
    stem = re.sub(r"[^\w-]+", "-", photo.rsplit(".", 1)[0]).strip("-").lower() or "photo"
    return f"{stem}-framed"


async def _keep_card(request, png, stem, f: Frame):
    """Add it to the history, with its photo and framing so it can be opened and changed later."""
    entry = _get(f.id)
    edit = {k: v for k, v in asdict(f).items() if k != "id"}
    item = store.create(_owner(request), "card", publish=False, name=f"{stem}.png", edit=edit,
                        photo=entry["name"], face=[float(v) for v in astuple(entry["face"])])
    store.put_bytes(item, "card.png", png)
    await run_in_threadpool(lambda: entry["photo"].convert("RGB").save(store.path(item, "source.jpg"), "JPEG", quality=95))
    await run_in_threadpool(store.put_thumb, item, card.Image.open(store.path(item, "card.png")))
    store.save(item)
    return item


@app.post("/api/cards")
async def keep_card(request: Request, f: Frame = Depends(frame_form)):
    """Render the picture, add it to the history and return its download link."""
    im, _, _, _ = await run_in_threadpool(_render, f)
    item = await _keep_card(request, card.to_png(im), _file_stem(f), f)
    return {"item": item["id"], "download": f"api/items/{item['id']}/file"}


@app.post("/api/save")
async def save(request: Request, f: Frame = Depends(frame_form)):
    if SAVE_DIR is None:
        raise HTTPException(400, "Saving to a folder is not set up on this server.")
    im, _, _, _ = await run_in_threadpool(_render, f)
    png = card.to_png(im)
    stem = _file_stem(f)
    out, n = SAVE_DIR / f"{stem}.png", 2
    while out.exists():  # never overwrite
        out, n = SAVE_DIR / f"{stem}-{n}.png", n + 1
    try:
        out.write_bytes(png)
    except OSError:
        raise HTTPException(500, f"Cannot write to the save folder ({SAVE_DIR}). Check it exists and is writable by user 1000.")
    await _keep_card(request, png, stem, f)
    return {"saved": out.name}


# ---- sticker tab -----------------------------------------------------------

STICKER_SOURCE_SIDE = 2000  # cut-outs work on at most this; the sticker is 512 anyway


async def _sticker_source(request, photo, item):
    """The picture to make a sticker from: an upload, or a finished restore."""
    if item:
        it = _item(request, item)
        if it["kind"] != "restore" or it["state"] != "done":
            raise HTTPException(409, "That restore isn't finished.")
        return await run_in_threadpool(store.get_image, it, "result.png"), it.get("name") or "photo"
    if photo is None:
        raise HTTPException(400, "Choose a picture first.")
    return await _read_upload(photo), photo.filename or "picture"


def _polish_fields(request, allow_pause, quality=""):
    p = store.get_settings(_owner(request))["polish_prompt"]
    quality = _quality(quality)
    return {"polish": True, "prompt": p["prompt"], "avoid": p.get("avoid", ""), "allow_pause": allow_pause,
            "quality": quality, **_ai_check(request, quality, "AI polishing")}


def _style(request, index):
    styles = store.get_settings(_owner(request))["sticker_styles"]
    return styles[index] if 0 <= index < len(styles) else styles[0]


async def _new_sticker(request, im, name, **fields):
    item = store.create(_owner(request), "sticker", publish=False, state="queued", name=name, **fields)
    await run_in_threadpool(store.put_image, item, "source.png", im)
    await run_in_threadpool(_thumb_of_source, item, im)
    jobs.submit(item)
    return item


@app.post("/api/stickers")
async def start_sticker(request: Request, photo: UploadFile | None = File(None), item: str = Form(""),
                        mode: str = Form("cartoon"), style: int = Form(0),
                        border: bool = Form(True), polish: bool = Form(False), allow_pause: bool = Form(False),
                        quality: str = Form("")):
    """mode "cartoon": the AI redraws the person in a style; "cutout": a drawing is cut out as it is,
    after the AI redraws it crisp if polish is on."""
    if not sticker.available():
        raise HTTPException(400, "Stickers are not set up on this server (the cut-out model is missing).")
    _queue_limit(request)
    im, name = await _sticker_source(request, photo, item)
    if mode == "cutout":
        im.thumbnail((STICKER_SOURCE_SIDE, STICKER_SOURCE_SIDE), card.Image.LANCZOS)
        if polish:
            if _quality(quality) != jobs.CLOUD and not comfy.enabled():
                raise HTTPException(400, "AI polishing is not set up on this server. Turn off \"Polish with AI\".")
            _ai_check(request, _quality(quality), "AI polishing")
            ask = None if _quality(quality) == jobs.CLOUD else await _pause_check(allow_pause)
            if ask:
                return ask
        made = [await _new_sticker(request, im, name, mode="cutout", border=border,
                                   **(_polish_fields(request, allow_pause, quality) if polish else {}))]
        return {"items": [_public(i) for i in made]}
    quality = _quality(quality)
    if quality != jobs.CLOUD and not comfy.enabled():
        raise HTTPException(400, "AI cartoons are not set up on this server. Try \"Cartoon or drawing\".")
    extra = _ai_check(request, quality, "AI cartoons")
    try:
        head = await run_in_threadpool(sticker.head_crop, im)
    except card.NoFaceError:
        raise HTTPException(422, "No face found. For a cartoon or drawing, choose \"Cartoon or drawing\".")
    ask = None if quality == jobs.CLOUD else await _pause_check(allow_pause)
    if ask:
        return ask
    s = _style(request, style)
    made = await _new_sticker(request, head, name, mode="cartoon", border=border, style=s["name"],
                              prompt=s["prompt"], avoid=s.get("avoid", ""), allow_pause=allow_pause,
                              quality=quality, **extra)
    return {"items": [_public(made)]}


@app.post("/api/stickers/{item_id}/again")
async def sticker_again(request: Request, item_id: str, allow_pause: bool = Form(False), quality: str = Form(""),
                        style: int = Form(-1)):
    """Another AI drawing of the same picture: in the same style unless one is given, or polished again."""
    it = _item(request, item_id)
    if it["kind"] != "sticker" or not (it.get("mode") == "cartoon" or it.get("polish")):
        raise HTTPException(400, "Only stickers made with AI can be tried again.")
    quality = _quality(quality) or it.get("quality")
    extra = _ai_check(request, quality, "AI")
    _queue_limit(request)
    ask = None if quality == jobs.CLOUD else await _pause_check(allow_pause)
    if ask:
        return ask
    im = await run_in_threadpool(store.get_image, it, "source.png")
    keep = {k: it[k] for k in ("mode", "style", "polish") if k in it}
    prompt, avoid = it["prompt"], it.get("avoid", "")
    if style >= 0 and it.get("mode") == "cartoon":
        s = _style(request, style)
        keep["style"], prompt, avoid = s["name"], s["prompt"], s.get("avoid", "")
    new = await _new_sticker(request, im, it["name"], border=it.get("border", True), prompt=prompt,
                             avoid=avoid, allow_pause=allow_pause, quality=quality, **keep, **extra)
    return _public(new)


@app.post("/api/stickers/{item_id}/polish")
async def sticker_polish(request: Request, item_id: str, allow_pause: bool = Form(False), quality: str = Form("")):
    """A polished copy of a plain cut-out: the AI redraws the picture crisp, then it is cut out."""
    it = _item(request, item_id)
    if it["kind"] != "sticker" or it.get("mode") != "cutout" or it.get("polish"):
        raise HTTPException(400, "Only plain cut-outs can be polished.")
    fields = _polish_fields(request, allow_pause, quality)
    _queue_limit(request)
    ask = None if fields["quality"] == jobs.CLOUD else await _pause_check(allow_pause)
    if ask:
        return ask
    im = await run_in_threadpool(store.get_image, it, "source.png")
    new = await _new_sticker(request, im, it["name"], mode="cutout", border=it.get("border", True), **fields)
    return _public(new)


_border_lock = asyncio.Lock()  # one at a time, so two quick presses can't make the same version twice


@app.post("/api/stickers/{item_id}/border")
async def sticker_border(request: Request, item_id: str, border: bool = Form(...)):
    """The same drawing with or without the white outline, as its own sticker: the one asked
    about never changes. If that version was made before, it is returned again."""
    it = _item(request, item_id)
    if it["kind"] != "sticker" or it["state"] != "done" or not store.path(it, "cut.png").exists():
        raise HTTPException(409, "That sticker isn't finished.")
    if it.get("border", True) == border:
        return _public(it)
    async with _border_lock:
        return _public(await _other_border(request, it, border))


async def _other_border(request, it, border):
    drawing = it.get("drawing", it["id"])  # shared by the versions of one drawing
    for other in _done_stickers(request):
        if other.get("drawing", other["id"]) == drawing and other.get("border", True) == border:
            return other
    fields = {k: v for k, v in it.items() if k not in ("id", "owner", "kind", "created")}
    new = store.create(_owner(request), "sticker", publish=False, **{**fields, "border": border, "drawing": drawing})
    store.path(new, "source.png").parent.mkdir(parents=True, exist_ok=True)
    for name in ("source.png", "source_thumb.jpg"):
        if store.path(it, name).exists():
            await run_in_threadpool(shutil.copyfile, store.path(it, name), store.path(new, name))
    cut = await run_in_threadpool(lambda: card.Image.open(store.path(it, "cut.png")).convert("RGBA"))
    await run_in_threadpool(jobs.finish_sticker, new, cut)
    store.save(new)
    return new


def _done_stickers(request):
    return [i for i in store.for_owner(_owner(request))
            if i["kind"] == "sticker" and i["state"] == "done" and store.path(i, "sticker.webp").exists()]


@app.get("/api/stickers.zip")
def stickers_zip(request: Request):
    done = _done_stickers(request)
    if not done:
        raise HTTPException(404, "No stickers yet.")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:  # WebP is already compressed
        for i in done:
            z.write(store.path(i, "sticker.webp"), _download_name(i))
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": 'attachment; filename="stickers.zip"'})


@app.post("/api/stickers/save")
def stickers_save(request: Request):
    """Copy every sticker into SAVE_DIR/stickers; ones already there are skipped."""
    if SAVE_DIR is None:
        raise HTTPException(400, "Saving to a folder is not set up on this server.")
    folder, added = SAVE_DIR / "stickers", 0
    try:
        folder.mkdir(exist_ok=True)
        for i in _done_stickers(request):
            out = folder / _download_name(i)
            if not out.exists():
                out.write_bytes(store.path(i, "sticker.webp").read_bytes())
                added += 1
    except OSError:
        raise HTTPException(500, f"Cannot write to the save folder ({SAVE_DIR}). Check it exists and is writable by user 1000.")
    return {"added": added, "folder": "stickers"}


# ---- OpenRouter (each account's own key) -----------------------------------

def _cloud_public(request):
    """What the page may know: whether a key is saved (and its last four characters),
    never the key itself; and the chosen model."""
    saved = keys.info(_owner(request), "openrouter")
    s = store.get_settings(_owner(request))
    model = s["openrouter_model"] or openrouter.DEFAULT_MODEL
    return {"saved": bool(saved and saved["readable"]), "hint": saved["hint"] if saved else "",
            "unreadable": bool(saved and not saved["readable"]),
            "model": model, "model_name": openrouter.cached_name(model, s["openrouter_model_name"]
                                                                 if s["openrouter_model"] else ""),
            "default_model": openrouter.DEFAULT_MODEL}


@app.get("/api/openrouter")
async def openrouter_info(request: Request):
    """The key's state, the chosen model and the models that can edit a picture (most used
    first, marked when their weights are open)."""
    listed = await openrouter.models(_cloud_key(request))
    return {**_cloud_public(request), "models": [{k: m[k] for k in ("id", "name", "open")} for m in listed]}


@app.put("/api/openrouter/key")
async def openrouter_key(request: Request):
    """Check the key with OpenRouter, then keep it (encrypted) for this account."""
    body = await request.json()
    key = str(body.get("key") or "").strip()
    if not openrouter.valid_key(key):
        raise HTTPException(400, "That doesn't look like an OpenRouter API key. Copy it again from openrouter.ai/keys.")
    try:
        await openrouter.check_key(key)
    except openrouter.OpenRouterError as e:
        raise HTTPException(400, str(e))
    keys.put(_owner(request), "openrouter", key)
    return _cloud_public(request)


@app.delete("/api/openrouter/key")
def openrouter_forget(request: Request):
    keys.remove(_owner(request), "openrouter")
    s = store.get_settings(_owner(request))
    for key in ("restore_quality", "sticker_quality"):  # back to the server's own model
        if s[key] == jobs.CLOUD:
            s[key] = ""
    store.put_settings(_owner(request), s)
    return _cloud_public(request)


@app.put("/api/openrouter/model")
async def openrouter_model(request: Request):
    body = await request.json()
    model = str(body.get("model") or "").strip()
    if model and not openrouter.valid_model(model):
        raise HTTPException(400, "A model name looks like company/model, for example " + openrouter.DEFAULT_MODEL + ".")
    s = store.get_settings(_owner(request))
    info = await openrouter.model_info(model, _cloud_key(request)) if model else None
    s["openrouter_model"] = "" if model == openrouter.DEFAULT_MODEL else model
    s["openrouter_model_name"] = info["name"] if info else model
    store.put_settings(_owner(request), s)
    return _cloud_public(request)


# ---- layouts, fonts, settings ----------------------------------------------

@app.get("/api/layouts")
def layouts():
    return {"layouts": [l.public() for l in card.LAYOUTS],
            "min_side": card.MIN_SIDE, "max_side": card.MAX_LAYOUT_SIDE}


@app.get("/api/fonts")
def list_fonts():
    return {"fonts": fonts.list_fonts()}


@app.post("/api/fonts")
async def add_font(font: UploadFile = File(...)):
    data = await font.read()
    try:
        font_id = await run_in_threadpool(fonts.add, font.filename, data)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"id": font_id, "fonts": fonts.list_fonts()}


@app.delete("/api/fonts/{font_id}")
def delete_font(font_id: str):
    fonts.remove(font_id)
    return {"fonts": fonts.list_fonts()}


@app.get("/api/settings")
def get_settings(request: Request):
    return store.get_settings(_owner(request))


@app.put("/api/settings")
async def put_settings(request: Request):
    body = await request.json()
    s = store.get_settings(_owner(request))
    if isinstance(body.get("layout"), str):
        s["layout"] = body["layout"][:40]
    if isinstance(body.get("caption"), bool):
        s["caption"] = body["caption"]
    if isinstance(body.get("font"), str):
        s["font"] = body["font"][:200]
    if isinstance(body.get("custom_layouts"), list):
        customs = []
        for c in body["custom_layouts"][:20]:
            try:
                w, h = int(c["width"]), int(c["height"])
            except (KeyError, TypeError, ValueError):
                continue
            if card.MIN_SIDE <= w <= card.MAX_LAYOUT_SIDE and card.MIN_SIDE <= h <= card.MAX_LAYOUT_SIDE:
                customs.append({"name": str(c.get("name") or "Custom")[:40], "width": w, "height": h})
        s["custom_layouts"] = customs
    if isinstance(body.get("sticker_styles"), list):
        styles = []
        for st in body["sticker_styles"][:20]:
            if isinstance(st, dict) and isinstance(st.get("prompt"), str) and st["prompt"].strip():
                styles.append({"name": str(st.get("name") or "Style").strip()[:40] or "Style",
                               "prompt": st["prompt"].strip()[:3000],
                               "avoid": str(st.get("avoid") or "").strip()[:1500]})
        s["sticker_styles"] = styles or store.DEFAULT_SETTINGS["sticker_styles"]
    if isinstance(body.get("sticker_style"), int):
        s["sticker_style"] = body["sticker_style"]
    if s["sticker_style"] not in range(len(s["sticker_styles"])):
        s["sticker_style"] = 0
    if isinstance(body.get("sticker_border"), bool):
        s["sticker_border"] = body["sticker_border"]
    for key in ("restore_quality", "sticker_quality"):
        if body.get(key) in ("", *comfy.QUALITIES, jobs.CLOUD):
            s[key] = body[key]
    if isinstance(body.get("sticker_polish"), bool):
        s["sticker_polish"] = body["sticker_polish"]
    p = body.get("polish_prompt")
    if isinstance(p, dict) and isinstance(p.get("prompt"), str):
        s["polish_prompt"] = ({"prompt": p["prompt"].strip()[:3000], "avoid": str(p.get("avoid") or "").strip()[:1500]}
                              if p["prompt"].strip() else store.DEFAULT_SETTINGS["polish_prompt"])
    store.put_settings(_owner(request), s)
    return s
