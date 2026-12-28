"""Optional AI edits through OpenRouter's image API, paid by the person's own API key.

A picture and a prompt go to POST /images with the picture as an input reference; the
picture that comes back is cropped to the asked shape. Nothing here touches the GPU:
these jobs run in their own queue (jobs.py). The photo leaves the server, to
OpenRouter and the company that runs the chosen model.
"""
import asyncio
import base64
import io
import logging
import math
import os
import re
import time

import httpx
from PIL import Image

API = (os.environ.get("OPENROUTER_URL") or "https://openrouter.ai/api/v1").rstrip("/")
# Nano Banana Pro: keeps faces and details faithful when editing, and takes any photo shape
DEFAULT_MODEL = os.environ.get("OPENROUTER_MODEL") or "google/gemini-3-pro-image"
# shown until the model list has been read, e.g. right after a restart
KNOWN_NAMES = {"google/gemini-3-pro-image": "Nano Banana Pro (Gemini 3 Pro Image)"}
TIMEOUT = float(os.environ.get("OPENROUTER_TIMEOUT", "300"))
MODEL_ID = re.compile(r"^[\w.\-]+/[\w.:\-]+$")
KEY = re.compile(r"^[\x21-\x7e]{20,200}$")
HEADERS = {"X-OpenRouter-Title": "Portrait"}
TRANSPORT = None  # tests swap in a stand-in for OpenRouter and Hugging Face
# Hugging Face's public model search, to find open weights OpenRouter doesn't mark
HF_API = (os.environ.get("HUGGINGFACE_URL") or "https://huggingface.co/api").rstrip("/")

# OpenRouter has no restore workflow, so restores get this prompt
RESTORE_PROMPT = ("Restore this photo. Make it sharp, clear and clean: remove blur, noise, grain, scratches, "
                  "dust and compression artefacts, and bring out natural detail in the face, eyes, hair, skin "
                  "and clothes. Keep everything else exactly the same: the same person and likeness, expression, "
                  "pose, clothing, colours, lighting, background and framing. Do not add, remove, move or restyle "
                  "anything. Photorealistic, natural skin texture, no painted or airbrushed look.")

log = logging.getLogger("portrait.openrouter")


class OpenRouterError(RuntimeError):
    pass


def valid_model(model):
    return isinstance(model, str) and len(model) <= 100 and bool(MODEL_ID.match(model))


def valid_key(key):
    return isinstance(key, str) and bool(KEY.match(key))


def _auth(key):
    return {**HEADERS, "Authorization": f"Bearer {key}"}


def _message(r):
    try:
        err = r.json().get("error") or {}
    except ValueError:
        err = {}
    if not isinstance(err, dict):
        err = {"message": str(err)}
    meta = err.get("metadata") if isinstance(err.get("metadata"), dict) else {}
    return str(err.get("message") or r.text[:200] or r.reason_phrase).strip()[:200], meta


def _explain(r, model=None):
    """An OpenRouter error in plain words."""
    msg, meta = _message(r)
    source = meta.get("limit_source")
    if r.status_code == 401:
        return "OpenRouter didn't accept your API key. Check it in Settings."
    if source == "openrouter_in_flight_budget":
        return "Your OpenRouter account is busy with other requests. Try again in a minute."
    if source == "openrouter_key_limit":
        return "Your OpenRouter key has reached its spending limit. Raise it on openrouter.ai, then try again."
    if r.status_code == 402:
        return "Your OpenRouter account is out of credit. Add credit on openrouter.ai, then try again."
    if r.status_code == 403:
        return f"OpenRouter or the model refused this picture: {msg}"
    if r.status_code == 404:
        return f"OpenRouter doesn't offer the model {model or 'chosen'} any more. Pick another in Settings."
    if r.status_code == 408:
        return "The model took too long. Try again, or pick another model in Settings."
    if r.status_code == 429:
        return "OpenRouter or the model is busy (too many requests). Try again in a minute."
    if r.status_code >= 500:
        return f"The model didn't finish the picture (you are not charged for that). Try again, or pick another model. ({msg})"
    return f"OpenRouter rejected the request: {msg}"


async def check_key(key):
    """Raise OpenRouterError unless OpenRouter accepts the key."""
    try:
        async with httpx.AsyncClient(base_url=API, timeout=20, transport=TRANSPORT) as http:
            r = await http.get("/key", headers=_auth(key))
    except httpx.HTTPError:
        raise OpenRouterError("Cannot reach OpenRouter to check the key. Try again later.")
    if r.status_code in (401, 403):
        raise OpenRouterError("OpenRouter didn't accept that key. Copy it again from openrouter.ai/keys.")
    if r.status_code != 200:
        raise OpenRouterError(_explain(r))


_models = {"at": 0.0, "list": None}
MODELS_TTL = 3600


def _range_max(spec):
    if isinstance(spec, dict):
        return spec.get("max", 1 if spec.get("type") == "boolean" else 0) or 0
    return 1 if spec else 0


def _short(name, model_id):
    """"Google: Nano Banana Pro (Gemini 3 Pro Image)" -> "Nano Banana Pro (Gemini 3 Pro Image)"."""
    name = str(name or "").split(": ", 1)[-1].strip()
    return name[:60] or model_id


async def _json(http, path, key, **params):
    r = await http.get(path, params=params or None, headers=_auth(key) if key else HEADERS)
    r.raise_for_status()
    return r.json()


def _items(data):
    data = data.get("data", data) if isinstance(data, dict) else data
    return [m for m in data if isinstance(m, dict)] if isinstance(data, list) else []


async def _ranking(http, key):
    """{model id: (popularity rank, open weights)} from OpenRouter's model list sorted by
    use; {} if it can't be read."""
    try:
        data = await _json(http, "/models", key, output_modalities="image", sort="most-popular", limit=1000)
    except (httpx.HTTPError, ValueError) as e:
        log.warning("cannot read OpenRouter's popularity order: %r", e)
        return {}
    out = {}
    for rank, m in enumerate(_items(data)):
        hf = m.get("hugging_face_id")
        out.setdefault(m.get("id"), (rank, m.get("is_open_weight") is True or (isinstance(hf, str) and bool(hf.strip()))))
    return out


# OpenRouter maker -> the Hugging Face accounts that publish its weights (same name if absent)
HF_ORGS = {"minimax": {"minimaxai"}, "meta": {"meta-llama", "facebook"}, "bytedance-seed": {"bytedance-seed"},
           "qwen": {"qwen"}, "tencent": {"tencent", "tencent-hunyuan"}, "mistralai": {"mistralai"}}
HF_TTL = 24 * 3600   # what Hugging Face says is kept for a day
HF_WAIT = 8          # the model list never waits longer than this for Hugging Face
HF_MAX = 40          # lookups per list read
_hf = {}             # model id -> (when looked up, open on Hugging Face)


def _norm(name):
    return re.sub(r"[._\s]+", "-", str(name).lower()).strip("-")


def hf_match(model, repos):
    """True when the maker's own Hugging Face account has a repository with exactly the
    model's name (dots, dashes and case aside), e.g. black-forest-labs/flux.2-klein-4b ->
    black-forest-labs/FLUX.2-klein-4B. Anything looser could put a closed model under Open."""
    maker, slug = model.split("/", 1)
    slug = slug.split(":", 1)[0]
    orgs = HF_ORGS.get(maker.lower(), {maker.lower()})
    for repo in repos if isinstance(repos, list) else ():
        rid = repo.get("id") or repo.get("modelId") if isinstance(repo, dict) else None
        if not isinstance(rid, str) or "/" not in rid or repo.get("private"):
            continue
        owner, name = rid.split("/", 1)
        if owner.lower() in orgs and _norm(name) == _norm(slug):
            return True
    return False


async def _open_on_hf(ids):
    """The models among ids whose weights the maker publishes on Hugging Face. Looked up once
    a day each; a slow or unreachable Hugging Face just leaves them as OpenRouter marks them."""
    now = time.time()
    todo = [m for m in ids if m not in _hf or now - _hf[m][0] >= HF_TTL][:HF_MAX]
    if todo:
        gate = asyncio.Semaphore(8)

        async def one(http, model):
            async with gate:
                r = await http.get("/models", params={"search": model.split("/", 1)[1].split(":", 1)[0],
                                                      "sort": "downloads", "limit": 100})
                r.raise_for_status()
                _hf[model] = (time.time(), hf_match(model, r.json()))
        try:
            async with httpx.AsyncClient(base_url=HF_API, timeout=HF_WAIT, transport=TRANSPORT) as http:
                done = await asyncio.wait_for(asyncio.gather(*(one(http, m) for m in todo), return_exceptions=True),
                                              HF_WAIT)
            failed = [e for e in done if isinstance(e, Exception)]
            if failed:
                log.info("Hugging Face lookups failed for %d models: %r", len(failed), failed[0])
        except (asyncio.TimeoutError, httpx.HTTPError) as e:
            log.warning("Hugging Face didn't answer in time: %r", e)
    return {m for m in ids if m in _hf and _hf[m][1]}


async def models(key=None):
    """Image models that can edit a picture (they take an input reference):
    [{"id", "name", "params", "created", "open", "rank"}], most used
    first (OpenRouter's own ranking), then newest. "open" means OpenRouter lists the model's
    weights as open, or the maker publishes them on Hugging Face under the same name. Read
    from OpenRouter at most once an hour; the last list (or []) if it can't be reached."""
    if _models["list"] is not None and time.time() - _models["at"] < MODELS_TTL:
        return _models["list"]
    try:
        async with httpx.AsyncClient(base_url=API, timeout=20, transport=TRANSPORT) as http:
            catalog, ranking = await asyncio.gather(_json(http, "/images/models", key), _ranking(http, key))
            out = []
            for m in _items(catalog):
                if not valid_model(m.get("id")):
                    continue
                params = m.get("supported_parameters") or {}
                if isinstance(params, list):
                    params = {p: {} for p in params}
                if _range_max(params.get("input_references")) < 1:
                    continue
                rank, open_weights = ranking.get(m["id"], (None, False))
                out.append({"id": m["id"], "name": _short(m.get("name"), m["id"]), "params": params,
                            "created": m.get("created") or 0, "open": open_weights, "rank": rank})
    except (httpx.HTTPError, ValueError) as e:
        log.warning("cannot list OpenRouter image models: %r", e)
        return _models["list"] or []
    on_hf = await _open_on_hf([m["id"] for m in out if not m["open"]])
    for m in out:
        m["open"] = m["open"] or m["id"] in on_hf
    out.sort(key=lambda m: (m["rank"] is None, m["rank"] or 0, -m["created"]))
    _models.update(at=time.time(), list=out)
    return out


def cached_name(model, fallback=""):
    """The model's short name from the last list read, else fallback, else its id."""
    for m in _models["list"] or ():
        if m["id"] == model:
            return m["name"]
    return fallback or KNOWN_NAMES.get(model, model)


async def model_info(model, key=None):
    for m in await models(key):
        if m["id"] == model:
            return m
    return None


def _ratio(text):
    try:
        w, h = (float(x) for x in str(text).split(":"))
        return w / h if w > 0 and h > 0 else None
    except ValueError:
        return None


def pick_aspect(values, w, h):
    """The model's aspect ratio closest to w:h, or None."""
    want = math.log(w / h)
    best = None
    for v in values or ():
        r = _ratio(v)
        if r and (best is None or abs(math.log(r) - want) < best[0]):
            best = (abs(math.log(r) - want), v)
    return best[1] if best else None


def request_body(model, prompt, picture_url, size, params, resolution="2K"):
    """The JSON for one edit, using only the options the model says it takes."""
    body = {"model": model, "prompt": prompt,
            "input_references": [{"type": "image_url", "image_url": {"url": picture_url}}]}
    values = lambda key: (params.get(key) or {}).get("values") if isinstance(params.get(key), dict) else None
    aspect = pick_aspect(values("aspect_ratio"), *size)
    if aspect:
        body["aspect_ratio"] = aspect
    res = values("resolution") or []
    for want in (resolution, "2K", "1K"):
        if want in res:
            body["resolution"] = want
            break
    if "high" in (values("quality") or []):
        body["quality"] = "high"
    if "opaque" in (values("background") or []):
        body["background"] = "opaque"
    return body


def _data_url(picture):
    buf = io.BytesIO()
    picture.convert("RGB").save(buf, "JPEG", quality=95)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def fit(image, size):
    """Scale to cover size and crop the middle, so the shape is kept, not stretched."""
    w, h = size
    s = max(w / image.width, h / image.height)
    scaled = image.resize((max(w, round(image.width * s)), max(h, round(image.height * s))), Image.LANCZOS)
    left, top = (scaled.width - w) // 2, (scaled.height - h) // 2
    return scaled.crop((left, top, left + w, top + h))


async def edit(key, model, picture: Image.Image, prompt, size, avoid="", resolution="2K") -> Image.Image:
    """Send picture with prompt to the model; return the result at exactly size."""
    if not key:
        raise OpenRouterError("No OpenRouter API key is saved. Add one in Settings.")
    if avoid:
        prompt = f"{prompt}\n\nAvoid: {avoid}"
    info = await model_info(model, key)
    body = request_body(model, prompt, _data_url(picture), size, (info or {}).get("params") or {}, resolution)
    try:
        async with httpx.AsyncClient(base_url=API, timeout=TIMEOUT, transport=TRANSPORT) as http:
            r = await http.post("/images", json=body, headers=_auth(key))
            if r.status_code != 200:
                raise OpenRouterError(_explain(r, model))
            items = (r.json().get("data") or [])
            item = items[0] if items and isinstance(items[0], dict) else {}
            if item.get("b64_json"):
                raw = base64.b64decode(item["b64_json"].split(",", 1)[-1])
            elif str(item.get("url", "")).startswith("https://"):
                got = await http.get(item["url"])
                got.raise_for_status()
                raw = got.content
            else:
                raise OpenRouterError("The model sent back no picture. It may have refused this one; "
                                      "try another picture or model.")
    except httpx.TimeoutException:
        raise OpenRouterError(f"OpenRouter took longer than {int(TIMEOUT)} s. Try again, or pick another model.")
    except httpx.HTTPError as e:
        log.warning("OpenRouter request failed: %r", e)
        raise OpenRouterError("Cannot reach OpenRouter. Check the server's internet connection, then try again.")
    except ValueError:
        raise OpenRouterError("OpenRouter sent back something that isn't a picture.")
    try:
        out = await asyncio.to_thread(lambda: Image.open(io.BytesIO(raw)).convert("RGB"))
    except Exception:
        raise OpenRouterError("OpenRouter sent back something that isn't a picture.")
    return out if out.size == tuple(size) else fit(out, size)
