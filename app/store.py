"""History items (restores, cards and stickers) kept on disk per account or browser.

Each item is a folder DATA_DIR/items/<id>/ holding item.json and its images.
Items belong to the browser that made them (a random id in a cookie) and are
deleted after the time their owner chose in Settings, or RETENTION_DAYS (finished
stickers are kept until deleted).
"""
import copy
import json
import os
import shutil
import time
import uuid
from pathlib import Path

from PIL import Image

DATA_DIR = Path(os.environ.get("DATA_DIR") or "/tmp/portrait-data")
RETENTION_DAYS = float(os.environ.get("RETENTION_DAYS", "7"))  # until a person picks their own
KEEP_DAYS = (1, 7, 30, 90, 365, 0)  # the choices; 0 keeps pictures until they are deleted by hand
ITEMS = DATA_DIR / "items"
THUMB = 360  # longest side of history thumbnails

FINAL = ("done", "error", "cancelled")
WAITING = "waiting"  # uploaded for a restore, not started yet


def _dir(item_id):
    if not item_id.isalnum():
        raise KeyError(item_id)
    return ITEMS / item_id


def save(item):
    d = _dir(item["id"])
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "item.json.tmp"
    tmp.write_text(json.dumps(item))
    tmp.replace(d / "item.json")


def create(owner, kind, publish=True, **fields):
    """New item. With publish=False it isn't listed until save() is called,
    so its files can be written first."""
    item = {"id": uuid.uuid4().hex, "owner": owner, "kind": kind, "created": time.time(),
            "state": "done", **fields}
    if publish:
        save(item)
    return item


def load(item_id):
    try:
        return json.loads((_dir(item_id) / "item.json").read_text())
    except (OSError, ValueError):
        raise KeyError(item_id)


def owned(item_id, owner):
    item = load(item_id)
    if item["owner"] != owner:
        raise KeyError(item_id)
    return item


def all_items():
    if not ITEMS.exists():
        return []
    out = []
    for d in ITEMS.iterdir():
        try:
            out.append(json.loads((d / "item.json").read_text()))
        except (OSError, ValueError):
            continue
    return sorted(out, key=lambda i: i["created"])


def for_owner(owner):
    return [i for i in reversed(all_items()) if i["owner"] == owner]


def path(item, name):
    return _dir(item["id"]) / name


def put_image(item, name, image: Image.Image):
    p = path(item, name)
    p.parent.mkdir(parents=True, exist_ok=True)
    image.save(p, "PNG", compress_level=6)
    return name


def put_bytes(item, name, data: bytes):
    p = path(item, name)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return name


def put_thumb(item, image: Image.Image):
    t = image.convert("RGB")
    t.thumbnail((THUMB, THUMB), Image.LANCZOS)
    p = path(item, "thumb.jpg")
    p.parent.mkdir(parents=True, exist_ok=True)
    t.save(p, "JPEG", quality=85)


def get_image(item, name) -> Image.Image:
    return Image.open(path(item, name)).convert("RGB")


def delete(item_id):
    shutil.rmtree(_dir(item_id), ignore_errors=True)


def keep_days(owner):
    """Days this owner's pictures are kept, or None to keep them until deleted."""
    try:
        days = json.loads((DATA_DIR / "settings" / f"{owner}.json").read_text()).get("keep_days")
    except FileNotFoundError:
        days = None
    except (OSError, ValueError):
        return None  # the choice can't be read now: better to keep too long than to delete
    return RETENTION_DAYS if days is None else days or None


def _older(item, days):
    """Finished or never started, and older than that. Finished stickers are kept until
    deleted: they are a collection, not a to-do list."""
    return (days is not None and item["created"] < time.time() - days * 86400
            and (item["state"] in FINAL or item["state"] == WAITING)
            and not (item["kind"] == "sticker" and item["state"] == "done"))


def expired():
    """Items kept longer than their owner wants."""
    items = all_items()
    days = {owner: keep_days(owner) for owner in {i["owner"] for i in items}}
    return [i for i in items if _older(i, days[i["owner"]])]


def older_than(owner, days):
    return [i for i in for_owner(owner) if _older(i, days)]


def orphans(min_age=86400):
    """Item folders that never got an item.json (e.g. a crash mid-upload)."""
    if not ITEMS.exists():
        return []
    cutoff = time.time() - min_age
    return [d.name for d in ITEMS.iterdir()
            if d.is_dir() and not (d / "item.json").exists() and d.stat().st_mtime < cutoff]


_AVOID = ("photo, photorealistic, realistic skin texture, other people, background scenery, text, watermark, "
          "frame, border, added clothing, deformed hands, extra fingers, blurry, low quality")
# Drawing styles for AI stickers; the first is the default. People can edit them in the page.
STICKER_STYLES = [
    {"name": "Cute anime",
     "prompt": "Redraw the person in the centre of this photo as a polished, cute Studio Ghibli style anime "
               "illustration for a chat sticker, from the chest up. Keep their likeness: the same face shape, "
               "hairstyle, hair colour, smile and accessories. Copy their clothing exactly as it is in the photo, "
               "adding nothing. Polished digital painting with clean soft line art, detailed glossy hair with soft "
               "highlights, gentle soft shading and a soft glow, large bright expressive eyes, rosy cheeks, smooth "
               "skin, warm pastel colours. Only this person, centred, with their whole head visible and nothing cut "
               "off at the top or sides. Remove everyone and everything else. Plain pure white background with no "
               "shadow, no scenery and no text.",
     "avoid": _AVOID},
    {"name": "Webtoon",
     "prompt": "Redraw the person in the centre of this photo as a soft semi-realistic digital illustration, like "
               "a polished Korean webtoon portrait, from the chest up, for a chat sticker. Natural proportions, "
               "natural eye size, the same face shape, features, hairstyle, hair colour and expression as in the "
               "photo. Copy their clothing exactly as it is in the photo, adding nothing. Thin delicate brown line "
               "art, soft muted natural colours, light watercolour-like shading, fine hair strands. Only this "
               "person, centred, with their whole head visible and nothing cut off at the top or sides. Remove "
               "everyone and everything else. Plain pure white background with no shadow, no glow, no scenery "
               "and no text.",
     "avoid": "photo, photorealistic, chibi, childlike, big anime eyes, exaggerated features, glossy plastic hair, "
              "heavy outlines, saturated colours, glow, other people, background scenery, text, watermark, frame, "
              "border, added clothing, deformed hands, extra fingers, blurry, low quality"},
]

# Polishing a cartoon before cutting it out: the AI redraws it crisp, changing nothing else
POLISH = {"prompt": "Restore and upscale this cartoon illustration. Keep everything exactly as it is: the same "
                    "character, pose, expression, proportions, colours, outlines and background. Redraw it crisp and "
                    "clean like the original high-quality artwork: smooth sharp line art, clean even colours with soft "
                    "shading, no blur, no noise, no compression artefacts, no smudges. Do not add, remove or move "
                    "anything.",
          "avoid": "different character, changed pose, changed expression, changed colours, changed background, "
                   "extra objects, blurry, noise, jpeg artifacts, smudged lines, low quality, photo, photorealistic, "
                   "3d render"}

# restore_quality / sticker_quality: "fast", "best", "openrouter", or "" for what the workflow is set to;
# openrouter_model: "" for openrouter.DEFAULT_MODEL
DEFAULT_SETTINGS = {"layout": "card", "caption": True, "font": "builtin", "custom_layouts": [],
                    "sticker_styles": STICKER_STYLES, "sticker_style": 0, "sticker_border": True,
                    "sticker_polish": True, "polish_prompt": POLISH,
                    "restore_quality": "", "sticker_quality": "",
                    "openrouter_model": "", "openrouter_model_name": "",
                    "keep_days": None}  # one of KEEP_DAYS, or None for RETENTION_DAYS


def get_settings(owner):
    try:
        saved = json.loads((DATA_DIR / "settings" / f"{owner}.json").read_text())
    except (OSError, ValueError):
        saved = {}
    return copy.deepcopy({**DEFAULT_SETTINGS, **{k: v for k, v in saved.items() if k in DEFAULT_SETTINGS}})


def put_settings(owner, settings):
    d = DATA_DIR / "settings"
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f"{owner}.json.tmp"
    tmp.write_text(json.dumps(settings))
    tmp.replace(d / f"{owner}.json")
