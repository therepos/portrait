"""OpenRouter: each account's own key (kept encrypted), the model choice, and jobs sent to
OpenRouter's image API (a stand-in here, never the real service)."""
import asyncio
import base64
import io
import json
import stat

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import auth, card, comfy, gpu, jobs, keys, main, openrouter, sticker, store

KEY = "sk-or-v1-" + "a1b2c3d4" * 8

MODELS = {"data": [
    {"id": "google/gemini-3-pro-image", "name": "Google: Nano Banana Pro (Gemini 3 Pro Image)", "created": 2,
     "supported_parameters": {"resolution": {"type": "enum", "values": ["1K", "2K", "4K"]},
                              "aspect_ratio": {"type": "enum", "values": ["1:1", "3:4", "4:3", "9:16", "16:9"]},
                              "input_references": {"type": "range", "min": 0, "max": 14}}},
    {"id": "openai/gpt-image-2", "name": "OpenAI: GPT Image 2", "created": 3,
     "supported_parameters": {"aspect_ratio": {"type": "enum", "values": ["1:1", "2:3", "3:2"]},
                              "quality": {"type": "enum", "values": ["auto", "low", "high"]},
                              "input_references": {"type": "range", "min": 0, "max": 16}}},
    {"id": "recraft/recraft-v2", "name": "Recraft: V2", "created": 1, "supported_parameters": {}},
    {"id": "black-forest-labs/flux.2-klein-4b", "name": "Black Forest Labs: FLUX.2 Klein 4B", "created": 1,
     "supported_parameters": {"input_references": {"type": "range", "min": 0, "max": 4}}},
    {"id": "bytedance-seed/seedream-5-5", "name": "ByteDance Seed: Seedream 5.5", "created": 4,
     "supported_parameters": {"input_references": {"type": "range", "min": 0, "max": 10}}},
]}

# OpenRouter's general model list, sorted by use (sort=most-popular)
POPULAR = {"data": [
    {"id": "bytedance-seed/seedream-5-5", "hugging_face_id": None, "is_open_weight": False},
    {"id": "openai/gpt-image-2", "hugging_face_id": "", "is_open_weight": False},
    {"id": "black-forest-labs/flux.2-klein-4b", "hugging_face_id": "black-forest-labs/FLUX.2-klein-4B",
     "is_open_weight": True},
    {"id": "google/gemini-3-pro-image", "hugging_face_id": None, "is_open_weight": False},
]}

# per-provider prices, as /images/models/<id>/endpoints gives them
PER_TOKEN = [{"billable": "input_image", "unit": "token", "cost_usd": 0.000002},
             {"billable": "output_image", "unit": "token", "cost_usd": 0.00012}]
ENDPOINTS = {
    "bytedance-seed/seedream-5-5": [[{"billable": "output_image", "unit": "image", "cost_usd": 0.02},
                                     {"billable": "output_image", "unit": "image", "cost_usd": 0.035,
                                      "variant": "high_resolution"},
                                     {"billable": "input_image", "unit": "image", "cost_usd": 0.008}]],
    "black-forest-labs/flux.2-klein-4b": [[{"billable": "output_image", "unit": "image", "cost_usd": 0.03}],
                                          [{"billable": "output_image", "unit": "image", "cost_usd": 0.014}]],
    "google/gemini-3-pro-image": [PER_TOKEN, PER_TOKEN],
    "openai/gpt-image-2": [PER_TOKEN],
}


def picture_b64(size=(600, 800), colour=(250, 250, 250)):
    buf = io.BytesIO()
    Image.new("RGB", size, colour).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


class FakeOpenRouter:
    """Answers like OpenRouter's API; records what was sent."""

    def __init__(self):
        self.sent = []
        self.listed = []  # catalog paths read
        self.popular = lambda req: httpx.Response(200, json=POPULAR)
        self.answer = lambda req: httpx.Response(200, json={"data": [{"b64_json": picture_b64()}]})

    def __call__(self, req):
        path = req.url.path
        if path.endswith("/images/models"):
            self.listed.append(path)
            return httpx.Response(200, json=MODELS)
        if path.endswith("/api/v1/models"):
            self.listed.append(path)
            assert req.url.params["output_modalities"] == "image"
            assert req.url.params["sort"] == "most-popular"
            return self.popular(req)
        if path.endswith("/endpoints"):
            self.listed.append(path)
            model = path.split("/images/models/", 1)[1].rsplit("/endpoints", 1)[0]
            if model not in ENDPOINTS:
                return httpx.Response(404, json={"error": {"message": "Not found"}})
            return httpx.Response(200, json={"id": model, "endpoints": [
                {"provider_name": f"p{i}", "pricing": pricing} for i, pricing in enumerate(ENDPOINTS[model])]})
        if req.url.path.endswith("/key"):
            ok = req.headers.get("authorization") == f"Bearer {KEY}"
            return httpx.Response(200 if ok else 401, json={"data": {}} if ok else {"error": {"message": "No auth"}})
        self.sent.append(req)
        return self.answer(req)


@pytest.fixture
def fake(monkeypatch):
    f = FakeOpenRouter()
    monkeypatch.setattr(openrouter, "TRANSPORT", httpx.MockTransport(f))
    monkeypatch.setattr(openrouter, "_models", {"at": 0.0, "list": None})
    return f


@pytest.fixture
def client(monkeypatch, tmp_path, fake):
    monkeypatch.setattr(auth, "ALLOW_OPEN", True)
    monkeypatch.setattr(auth, "USERNAME", "")
    monkeypatch.setattr(auth, "PASSWORD", "")
    monkeypatch.delenv("PORTRAIT_SECRET_KEY", raising=False)
    monkeypatch.setattr(store, "DATA_DIR", tmp_path)
    monkeypatch.setattr(store, "ITEMS", tmp_path / "items")
    monkeypatch.setattr(comfy, "URL", "")  # no ComfyUI: OpenRouter alone

    async def no_gpu(*_):
        raise AssertionError("the GPU must not be touched for OpenRouter jobs")
    monkeypatch.setattr(comfy, "vram_free", no_gpu)
    monkeypatch.setattr(comfy, "restore", no_gpu)
    monkeypatch.setattr(gpu, "pause", no_gpu)
    return TestClient(main.app)


def png(size=(300, 400)):
    buf = io.BytesIO()
    Image.new("RGB", size, (120, 90, 60)).save(buf, "PNG")
    return buf.getvalue()


def owner_of(client):
    return client.cookies.get(main.COOKIE)


def save_key(client, key=KEY):
    return client.put("/api/openrouter/key", json={"key": key})


# ---- the key ----------------------------------------------------------------

def test_key_is_encrypted_on_disk_and_never_sent_back(client, tmp_path):
    client.get("/api/config")
    r = save_key(client)
    assert r.status_code == 200, r.text
    assert r.json()["saved"] and r.json()["hint"] == KEY[-4:]
    f = tmp_path / "keys" / f"{owner_of(client)}.json"
    assert KEY not in f.read_text() and stat.S_IMODE(f.stat().st_mode) == 0o600
    assert stat.S_IMODE((tmp_path / "keys.secret").stat().st_mode) == 0o600
    assert keys.get(owner_of(client), "openrouter") == KEY
    for path in ("/api/config", "/api/settings", "/api/openrouter", "/api/items"):
        assert KEY not in client.get(path).text and KEY[:-4] not in client.get(path).text


def test_key_survives_a_restart_with_the_same_secret(client):
    client.get("/api/config")
    save_key(client)
    assert TestClient(main.app, cookies={main.COOKIE: owner_of(client)}).get("/api/config").json()["openrouter"]["saved"]


def test_key_from_the_environment_secret(client, monkeypatch, tmp_path):
    monkeypatch.setenv("PORTRAIT_SECRET_KEY", "a long random secret kept outside the data folder")
    keys.put("abc", "openrouter", KEY)
    assert not (tmp_path / "keys.secret").exists() and keys.get("abc", "openrouter") == KEY
    monkeypatch.setenv("PORTRAIT_SECRET_KEY", "another secret")
    assert keys.get("abc", "openrouter") is None
    assert keys.info("abc", "openrouter") == {"hint": KEY[-4:], "readable": False}


def test_wrong_key_is_refused_and_not_kept(client):
    client.get("/api/config")
    r = save_key(client, "sk-or-v1-" + "0" * 40)
    assert r.status_code == 400 and "didn't accept" in r.json()["detail"]
    assert save_key(client, "short").status_code == 400
    assert not client.get("/api/config").json()["openrouter"]["saved"]


def test_key_can_be_replaced_and_removed(client):
    client.get("/api/config")
    save_key(client)
    client.put("/api/settings", json={"restore_quality": "openrouter"})
    r = client.delete("/api/openrouter/key")
    assert r.json()["saved"] is False and keys.get(owner_of(client), "openrouter") is None
    assert client.get("/api/settings").json()["restore_quality"] == ""
    assert client.get("/api/config").json()["can_restore"] is False


def test_keys_follow_the_browser_into_the_account(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DATA_DIR", tmp_path)
    keys.put("browser1", "openrouter", KEY)
    keys.move("browser1", "uaccount")
    assert keys.get("uaccount", "openrouter") == KEY and keys.get("browser1", "openrouter") is None


# ---- choosing it --------------------------------------------------------------

def test_without_comfyui_or_a_key_there_is_no_restore(client):
    c = client.get("/api/config").json()
    assert not c["can_restore"] and not c["can_local"] and c["openrouter"]["saved"] is False
    r = client.post("/api/restores", files={"photo": ("a.png", png(), "image/png")})
    assert r.status_code == 400


def test_openrouter_needs_a_key(client, monkeypatch):
    monkeypatch.setattr(comfy, "enabled", lambda: True)
    item = client.post("/api/restores", files={"photo": ("a.png", png(), "image/png")}).json()
    r = client.post("/api/restores/start", data={"ids": item["id"], "quality": "openrouter"})
    assert r.status_code == 400 and "API key" in r.json()["detail"]


def test_model_list_offers_only_models_that_edit(client):
    data = client.get("/api/openrouter").json()
    assert "recraft/recraft-v2" not in [m["id"] for m in data["models"]]
    assert data["model"] == openrouter.DEFAULT_MODEL


def test_model_choice_is_checked_and_remembered(client):
    assert client.put("/api/openrouter/model", json={"model": "bad model; rm"}).status_code == 400
    r = client.put("/api/openrouter/model", json={"model": "openai/gpt-image-2"}).json()
    assert r["model"] == "openai/gpt-image-2" and r["model_name"] == "GPT Image 2"
    assert client.get("/api/config").json()["openrouter"]["model"] == "openai/gpt-image-2"


def start_cloud_restore(client, size=(300, 400)):
    client.get("/api/config")
    assert save_key(client).status_code == 200
    item = client.post("/api/restores", files={"photo": ("a.png", png(size), "image/png")}).json()
    r = client.post("/api/restores/start", data={"ids": item["id"], "quality": "openrouter"})
    assert r.status_code == 200, r.text
    return store.load(item["id"])


def test_restore_runs_on_openrouter_without_the_gpu(client, fake):
    item = start_cloud_restore(client)
    assert item["quality"] == "openrouter" and item["cloud_model"] == openrouter.DEFAULT_MODEL
    assert jobs.lane(item) == "cloud" and not jobs.on_gpu(item)
    asyncio.run(jobs._run(item))
    done = store.load(item["id"])
    assert done["state"] == "done", done.get("error")
    result = Image.open(store.path(done, "result.png"))
    assert list(result.size) == done["target_size"]   # fitted to the photo's own shape
    body = json.loads(fake.sent[0].content)
    assert fake.sent[0].headers["authorization"] == f"Bearer {KEY}"
    assert body["model"] == openrouter.DEFAULT_MODEL and body["prompt"] == openrouter.RESTORE_PROMPT
    assert body["aspect_ratio"] == "3:4" and body["resolution"] == "2K"
    assert body["input_references"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    listed = client.get("/api/items").json()["items"][0]
    assert listed["model"] == "Nano Banana Pro (Gemini 3 Pro Image)"


def test_openrouter_does_not_ask_to_pause_the_gpu(client, monkeypatch):
    monkeypatch.setattr(comfy, "enabled", lambda: True)
    item = start_cloud_restore(client)                  # no 409 although the GPU helper would be asked
    assert item["state"] == "queued" and not item.get("allow_pause")


@pytest.mark.parametrize("status,error,words", [
    (401, {"message": "User not found."}, "didn't accept your API key"),
    (402, {"message": "Insufficient credits", "metadata": {"limit_source": "openrouter_credits"}}, "out of credit"),
    (402, {"message": "Busy", "metadata": {"limit_source": "openrouter_in_flight_budget"}}, "Try again in a minute"),
    (403, {"message": "Key limit", "metadata": {"limit_source": "openrouter_key_limit"}}, "spending limit"),
    (403, {"message": "Request flagged by moderation"}, "refused this picture: Request flagged by moderation"),
    (404, {"message": "No such model"}, "Pick another in Settings"),
    (502, {"message": "Provider returned error"}, "not charged"),
])
def test_openrouter_errors_are_plain(client, fake, status, error, words):
    item = start_cloud_restore(client)
    fake.answer = lambda req: httpx.Response(status, json={"error": {"code": status, **error}})
    asyncio.run(jobs._run(item))
    failed = store.load(item["id"])
    assert failed["state"] == "error" and words in failed["error"]


def test_no_picture_back_is_an_error(client, fake):
    item = start_cloud_restore(client)
    fake.answer = lambda req: httpx.Response(200, json={"data": []})
    asyncio.run(jobs._run(item))
    assert "no picture" in store.load(item["id"])["error"]


def test_removed_key_fails_the_queued_job_plainly(client):
    item = start_cloud_restore(client)
    client.delete("/api/openrouter/key")
    asyncio.run(jobs._run(item))
    assert "No OpenRouter API key" in store.load(item["id"])["error"]


def test_cartoon_sticker_on_openrouter(client, fake, monkeypatch):
    monkeypatch.setattr(sticker, "available", lambda: True)
    monkeypatch.setattr(card, "find_faces", lambda im: [card.Face(150, 140, 60)])
    monkeypatch.setattr(sticker, "mask", lambda im: np.ones((im.height, im.width), np.float32))
    client.get("/api/config")
    save_key(client)
    client.put("/api/openrouter/model", json={"model": "openai/gpt-image-2"})
    client.put("/api/settings", json={"sticker_styles": [{"name": "Mine", "prompt": "draw it", "avoid": "photo"}]})
    r = client.post("/api/stickers", data={"mode": "cartoon", "quality": "openrouter"},
                    files={"photo": ("me.png", png(), "image/png")})
    assert r.status_code == 200, r.text
    item = store.load(r.json()["items"][0]["id"])
    assert jobs.lane(item) == "cloud" and item["cloud_model"] == "openai/gpt-image-2"
    fake.answer = lambda req: httpx.Response(200, json={"data": [{"b64_json": picture_b64((512, 512), (255, 255, 255))}]})
    asyncio.run(jobs._run(item))
    assert store.load(item["id"])["state"] == "done", store.load(item["id"]).get("error")
    body = json.loads(fake.sent[0].content)
    assert body["prompt"] == "draw it\n\nAvoid: photo" and body["quality"] == "high"
    again = client.post(f"/api/stickers/{item['id']}/again").json()
    assert again["quality"] == "openrouter"


def test_aspect_ratio_closest_to_the_photo():
    assert openrouter.pick_aspect(["1:1", "3:4", "4:3", "16:9"], 300, 400) == "3:4"
    assert openrouter.pick_aspect(["1:1", "16:9", "auto"], 1920, 1000) == "16:9"
    assert openrouter.pick_aspect(None, 1, 1) is None


def test_fit_keeps_the_shape():
    out = openrouter.fit(Image.new("RGB", (1000, 1000)), (300, 400))
    assert out.size == (300, 400)


def test_model_list_is_most_used_first_with_open_weights_and_prices(client):
    models = client.get("/api/openrouter").json()["models"]
    assert [m["id"] for m in models] == ["bytedance-seed/seedream-5-5", "openai/gpt-image-2",
                                         "black-forest-labs/flux.2-klein-4b", "google/gemini-3-pro-image"]
    by_id = {m["id"]: m for m in models}
    assert [m["id"] for m in models if m["open"]] == ["black-forest-labs/flux.2-klein-4b"]
    # one picture out and one in; the high-resolution variant can cost more
    assert by_id["bytedance-seed/seedream-5-5"] == {
        "id": "bytedance-seed/seedream-5-5", "name": "Seedream 5.5", "open": False,
        "price": 0.028, "price_from": True}
    # the cheapest provider
    assert (by_id["black-forest-labs/flux.2-klein-4b"]["price"],
            by_id["black-forest-labs/flux.2-klein-4b"]["price_from"]) == (0.014, False)
    # charged by size (per token): no price per picture
    assert by_id["google/gemini-3-pro-image"]["price"] is None


def test_model_list_is_read_once_an_hour(client, fake):
    client.get("/api/openrouter")
    reads = len(fake.listed)
    assert reads == 2 + 4  # catalog, popularity, one price read per model
    client.get("/api/openrouter")
    assert len(fake.listed) == reads


def test_without_popularity_the_list_is_newest_first(client, fake):
    fake.popular = lambda req: httpx.Response(500, json={"error": {"message": "down"}})
    models = client.get("/api/openrouter").json()["models"]
    assert [m["id"] for m in models] == ["bytedance-seed/seedream-5-5", "openai/gpt-image-2",
                                         "google/gemini-3-pro-image", "black-forest-labs/flux.2-klein-4b"]
    assert not any(m["open"] for m in models)


def test_a_model_without_prices_still_shows(client, monkeypatch):
    monkeypatch.delitem(ENDPOINTS, "openai/gpt-image-2")
    models = {m["id"]: m for m in client.get("/api/openrouter").json()["models"]}
    assert models["openai/gpt-image-2"]["price"] is None
    assert models["bytedance-seed/seedream-5-5"]["price"] == 0.028


@pytest.mark.parametrize("endpoints, expected", [
    ([], (None, True)),
    ([{"pricing": [{"billable": "output_image", "unit": "image", "cost_usd": 0.04}]}], (0.04, False)),
    ([{"pricing": [{"billable": "output_image", "unit": "image", "cost_usd": 0.04},
                   {"billable": "input_image", "unit": "token", "cost_usd": 0.000001}]}], (0.04, True)),
    ([{"pricing": [{"billable": "output_image", "unit": "image", "cost_usd": "x"}]}], (None, True)),
    ([{"pricing": PER_TOKEN}, {"pricing": [{"billable": "output_image", "unit": "image", "cost_usd": 0.05}]}],
     (0.05, False)),
])
def test_price_per_picture(endpoints, expected):
    got = openrouter.price({"endpoints": endpoints})
    assert (got["price"], got["price_from"]) == expected
