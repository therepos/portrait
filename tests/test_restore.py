"""Restores: the Fast / Best quality switch in the workflow, and photos that wait to be started."""
import asyncio
import io
import json
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import auth, comfy, jobs, main, store


def workflow(fast=True):
    """A cut-down copy of a Qwen Image Edit workflow with a 4-step LoRA switch."""
    return {
        "41": {"class_type": "LoadImage", "inputs": {"image": "x.png"}},
        "195": {"class_type": "SaveImageAdvanced", "inputs": {"images": ["158", 0]}},
        "152": {"class_type": "CFGNorm", "inputs": {"strength": 1}},
        "153": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["152", 0]}},
        "154": {"class_type": "PrimitiveFloat", "inputs": {"value": 4}},
        "155": {"class_type": "PrimitiveFloat", "inputs": {"value": 1}},
        "165": {"class_type": "PrimitiveInt", "inputs": {"value": 4}},
        "166": {"class_type": "PrimitiveInt", "inputs": {"value": 40}},
        "168": {"class_type": "PrimitiveBoolean", "inputs": {"value": fast},
                "_meta": {"title": "Enable 4steps LoRA?"}},
        "163": {"class_type": "ComfySwitchNode", "inputs": {"switch": ["168", 0], "on_false": ["152", 0],
                                                            "on_true": ["153", 0]}},
        "164": {"class_type": "ComfySwitchNode", "inputs": {"switch": ["168", 0], "on_false": ["154", 0],
                                                            "on_true": ["155", 0]}},
        "167": {"class_type": "ComfySwitchNode", "inputs": {"switch": ["168", 0], "on_false": ["166", 0],
                                                            "on_true": ["165", 0]}},
        "169": {"class_type": "KSampler", "inputs": {"seed": 1, "steps": ["167", 0], "cfg": ["164", 0],
                                                     "model": ["163", 0], "positive": ["151", 0],
                                                     "negative": ["149", 0]}},
        "149": {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {"prompt": "avoid"}},
        "151": {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {"prompt": "restore"}},
        "158": {"class_type": "VAEDecode", "inputs": {"samples": ["169", 0]}},
    }


def plain_workflow():
    wf = workflow()
    for k in ("163", "164", "165", "166", "167", "168"):
        del wf[k]
    wf["169"]["inputs"].update(steps=30, cfg=4)
    return wf


@pytest.fixture
def wf_file(monkeypatch, tmp_path):
    def use(wf):
        p = tmp_path / f"wf-{time.monotonic_ns()}.json"
        p.write_text(json.dumps(wf))
        monkeypatch.setattr(comfy, "WORKFLOW", p)
        return p
    use(workflow())
    return use


def test_switch_found_and_flipped_either_way():
    wf = workflow()
    assert comfy.speed_switch(wf) == ("168", True)
    comfy.set_quality(wf, "best")
    assert wf["168"]["inputs"]["value"] is False
    comfy.set_quality(wf, "fast")
    assert wf["168"]["inputs"]["value"] is True
    # wired the other way round: "on" means the full 40 steps
    wf = workflow()
    wf["167"]["inputs"].update(on_true=["166", 0], on_false=["165", 0])
    assert comfy.speed_switch(wf) == ("168", False)
    comfy.set_quality(wf, "fast")
    assert wf["168"]["inputs"]["value"] is False


def test_workflow_without_a_switch_is_left_alone():
    wf = plain_workflow()
    assert comfy.speed_switch(wf) is None
    before = json.dumps(wf)
    comfy.set_quality(wf, "best")
    assert json.dumps(wf) == before


def test_quality_info_reads_the_workflow_file(wf_file):
    assert comfy.quality_info() == {"default": "fast", "steps": {"fast": 4, "best": 40}}
    wf_file(workflow(fast=False))
    assert comfy.quality_info()["default"] == "best"
    assert comfy.pick_quality("") == "best" and comfy.pick_quality("fast") == "fast"
    assert comfy.steps_for("fast") == 4
    wf_file(plain_workflow())
    assert comfy.quality_info()["default"] is None
    assert comfy.pick_quality("best") is None and comfy.steps_for(None) == 30


def test_prepare_sets_the_switch_for_each_job(wf_file):
    wf, _, _ = comfy._prepare("in.png", (512, 512), quality="best")
    assert wf["168"]["inputs"]["value"] is False and wf["41"]["inputs"]["image"] == "in.png"
    wf, _, _ = comfy._prepare("in.png", (512, 512), quality="fast")
    assert wf["168"]["inputs"]["value"] is True


def test_estimate_follows_the_quality(wf_file):
    fast = {"state": "queued", "quality": "fast", "steps": 4}
    best = {"state": "queued", "quality": "best", "steps": 40}
    assert jobs.estimate(fast) < jobs.estimate(best)
    jobs._stats["step.fast"] = 3.0  # learned per quality
    try:
        assert jobs.typical("fast") == pytest.approx(jobs._stats["load"] + 4 * 3.0 + jobs._stats["finish"])
        assert jobs.typical("best") == pytest.approx(jobs._stats["load"] + 40 * jobs._stats["step"]
                                                     + jobs._stats["finish"])
    finally:
        jobs._stats.pop("step.fast")


@pytest.fixture
def client(monkeypatch, tmp_path, wf_file):
    monkeypatch.setattr(auth, "ALLOW_OPEN", True)
    monkeypatch.setattr(auth, "USERNAME", "")
    monkeypatch.setattr(auth, "PASSWORD", "")
    monkeypatch.setattr(store, "DATA_DIR", tmp_path)
    monkeypatch.setattr(store, "ITEMS", tmp_path / "items")
    monkeypatch.setattr(comfy, "URL", "http://comfy.invalid")

    async def roomy():
        return 64 * 2**30
    monkeypatch.setattr(comfy, "vram_free", roomy)
    return TestClient(main.app)


def png():
    buf = io.BytesIO()
    Image.new("RGB", (300, 400), (120, 90, 60)).save(buf, "PNG")
    return buf.getvalue()


def upload(client, name="a.png"):
    r = client.post("/api/restores", files={"photo": (name, png(), "image/png")})
    assert r.status_code == 200, r.text
    return r.json()


def test_config_offers_the_choice(client, wf_file):
    q = client.get("/api/config").json()["quality"]
    assert q["default"] == "fast" and q["steps"] == {"fast": 4, "best": 40}
    assert q["seconds"]["fast"] < q["seconds"]["best"]
    wf_file(plain_workflow())
    assert client.get("/api/config").json()["quality"] is None


def test_upload_waits_until_started(client):
    item = upload(client)
    assert item["state"] == store.WAITING
    assert "eta_seconds" not in client.get("/api/items").json()["items"][0]
    r = client.post("/api/restores/start", data={"ids": item["id"], "quality": "best"})
    started = r.json()["items"][0]
    assert started["state"] == "queued" and started["quality"] == "best"
    assert store.load(item["id"])["steps"] == 40


def test_quality_left_out_uses_the_workflow_setting(client):
    item = upload(client)
    started = client.post("/api/restores/start", data={"ids": item["id"]}).json()["items"][0]
    assert started["quality"] == "fast" and store.load(item["id"])["steps"] == 4


def test_waiting_photo_can_be_removed(client):
    item = upload(client)
    assert client.delete(f"/api/items/{item['id']}").status_code == 200
    assert client.get("/api/items").json()["items"] == []


def test_start_all_starts_only_waiting_photos(client):
    a, b = upload(client, "a.png"), upload(client, "b.png")
    done = store.load(a["id"])
    done["state"] = "done"
    store.save(done)
    r = client.post("/api/restores/start", data={"quality": "fast"})
    assert [i["id"] for i in r.json()["items"]] == [b["id"]]
    r = client.post("/api/restores/start", data={})
    assert r.status_code == 400


def test_waiting_photos_count_towards_the_limit(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_QUEUED", 2)
    upload(client)
    upload(client)
    r = client.post("/api/restores", files={"photo": ("c.png", png(), "image/png")})
    assert r.status_code == 429


def test_finished_fast_restore_can_be_redone_in_best_quality(client):
    item = upload(client)
    client.post("/api/restores/start", data={"ids": item["id"], "quality": "fast"})
    it = store.load(item["id"])
    it["state"] = "done"
    store.save(it)
    redo = client.post("/api/restores/start", data={"ids": item["id"], "quality": "best"}).json()["items"][0]
    assert redo["id"] != item["id"] and redo["quality"] == "best" and redo["state"] == "queued"
    assert store.load(item["id"])["state"] == "done"            # the first result is kept
    assert store.path(store.load(redo["id"]), "source.png").exists()


def test_restart_leaves_waiting_photos_alone(client, monkeypatch):
    item = upload(client)
    started = []
    monkeypatch.setattr(jobs, "submit", started.append)

    async def idle(*_):
        return None
    monkeypatch.setattr(jobs, "_queue", idle)
    asyncio.run(jobs.worker())
    assert started == [] and store.load(item["id"])["state"] == store.WAITING


def test_waiting_photos_expire(client, monkeypatch):
    item = upload(client)
    it = store.load(item["id"])
    it["created"] = time.time() - (store.RETENTION_DAYS + 1) * 86400
    store.save(it)
    assert [i["id"] for i in store.expired()] == [item["id"]]


def test_quality_is_remembered(client):
    s = client.put("/api/settings", json={"restore_quality": "best", "sticker_quality": "nonsense"}).json()
    assert s["restore_quality"] == "best" and s["sticker_quality"] == ""


def test_ai_stickers_take_the_quality_too(client, monkeypatch):
    from app import sticker
    monkeypatch.setattr(sticker, "available", lambda: True)
    r = client.post("/api/stickers", data={"mode": "cutout", "polish": "true", "quality": "best"},
                    files={"photo": ("cat.png", png(), "image/png")})
    item = store.load(r.json()["items"][0]["id"])
    assert item["quality"] == "best" and item["steps"] == 40
    item["state"] = "done"
    store.save(item)
    again = client.post(f"/api/stickers/{item['id']}/again").json()
    assert again["quality"] == "best"                            # kept unless another is asked for
    again = client.post(f"/api/stickers/{item['id']}/again", data={"quality": "fast"}).json()
    assert again["quality"] == "fast"
