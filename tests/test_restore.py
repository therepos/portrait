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


def qwen21_workflow():
    """A Qwen Image 2.1 edit workflow: one encoder node gives both texts and the latent."""
    return {
        "1": {"class_type": "LoadImage", "inputs": {"image": "x.png"}},
        "2": {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": ["1", 0], "upscale_method": "lanczos",
                                                                  "megapixels": 1.0, "resolution_steps": 32}},
        "3": {"class_type": "UNETLoader", "inputs": {"unet_name": "qwen_image_2.1_int8_convrot.safetensors"}},
        "6": {"class_type": "QwenImage21Cache", "inputs": {"model": ["3", 0], "device": "auto", "dtype": "default"}},
        "7": {"class_type": "TextEncodeQwenImage21", "inputs": {"prompt": "restore", "negative_prompt": "",
                                                               "resolution": 0, "images.image_1": ["2", 0]}},
        "8": {"class_type": "KSampler", "inputs": {"seed": 0, "steps": 25, "cfg": 1.0, "model": ["6", 0],
                                                   "positive": ["7", 0], "negative": ["7", 1],
                                                   "latent_image": ["7", 2]}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0]}},
    }


@pytest.fixture
def wf_file(monkeypatch, tmp_path):
    monkeypatch.setattr(comfy, "BEST_WORKFLOW", tmp_path / "no-best.json")

    def use(wf):
        p = tmp_path / f"wf-{time.monotonic_ns()}.json"
        p.write_text(json.dumps(wf))
        monkeypatch.setattr(comfy, "WORKFLOW", p)
        return p
    use(workflow())
    return use


@pytest.fixture
def best_file(monkeypatch, tmp_path):
    def use(wf):
        p = tmp_path / f"best-{time.monotonic_ns()}.json"
        p.write_text(json.dumps(wf))
        monkeypatch.setattr(comfy, "BEST_WORKFLOW", p)
        return p
    use(qwen21_workflow())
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
    assert comfy.quality_info() == {"default": "fast", "steps": {"fast": 4, "best": 40},
                                    "multiple": {"fast": 16, "best": 16},
                                    "labels": {"fast": "Fast", "best": "Best quality"}}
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


def test_best_workflow_runs_best_quality(wf_file, best_file):
    info = comfy.quality_info()
    assert info["default"] == "fast" and info["steps"] == {"fast": 4, "best": 25}
    wf, _, samplers = comfy._prepare("in.png", (512, 512), quality="best")
    assert wf["7"]["class_type"] == "TextEncodeQwenImage21" and samplers == {"8"}
    assert wf["1"]["inputs"]["image"] == "in.png"
    assert wf["2"]["class_type"] == "ImageScale" and wf["2"]["inputs"]["width"] == 512  # exact size
    assert wf["8"]["inputs"]["seed"] != 0
    wf, _, _ = comfy._prepare("in.png", (512, 512), quality="fast")
    assert wf["168"]["inputs"]["value"] is True  # Fast: the main workflow in its fast mode
    assert comfy.steps_for("best") == 25 and comfy.steps_for("fast") == 4
    wf_file(workflow(fast=False))
    assert comfy.quality_info()["default"] == "best"  # the main file's switch still sets the start
    wf, _, _ = comfy._prepare("in.png", (512, 512), quality="fast")
    assert wf["168"]["inputs"]["value"] is True


def test_choices_are_named_after_the_models(client, wf_file, best_file):
    main_wf = workflow()
    main_wf["161"] = {"class_type": "UNETLoader", "inputs": {"unet_name": "qwen_image_edit_2511_int8_convrot.safetensors"}}
    main_wf["152"]["inputs"]["model"] = ["161", 0]
    wf_file(main_wf)
    assert client.get("/api/config").json()["quality"]["labels"] == {"fast": "Qwen 2511", "best": "Qwen 2.1"}
    item = upload(client)
    started = client.post(f"/api/restores/{item['id']}/start", data={"quality": "best"}).json()
    assert started["model"] == "Qwen 2.1"  # kept with the item, as named when it ran
    best_file(main_wf)                     # same model on both sides: Best says so
    assert comfy.quality_info()["labels"] == {"fast": "Qwen 2511", "best": "Qwen 2511 HQ"}
    comfy.BEST_WORKFLOW.unlink()
    assert comfy.quality_info()["labels"] == {"fast": "Qwen 2511", "best": "Qwen 2511 HQ"}
    wf_file(workflow())                    # no model loader to name: the plain words
    assert comfy.quality_info()["labels"] == {"fast": "Fast", "best": "Best quality"}


def test_model_names_are_short():
    def name(f):
        return comfy.model_name({"1": {"class_type": "UNETLoader", "inputs": {"unet_name": f}}})
    assert name("qwen_image_edit_2511_int8_convrot.safetensors") == "Qwen 2511"
    assert name("qwen_image_2.1_int8_convrot.safetensors") == "Qwen 2.1"
    assert name("sub/qwen_image_edit_2509_fp8_e4m3fn.safetensors") == "Qwen 2509"
    assert name("flux1-kontext-dev-Q4_K_M.gguf") == "Flux1 Kontext"


def test_best_workflow_without_a_switch_in_the_main_one(wf_file, best_file):
    wf_file(plain_workflow())
    assert comfy.quality_info()["default"] == "fast"
    assert comfy.quality_info()["steps"] == {"fast": 30, "best": 25}
    assert comfy.pick_quality("best") == "best"
    wf, _, _ = comfy._prepare("in.png", (512, 512), quality="fast")
    assert wf["169"]["class_type"] == "KSampler"


def test_qwen21_works_in_32_pixel_steps(wf_file, best_file):
    w, h = comfy.model_size(1200, 1541, "best")
    assert w % 32 == 0 and h % 32 == 0 and abs(w * h - 1_000_000) <= 100_000
    assert comfy.model_size(1000, 1300, "fast") == comfy.model_size(1000, 1300)  # unchanged


def test_sticker_prompts_reach_the_qwen21_encoder():
    wf = qwen21_workflow()
    comfy.set_prompts(wf, "draw a sticker", "photo")
    assert wf["7"]["inputs"]["prompt"] == "draw a sticker" and wf["7"]["inputs"]["negative_prompt"] == "photo"


def test_sticker_prompts_follow_an_exported_subgraph():
    wf = qwen21_workflow()
    wf["20"] = {"class_type": "PrimitiveBoolean", "inputs": {"value": False}}
    wf["21"] = {"class_type": "ComfySwitchNode", "inputs": {"switch": ["20", 0], "on_false": "restore",
                                                            "on_true": ["22", 0]}}
    wf["22"] = {"class_type": "TextGenerateV2", "inputs": {"prompt": "restore"}}
    wf["23"] = {"class_type": "PreviewAny", "inputs": {"source": ["21", 0]}}
    wf["7"]["inputs"]["prompt"] = ["23", 0]
    comfy.set_prompts(wf, "draw a sticker", "photo")
    assert wf["21"]["inputs"]["on_false"] == "draw a sticker"
    assert wf["7"]["inputs"]["negative_prompt"] == "photo"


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


def test_config_offers_best_workflow(client, best_file):
    q = client.get("/api/config").json()["quality"]
    assert q["steps"] == {"fast": 4, "best": 25}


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
    r = client.post(f"/api/restores/{item['id']}/start", data={"quality": "best"})
    started = r.json()
    assert started["state"] == "queued" and started["quality"] == "best"
    assert store.load(item["id"])["steps"] == 40


def test_quality_left_out_uses_the_workflow_setting(client):
    item = upload(client)
    started = client.post(f"/api/restores/{item['id']}/start").json()
    assert started["quality"] == "fast" and store.load(item["id"])["steps"] == 4


def test_waiting_photo_can_be_removed(client):
    item = upload(client)
    assert client.delete(f"/api/items/{item['id']}").status_code == 200
    assert client.get("/api/items").json()["items"] == []


def test_a_new_photo_replaces_the_waiting_one(client):
    done = store.load(upload(client, "a.png")["id"])
    done["state"] = "done"
    store.save(done)
    upload(client, "b.png")
    upload(client, "c.png")
    assert [i["name"] for i in client.get("/api/items").json()["items"]] == ["c.png", "a.png"]


def test_a_bad_file_leaves_the_waiting_photo_alone(client):
    item = upload(client)
    r = client.post("/api/restores", files={"photo": ("x.png", b"not a photo", "image/png")})
    assert r.status_code == 400
    assert [i["id"] for i in client.get("/api/items").json()["items"]] == [item["id"]]


def test_one_restore_at_a_time(client):
    first = store.load(upload(client, "a.png")["id"])
    first["state"] = "done"
    store.save(first)
    item = upload(client, "b.png")
    assert client.post(f"/api/restores/{item['id']}/start").status_code == 200
    assert client.post(f"/api/restores/{first['id']}/start").status_code == 409
    r = client.post("/api/restores", files={"photo": ("c.png", png(), "image/png")})
    assert r.status_code == 409 and "cancel" in r.json()["detail"]
    client.post(f"/api/items/{item['id']}/cancel")
    assert client.post(f"/api/restores/{first['id']}/start").status_code == 200


def test_finished_fast_restore_can_be_redone_in_best_quality(client):
    item = upload(client)
    client.post(f"/api/restores/{item['id']}/start", data={"quality": "fast"})
    it = store.load(item["id"])
    it["state"] = "done"
    store.save(it)
    redo = client.post(f"/api/restores/{item['id']}/start", data={"quality": "best"}).json()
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
