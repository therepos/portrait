"""How long each account's pictures are kept."""
import time

import pytest
from fastapi.testclient import TestClient

from app import auth, main, store

DAY = 86400


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(store, "DATA_DIR", tmp_path)
    monkeypatch.setattr(store, "ITEMS", tmp_path / "items")
    monkeypatch.setattr(store, "RETENTION_DAYS", 7.0)
    monkeypatch.setattr(auth, "USERNAME", "")
    monkeypatch.setattr(auth, "PASSWORD", "")
    monkeypatch.setattr(auth, "ALLOW_OPEN", True)
    c = TestClient(main.app)
    c.get("/api/items")
    c.owner = c.cookies.get(main.COOKIE)
    return c


def old(owner, days, kind="restore", **fields):
    return store.create(owner, kind, created=time.time() - days * DAY, **fields)["id"]


def names(items):
    return {i["id"] for i in items}


def test_the_server_setting_holds_until_one_is_picked(client):
    ten, five = old(client.owner, 10), old(client.owner, 5)
    assert client.get("/api/items").json()["keep_days"] == 7
    assert names(store.expired()) == {ten}
    r = client.put("/api/history/keep", json={"days": 30})
    assert r.status_code == 200 and r.json()["days"] == 30
    assert store.expired() == [] and {ten, five} == names(client.get("/api/items").json()["items"])


def test_until_deleted(client):
    old(client.owner, 4000)
    assert client.put("/api/history/keep", json={"days": 0}).json()["days"] == 0
    assert store.expired() == [] and client.get("/api/items").json()["keep_days"] == 0


def test_each_owner_has_their_own_time(client):
    mine, theirs = old(client.owner, 10), old("someone", 10)
    client.put("/api/history/keep", json={"days": 90})
    assert names(store.expired()) == {theirs}
    assert mine in names(store.for_owner(client.owner))


def test_a_shorter_time_asks_before_deleting(client):
    gone, new = old(client.owner, 3), old(client.owner, 0.5)
    sticker = old(client.owner, 300, "sticker")
    running = old(client.owner, 3, state="running")
    theirs = old("someone", 3)
    r = client.put("/api/history/keep", json={"days": 1})
    assert r.status_code == 409 and r.json()["count"] == 1
    assert store.keep_days(client.owner) == 7 and store.load(gone)
    assert client.put("/api/history/keep", json={"days": 1, "delete": True}).json()["days"] == 1
    assert names(store.all_items()) == {new, sticker, running, theirs}


def test_only_times_in_the_list(client):
    for days in (-1, 2, "7", True, None, [7]):
        assert client.put("/api/history/keep", json={"days": days}).status_code == 400


def test_a_server_time_of_its_own_is_in_the_list(client, monkeypatch):
    monkeypatch.setattr(store, "RETENTION_DAYS", 14.0)
    assert client.get("/api/history/keep").json() == {"days": 14, "choices": [1, 7, 14, 30, 90, 365, 0]}


def test_saving_other_settings_leaves_the_time_alone(client):
    client.put("/api/history/keep", json={"days": 90})
    client.put("/api/settings", json={"caption": False, "keep_days": 1})
    assert store.keep_days(client.owner) == 90


def test_nothing_is_deleted_when_the_choice_cannot_be_read(client):
    client.put("/api/history/keep", json={"days": 90})
    (store.DATA_DIR / "settings" / f"{client.owner}.json").write_text("{broken")
    old(client.owner, 50)
    assert store.expired() == []
