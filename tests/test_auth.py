"""Single-account login, history ownership and the per-person queue limit."""
import pytest
from fastapi.testclient import TestClient

from app import auth, main, store


@pytest.fixture
def client(monkeypatch, tmp_path):
    def make(username="ryan", password="s3cret", allow_open=None):
        monkeypatch.setattr(auth, "ALLOW_OPEN", (not username) if allow_open is None else allow_open)
        monkeypatch.setattr(store, "DATA_DIR", tmp_path)
        monkeypatch.setattr(store, "ITEMS", tmp_path / "items")
        monkeypatch.setattr(auth, "USERNAME", username)
        monkeypatch.setattr(auth, "PASSWORD", password)
        monkeypatch.setattr(auth, "_failures", {})

        async def no_wait(_):
            pass
        monkeypatch.setattr(auth.asyncio, "sleep", no_wait)
        return TestClient(main.app)  # no lifespan: the restore worker isn't needed here
    return make


def test_setup_needed_without_account(client):
    c = client(username="", password="", allow_open=False)
    r = c.get("/")
    assert r.status_code == 503 and "Setup needed" in r.text
    assert c.get("/api/items").status_code == 503
    assert c.get("/healthz").status_code == 200  # container health check still passes


def test_open_without_account(client):
    c = client(username="", password="")
    assert c.get("/api/items").status_code == 200
    assert c.get("/login", follow_redirects=False).status_code == 303


def test_everything_locked_until_signed_in(client):
    c = client()
    assert c.get("/api/items").status_code == 401
    r = c.get("/", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "login"
    assert c.get("/login").status_code == 200
    assert c.get("/healthz").status_code == 200


def test_wrong_then_right_password(client):
    c = client()
    assert c.post("/api/login", data={"username": "ryan", "password": "nope"}).status_code == 401
    assert c.post("/api/login", data={"username": "ryan", "password": "s3cret"}).status_code == 200
    assert c.get("/api/items").status_code == 200
    assert c.get("/api/config").json()["user"] == "ryan"


def test_sign_out(client):
    c = client()
    c.post("/api/login", data={"username": "ryan", "password": "s3cret"})
    c.post("/api/logout")
    assert c.get("/api/items").status_code == 401


def test_tampered_or_old_password_session_rejected(client, monkeypatch):
    c = client()
    c.post("/api/login", data={"username": "ryan", "password": "s3cret"})
    monkeypatch.setattr(auth, "PASSWORD", "changed")  # password change signs everyone out
    assert c.get("/api/items").status_code == 401
    c.cookies.set(auth.COOKIE, "ryan|9999999999|deadbeef")
    assert c.get("/api/items").status_code == 401


def test_lockout_after_repeated_wrong_passwords(client):
    c = client()
    for _ in range(auth.MAX_FAILURES):
        c.post("/api/login", data={"username": "ryan", "password": "nope"})
    r = c.post("/api/login", data={"username": "ryan", "password": "s3cret"})
    assert r.status_code == 429


def test_browser_history_moves_into_account(client):
    c = client(username="", password="")
    c.get("/api/items")                      # gets a browser id
    browser = c.cookies.get(main.COOKIE)
    item = store.create(browser, "card", name="old.png")
    c2 = client()
    c2.cookies.set(main.COOKIE, browser)
    c2.post("/api/login", data={"username": "ryan", "password": "s3cret"})
    ids = [i["id"] for i in c2.get("/api/items").json()["items"]]
    assert item["id"] in ids


def test_queue_limit(client, monkeypatch):
    c = client(username="", password="")
    monkeypatch.setattr(main.comfy, "enabled", lambda: True)
    c.get("/api/items")
    owner = c.cookies.get(main.COOKIE)
    for _ in range(main.MAX_QUEUED):
        store.create(owner, "sticker", state="queued")
    failed = store.create(owner, "restore", state="error", name="a.jpg")
    r = c.post(f"/api/restores/{failed['id']}/start")
    assert r.status_code == 429 and "waiting" in r.json()["detail"]


def test_failed_restore_can_be_tried_again(client, monkeypatch):
    c = client(username="", password="")
    monkeypatch.setattr(main.comfy, "enabled", lambda: True)

    async def roomy():
        return None
    monkeypatch.setattr(main.comfy, "vram_free", roomy)
    c.get("/api/items")
    owner = c.cookies.get(main.COOKIE)
    failed = store.create(owner, "restore", state="error", error="Cannot reach ComfyUI.", name="a.jpg")
    r = c.post(f"/api/restores/{failed['id']}/start")
    assert r.status_code == 200 and r.json()["state"] == "queued" and "error" not in r.json()
    assert store.load(failed["id"])["state"] == "queued"
    assert c.post(f"/api/restores/{failed['id']}/start").status_code == 409  # already going


def _signed_in(password="s3cret"):
    c = TestClient(main.app)
    assert c.post("/api/login", data={"username": "ryan", "password": password}).status_code == 200
    return c


def test_change_password_from_settings(client, tmp_path):
    me = client()
    me.post("/api/login", data={"username": "ryan", "password": "s3cret"})
    other = _signed_in()
    r = me.post("/api/password", json={"current": "s3cret", "new": "new-pass-1"})
    assert r.status_code == 200
    assert me.get("/api/items").status_code == 200  # this browser stays signed in
    assert other.get("/api/items").status_code == 401  # every other browser is signed out
    assert TestClient(main.app).post("/api/login", data={"username": "ryan", "password": "s3cret"}).status_code == 401
    _signed_in("new-pass-1")
    saved = (tmp_path / "password")
    assert saved.stat().st_mode & 0o777 == 0o600
    assert "new-pass-1" not in saved.read_text()  # only a salted hash is kept


def test_deleting_the_saved_password_brings_back_the_env_one(client, tmp_path):
    me = client()
    me.post("/api/login", data={"username": "ryan", "password": "s3cret"})
    me.post("/api/password", json={"current": "s3cret", "new": "new-pass-1"})
    (tmp_path / "password").unlink()
    _signed_in("s3cret")


@pytest.mark.parametrize("body, status", [
    ({"current": "wrong", "new": "new-pass-1"}, 403),
    ({"current": "s3cret", "new": "short"}, 400),
    ({"current": "s3cret"}, 400),
])
def test_password_change_refused(client, tmp_path, body, status):
    me = client()
    me.post("/api/login", data={"username": "ryan", "password": "s3cret"})
    assert me.post("/api/password", json=body).status_code == status
    assert not (tmp_path / "password").exists()
    _signed_in("s3cret")


def test_password_change_needs_sign_in_and_counts_wrong_tries(client):
    me = client()
    assert me.post("/api/password", json={"current": "s3cret", "new": "new-pass-1"}).status_code == 401
    me.post("/api/login", data={"username": "ryan", "password": "s3cret"})
    for _ in range(auth.MAX_FAILURES):
        me.post("/api/password", json={"current": "nope", "new": "new-pass-1"})
    assert me.post("/api/password", json={"current": "s3cret", "new": "new-pass-1"}).status_code == 429


def test_no_password_to_change_without_sign_in(client):
    c = client(username="", password="")
    assert c.post("/api/password", json={"current": "x", "new": "new-pass-1"}).status_code == 400
