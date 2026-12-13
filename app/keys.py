"""Each account's own API keys (for now an OpenRouter key), kept encrypted on disk.

A key is encrypted with Fernet (AES with an integrity check) under a server secret:
PORTRAIT_SECRET_KEY if set, so the secret can live outside the data folder (backups of
the folder then hold only scrambled keys), else a random secret kept in
DATA_DIR/keys.secret (mode 600). The key itself is never sent back to the browser; the
page only learns that one is saved and its last four characters.
"""
import base64
import hashlib
import json
import os
import secrets
import time

from . import store


def _fernet():
    from cryptography.fernet import Fernet
    env = os.environ.get("PORTRAIT_SECRET_KEY") or ""
    if env:
        raw = env.encode()
    else:
        path = store.DATA_DIR / "keys.secret"
        try:
            raw = path.read_bytes()
        except OSError:
            raw = secrets.token_bytes(32)
            path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(raw)
    return Fernet(base64.urlsafe_b64encode(hashlib.sha256(b"portrait-keys|" + raw).digest()))


def _path(owner):
    if not owner.isalnum():
        raise KeyError(owner)
    return store.DATA_DIR / "keys" / f"{owner}.json"


def _read(owner):
    try:
        return json.loads(_path(owner).read_text())
    except (OSError, ValueError):
        return {}


def _write(owner, data):
    p = _path(owner)
    if not data:
        p.unlink(missing_ok=True)
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    p.parent.chmod(0o700)
    tmp = p.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps(data))
    tmp.replace(p)


def put(owner, service, key):
    data = _read(owner)
    data[service] = {"token": _fernet().encrypt(key.encode()).decode(), "hint": key[-4:], "saved": time.time()}
    _write(owner, data)


def get(owner, service):
    """The saved key, or None (none saved, or it can't be read with the current secret)."""
    entry = _read(owner).get(service)
    if not entry:
        return None
    try:
        return _fernet().decrypt(entry["token"].encode()).decode()
    except Exception:
        return None


def info(owner, service):
    """{"hint": last four characters, "readable": bool} for a saved key, else None."""
    entry = _read(owner).get(service)
    if not entry:
        return None
    return {"hint": entry.get("hint", ""), "readable": get(owner, service) is not None}


def remove(owner, service):
    data = _read(owner)
    if data.pop(service, None) is not None:
        _write(owner, data)


def move(old, new):
    """Bring a browser's keys into an account on sign-in, unless the account has its own."""
    data = _read(old)
    if not data or old == new:
        return
    mine = _read(new)
    for service, entry in data.items():
        mine.setdefault(service, entry)
    _write(new, mine)
    _write(old, {})
