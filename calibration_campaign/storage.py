"""Transactional shot journal, immutable reference versions and campaign locks."""

from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import io
import json
import os
import sqlite3
import time
import uuid
import zlib

import numpy as np

from .backend import Frame, VALID
from .settings import SCHEMA


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def sha256(path):
    with open(path, "rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as file:
        file.write(canonical(value) + "\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(temp, path)


def read_json(path, default=None):
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def lock(path):
    """The OS releases this lock after an abrupt process or power interruption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as f:
        if os.name == "nt":
            import msvcrt
            if path.stat().st_size == 0:
                f.write(b"0")
                f.flush()
            f.seek(0)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError(f"Кампания уже выполняется: {path}") from error
            try:
                yield
            finally:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise RuntimeError(f"Кампания уже выполняется: {path}") from error
            try:
                yield
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS scans (
    id TEXT PRIMARY KEY, metadata TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS shots (
    scan TEXT NOT NULL, global_code INTEGER NOT NULL, repeat INTEGER NOT NULL,
    payload BLOB NOT NULL, sample_count INTEGER NOT NULL, metadata TEXT NOT NULL,
    PRIMARY KEY (scan, global_code, repeat), FOREIGN KEY (scan) REFERENCES scans(id));
CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY, scan TEXT NOT NULL, global_code INTEGER NOT NULL, repeat INTEGER NOT NULL,
    status TEXT NOT NULL, utc TEXT NOT NULL, seconds REAL, metadata TEXT);
CREATE TABLE IF NOT EXISTS items (id TEXT PRIMARY KEY, metadata TEXT NOT NULL, arrays BLOB);
CREATE INDEX IF NOT EXISTS failed_attempts ON attempts(status)
    WHERE status IN ('failed','uncertain');
"""


class Store:
    def __init__(self, path, read_only=False):
        self.path = Path(path)
        memory = str(path) == ":memory:"
        self.read_only = read_only
        if memory:
            self.db = sqlite3.connect(":memory:")
            self.db.executescript(SCHEMA_SQL)
        elif read_only:
            uri = self.path.resolve().as_uri() + "?mode=ro"
            self.db = sqlite3.connect(uri, uri=True)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(self.path)
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.execute("PRAGMA foreign_keys=ON")
            self.db.executescript(SCHEMA_SQL)
            with self.db:
                self.db.execute("UPDATE attempts SET status='uncertain' WHERE status='started'")

    def __enter__(self):
        return self

    def close(self):
        if not self.read_only and self.path.name != ":memory:":
            self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        self.db.close()

    def __exit__(self, *_):
        self.close()

    def scan(self, name, metadata):
        value = canonical(metadata)
        found = self.db.execute("SELECT metadata FROM scans WHERE id=?", (name,)).fetchone()
        if found is None:
            with self.db:
                self.db.execute("INSERT INTO scans VALUES (?,?)", (name, value))
        elif found[0] != value:
            raise RuntimeError(f"Изменилась сетка или карта завершенного или прерванного скана {name}")

    def scan_docs(self):
        return [(name, json.loads(meta)) for name, meta in self.db.execute(
            "SELECT id,metadata FROM scans ORDER BY rowid")]

    def present(self, name):
        return set(self.db.execute("SELECT global_code,repeat FROM shots WHERE scan=?", (name,)))

    def take(self, name, code, repeat, n, action, backend_kind):
        with self.db:
            row = self.db.execute("INSERT INTO attempts(scan,global_code,repeat,status,utc,metadata) "
                                  "VALUES (?,?,?,'started',?,?)",
                                  (name, code, repeat, utc(), canonical({"source": backend_kind})))
            attempt = row.lastrowid
        started = time.monotonic()
        try:
            frame = action()
            if any(np.shape(x) != (n,) for x in (frame.count, frame.raw, frame.flags)):
                raise ValueError(f"Неверный формат измерения {name}")
            if np.any(np.asarray(frame.count) > 65535) or np.any(np.asarray(frame.count) < 0):
                raise ValueError("Счет вне формата 16 бит")
            elapsed = time.monotonic() - started
            details = {**frame.details, "source": backend_kind, "utc": utc(),
                       "n_valid": int(np.count_nonzero(frame.flags & VALID)), "n_requested": n,
                       "wall_s": elapsed}
            payload = zlib.compress(np.asarray(frame.count, "<u2").tobytes() +
                                    np.asarray(frame.raw, "<u2").tobytes() +
                                    np.asarray(frame.flags, "u1").tobytes(), level=1)
            with self.db:
                self.db.execute("INSERT INTO shots VALUES (?,?,?,?,?,?)",
                                (name, code, repeat, payload, n, canonical(details)))
                self.db.execute("UPDATE attempts SET status='complete',seconds=?,metadata=? WHERE id=?",
                                (elapsed, canonical(details), attempt))
        except BaseException as error:
            elapsed = time.monotonic() - started
            with self.db:
                self.db.execute("UPDATE attempts SET status=?,seconds=?,metadata=? WHERE id=?",
                                ("failed" if isinstance(error, Exception) else "uncertain", elapsed,
                                 canonical({"error": str(error), "source": backend_kind,
                                            "physical_outcome": "unknown",
                                            "known_operations": getattr(error,"campaign_operations",{}),
                                            "adapter_recovery_events": getattr(error,"campaign_recovery_events",[]),
                                            "adapter_lost_shot": getattr(error,"campaign_lost_shot",None)}),
                                 attempt))
            raise

    @staticmethod
    def _decode(payload, n, details):
        raw = zlib.decompress(payload)
        if len(raw) != n * 5:
            raise ValueError("Нарушена размерность блока отсчетов")
        return Frame(np.frombuffer(raw, "<u2", n), np.frombuffer(raw, "<u2", n, n * 2),
                     np.frombuffer(raw, "u1", n, n * 4), json.loads(details))

    def frame(self, name, code, repeat):
        row = self.db.execute("SELECT payload,sample_count,metadata FROM shots WHERE scan=? "
                              "AND global_code=? AND repeat=?", (name,code,repeat)).fetchone()
        return self._decode(*row) if row is not None else None

    def frames(self, name):
        for code, repeat, payload, n, details in self.db.execute(
                "SELECT global_code,repeat,payload,sample_count,metadata FROM shots "
                "WHERE scan=? ORDER BY global_code,repeat", (name,)):
            yield code, repeat, self._decode(payload,n,details)

    def put(self, name, metadata, **arrays):
        payload = None
        if arrays:
            buffer = io.BytesIO()
            np.savez_compressed(buffer, **arrays)
            payload = buffer.getvalue()
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO items VALUES (?,?,?)",
                            (name, canonical(metadata), payload))

    def get(self, name):
        row = self.db.execute("SELECT metadata,arrays FROM items WHERE id=?", (name,)).fetchone()
        if row is None:
            return None
        metadata, payload = row
        if payload is None:
            return json.loads(metadata), {}
        with np.load(io.BytesIO(payload), allow_pickle=False) as arrays:
            return json.loads(metadata), dict(arrays)

    def names(self, prefix=""):
        return [r[0] for r in self.db.execute("SELECT id FROM items WHERE id LIKE ? ORDER BY id", (prefix+"%",))]

    def attempt_rows(self):
        for a in self.db.execute("SELECT scan,global_code,repeat,status,utc,seconds,metadata FROM attempts ORDER BY id"):
            yield (*a[:-1], json.loads(a[-1]) if a[-1] else {})

    def copy_database(self, destination):
        destination.parent.mkdir(exist_ok=True, parents=True)
        with closing(sqlite3.connect(destination)) as target:
            self.db.backup(target)
            target.execute("PRAGMA journal_mode=DELETE").fetchall()


class References:
    def __init__(self, root):
        self.root = root / "references"
        self.path = self.root / "reference_index.json"
        self.checked = set()

    def lookup(self, compatibility):
        index = read_json(self.path, {"schema": SCHEMA, "entries": {}})
        entry = index["entries"].get(digest(compatibility))
        if entry and self.valid(entry):
            return entry
        return None

    def path_for(self, entry):
        relative = Path(entry["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Недопустимый путь эталона")
        return self.root / relative

    def valid(self, entry):
        path = self.path_for(entry)
        checksum = entry["sha256"]
        if (path, checksum) in self.checked:
            return True
        if not path.is_file() or sha256(path) != checksum:
            return False
        with Store(path, read_only=True) as store:
            sealed = store.get("seal")
            if sealed is None or sealed[0]["compatibility"] != entry["compatibility"]:
                return False
            if sealed[0]["n_shots"] != entry["n_shots"]:
                return False
        self.checked.add((path, checksum))
        return True

    def candidate(self, mode, chip, campaign, compatibility):
        name = f"{mode[0][-1]}{mode[1]}-{digest(compatibility)[:10]}-{campaign}.sqlite"
        return self.root / chip / name

    def publish(self, path, compatibility, n_shots, campaign):
        with Store(path, read_only=True) as store:
            seal = store.get("seal")
            if seal is None or seal[0] != {"compatibility": compatibility, "n_shots": n_shots}:
                raise ValueError("Попытка публикации неподтвержденного эталона")
        entry = {"path": path.relative_to(self.root).as_posix(), "sha256": sha256(path),
                 "compatibility": compatibility, "n_shots": n_shots,
                 "origin_campaign": campaign, "published_utc": utc()}
        with lock(self.root / ".index.lock"):
            index = read_json(self.path, {"schema": SCHEMA, "entries": {}})
            key = digest(compatibility)
            old = index["entries"].get(key)
            if old and old["path"] == entry["path"] and old["sha256"] == entry["sha256"]:
                return old
            index["entries"][key] = entry
            write_json(self.path, index)
        self.checked.add((path, entry["sha256"]))
        return entry


def fresh_id():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
