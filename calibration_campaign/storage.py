"""Transactional shot journal, immutable reference versions and campaign locks."""

from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import io
import json
import os
import sqlite3
import shutil
import tempfile
import time
import uuid
import zlib

import numpy as np

from .backend import Frame, VALID
from .settings import SCHEMA


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _json_numpy(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False, default=_json_numpy)


def _progress_safe(value):
    # Advisory telemetry only: NaN/Inf means unavailable, not zero.
    if isinstance(value, (np.generic,np.ndarray)):
        return _progress_safe(_json_numpy(value))
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value,dict):
        return {k:_progress_safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [_progress_safe(v) for v in value]
    return value


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def sha256(path):
    with open(path, "rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


# Bounded retry only for sharing/permission conflicts, not disk-full or I/O errors.
_JSON_RETRY_DELAYS = (0.01, 0.02, 0.04, 0.08, 0.16, 0.32)

def _sharing_conflict(error):
    return isinstance(error, PermissionError) or getattr(error, "winerror", None) in (5, 32, 33)


def write_json(path, value):
    path = Path(path)
    payload = canonical(value) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        # Distinct same-directory temporary file, closed before atomic replacement.
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name+".", suffix=".tmp", delete=False) as file:
            temp = Path(file.name)
            file.write(payload)
            file.flush()
            os.fsync(file.fileno())
        for delay in (*_JSON_RETRY_DELAYS, None):
            try:
                os.replace(temp, path)
                return
            except OSError as error:
                if delay is None or not _sharing_conflict(error):
                    raise
                time.sleep(delay)
    finally:
        if temp is not None:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                # A locked temporary file must never mask the original exception.
                pass


def write_progress_json(path, value, *, advisory=False):
    """Progress is advisory; keep the last valid snapshot on a sharing conflict."""
    try:
        write_json(path, _progress_safe(value) if advisory else value)
    except (TypeError,ValueError) as error:
        if not advisory:
            raise
        print(f"Предупреждение: progress.json не обновлен: {error}",flush=True)
        return False
    except OSError as error:
        if not _sharing_conflict(error):
            raise
        print(f"Предупреждение: progress.json временно недоступен: {error}. "
              "Измерения продолжаются; SQLite и контрольные точки обязательны.", flush=True)
        return False
    return True



class ProgressPublisher:
    """Latest-only asynchronous advisory telemetry. Never owns scientific storage."""
    def __init__(self, path):
        from threading import Condition, Thread
        self.path = Path(path)
        self._cv = Condition()
        self._pending = None
        self._closed = False
        self._stats = dict(submitted=0, coalesced=0, written=0, failed=0,
                           wall_s=0., last_error=None)
        self._thread = Thread(target=self._serve, name="kpx-progress", daemon=True)
        self._thread.start()

    def publish(self, value):
        from copy import deepcopy
        snapshot = deepcopy(value)
        with self._cv:
            if self._closed:
                return
            self._stats["submitted"] += 1
            if self._pending is not None:
                self._stats["coalesced"] += 1
            self._pending = snapshot
            self._cv.notify()

    def _serve(self):
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._pending is not None or self._closed)
                if self._pending is None:
                    return
                value, self._pending = self._pending, None
            start = time.monotonic()
            error = None
            try:
                written = write_progress_json(self.path, value, advisory=True)
                if not written:
                    error = "progress snapshot unavailable"
            except Exception as exc:
                # The primary database, stage checkpoints and disk checks are
                # independent and remain synchronous. Telemetry cannot abort them.
                written = False
                error = str(exc)
                print(f"Предупреждение: фоновая запись progress: {exc}", flush=True)
            with self._cv:
                self._stats["written" if written else "failed"] += 1
                self._stats["wall_s"] += time.monotonic() - start
                if error is not None:
                    self._stats["last_error"] = error

    def close(self):
        # Drain the most recent snapshot; no stale writer is allowed into a later session.
        with self._cv:
            self._closed = True
            self._cv.notify()
        self._thread.join()

    def metrics(self):
        with self._cv:
            return dict(self._stats)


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
CREATE INDEX IF NOT EXISTS partial_attempts_by_scan ON attempts(scan,global_code,repeat)
    WHERE status='partial';
CREATE TABLE IF NOT EXISTS physical_fifo (
    scan TEXT NOT NULL, global_code INTEGER NOT NULL, repeat INTEGER NOT NULL,
    buffers BLOB NOT NULL, available TEXT NOT NULL, decoded BLOB, metadata TEXT NOT NULL,
    PRIMARY KEY (scan,global_code,repeat),
    FOREIGN KEY (scan,global_code,repeat) REFERENCES shots(scan,global_code,repeat));
CREATE TABLE IF NOT EXISTS reused_observations (
    scan TEXT NOT NULL, global_code INTEGER NOT NULL, repeat INTEGER NOT NULL,
    source_scan TEXT NOT NULL, source_code INTEGER NOT NULL, source_repeat INTEGER NOT NULL,
    PRIMARY KEY (scan,global_code,repeat),
    FOREIGN KEY (scan,global_code,repeat) REFERENCES shots(scan,global_code,repeat),
    FOREIGN KEY (source_scan,source_code,source_repeat) REFERENCES physical_fifo(scan,global_code,repeat));
"""


REJECTED_SQL = """
CREATE TABLE IF NOT EXISTS rejected_shots (
    attempt_id INTEGER PRIMARY KEY,
    payload BLOB NOT NULL,
    sample_count INTEGER NOT NULL,
    metadata TEXT NOT NULL,
    FOREIGN KEY (attempt_id) REFERENCES attempts(id));
"""


class Store:
    def __init__(self, path, read_only=False, *, frozen=False, profiler=None, volatile_frames=False, chain_commit=False):
        self.path = Path(path)
        memory = str(path) == ":memory:"
        self.read_only = read_only
        self._snapshot = None
        if volatile_frames and not memory:
            raise ValueError("Кадры в памяти поддерживаются только при автономном replay")
        self.volatile_frames = {} if volatile_frames else None
        self.profiler = profiler
        self.chain_commit = bool(chain_commit and not memory and not read_only)
        self.pending_shots = 0
        self.pending_samples = 0
        self.pending_retained = 0
        self.rolled_back_pending = 0
        self.flush_s = 0.
        self.shots_saved = self.samples_saved = self.commands_sent = self.wall_s = 0
        self.responses = self.uncertain = 0
        self.requested_pixel_reads = self.exposures_known = 0
        self.closed_failures = None
        self.rejected = 0
        self.reused_saved = self.retained_saved = 0
        self.reuse_save_s = 0.
        self.direct_control_requests = 0
        self._reject_table = False
        self.save_s = 0.
        if memory:
            self.db = sqlite3.connect(":memory:")
            self.db.executescript(SCHEMA_SQL)
        elif read_only:
            database = self.path.resolve()
            wal = database.with_name(database.name + "-wal")
            has_wal = wal.is_file() and wal.stat().st_size != 0
            if frozen and has_wal:
                self._snapshot = tempfile.TemporaryDirectory(prefix="kpx-read-")
                copy = Path(self._snapshot.name)/database.name
                try:
                    names = (database,wal)
                    before = self._file_state(names)
                    shutil.copyfile(database,copy)
                    shutil.copyfile(wal,copy.with_name(wal.name))
                    if before != self._file_state(names):
                        raise RuntimeError(f"Исходная SQLite меняется. Нужна остановленная копия: {database}")
                    self.db = sqlite3.connect(copy)
                    self.db.execute("PRAGMA query_only=ON")
                except BaseException:
                    self._snapshot.cleanup()
                    raise
            else:
                uri = database.as_uri() + ("?mode=ro&immutable=1" if frozen else "?mode=ro")
                self.db = sqlite3.connect(uri, uri=True)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(self.path,timeout=30.)
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.execute("PRAGMA foreign_keys=ON")
            self.db.executescript(SCHEMA_SQL)
            with self.db:
                self.db.execute("UPDATE attempts SET status='uncertain' WHERE status='started'")

    @staticmethod
    def _file_state(paths):
        state = [p.stat() for p in paths]
        return [(st.st_size,st.st_mtime_ns,st.st_ctime_ns) for st in state]

    def __enter__(self):
        return self

    @property
    def durable_shots_saved(self):
        return self.shots_saved - self.pending_shots

    def flush(self):
        if self.pending_shots:
            t = time.monotonic()
            self.db.commit()
            self.pending_shots = self.pending_samples = self.pending_retained = 0
            elapsed = time.monotonic()-t
            self.flush_s += elapsed
            self.save_s += elapsed
            if self.profiler:
                self.profiler.interval("sqlite_flush", elapsed)

    @contextmanager
    def _result_transaction(self, deferred):
        if not deferred:
            with self.db:
                yield
            return
        try:
            yield
        except BaseException:
            self.db.rollback()
            raise
        self.pending_shots = 1

    def close(self):
        if not self.read_only and self.path.name != ":memory:":
            try:
                self.flush()
                self.closed_failures = self.failure_count()
                self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
            finally:
                self.db.close()
        else:
            self.db.close()
        if self._snapshot is not None:
            self._snapshot.cleanup()

    def __exit__(self, *_):
        self.close()

    def failure_count(self):
        if self.closed_failures is not None:
            return self.closed_failures
        return self.db.execute(
            "SELECT COUNT(*) FROM attempts WHERE status IN ('failed','uncertain','partial','started')"
        ).fetchone()[0]

    def scan(self, name, metadata):
        value = canonical(metadata)
        found = self.db.execute("SELECT metadata FROM scans WHERE id=?", (name,)).fetchone()
        if found is None:
            self.flush()
            with self.db:
                self.db.execute("INSERT INTO scans VALUES (?,?)", (name, value))
        elif found[0] != value:
            raise RuntimeError(f"Изменилась сетка или карта завершенного или прерванного скана {name}")

    def scan_docs(self):
        return [(name, json.loads(meta)) for name, meta in self.db.execute(
            "SELECT id,metadata FROM scans ORDER BY rowid")]

    def frame_count(self, name):
        return self.db.execute("SELECT COUNT(*) FROM shots WHERE scan=?", (name,)).fetchone()[0]

    def present(self, name):
        return set(self.db.execute("SELECT global_code,repeat FROM shots WHERE scan=?", (name,)))

    def take(self, name, code, repeat, n, action, backend_kind, *, assess=None, reject_incomplete=False):
        if reject_incomplete and not self._reject_table:
            self.flush()
            self.db.executescript(REJECTED_SQL)
            self._reject_table = True
        started = time.monotonic()
        profile = self.profiler
        try:
            with self.db:
                row = self.db.execute("INSERT INTO attempts(scan,global_code,repeat,status,utc,metadata) "
                                      "VALUES (?,?,?,'started',?,?)",
                                      (name, code, repeat, utc(), canonical({"source": backend_kind})))
                attempt = row.lastrowid
        except BaseException:
            # sqlite context may have rolled back the preceding not-yet-durable
            # result. Its already durable STARTED marker remains for recovery.
            if self.pending_shots and not self.db.in_transaction:
                self.shots_saved -= self.pending_shots
                self.samples_saved -= self.pending_samples
                self.retained_saved -= self.pending_retained
                self.rolled_back_pending += self.pending_shots
                self.pending_shots = self.pending_samples = self.pending_retained = 0
            raise
        # The previous result and the new STARTED marker are now both durable.
        self.pending_shots = self.pending_samples = self.pending_retained = 0
        acquired = time.monotonic()
        if profile:
            profile.interval("sqlite_started", acquired-started)
        try:
            frame = action()
            if any(np.shape(x) != (n,) for x in (frame.count, frame.raw, frame.flags)):
                raise ValueError(f"Неверный формат измерения {name}")
            if np.any(np.asarray(frame.count) > 65535) or np.any(np.asarray(frame.count) < 0):
                raise ValueError("Счет вне формата 16 бит")
            encoding = time.monotonic()
            if self.volatile_frames is None:
                payload = zlib.compress(np.asarray(frame.count, "<u2").tobytes() +
                                        np.asarray(frame.raw, "<u2").tobytes() +
                                        np.asarray(frame.flags, "u1").tobytes(), level=1)
            else:
                payload = b""
            transaction = time.monotonic()
            elapsed = transaction - started
            evidence = assess(frame) if assess else {}
            details = {**frame.details, **evidence, "source": backend_kind, "utc": utc(),
                       "n_valid": int(np.count_nonzero(frame.flags & VALID)), "n_requested": n,
                       "wall_s": elapsed, "acquire_s": encoding-acquired}
            rejected = reject_incomplete and evidence.get("reference_frame_status")=="incomplete"
            if rejected:
                details["physical_outcome"] = "partial_readout"
            serialized = canonical(details)
            with self._result_transaction(self.chain_commit and not rejected):
                if rejected:
                    self.db.execute("INSERT INTO rejected_shots VALUES (?,?,?,?)",
                                    (attempt,payload,n,serialized))
                else:
                    self.db.execute("INSERT INTO shots VALUES (?,?,?,?,?,?)",
                                    (name, code, repeat, payload, n, serialized))
                if not rejected and frame.physical is not None and self.volatile_frames is None:
                    self._retain_fifo(name,code,repeat,frame.physical,details)
                self.db.execute("UPDATE attempts SET status=?,seconds=?,metadata=? WHERE id=?",
                                ("partial" if rejected else "complete",elapsed,serialized,attempt))
                before_commit = time.monotonic()
            finished = time.monotonic()
            if self.volatile_frames is not None and not rejected:
                self.volatile_frames[name,code,repeat] = frame
            if profile:
                profile.interval("acquire", encoding-acquired)
                profile.interval("blob_compress", transaction-encoding)
                profile.interval("sqlite_write", before_commit-transaction)
                profile.interval("sqlite_commit", finished-before_commit)
                profile.interval("group_total", finished-started)
        except BaseException as error:
            elapsed = time.monotonic() - started
            with self.db:
                self.db.execute("UPDATE attempts SET status=?,seconds=?,metadata=? WHERE id=?",
                                ("failed" if isinstance(error, Exception) else "uncertain", elapsed,
                                 canonical({"error": str(error), "source": backend_kind,
                                            "physical_outcome": "unknown",
                                            "known_operations": getattr(error,"campaign_operations",{}),
                                            "transport": getattr(error,"campaign_transport",None),
                                            "adapter_recovery_events": getattr(error,"campaign_recovery_events",[]),
                                            "adapter_lost_shot": getattr(error,"campaign_lost_shot",None)}),
                                 attempt))
            self.record_transport(getattr(error,"campaign_transport",None))
            lost = getattr(error,"campaign_lost_shot",None) or {}
            self.requested_pixel_reads += lost.get("get_pixel_requests",0)
            self.exposures_known += lost.get("upo_acquisition_attempt_count",0)
            raise
        self.shots_saved += int(not rejected)
        self.retained_saved += int(not rejected and frame.physical is not None and self.volatile_frames is None)
        self.samples_saved += n*int(not rejected)
        if self.pending_shots:
            self.pending_samples=n
            self.pending_retained=int(frame.physical is not None and self.volatile_frames is None)
        self.rejected += int(rejected)
        self.wall_s += finished-started
        self.save_s += acquired-started+finished-encoding
        self.record_transport(details.get("transport"))
        self.requested_pixel_reads += details.get("get_pixel_requests",0)
        self.exposures_known += details.get("upo_acquisition_attempt_count",0)
        return Frame(frame.count,frame.raw,frame.flags,details if assess else frame.details)

    @staticmethod
    def _pack_samples(count, raw, flags):
        return zlib.compress(np.asarray(count,"<u2").tobytes()+
                             np.asarray(raw,"<u2").tobytes()+
                             np.asarray(flags,"u1").tobytes(),1)

    def _retain_fifo(self, name, code, repeat, physical, details):
        buffers=physical["buffers"]
        if len(buffers)!=3 or any(len(b)!=2048 for b in buffers):
            raise ValueError("Invalid complete FIFO layout")
        hashes=[hashlib.sha256(b).hexdigest() for b in buffers]
        if hashes!=details.get("buffer_sha256"):
            raise ValueError("FIFO integrity mismatch")
        coords=physical["eligible"]
        samples=physical.get("samples")
        if len(set(coords))!=len(coords) or (samples is not None and any(len(x)!=len(coords) for x in samples)):
            raise ValueError("Invalid FIFO availability mask")
        # A compact 1024-bit physical availability mask, column-major.
        # Decoded samples follow increasing bit index, independent of query order.
        indices=np.asarray([32*c+r for c,r in coords],dtype=int)
        if any(not (0<=c<32 and 0<=r<32) for c,r in coords):
            raise ValueError("Physical address outside 32x32")
        order=np.argsort(indices)
        mask=np.zeros(1024,dtype=np.uint8)
        mask[indices]=1
        available=np.packbits(mask,bitorder="little").tobytes().hex()
        if samples is not None:
            samples=tuple(np.asarray(x)[order] for x in samples)
        meta={k:details.get(k) for k in ("attempt_id","connection_generation","configuration_sha256",
              "buffer_sha256","counter_order","icr_after","exposure_command_us","stimulus","kipix_sha256",
              "counter","exposure_s","mode","sclk_mhz","fclk_mhz",
              "origin","nominal_injections","actual_injections","injection_count_source")}
        self.db.execute("INSERT INTO physical_fifo VALUES (?,?,?,?,?,?,?)",
                        (name,code,repeat,zlib.compress(b"".join(buffers),1),available,
                         self._pack_samples(*samples) if samples is not None else None,canonical(meta)))

    def retained_frame(self, key):
        row=self.db.execute("SELECT available,decoded,metadata FROM physical_fifo WHERE scan=? AND global_code=? AND repeat=?",key).fetchone()
        if row is None or row[1] is None:
            return None
        available=np.unpackbits(np.frombuffer(bytes.fromhex(row[0]),dtype=np.uint8),bitorder="little",count=1024)
        coords=tuple((int(i)//32,int(i)%32) for i in np.flatnonzero(available))
        return coords,self._decode(row[1],len(coords),row[2])

    def physical_fifo(self, key):
        """Raw FIFO evidence, for offline diagnostics rather than planners."""
        row=self.db.execute("SELECT buffers,available,metadata FROM physical_fifo WHERE scan=? AND global_code=? AND repeat=?",key).fetchone()
        if row is None:
            return None
        raw=zlib.decompress(row[0]); meta=json.loads(row[2])
        buffers=tuple(raw[i:i+2048] for i in range(0,len(raw),2048))
        if len(raw)!=6144 or [hashlib.sha256(b).hexdigest() for b in buffers]!=meta["buffer_sha256"]:
            raise ValueError("Corrupt retained FIFO")
        return buffers,row[1],meta

    def alias_source(self, key):
        return self.db.execute("SELECT source_scan,source_code,source_repeat FROM reused_observations WHERE scan=? AND global_code=? AND repeat=?",key).fetchone()

    def save_reused(self, name, code, repeat, source, frame, evidence):
        """One logical record, no STARTED marker and no shutter/transport charge."""
        if tuple(source[1:])!=(code,repeat) or source[0]==name:
            raise ValueError("Reuse must reference a distinct scan with the same code and repeat")
        start=time.monotonic()
        self.flush()
        details={**frame.details,**evidence,"source": "retained_fifo",
                 "observation_source":"retained_fifo","physical_source":list(source),
                 "utc":utc(),"n_requested":len(frame.count),
                 "n_valid":int(np.count_nonzero(frame.flags&VALID)),
                 "wall_s":0.,"acquire_s":0.,"upo_acquisition_attempt_count":0,
                 "get_pixel_requests":0}
        with self.db:
            self.db.execute("INSERT INTO shots VALUES (?,?,?,?,?,?)",
                            (name,code,repeat,self._pack_samples(frame.count,frame.raw,frame.flags),
                             len(frame.count),canonical(details)))
            self.db.execute("INSERT INTO reused_observations VALUES (?,?,?,?,?,?)",(name,code,repeat,*source))
        self.shots_saved+=1
        self.reused_saved+=1
        self.samples_saved+=len(frame.count)
        elapsed=time.monotonic()-start
        self.wall_s+=elapsed
        self.save_s+=elapsed
        self.reuse_save_s+=elapsed
        return Frame(frame.count,frame.raw,frame.flags,details)

    def physical_count(self):
        # Works also for frozen databases of old releases.
        logical=self.db.execute("SELECT COUNT(*) FROM shots").fetchone()[0]
        if not self.db.execute("SELECT 1 FROM sqlite_master WHERE name='reused_observations'").fetchone():
            return logical
        return logical-self.db.execute("SELECT COUNT(*) FROM reused_observations").fetchone()[0]

    def partial_counts(self, name):
        return {(g,r):n for g,r,n in self.db.execute(
            "SELECT global_code,repeat,COUNT(*) FROM attempts WHERE scan=? AND status='partial' "
            "GROUP BY global_code,repeat",(name,))} if self.db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='rejected_shots'").fetchone() else {}

    def shot_metadata(self, name):
        return {(g,r):json.loads(meta) for g,r,meta in self.db.execute(
            "SELECT global_code,repeat,metadata FROM shots WHERE scan=?", (name,))}

    def record_transport(self, details):
        if details:
            self.commands_sent += details.get("sent",0)
            self.direct_control_requests += details.get("direct_control_requests",0)
            self.responses += details.get("responses",0)
            self.uncertain += details.get("uncertain",0)

    @staticmethod
    def _decode(payload, n, details):
        raw = zlib.decompress(payload)
        if len(raw) != n * 5:
            raise ValueError("Нарушена размерность блока отсчетов")
        return Frame(np.frombuffer(raw, "<u2", n), np.frombuffer(raw, "<u2", n, n * 2),
                     np.frombuffer(raw, "u1", n, n * 4), json.loads(details))

    def frame(self, name, code, repeat):
        if self.volatile_frames is not None:
            return self.volatile_frames.get((name,code,repeat))
        row = self.db.execute("SELECT payload,sample_count,metadata FROM shots WHERE scan=? "
                              "AND global_code=? AND repeat=?", (name,code,repeat)).fetchone()
        return self._decode(*row) if row is not None else None

    def frames(self, name):
        for code, repeat, payload, n, details in self.db.execute(
                "SELECT global_code,repeat,payload,sample_count,metadata FROM shots "
                "WHERE scan=? ORDER BY global_code,repeat", (name,)):
            frame = (self._decode(payload,n,details) if self.volatile_frames is None else
                     self.volatile_frames[name,code,repeat])
            yield code, repeat, frame

    def put(self, name, metadata, **arrays):
        self.flush()
        payload = None
        if arrays:
            buffer = io.BytesIO()
            np.savez_compressed(buffer, **arrays)
            payload = buffer.getvalue()
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO items VALUES (?,?,?)",
                            (name, canonical(metadata), payload))
        self.pending_shots = 0

    def has_item(self, name):
        return self.db.execute("SELECT 1 FROM items WHERE id=?", (name,)).fetchone() is not None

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
        self.flush()
        destination.parent.mkdir(exist_ok=True, parents=True)
        with closing(sqlite3.connect(destination)) as target:
            self.db.backup(target)
            target.execute("PRAGMA journal_mode=DELETE").fetchall()


class References:
    def __init__(self, root):
        self.root = root / "references"
        self.path = self.root / "reference_index.json"
        self.checked = set()

    @staticmethod
    def _identity(path, checksum):
        st = path.stat()
        return path,checksum,st.st_size,st.st_mtime_ns,st.st_ctime_ns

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
        if not path.is_file():
            return False
        wal = path.with_name(path.name+"-wal")
        if wal.is_file() and wal.stat().st_size:
            return False
        identity = self._identity(path,checksum)
        if identity in self.checked:
            return True
        if sha256(path) != checksum:
            return False
        with Store(path, read_only=True, frozen=True) as store:
            sealed = store.get("seal")
            if sealed is None or sealed[0]["compatibility"] != entry["compatibility"]:
                return False
            if sealed[0]["n_shots"] != entry["n_shots"]:
                return False
        self.checked.add(identity)
        return True

    def candidate(self, mode, chip, campaign, compatibility):
        name = f"{mode[0][-1]}{mode[1]}-{digest(compatibility)[:10]}-{campaign}.sqlite"
        return self.root / chip / name

    def publish(self, path, compatibility, n_shots, campaign):
        wal = path.with_name(path.name+"-wal")
        if wal.is_file() and wal.stat().st_size:
            raise RuntimeError("Эталон еще содержит активный WAL. Публикация возможна после завершения чтения.")
        with Store(path, read_only=True, frozen=True) as store:
            seal = store.get("seal")
            if seal is None or {key:seal[0].get(key) for key in ("compatibility","n_shots")} != {
                    "compatibility":compatibility,"n_shots":n_shots}:
                raise ValueError("Попытка публикации неподтвержденного эталона")
        entry = {"path": path.relative_to(self.root).as_posix(), "sha256": sha256(path),
                 "compatibility": compatibility, "n_shots": n_shots,
                 "origin_campaign": campaign, "published_utc": utc()}
        if "coverage" in seal[0]:
            entry["coverage"] = seal[0]["coverage"]
        with lock(self.root / ".index.lock"):
            index = read_json(self.path, {"schema": SCHEMA, "entries": {}})
            key = digest(compatibility)
            old = index["entries"].get(key)
            if old and old["path"] == entry["path"] and old["sha256"] == entry["sha256"]:
                return old
            index["entries"][key] = entry
            write_json(self.path, index)
        self.checked.add(self._identity(path,entry["sha256"]))
        return entry


def fresh_id():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
