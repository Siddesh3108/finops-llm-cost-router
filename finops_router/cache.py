"""Semantic cache: exact-match fast path + cosine similarity search, persisted in SQLite.

* Vectors live in one contiguous float32 matrix, so a lookup is a single mat-vec product
  (about 1 ms for 50k entries x 256 dims on one CPU core).
* Entries are namespaced (different system prompts never share answers), expire by TTL
  and are evicted least-recently-used once ``max_entries`` is reached.
* If the embedding space changes (different embedder / retrained model) the persisted
  cache is discarded automatically instead of returning garbage matches.
"""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

log = logging.getLogger("finops.cache")


def normalize_query(text: str) -> str:
    return " ".join(text.lower().split())


def _key(text: str) -> str:
    return hashlib.sha1(normalize_query(text).encode("utf-8")).hexdigest()


@dataclass
class CacheHit:
    response: Dict[str, Any]
    score: float
    match: str  # "exact" | "semantic"
    entry_id: int
    cached_query: str
    hits: int
    age_s: float


@dataclass
class _Row:
    rid: int
    slot: int
    ns: str
    key: str
    query: str
    response: Dict[str, Any]
    created: float
    last: float
    hits: int
    expires: Optional[float]


class SemanticCache:
    def __init__(
        self,
        dim: int,
        path: str = ":memory:",
        fingerprint: str = "",
        threshold: float = 0.9,
        ttl_s: Optional[float] = None,
        max_entries: int = 50_000,
        clock: Callable[[], float] = time.time,
        flush_every: int = 200,
    ):
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = int(dim)
        self.threshold = float(threshold)
        self.ttl_s = ttl_s
        self.max_entries = int(max_entries)
        self._clock = clock
        self._flush_every = int(flush_every)
        self._lock = threading.RLock()

        self._cap = 256
        self._emb = np.zeros((self._cap, self.dim), dtype=np.float32)
        self._active = np.zeros(self._cap, dtype=bool)
        self._nsid = np.full(self._cap, -1, dtype=np.int32)
        self._expires = np.full(self._cap, np.inf, dtype=np.float64)
        self._last = np.zeros(self._cap, dtype=np.float64)
        self._rows: Dict[int, _Row] = {}
        self._exact: Dict[Tuple[int, str], int] = {}
        self._ns_ids: Dict[str, int] = {}
        self._free: List[int] = []
        self._next = 0
        self._dirty: Set[int] = set()

        self.exact_hits = 0
        self.semantic_hits = 0
        self.misses = 0
        self.evictions = 0
        self.expirations = 0

        self._path = path
        self._db = self._open_db(path)
        self._init_db(fingerprint)
        self._load()

    # ------------------------------------------------------------------ db
    @staticmethod
    def _open_db(path: str) -> sqlite3.Connection:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(path, check_same_thread=False, timeout=30)
        if path != ":memory:":
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
        return db

    def _init_db(self, fingerprint: str) -> None:
        db = self._db
        db.execute("CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT)")
        db.execute(
            "CREATE TABLE IF NOT EXISTS cache ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT, ns TEXT NOT NULL, key TEXT NOT NULL,"
            " query TEXT NOT NULL, emb BLOB NOT NULL, response TEXT NOT NULL,"
            " created REAL NOT NULL, last REAL NOT NULL, hits INTEGER NOT NULL DEFAULT 0,"
            " expires REAL, UNIQUE(ns, key))"
        )
        row = db.execute("SELECT v FROM meta WHERE k='fingerprint'").fetchone()
        stored = row[0] if row else None
        if fingerprint and stored != fingerprint:
            if stored is not None:
                n = db.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
                log.warning("embedding space changed (%s -> %s): discarding %d cached entries", stored, fingerprint, n)
            db.execute("DELETE FROM cache")
            db.execute("INSERT OR REPLACE INTO meta(k, v) VALUES ('fingerprint', ?)", (fingerprint,))
        db.commit()

    def _load(self) -> None:
        now = self._clock()
        stale: List[int] = []
        rows = self._db.execute(
            "SELECT id, ns, key, query, emb, response, created, last, hits, expires FROM cache ORDER BY id"
        ).fetchall()
        for rid, ns, key, query, blob, resp, created, last, hits, expires in rows:
            vec = np.frombuffer(blob, dtype=np.float32)
            if vec.shape[0] != self.dim or (expires is not None and expires <= now):
                stale.append(rid)
                continue
            try:
                response = json.loads(resp)
            except ValueError:
                stale.append(rid)
                continue
            self._add_row(rid, ns, key, query, vec, response, created, last, hits, expires)
        if stale:
            self._db.executemany("DELETE FROM cache WHERE id=?", [(r,) for r in stale])
            self._db.commit()
        if self._rows:
            log.info("semantic cache restored %d entries from %s", len(self._rows), self._path)

    # ------------------------------------------------------------- storage
    def _grow(self) -> None:
        new_cap = self._cap * 2
        emb = np.zeros((new_cap, self.dim), dtype=np.float32)
        emb[: self._cap] = self._emb
        self._emb = emb
        for name, fill, dtype in (("_active", False, bool), ("_nsid", -1, np.int32),
                                   ("_expires", np.inf, np.float64), ("_last", 0.0, np.float64)):
            arr = np.full(new_cap, fill, dtype=dtype)
            arr[: self._cap] = getattr(self, name)
            setattr(self, name, arr)
        self._cap = new_cap

    def _alloc_slot(self) -> int:
        if self._free:
            return self._free.pop()
        if self._next >= self._cap:
            self._grow()
        slot = self._next
        self._next += 1
        return slot

    def _ns_id(self, ns: str) -> int:
        nid = self._ns_ids.get(ns)
        if nid is None:
            nid = len(self._ns_ids)
            self._ns_ids[ns] = nid
        return nid

    def _add_row(self, rid: int, ns: str, key: str, query: str, vec: np.ndarray, response: Dict[str, Any],
                 created: float, last: float, hits: int, expires: Optional[float]) -> int:
        slot = self._alloc_slot()
        nid = self._ns_id(ns)
        self._emb[slot] = vec
        self._active[slot] = True
        self._nsid[slot] = nid
        self._expires[slot] = np.inf if expires is None else expires
        self._last[slot] = last
        self._rows[slot] = _Row(rid, slot, ns, key, query, response, created, last, int(hits), expires)
        self._exact[(nid, key)] = slot
        return slot

    def _remove_slot(self, slot: int, delete_db: bool = True) -> None:
        row = self._rows.pop(slot, None)
        if row is None:
            return
        self._exact.pop((self._ns_ids[row.ns], row.key), None)
        self._active[slot] = False
        self._nsid[slot] = -1
        self._expires[slot] = np.inf
        self._free.append(slot)
        self._dirty.discard(slot)
        if delete_db:
            self._db.execute("DELETE FROM cache WHERE id=?", (row.rid,))
            self._db.commit()

    def _alive(self, slot: int, now: float) -> bool:
        return bool(self._active[slot]) and self._expires[slot] > now

    # ---------------------------------------------------------------- API
    def __len__(self) -> int:
        with self._lock:
            return len(self._rows)

    def lookup(self, text: str, emb: np.ndarray, namespace: str = "default",
               threshold: Optional[float] = None) -> Optional[CacheHit]:
        thr = self.threshold if threshold is None else float(threshold)
        now = self._clock()
        emb = np.asarray(emb, dtype=np.float32).reshape(-1)
        if emb.shape[0] != self.dim:
            raise ValueError(f"embedding has dim {emb.shape[0]}, cache expects {self.dim}")
        with self._lock:
            nid = self._ns_ids.get(namespace)
            if nid is None or not self._rows:
                self.misses += 1
                return None
            slot = self._exact.get((nid, _key(text)))
            if slot is not None and self._alive(slot, now):
                return self._register_hit(slot, 1.0, "exact", now)
            n = self._next
            mask = self._active[:n] & (self._nsid[:n] == nid) & (self._expires[:n] > now)
            if not mask.any():
                self.misses += 1
                return None
            scores = np.where(mask, self._emb[:n] @ emb, -np.inf)
            slot = int(np.argmax(scores))
            best = float(scores[slot])
            if best >= thr:
                return self._register_hit(slot, best, "semantic", now)
            self.misses += 1
            return None

    def _register_hit(self, slot: int, score: float, match: str, now: float) -> CacheHit:
        row = self._rows[slot]
        row.hits += 1
        row.last = now
        self._last[slot] = now
        self._dirty.add(slot)
        if match == "exact":
            self.exact_hits += 1
        else:
            self.semantic_hits += 1
        hit = CacheHit(row.response, min(1.0, score), match, row.rid, row.query, row.hits, now - row.created)
        if len(self._dirty) >= self._flush_every:
            self.flush()
        return hit

    def store(self, text: str, emb: np.ndarray, response: Dict[str, Any], namespace: str = "default",
              ttl_s: Optional[float] = None) -> int:
        emb = np.asarray(emb, dtype=np.float32).reshape(-1)
        if emb.shape[0] != self.dim:
            raise ValueError(f"embedding has dim {emb.shape[0]}, cache expects {self.dim}")
        now = self._clock()
        ttl = self.ttl_s if ttl_s is None else ttl_s
        expires = None if ttl is None else now + float(ttl)
        key = _key(text)
        payload = json.dumps(response, ensure_ascii=False)
        with self._lock:
            nid = self._ns_id(namespace)
            old = self._exact.get((nid, key))
            if old is not None:
                self._remove_slot(old)
            while len(self._rows) >= self.max_entries and self._rows:
                self._evict_one(now)
            cur = self._db.execute(
                "INSERT INTO cache(ns, key, query, emb, response, created, last, hits, expires)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (namespace, key, text, emb.tobytes(), payload, now, now, 0, expires),
            )
            self._db.commit()
            rid = int(cur.lastrowid)
            self._add_row(rid, namespace, key, text, emb, response, now, now, 0, expires)
            return rid

    def _evict_one(self, now: float) -> None:
        expired = [s for s in list(self._rows) if self._expires[s] <= now]
        if expired:
            for s in expired:
                self._remove_slot(s)
                self.expirations += 1
            return
        n = self._next
        lru = np.where(self._active[:n], self._last[:n], np.inf)
        self._remove_slot(int(np.argmin(lru)))
        self.evictions += 1

    def purge_expired(self) -> int:
        now = self._clock()
        with self._lock:
            expired = [s for s in list(self._rows) if self._expires[s] <= now]
            for s in expired:
                self._remove_slot(s)
            self.expirations += len(expired)
            return len(expired)

    def clear(self, namespace: Optional[str] = None) -> int:
        with self._lock:
            if namespace is None:
                slots = list(self._rows)
            else:
                slots = [s for s, r in self._rows.items() if r.ns == namespace]
            for s in slots:
                self._remove_slot(s, delete_db=False)
            if namespace is None:
                self._db.execute("DELETE FROM cache")
            else:
                self._db.execute("DELETE FROM cache WHERE ns=?", (namespace,))
            self._db.commit()
            return len(slots)

    def flush(self) -> None:
        """Persist hit counters / recency (inserts and deletes are written immediately)."""
        with self._lock:
            if not self._dirty:
                return
            updates = [(r.last, r.hits, r.rid) for s in self._dirty if (r := self._rows.get(s)) is not None]
            self._dirty.clear()
            if updates:
                self._db.executemany("UPDATE cache SET last=?, hits=? WHERE id=?", updates)
                self._db.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self.flush()
                self._db.close()
            except sqlite3.Error:  # already closed
                pass

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            lookups = self.exact_hits + self.semantic_hits + self.misses
            return {
                "entries": len(self._rows),
                "namespaces": len(self._ns_ids),
                "lookups": lookups,
                "exact_hits": self.exact_hits,
                "semantic_hits": self.semantic_hits,
                "misses": self.misses,
                "hit_rate": (self.exact_hits + self.semantic_hits) / lookups if lookups else 0.0,
                "evictions": self.evictions,
                "expirations": self.expirations,
                "threshold": self.threshold,
                "max_entries": self.max_entries,
                "dim": self.dim,
            }

    def top_entries(self, k: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            rows = sorted(self._rows.values(), key=lambda r: (-r.hits, -r.last))[:k]
            return [
                {"query": r.query[:120], "hits": r.hits, "namespace": r.ns,
                 "tier": r.response.get("tier"), "label": r.response.get("label")}
                for r in rows
            ]
