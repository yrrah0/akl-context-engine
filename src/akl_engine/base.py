"""Hardened shared guardrails, WAL-mode SQLite incremental cache, atomic cross-process
FolderLock, Personalized PageRank, and Write-Ahead Hash-Checked UndoJournal.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import time
from typing import Any, Callable


class SubengineError(ValueError):
    """Raised when a subengine operation violates safety, schema, lock, or path rules."""


@dataclass
class EngineConfig:
    """Declarative per-folder `.subengine.json` manifest."""

    archetype: str  # "code_engine" | "knowledge_engine"
    folder_name: str
    ignore_dirs: list[str] = field(
        default_factory=lambda: [".git", "__pycache__", ".pytest_cache", "node_modules", "third_party"]
    )
    readonly_paths: list[str] = field(default_factory=lambda: ["third_party", "legacy"])

    @classmethod
    def load(cls, folder: Path) -> "EngineConfig":
        cfg_path = folder / ".subengine.json"
        if not cfg_path.exists():
            raise SubengineError(f"No .subengine.json manifest found in {folder}")
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        return cls(
            archetype=raw["archetype"],
            folder_name=raw.get("folder_name", folder.name),
            ignore_dirs=raw.get(
                "ignore_dirs", [".git", "__pycache__", ".pytest_cache", "node_modules", "third_party"]
            ),
            readonly_paths=raw.get("readonly_paths", ["third_party", "legacy"]),
        )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def resolve_safe_path(root: Path, rel_path: str) -> Path:
    """Resolve `rel_path` strictly inside `root`, blocking traversal, null bytes, & absolute escapes."""
    if not rel_path or "\x00" in rel_path:
        raise SubengineError(f"Invalid path: {rel_path!r}")
    p_obj = Path(rel_path)
    if p_obj.is_absolute():
        raise SubengineError(f"Absolute path blocked: '{rel_path}'")
    root_res = root.resolve()
    candidate = (root_res / p_obj).resolve()
    try:
        candidate.relative_to(root_res)
    except ValueError as exc:
        raise SubengineError(f"Path traversal blocked: '{rel_path}' escapes '{root.name}'") from exc
    return candidate


def check_writable(root: Path, rel_path: str, cfg: EngineConfig) -> Path:
    """Verify path stays within root AND does not touch any configured read-only subtree."""
    target = resolve_safe_path(root, rel_path)
    norm_rel = target.relative_to(root.resolve()).as_posix()
    for ro in cfg.readonly_paths:
        ro_clean = ro.strip("/").rstrip("/")
        if norm_rel == ro_clean or norm_rel.startswith(ro_clean + "/"):
            raise SubengineError(
                f"Read-only guardrail blocked mutation on '{norm_rel}' (rule: '{ro_clean}')"
            )
    if norm_rel.startswith(".subengine"):
        raise SubengineError(f"Protected metadata file blocked: '{norm_rel}'")
    return target


def iter_managed_files(root: Path, cfg: EngineConfig, exts: set[str]) -> list[Path]:
    """Fast pruned os.walk (disk = source of truth) skipping ignore_dirs BEFORE descending."""
    root_res = root.resolve()
    ignored = set(cfg.ignore_dirs)
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root_res):
        # Prune ignored & metadata directories in-place so os.walk never enters third_party/.git
        dirnames[:] = [
            d for d in dirnames if d not in ignored and not d.startswith(".subengine")
        ]
        base = Path(dirpath)
        for fname in filenames:
            if fname.startswith(".subengine"):
                continue
            p = base / fname
            if p.suffix.lower() in exts:
                out.append(p)
    out.sort()
    return out


def approx_tokens(text: str) -> int:
    """Calibrated token estimator for dense ASCII/code/AKL (~2.0 chars/BPE-token)."""
    return max(1, (len(text) + 1) // 2)


def personalized_pagerank(
    nodes: list[str],
    edges: list[tuple[str, str]],
    seeds: set[str] | None = None,
    damping: float = 0.85,
    iters: int = 25,
) -> dict[str, float]:
    """Pure-Python Personalized PageRank with hub-degree damping (Aider/RepoGraph pattern)."""
    if not nodes:
        return {}
    node_set = set(nodes)
    adj: dict[str, list[str]] = {u: [] for u in nodes}
    for u, v in edges:
        if u in node_set and v in node_set and u != v:
            adj[u].append(v)
            adj[v].append(u)

    valid_seeds = [s for s in (seeds or set()) if s in node_set]
    if valid_seeds:
        teleport = {u: (1.0 / len(valid_seeds) if u in valid_seeds else 0.0) for u in nodes}
    else:
        teleport = {u: 1.0 / len(nodes) for u in nodes}

    rank = dict(teleport)
    for _ in range(iters):
        new_rank = {u: (1.0 - damping) * teleport[u] for u in nodes}
        dangling = sum(rank[u] for u in nodes if not adj[u])
        for u in nodes:
            if dangling > 0:
                new_rank[u] += damping * dangling * teleport[u]
            deg = len(adj[u])
            if deg > 0:
                share = damping * rank[u] / (deg ** 1.05)
                for v in adj[u]:
                    new_rank[v] += share
        total = sum(new_rank.values()) or 1.0
        rank = {u: val / total for u, val in new_rank.items()}
    return rank


class FolderLock:
    """Cross-platform atomic exclusive lockfile (`.subengine.lock`) guarding folder mutations."""

    def __init__(self, root: Path, timeout_s: float = 2.0) -> None:
        self.lock_path = root.resolve() / ".subengine.lock"
        self.timeout_s = timeout_s
        self._fd: int | None = None

    def __enter__(self) -> "FolderLock":
        deadline = time.monotonic() + self.timeout_s
        while True:
            try:
                self._fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(self._fd, f"pid={os.getpid()}\n".encode("utf-8"))
                os.close(self._fd)
                self._fd = None
                return self
            except FileExistsError:
                if time.monotonic() >= deadline:
                    raise SubengineError(
                        f"Concurrent mutation blocked: '{self.lock_path.name}' is held by another agent"
                    )
                time.sleep(0.02)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            self.lock_path.unlink(missing_ok=True)
        except OSError:
            pass


class IncrementalSQLiteCache:
    """Disk-truth incremental metadata cache keyed by `(rel_path, mtime_ns, size)` with WAL mode."""

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS file_cache (
                namespace TEXT NOT NULL,
                rel_path TEXT NOT NULL,
                mtime_ns INTEGER NOT NULL,
                size INTEGER NOT NULL,
                data_json TEXT NOT NULL,
                PRIMARY KEY (namespace, rel_path)
            )
            """
        )

    def __init__(self, root: Path, namespace: str) -> None:
        self.root = root.resolve()
        self.namespace = namespace
        self.db_path = self.root / ".subengine_cache.sqlite"
        self._schema_ready = False
        with closing(sqlite3.connect(self.db_path, timeout=5.0)) as conn:
            self._ensure_schema(conn)
            conn.commit()
        self._schema_ready = True

    def sync_parse(
        self,
        files: list[Path],
        parse_fn: Callable[[Path, str], dict[str, Any]],
    ) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
        with closing(sqlite3.connect(self.db_path, timeout=5.0)) as conn:
            if not self._schema_ready or not self.db_path.exists():
                self._ensure_schema(conn)
                self._schema_ready = True
            try:
                rows = conn.execute(
                    "SELECT rel_path, mtime_ns, size, data_json FROM file_cache WHERE namespace=?",
                    (self.namespace,),
                ).fetchall()
            except sqlite3.OperationalError:
                self._ensure_schema(conn)
                rows = []
            existing = {row[0]: (row[1], row[2], row[3]) for row in rows}

            results: dict[str, dict[str, Any]] = {}
            hits = 0
            misses = 0
            current_rels: set[str] = set()
            upserts: list[tuple[str, str, int, int, str]] = []

            for f in files:
                rel = f.relative_to(self.root).as_posix()
                current_rels.add(rel)
                st = f.stat()
                cached = existing.get(rel)
                if cached and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
                    results[rel] = json.loads(cached[2])
                    hits += 1
                else:
                    parsed = parse_fn(f, rel)
                    results[rel] = parsed
                    upserts.append(
                        (self.namespace, rel, st.st_mtime_ns, st.st_size, json.dumps(parsed))
                    )
                    misses += 1

            stale = set(existing.keys()) - current_rels
            if stale:
                conn.executemany(
                    "DELETE FROM file_cache WHERE namespace=? AND rel_path=?",
                    [(self.namespace, rel) for rel in stale],
                )
            if upserts:
                conn.executemany(
                    "INSERT OR REPLACE INTO file_cache VALUES (?, ?, ?, ?, ?)", upserts
                )
            conn.commit()
        return results, {"cache_hits": hits, "cache_misses": misses, "pruned": len(stale)}


def tree_digest(root: Path) -> str:
    """Compute SHA-256 digest of all non-subengine files in `root` to verify byte-identical undo."""
    root_res = root.resolve()
    h = hashlib.sha256()
    for p in sorted(root_res.rglob("*")):
        rel = p.relative_to(root_res).as_posix()
        if any(part.startswith(".subengine") or part == "__pycache__" for part in p.relative_to(root_res).parts):
            continue
        if p.is_file():
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            h.update(p.read_bytes())
            h.update(b"\n")
    return h.hexdigest()


class UndoJournal:
    """Write-Ahead UndoJournal with post-move SHA-256 verification to prevent clobbering edits."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.journal_path = self.root / ".subengine_journal.json"

    def _read(self) -> list[dict[str, Any]]:
        if not self.journal_path.exists():
            return []
        return json.loads(self.journal_path.read_text(encoding="utf-8"))

    def _write(self, entries: list[dict[str, Any]]) -> None:
        tmp = self.journal_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(entries, indent=2), encoding="utf-8")
        os.replace(tmp, self.journal_path)

    def begin_tx(
        self,
        op: str,
        moved: tuple[str, str],
        modified_before: dict[str, str],
        created_files: list[str] | None = None,
    ) -> int:
        """Write-ahead log entry persisted BEFORE mutating disk (crash-safe)."""
        entries = self._read()
        tx_id = (entries[-1]["tx_id"] + 1) if entries else 1
        entries.append(
            {
                "tx_id": tx_id,
                "status": "pending",
                "op": op,
                "src": moved[0],
                "dst": moved[1],
                "modified_before": modified_before,
                "created_files": created_files or [],
                "post_hashes": {},
            }
        )
        self._write(entries)
        return tx_id

    def commit_tx(self, tx_id: int, post_hashes: dict[str, str]) -> None:
        entries = self._read()
        for e in entries:
            if e["tx_id"] == tx_id:
                e["status"] = "committed"
                e["post_hashes"] = post_hashes
                self._write(entries)
                return
        raise SubengineError(f"Cannot commit unknown tx={tx_id}")

    def abort_tx(self, tx_id: int) -> None:
        entries = [e for e in self._read() if e["tx_id"] != tx_id]
        self._write(entries)

    def undo_last(self, *, force: bool = False) -> dict[str, Any]:
        entries = self._read()
        if not entries:
            raise SubengineError("Undo journal is empty; nothing to roll back.")
        last = entries[-1]
        src_path = resolve_safe_path(self.root, last["src"])
        dst_path = resolve_safe_path(self.root, last["dst"])
        if not dst_path.exists():
            raise SubengineError(f"Cannot undo tx={last['tx_id']}: '{last['dst']}' missing on disk.")

        # Safety Theorem S3: Verify no intervening human/agent edits occurred after commit
        if not force and last.get("post_hashes"):
            for rel_f, expected_sha in last["post_hashes"].items():
                fp = resolve_safe_path(self.root, rel_f)
                if not fp.exists() or sha256_file(fp) != expected_sha:
                    raise SubengineError(
                        f"Undo blocked (intervening edit detected on '{rel_f}' since tx={last['tx_id']}); "
                        f"pass force=true to override"
                    )

        entries.pop()
        src_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(dst_path), str(src_path))
        for rel_file, orig_content in last["modified_before"].items():
            f_path = resolve_safe_path(self.root, rel_file)
            f_path.parent.mkdir(parents=True, exist_ok=True)
            f_path.write_text(orig_content, encoding="utf-8")

        removed_created = 0
        for rel_created in last.get("created_files", []):
            c_path = resolve_safe_path(self.root, rel_created)
            if c_path.exists():
                c_path.unlink()
                removed_created += 1

        parent = dst_path.parent
        while parent != self.root:
            try:
                parent.rmdir()
            except OSError:
                break
            parent = parent.parent

        self._write(entries)
        return {
            "undone_tx": last["tx_id"],
            "restored": last["src"],
            "reverted_files": len(last["modified_before"]),
            "removed_created": removed_created,
        }
