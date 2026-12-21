"""AKL v0.2 Multi-Agent Knowledge Store (Hardened):
  - 8-hex-char deterministic hash IDs (4.29B space) + explicit collision guard
  - Bi-temporal validity with formal interval & DAG acyclicity enforcement
  - Git-tracked `.akl.jsonl` + SQLite WAL index
  - CRDT-style 3-way concurrent merge & PPR token-budgeted ephemeral wire slicer
"""

from __future__ import annotations

from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any


class AKLStoreError(ValueError):
    """Raised when an AKL v0.2 invariant, collision, or temporal constraint is violated."""


def make_hash_id(prefix: str, canonical_key: str, length: int = 8) -> str:
    """Deterministic short hash ID (default 8 hex chars = 4.29B space per prefix)."""
    if length < 4 or length > 32:
        raise AKLStoreError(f"Hash length must be in [4, 32], got {length}")
    digest = hashlib.sha256(f"{prefix}:{canonical_key}".encode("utf-8")).hexdigest()
    return f"{prefix}-{digest[:length]}"


def approx_tokens(text: str) -> int:
    """Calibrated token estimator for dense ASCII/code/AKL (~2.0 chars/BPE-token)."""
    return max(1, (len(text) + 1) // 2)


def compute_ppr(
    nodes: list[str],
    edges: list[tuple[str, str]],
    seeds: set[str] | None = None,
    damping: float = 0.85,
    iters: int = 25,
) -> dict[str, float]:
    """Pure-Python Personalized PageRank with undirected neighborhood transfer & hub damping."""
    if not nodes:
        return {}
    n = len(nodes)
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
        teleport = {u: 1.0 / n for u in nodes}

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


class AKLStoreV2:
    """Git-backed `.akl.jsonl` + SQLite WAL cache with formal bi-temporal invariants."""

    def __init__(self, jsonl_path: str | Path, sqlite_path: str | Path | None = None) -> None:
        self.jsonl_path = Path(jsonl_path)
        self.sqlite_path = Path(sqlite_path) if sqlite_path else self.jsonl_path.with_suffix(".sqlite")
        self.records: dict[str, dict[str, Any]] = {}
        if self.jsonl_path.exists():
            self.load()

    def _insert_checked(self, rec: dict[str, Any]) -> str:
        """Fail-closed insert rejecting hash collisions between distinct canonical payloads."""
        rid = rec["id"]
        if rid in self.records:
            existing = self.records[rid]
            # Same semantic identity if kind + core key fields match
            key_fields = ("kind", "path", "anchor", "sig", "src", "dst", "cond", "rule")
            if any(existing.get(k) != rec.get(k) for k in key_fields):
                raise AKLStoreError(
                    f"Hash collision detected for id='{rid}': existing={existing} vs new={rec}"
                )
            return rid
        self.records[rid] = rec
        return rid

    def verify_invariants(self) -> None:
        """Formally check bi-temporal interval bounds, dangling refs, and supersession DAG."""
        for rid, r in self.records.items():
            if r.get("id") != rid:
                raise AKLStoreError(f"Key mismatch: map key '{rid}' != record id '{r.get('id')}'")
            vf = r.get("valid_from")
            inv = r.get("invalid_at")
            if not isinstance(vf, int) or vf < 1:
                raise AKLStoreError(f"Record '{rid}': valid_from must be int >= 1, got {vf!r}")
            if inv is not None:
                if not isinstance(inv, int) or inv < vf:
                    raise AKLStoreError(
                        f"Record '{rid}': invalid_at ({inv!r}) must be >= valid_from ({vf})"
                    )
            sup = r.get("superseded_by")
            if sup is not None:
                if sup not in self.records:
                    raise AKLStoreError(f"Record '{rid}': superseded_by '{sup}' does not exist")
                if inv is None:
                    raise AKLStoreError(f"Record '{rid}': has superseded_by='{sup}' but invalid_at is None")

        # Verify supersession pointers form a strict DAG (no cycles)
        visited: set[str] = set()
        for rid in self.records:
            if rid in visited:
                continue
            path: set[str] = set()
            cur: str | None = rid
            while cur is not None:
                if cur in path:
                    raise AKLStoreError(f"Supersession cycle detected involving '{cur}'")
                if cur in visited:
                    break
                path.add(cur)
                cur = self.records[cur].get("superseded_by")
            visited |= path

    def load(self) -> None:
        self.records.clear()
        for line in self.jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            self._insert_checked(rec)
        self.verify_invariants()
        self._sync_sqlite()

    def save(self) -> None:
        self.verify_invariants()
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        ordered = sorted(self.records.values(), key=lambda r: (r["kind"], r["id"]))
        body = "\n".join(json.dumps(r, sort_keys=True, separators=(",", ":")) for r in ordered)
        self.jsonl_path.write_text(body + ("\n" if body else ""), encoding="utf-8")
        self._sync_sqlite()

    def _sync_sqlite(self) -> None:
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.sqlite_path, timeout=5.0)) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS records (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    anchor TEXT,
                    valid_from INTEGER NOT NULL,
                    invalid_at INTEGER,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute("DELETE FROM records")
            rows = [
                (
                    r["id"],
                    r["kind"],
                    r.get("anchor") or r.get("path") or r.get("src", ""),
                    int(r.get("valid_from", 1)),
                    r.get("invalid_at"),
                    json.dumps(r, sort_keys=True),
                )
                for r in self.records.values()
            ]
            conn.executemany("INSERT INTO records VALUES (?, ?, ?, ?, ?, ?)", rows)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_kind_valid ON records(kind, invalid_at)")
            conn.commit()

    def add_entity(self, path: str, *, rev: int = 1, author: str = "sys") -> str:
        hid = make_hash_id("p", path)
        return self._insert_checked(
            {
                "id": hid,
                "kind": "sym",
                "path": path,
                "valid_from": rev,
                "invalid_at": None,
                "author": author,
            }
        )

    def add_signature(self, path: str, sig: str, *, rev: int = 1, author: str = "sys") -> str:
        self.add_entity(path, rev=rev, author=author)
        hid = make_hash_id("S", f"{path}:{sig}")
        return self._insert_checked(
            {
                "id": hid,
                "kind": "sig",
                "anchor": path,
                "sig": sig,
                "valid_from": rev,
                "invalid_at": None,
                "author": author,
            }
        )

    def add_flow(self, src: str, dst: str, cond: str = "", *, rev: int = 1, author: str = "sys") -> str:
        src_p = src.split(":", 1)[0]
        dst_p = dst.split(":", 1)[0]
        self.add_entity(src_p, rev=rev, author=author)
        self.add_entity(dst_p, rev=rev, author=author)
        hid = make_hash_id("F", f"{src}->{dst}[{cond}]")
        return self._insert_checked(
            {
                "id": hid,
                "kind": "flow",
                "src": src,
                "dst": dst,
                "cond": cond,
                "anchor": src_p,
                "valid_from": rev,
                "invalid_at": None,
                "author": author,
            }
        )

    def add_invariant(self, rule: str, anchor: str, *, rev: int = 1, author: str = "sys") -> str:
        self.add_entity(anchor, rev=rev, author=author)
        hid = make_hash_id("I", f"{anchor}|{rule}")
        return self._insert_checked(
            {
                "id": hid,
                "kind": "inv",
                "rule": rule,
                "anchor": anchor,
                "valid_from": rev,
                "invalid_at": None,
                "superseded_by": None,
                "author": author,
            }
        )

    def invalidate(self, record_id: str, *, at_rev: int, superseded_by: str | None = None) -> None:
        """Bi-temporal non-destructive invalidation enforcing interval & DAG invariants."""
        if record_id not in self.records:
            raise AKLStoreError(f"Record '{record_id}' not found")
        rec = self.records[record_id]
        if at_rev < int(rec["valid_from"]):
            raise AKLStoreError(
                f"Cannot invalidate '{record_id}' at rev {at_rev} < valid_from {rec['valid_from']}"
            )
        if superseded_by is not None:
            if superseded_by == record_id:
                raise AKLStoreError(f"Record '{record_id}' cannot supersede itself")
            if superseded_by not in self.records:
                raise AKLStoreError(f"Superseding record '{superseded_by}' does not exist")
        prev_inv, prev_sup = rec.get("invalid_at"), rec.get("superseded_by")
        rec["invalid_at"] = at_rev
        if superseded_by is not None:
            rec["superseded_by"] = superseded_by
        try:
            self.verify_invariants()
        except AKLStoreError:
            rec["invalid_at"], rec["superseded_by"] = prev_inv, prev_sup
            raise

    def active_records(self, as_of_rev: int | None = None) -> list[dict[str, Any]]:
        out = []
        for r in self.records.values():
            vf = int(r.get("valid_from", 1))
            inv = r.get("invalid_at")
            if as_of_rev is None:
                if inv is None:
                    out.append(r)
            else:
                if vf <= as_of_rev and (inv is None or inv > as_of_rev):
                    out.append(r)
        return out

    @classmethod
    def from_v1_ir(cls, ir: dict[str, Any], jsonl_path: str | Path) -> "AKLStoreV2":
        store = cls(jsonl_path)
        store.records.clear()
        rev = int(ir["meta"]["rev"])
        for s in ir.get("signatures", []):
            store.add_signature(s["loc"], s["sig"], rev=rev)
        for fl in ir.get("flows", []):
            store.add_flow(fl["src"], fl["dst"], fl.get("cond", ""), rev=rev)
        for inv in ir.get("invariants", []):
            store.add_invariant(inv["rule"], inv["anchor"], rev=rev)
        store.save()
        return store

    def render_wire_slice(
        self,
        *,
        proj: str = "project",
        focus_paths: list[str] | None = None,
        max_tokens: int = 500,
        as_of_rev: int | None = None,
    ) -> str:
        """Project active store onto a PPR-ranked, token-budgeted AKL wire payload."""
        active = self.active_records(as_of_rev=as_of_rev)
        syms = [r["path"] for r in active if r["kind"] == "sym"]
        flows = [r for r in active if r["kind"] == "flow"]
        sigs = [r for r in active if r["kind"] == "sig"]
        invs = [r for r in active if r["kind"] == "inv"]

        edges = [(f["src"].split(":", 1)[0], f["dst"].split(":", 1)[0]) for f in flows]
        seeds = set(focus_paths or [])
        scores = compute_ppr(syms, edges, seeds=seeds)
        syms_ranked = [p for p in syms if scores.get(p, 0.0) > 0.0] if seeds else list(syms)
        ranked_paths = sorted(syms_ranked, key=lambda p: (-scores.get(p, 0.0), p))

        selected_paths: list[str] = []
        p2h: dict[str, str] = {}
        sig_by_p: dict[str, list[str]] = {}
        for s in sigs:
            sig_by_p.setdefault(s["anchor"], []).append(s["sig"])
        inv_by_p: dict[str, list[dict[str, Any]]] = {}
        for iv in invs:
            inv_by_p.setdefault(iv["anchor"], []).append(iv)

        used_tokens = 25
        for p in ranked_paths:
            cand_h = f"p{len(selected_paths) + 1}"
            est = approx_tokens(f"{cand_h}={p}")
            for sg in sig_by_p.get(p, []):
                est += approx_tokens(f"{cand_h}:{sg}")
            for iv in inv_by_p.get(p, []):
                est += approx_tokens(f"{iv['id']}: {iv['rule']} @{cand_h}")
            if selected_paths and used_tokens + est > max_tokens - 60:
                break
            selected_paths.append(p)
            p2h[p] = cand_h
            used_tokens += est

        sel_set = set(selected_paths)
        lines = [
            f"@akl v0.2 | proj:{proj} | slice:{len(selected_paths)}/{len(syms)} | budget:{max_tokens}",
            "#sym",
        ]
        for p in selected_paths:
            lines.append(f"{p2h[p]}={p}")

        sig_lines = [f"{p2h[p]}:{sg}" for p in selected_paths for sg in sig_by_p.get(p, [])]
        if sig_lines:
            lines.append("#sig")
            lines.extend(sig_lines)

        flow_lines = []
        for f in flows:
            sp, sm = (f["src"].split(":", 1) + [""])[:2]
            dp, dm = (f["dst"].split(":", 1) + [""])[:2]
            if sp in sel_set and dp in sel_set:
                c = f" [{f['cond']}]" if f.get("cond") else ""
                s_ep = f"{p2h[sp]}:{sm}" if sm else p2h[sp]
                d_ep = f"{p2h[dp]}:{dm}" if dm else p2h[dp]
                cand_line = f"{s_ep} -> {d_ep}{c}"
                if used_tokens + approx_tokens(cand_line) <= max_tokens - 15:
                    flow_lines.append(cand_line)
                    used_tokens += approx_tokens(cand_line)
        if flow_lines:
            lines.append("#flow")
            lines.extend(flow_lines)

        inv_lines = [
            f"{iv['id']}: {iv['rule']} @{p2h[p]}"
            for p in selected_paths
            for iv in inv_by_p.get(p, [])
        ]
        if inv_lines:
            lines.append("#inv")
            lines.extend(inv_lines)

        if len(selected_paths) < len(syms):
            lines.append(
                f"@truncated shown:{len(selected_paths)}/{len(syms)} (pass focus= or raise max_tokens)"
            )
        return "\n".join(lines) + "\n"


def merge_concurrent_stores(
    base: AKLStoreV2,
    branch_a: AKLStoreV2,
    branch_b: AKLStoreV2,
    out_path: str | Path,
) -> tuple[AKLStoreV2, list[str]]:
    """Commutative, idempotent CRDT-style 3-way semantic merge of `.akl.jsonl` branches."""
    merged = AKLStoreV2(out_path)
    conflicts: list[str] = []
    all_ids = sorted(set(base.records) | set(branch_a.records) | set(branch_b.records))

    for rid in all_ids:
        r0 = base.records.get(rid)
        ra = branch_a.records.get(rid)
        rb = branch_b.records.get(rid)

        if ra == rb and ra is not None:
            merged.records[rid] = dict(ra)
        elif ra == r0 and rb is not None:
            merged.records[rid] = dict(rb)
        elif rb == r0 and ra is not None:
            merged.records[rid] = dict(ra)
        elif ra is not None and rb is not None:
            ia, ib = ra.get("invalid_at"), rb.get("invalid_at")
            if ia is not None and ib is None:
                merged.records[rid] = dict(ra)
            elif ib is not None and ia is None:
                merged.records[rid] = dict(rb)
            else:
                conflicts.append(f"CONFLICT id={rid} (divergent mutation in both branches)")
                # Deterministic tie-break by canonical JSON ensures commutativity even on conflict
                ja = json.dumps(ra, sort_keys=True)
                jb = json.dumps(rb, sort_keys=True)
                merged.records[rid] = dict(ra if ja <= jb else rb)
        else:
            winner = ra or rb
            if winner is not None:
                merged.records[rid] = dict(winner)

    merged.save()
    return merged, conflicts
