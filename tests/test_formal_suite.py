"""Self-contained, zero-dependency 16-invariant formal verification suite for AKL Context Engine.

Runs identically on Linux, macOS, and Windows via:
    python -m unittest discover -s tests -v
or:
    pytest -v
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import shutil
import tempfile
import time
import unittest
from typing import Any

from akl_engine.base import EngineConfig, FolderLock, SubengineError, check_writable, iter_managed_files, tree_digest
from akl_engine.code_engine import CodeSubengine
from akl_engine.codec import decode_akl, encode_akl, validate_akl
from akl_engine.gateway import dispatch
from akl_engine.knowledge_engine import KnowledgeSubengine
from akl_engine.mcp_server import handle_rpc_request, measure_schema_footprint
from akl_engine.polyglot_engine import PolyglotSubengine
from akl_engine.search import parse_polyglot_file
from akl_engine.store import AKLStoreError, AKLStoreV2, compute_ppr, make_hash_id, merge_concurrent_stores


def _build_temp_workspace() -> Path:
    """Create a fresh isolated synthetic workspace with code_engine & knowledge_engine folders."""
    ws = Path(tempfile.mkdtemp(prefix="akl_oss_ws_"))
    code_dir = ws / "services"
    docs_dir = ws / "docs"
    for d in (code_dir / "auth", code_dir / "orders", code_dir / "legacy", code_dir / "third_party", docs_dir / "archive_ro"):
        d.mkdir(parents=True, exist_ok=True)

    (code_dir / ".subengine.json").write_text(
        json.dumps(
            {
                "archetype": "code_engine",
                "folder_name": "services",
                "ignore_dirs": [".git", "__pycache__", "third_party"],
                "readonly_paths": ["third_party", "legacy"],
            }
        ),
        encoding="utf-8",
    )
    (code_dir / "auth" / "__init__.py").write_text("", encoding="utf-8")
    (code_dir / "orders" / "__init__.py").write_text("", encoding="utf-8")
    (code_dir / "auth" / "rate_guard.py").write_text(
        "def check_rpm(ip: str, limit: int) -> bool:\n    return limit > 0\n",
        encoding="utf-8",
    )
    (code_dir / "auth" / "token_store.py").write_text(
        "from .rate_guard import check_rpm\n\n"
        "def fetch_session(sid: str) -> dict:\n    return {'sid': sid}\n",
        encoding="utf-8",
    )
    (code_dir / "auth" / "jwt_codec.py").write_text(
        "# Preserve comment\n"
        "from .token_store import fetch_session  # noqa: F401\n\n"
        "def decode_jwt(raw: str) -> dict:\n    return fetch_session(raw)\n",
        encoding="utf-8",
    )
    (code_dir / "orders" / "order_api.py").write_text(
        "from ..auth.token_store import fetch_session\n\n"
        "def place_order(sid: str, sku: str) -> dict:\n    return {'s': fetch_session(sid), 'sku': sku}\n",
        encoding="utf-8",
    )
    (code_dir / "legacy" / "old.py").write_text("def old() -> int:\n    return 0\n", encoding="utf-8")
    (code_dir / "third_party" / "vendor.py").write_text("def v() -> int:\n    return 1\n", encoding="utf-8")

    (docs_dir / ".subengine.json").write_text(
        json.dumps(
            {
                "archetype": "knowledge_engine",
                "folder_name": "docs",
                "ignore_dirs": [".git"],
                "readonly_paths": ["archive_ro"],
            }
        ),
        encoding="utf-8",
    )
    (docs_dir / "01_arch.md").write_text(
        "# Architecture\nSee [compression](02_compression.md).\n", encoding="utf-8"
    )
    (docs_dir / "02_compression.md").write_text(
        "# Compression\nBack to [arch](01_arch.md) and [cache](03_cache.md).\n", encoding="utf-8"
    )
    (docs_dir / "03_cache.md").write_text(
        "# Cache Routing\nSee [compression](02_compression.md).\n", encoding="utf-8"
    )
    (docs_dir / "README.md").write_text(
        "# Index\n- [01](01_arch.md)\n- [02](02_compression.md)\n- [03](03_cache.md)\n",
        encoding="utf-8",
    )
    (docs_dir / "archive_ro" / "frozen.md").write_text("# Frozen\n", encoding="utf-8")
    return ws


class TestAKLFormalProperties(unittest.TestCase):
    """P1-P5: AKL v0.1 & v0.2 Wire Codec, CRDT Merge, Bi-Temporal DAG, Hash & PPR Properties."""

    def test_p1_codec_bijection(self) -> None:
        rng = random.Random(2026)
        for i in range(60):
            files = [f"svc_{rng.randint(0, 2)}/mod_{k}.py" for k in range(rng.randint(3, 8))]
            ir = {
                "meta": {"proj": f"p_{i}", "rev": rng.randint(1, 10)},
                "signatures": [{"loc": rng.choice(files), "sig": f"f{j}(x:int)->bool"} for j in range(4)],
                "flows": [
                    {"src": f"{rng.choice(files)}:f0", "dst": f"{rng.choice(files)}:f1", "cond": "ok"}
                    for _ in range(5)
                ],
                "invariants": [
                    {"id": f"I{k + 1}", "rule": f"v{k}<=100", "anchor": rng.choice(files)} for k in range(4)
                ],
                "tables": [
                    {"name": "t", "cols": ["k", "f"], "rows": [[f"r{r}", rng.choice(files)] for r in range(3)]}
                ],
                "state": {
                    "goal": "g",
                    "owner": "a1",
                    "done": [f"{files[0]}:f0"],
                    "next": "n",
                    "blocker": "none",
                },
            }
            for intern in (False, True):
                txt = encode_akl(ir, intern=intern)
                ok, msg = validate_akl(txt)
                self.assertTrue(ok, msg)
                dec, _ = decode_akl(txt)
                self.assertEqual(dec, ir)

    def test_p2_crdt_merge_laws(self) -> None:
        rng = random.Random(42)
        tmp = Path(tempfile.mkdtemp(prefix="akl_oss_p2_"))
        try:
            for t in range(40):
                base = AKLStoreV2(tmp / f"b_{t}.jsonl")
                ids = [base.add_invariant(f"r_{k}==1", f"pkg/m{k}.py", rev=1) for k in range(4)]
                br_a = AKLStoreV2(tmp / f"a_{t}.jsonl")
                br_a.records = {k: dict(v) for k, v in base.records.items()}
                br_b = AKLStoreV2(tmp / f"c_{t}.jsonl")
                br_b.records = {k: dict(v) for k, v in base.records.items()}
                br_a.add_invariant(f"a_{t}>0", "pkg/a.py", rev=2)
                br_b.add_invariant(f"b_{t}>0", "pkg/b.py", rev=2)
                ia = rng.choice(ids)
                br_a.invalidate(ia, at_rev=2)

                m_id, c_id = merge_concurrent_stores(base, br_a, br_a, tmp / f"id_{t}.jsonl")
                self.assertEqual(c_id, [])
                self.assertEqual(m_id.records, br_a.records)
                m_ab, _ = merge_concurrent_stores(base, br_a, br_b, tmp / f"ab_{t}.jsonl")
                m_ba, _ = merge_concurrent_stores(base, br_b, br_a, tmp / f"ba_{t}.jsonl")
                self.assertEqual(m_ab.records, m_ba.records)
                self.assertIsNotNone(m_ab.records[ia]["invalid_at"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_p3_bitemporal_dag_and_no_leak(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="akl_oss_p3_"))
        try:
            st = AKLStoreV2(tmp / "dag.jsonl")
            i1 = st.add_invariant("ttl<=900", "auth/cache.py", rev=2)
            i2 = st.add_invariant("ttl<=600", "auth/cache.py", rev=3)
            with self.assertRaises(AKLStoreError):
                st.invalidate(i1, at_rev=1)
            with self.assertRaises(AKLStoreError):
                st.invalidate(i1, at_rev=2, superseded_by=i1)
            st.invalidate(i1, at_rev=3, superseded_by=i2)
            with self.assertRaises(AKLStoreError):
                st.invalidate(i2, at_rev=4, superseded_by=i1)
            self.assertIsNone(st.records[i2]["invalid_at"])
            wire = st.render_wire_slice(focus_paths=["auth/cache.py"], max_tokens=400)
            self.assertIn("ttl<=600", wire)
            self.assertNotIn("ttl<=900", wire)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_p4_hash_collision_freedom(self) -> None:
        seen = {make_hash_id("I", f"m_{i}.py|r_{i}") for i in range(10_000)}
        self.assertEqual(len(seen), 10_000)
        tmp = Path(tempfile.mkdtemp(prefix="akl_oss_p4_"))
        try:
            st = AKLStoreV2(tmp / "col.jsonl")
            st._insert_checked({"id": "I-aaaaaaaa", "kind": "inv", "anchor": "a.py", "rule": "x", "valid_from": 1, "invalid_at": None})
            with self.assertRaises(AKLStoreError):
                st._insert_checked({"id": "I-aaaaaaaa", "kind": "inv", "anchor": "b.py", "rule": "y", "valid_from": 1, "invalid_at": None})
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_p5_ppr_conservation_and_isolation(self) -> None:
        comp_a = [f"a_{i}" for i in range(5)]
        comp_b = [f"b_{i}" for i in range(5)]
        edges = [(comp_a[i], comp_a[(i + 1) % 5]) for i in range(5)]
        edges += [(comp_b[i], comp_b[(i + 1) % 5]) for i in range(5)]
        scores = compute_ppr(comp_a + comp_b, edges, seeds={"a_0"})
        self.assertAlmostEqual(sum(scores.values()), 1.0, places=5)
        self.assertTrue(all(scores[b] == 0.0 for b in comp_b))


class TestSubengineFormalTheorems(unittest.TestCase):
    """S1-S11: Security, Involution, Clobber Guard, Code Fences, Cache Equiv., BM25, Polyglot, MCP."""

    def setUp(self) -> None:
        self.ws = _build_temp_workspace()
        self.code_dir = self.ws / "services"
        self.docs_dir = self.ws / "docs"

    def tearDown(self) -> None:
        shutil.rmtree(self.ws, ignore_errors=True)

    def test_s1_path_and_readonly_security(self) -> None:
        cfg = EngineConfig.load(self.code_dir)
        for bad in ("", "\x00a.py", "../esc.py", "auth/../../esc.py", "/abs/x.py", "legacy/old.py", "third_party/vendor.py", ".subengine.json"):
            with self.assertRaises(SubengineError):
                check_writable(self.code_dir, bad, cfg)

    def test_s2_stateful_move_undo_involution(self) -> None:
        d_code = tree_digest(self.code_dir)
        out1 = dispatch(self.code_dir, "move_module", src="auth/token_store.py", dst="core/session_store.py", dry_run=False)
        self.assertIn("broken:0", out1)
        out2 = dispatch(self.code_dir, "move_module", src="core/session_store.py", dst="infra/store.py", dry_run=False)
        self.assertIn("broken:0", out2)
        dispatch(self.code_dir, "undo")
        dispatch(self.code_dir, "undo")
        self.assertEqual(tree_digest(self.code_dir), d_code)

        d_doc = tree_digest(self.docs_dir)
        out_d = dispatch(self.docs_dir, "move_doc", src="02_compression.md", dst="pillars/02_compression.md", dry_run=False)
        self.assertIn("broken:0", out_d)
        dispatch(self.docs_dir, "undo")
        self.assertEqual(tree_digest(self.docs_dir), d_doc)

    def test_s3_intervening_edit_clobber_protection(self) -> None:
        dispatch(self.code_dir, "move_module", src="auth/token_store.py", dst="core/session_store.py", dry_run=False)
        order_f = self.code_dir / "orders" / "order_api.py"
        order_f.write_text(order_f.read_text(encoding="utf-8") + "\n# HUMAN_EDIT\n", encoding="utf-8")
        with self.assertRaises(SubengineError):
            dispatch(self.code_dir, "undo", force=False)
        self.assertIn("# HUMAN_EDIT", order_f.read_text(encoding="utf-8"))
        dispatch(self.code_dir, "undo", force=True)

    def test_s4_fail_closed_code_guardrails(self) -> None:
        d0 = tree_digest(self.code_dir)
        with self.assertRaises(SubengineError):
            dispatch(self.code_dir, "move_module", src="auth/__init__.py", dst="core/__init__.py", dry_run=False)
        self.assertEqual(tree_digest(self.code_dir), d0)

        jwt_f = self.code_dir / "auth" / "jwt_codec.py"
        jwt_f.write_text("import auth.token_store\ndef f(): return auth.token_store.fetch_session('x')\n", encoding="utf-8")
        d1 = tree_digest(self.code_dir)
        with self.assertRaises(SubengineError):
            dispatch(self.code_dir, "move_module", src="auth/token_store.py", dst="core/session_store.py", dry_run=False)
        self.assertEqual(tree_digest(self.code_dir), d1)

        lock_f = self.code_dir / ".subengine.lock"
        lock_f.write_text("pid=999999\n", encoding="utf-8")
        try:
            with self.assertRaises(SubengineError):
                with FolderLock(self.code_dir, timeout_s=0.1):
                    pass
        finally:
            lock_f.unlink(missing_ok=True)

    def test_s5_markdown_code_fence_non_interference(self) -> None:
        fenced = "\nInline `[in](02_compression.md)`\n```md\n[ex](02_compression.md)\n[bad](missing.md)\n```\n"
        arch = self.docs_dir / "01_arch.md"
        arch.write_text(arch.read_text(encoding="utf-8") + fenced, encoding="utf-8")
        self.assertIn("broken:0", dispatch(self.docs_dir, "check_links"))
        dispatch(self.docs_dir, "move_doc", src="02_compression.md", dst="sub/02_compression.md", dry_run=False)
        after = arch.read_text(encoding="utf-8")
        self.assertIn("(sub/02_compression.md)", after)
        self.assertIn(fenced, after)

    def test_s6_cache_disk_equivalence(self) -> None:
        cfg = EngineConfig.load(self.code_dir)
        eng = CodeSubengine(self.code_dir, cfg)
        _ = eng._scan()
        (self.code_dir / "auth" / "extra.py").write_text("def extra() -> int:\n    return 2\n", encoding="utf-8")
        warm = eng._scan()
        for p in self.code_dir.glob(".subengine_cache.sqlite*"):
            p.unlink(missing_ok=True)
        cold = CodeSubengine(self.code_dir, cfg)._scan()
        self.assertEqual(warm["modules"], cold["modules"])

    def test_s7_and_s10_bm25_single_scan_and_pruned_walk(self) -> None:
        cfg = EngineConfig.load(self.code_dir)
        eng = CodeSubengine(self.code_dir, cfg)
        calls = {"n": 0}
        orig = eng._scan
        eng._scan = lambda: (calls.__setitem__("n", calls["n"] + 1) or orig())  # type: ignore[method-assign]
        res = eng.op_query_slice("rate limit rpm session", max_tokens=380)
        self.assertEqual(calls["n"], 1)
        self.assertIn("auth/rate_guard.py", res)
        self.assertFalse(any("third_party" in p.parts for p in iter_managed_files(self.code_dir, cfg, {".py"})))

    def test_s8_and_s11_polyglot_and_large_file_cap(self) -> None:
        poly = self.ws / "poly"
        (poly / "rtl").mkdir(parents=True)
        (poly / "web").mkdir(parents=True)
        (poly / ".subengine.json").write_text(
            json.dumps({"archetype": "polyglot_engine", "folder_name": "poly", "readonly_paths": []}),
            encoding="utf-8",
        )
        (poly / "rtl" / "alu.sv").write_text("module rv_alu();\nendmodule\n", encoding="utf-8")
        (poly / "rtl" / "top.sv").write_text("module rv_top();\n  rv_alu u0();\nendmodule\n", encoding="utf-8")
        (poly / "web" / "api.ts").write_text("export function fetchUser() {}\n", encoding="utf-8")
        (poly / "web" / "app.ts").write_text("import { fetchUser } from './api';\n", encoding="utf-8")
        self.assertIn("depends_on(1): rtl/alu.sv", dispatch(poly, "deps", target="rtl/top.sv"))
        self.assertIn("depends_on(1): web/api.ts", dispatch(poly, "deps", target="web/app.ts"))

        big_v = poly / "rtl" / "huge_net.v"
        big_v.write_text("module huge_net(input clk);\n" + ("  wire w; assign w = clk;\n" * 35_000) + "endmodule\n", encoding="utf-8")
        t0 = time.perf_counter()
        parsed = parse_polyglot_file(big_v, "rtl/huge_net.v")
        ms = (time.perf_counter() - t0) * 1000.0
        self.assertTrue(parsed["truncated_large"])
        self.assertIn("module huge_net", parsed["sigs"])
        self.assertLess(ms, 250.0)

    def test_s9_mcp_2tool_and_qualified_rewrite(self) -> None:
        fp = measure_schema_footprint()
        self.assertEqual(fp["tool_count"], 2)
        self.assertLess(fp["schema_est_tokens"], 450)
        resp = handle_rpc_request(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "folder_discover", "arguments": {"workspace": str(self.ws)}}}
        )
        self.assertIsNotNone(resp)
        self.assertFalse(resp["result"]["isError"])
        self.assertIn("services,code_engine", resp["result"]["content"][0]["text"])

        jwt_f = self.code_dir / "auth" / "jwt_codec.py"
        jwt_f.write_text("import auth.token_store\ndef f(): return auth.token_store.fetch_session('x')\n", encoding="utf-8")
        d0 = tree_digest(self.code_dir)
        out = dispatch(
            self.code_dir,
            "move_module",
            src="auth/token_store.py",
            dst="core/session_store.py",
            dry_run=False,
            allow_qualified_rewrite=True,
        )
        self.assertIn("broken:0", out)
        self.assertIn("core.session_store.fetch_session('x')", jwt_f.read_text(encoding="utf-8"))
        dispatch(self.code_dir, "undo")
        self.assertEqual(tree_digest(self.code_dir), d0)


if __name__ == "__main__":
    unittest.main()
