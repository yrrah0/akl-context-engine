# Formal Invariants — AKL Context Engine

Every change to `src/akl_engine/` MUST preserve all **16 mechanically verified invariants** tested in [tests/test_formal_suite.py](tests/test_formal_suite.py).

## AKL Wire & Multi-Agent Store (`INV-01` – `INV-05`)
- **INV-01 (Lossless Bijection):** `decode_akl(encode_akl(IR)) == IR` for both `intern=True` and `intern=False`.
- **INV-02 (CRDT Merge Laws):** 3-way `.akl.jsonl` merge is idempotent, commutative, and monotonic on invalidations.
- **INV-03 (Bi-Temporal DAG):** `valid_from >= 1`, `invalid_at >= valid_from`, acyclic supersession DAG, zero invalidated facts leaked to active slices.
- **INV-04 (Hash Collision Guard):** 8-hex-char SHA-256 IDs ($4.29\times 10^9$ space/kind) with fail-closed collision detection.
- **INV-05 (PPR Conservation & Isolation):** $\sum \text{PPR} = 1 \pm 10^{-6}$, non-negative, disconnected components strictly `0.0`.

## Folder Subengine Safety & Mutation (`INV-06` – `INV-11`)
- **INV-06 (Path Containment & Read-Only):** Blocks traversal (`../`, `..\\`), absolute paths, null bytes, `.subengine*` metadata, and configured `readonly_paths`.
- **INV-07 (Move $\circ$ Undo Involution):** Multi-step moves preserve `broken:0` at every step; LIFO `undo()` restores an identical SHA-256 tree digest (including removing auto-created `__init__.py` stubs).
- **INV-08 (WAL + Clobber Protection):** Write-ahead `"pending"` journal persisted before disk writes; `undo(force=False)` blocks if post-move SHA-256 hashes changed.
- **INV-09 (Fail-Closed Code Guardrails & Lock):** Blocks `__init__.py` moves, semicolon-chained imports, unaliased `import` + qualified body calls (unless `allow_qualified_rewrite=true` shadow-checked), and `.subengine.lock` contention; preserves trailing `# noqa` comments.
- **INV-10 (Code-Fence Non-Interference):** Markdown links inside ```` ``` ````, `~~~`, and inline `` `...` `` are byte-for-byte invariant across `move_doc` and never trigger false `BROKEN` diagnostics.
- **INV-11 (Package-Root Alignment):** `.subengine.json` for `code_engine` sits at the Python `sys.path` import root (e.g., `src/`).

## Indexing, Performance & Protocol (`INV-12` – `INV-16`)
- **INV-12 (Cache-Disk Equivalence & Self-Healing):** Warm SQLite scan matches fresh cold disk scan identically; live cache deletion self-heals automatically.
- **INV-13 (BM25 $\rightarrow$ PPR Cold-Start & Polyglot):** Natural-language `query_slice` finds seeds across `.py`, `.md`, `.sv`/`.v`, `.ts`, `.cpp` without manual focus.
- **INV-14 (Fixed 2-Tool MCP Budget):** `akl-mcp` exposes strictly 2 tools (`folder_discover`, `folder_exec`) under 450 est. Turn-0 tokens.
- **INV-15 (Single-Scan & Pruned Walk):** `op_query_slice` runs strictly 1 `_scan()` call; `os.walk` prunes `ignore_dirs` in-place before descending.
- **INV-16 (Large-File Parser Cap):** Files > 512 KB parse strictly their first 64 KB header in polyglot mode.
