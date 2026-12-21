# AKL Context Engine

A zero-dependency Python 3.10+ library, CLI gateway, and stdio MCP server implementing a structured knowledge notation (**AKL**) and folder-scoped deterministic subengines for codebase and documentation indexing, slicing, and atomic file relocation.

---

## System Architecture

```text
MCP Client / CLI Caller
  └── 2-Tool Stdio MCP Server (akl-mcp) / Single CLI Gateway (akl-gateway)
        ├── folder_discover(workspace)  -> scans for .subengine.json manifests
        └── folder_exec(folder, op, args) -> routes via in-memory warm engine cache
              ├── code_engine      : Python AST parser, BM25->PPR slicer, atomic move_module
              ├── knowledge_engine : Code-fence-aware Markdown link graph, atomic move_doc
              └── polyglot_engine  : Multi-language (.py, .ts/.js, .c/.cpp/.h, .sv/.v) slicer

Knowledge Serialization & Multi-Agent Store (akl_engine.codec / akl_engine.store)
  ├── AKL v0.1 Wire Codec : lossless IR <-> compact ASCII/TOON text + @akl-patch deltas
  └── AKL v0.2 Store      : Git-tracked .akl.jsonl + SQLite WAL index + bi-temporal CRDT merge
```

---

## How the Program Works

### 1. Gateway & Persistent 2-Tool MCP Server (`gateway.py`, `mcp_server.py`)
- **Single-Gateway Dispatch:** Instead of registering separate tools per folder or language, the server exposes two JSON-RPC 2.0 MCP tools (`folder_discover` and `folder_exec`) over stdio.
- **Warm Engine Registry:** `_ENGINE_CACHE` retains instantiated subengine objects in memory keyed by `(resolved_folder, archetype)` across RPC calls.
- **Manifest Discovery:** Each managed directory declares its archetype, ignored directories, and read-only subtrees in `.subengine.json`.

### 2. Indexing, Caching & Retrieval Pipeline (`base.py`, `search.py`)
1. **Pruned Directory Walk:** `iter_managed_files()` runs `os.walk()` and prunes ignored directories (e.g. `.git`, `node_modules`, `third_party`) and `.subengine*` metadata in-place before descending.
2. **Incremental SQLite WAL Cache:** `IncrementalSQLiteCache` stores parsed file metadata in `.subengine_cache.sqlite` keyed by `(namespace, rel_path, mtime_ns, size)`. Only added or modified files are re-parsed; deleted files are pruned; missing tables self-heal automatically.
3. **Cold-Start Seed Discovery (`query_slice`):** `bm25_rank_docs()` tokenizes identifiers (splitting `camelCase`, `snake_case`, and file paths) and ranks files with Okapi BM25 ($k_1=1.5, b=0.75$) to select top seed nodes in a single `_scan()` pass.
4. **Personalized PageRank & Token Clamping (`map` / `slice`):** `personalized_pagerank()` propagates rank across the file dependency or link graph from seed nodes with hub-degree damping ($d^{1.05}$). Nodes, signatures, and edges are packed greedily up to `max_tokens`, appending `@truncated` if clamped.

### 3. Folder Subengine Archetypes

#### `code_engine` (`code_engine.py`, `refactor.py`)
- **Parsing:** Uses Python's `ast` module to extract top-level function/class signatures plus both absolute and relative (`from .x`, `from ..pkg.x`) imports resolved against the folder root (`sys.path` root).
- **Atomic `move_module`:**
  1. Validates path containment, read-only rules, non-collision, and blocks moving `__init__.py`.
  2. Computes AST-span import rewrites across all managed `.py` files (rewriting incoming absolute/relative imports and outgoing relative imports inside the moved file while preserving trailing `# noqa` / `# type: ignore` comments).
  3. Fails closed on semicolon-chained import lines (`SEMICOLON_IMPORT`) and unaliased `import old.mod` with qualified body attribute calls `old.mod.*` (`QUALIFIED_ATTR`, unless `allow_qualified_rewrite=true` enables shadow-checked attribute rewriting).
  4. Scans string literals (`ast.Constant`) for non-import module paths (e.g. test mocks) and emits `@warn string_ref` during `dry_run=true`.
  5. Acquires `.subengine.lock`, writes a `"pending"` Write-Ahead Journal entry, creates any required `__init__.py` stubs, moves the file, applies rewrites, and commits post-move SHA-256 hashes.
- **Verification & Rollback:** `verify` parses all `.py` files and checks internal import resolution; `undo` verifies post-move SHA-256 hashes (refusing to overwrite intervening edits unless `force=true`), restores prior contents, and deletes auto-created stubs.

#### `knowledge_engine` (`knowledge_engine.py`)
- **Code-Fence-Aware Parsing:** Tracks fenced blocks (```` ``` ````, `~~~`) and inline backtick spans so links inside code examples are ignored by `check_links` and untouched by `move_doc`.
- **Atomic `move_doc`:** Moves the `.md` file under `.subengine.lock` + Write-Ahead Journal and recalculates both incoming relative links from peer Markdown files and outgoing relative links inside the moved document. External sibling links (`../...`) are checked for existence on disk.

#### `polyglot_engine` (`polyglot_engine.py`, `search.py`)
- Extracts module/class/function signatures and cross-file dependency edges across `.py`, `.ts`/`.tsx`/`.js`, `.c`/`.cpp`/`.h`/`.hpp`, and `.sv`/`.v`/`.svh`.
- Enforces a 512 KB `MAX_PARSE_BYTES` cap (reading the first 64 KB for headers on oversized generated files).

### 4. AKL Wire Codec & Multi-Agent Store (`codec.py`, `store.py`)
- **AKL v0.1 Codec:** Losslessly compiles structured project IR (`signatures`, `flows`, `invariants`, `tables`, `state`) into sectioned ASCII text (`#sym`, `#sig`, `#flow`, `#inv`, `#tab`, `#state`) using frequency-based `#sym` path interning and TOON-style counted tables (`name[N]{cols}:`). `apply_patch()` validates and applies incremental `@akl-patch` deltas while pinning existing `#sym` bindings.
- **AKL v0.2 Store:** Persists records in Git-tracked `.akl.jsonl` (synced to a local SQLite WAL index) using 8-hex-character SHA-256 IDs (`p-xxxxxxxx`, `I-xxxxxxxx`) with fail-closed collision checks.
- **Bi-Temporal Validity & Merge:** Records carry `valid_from`, `invalid_at`, and `superseded_by` (enforced as a strict DAG). `merge_concurrent_stores()` performs idempotent, commutative 3-way merges across parallel branches. `render_wire_slice()` filters active records, runs PPR from `focus_paths`, and projects paths onto ephemeral `p1..pN` wire handles within `max_tokens`.

---

## Installation & Usage

```bash
pip install -e .
```

### Folder Manifest (`.subengine.json`)
Place in any directory you want managed (see [examples/subengine_manifest.json](examples/subengine_manifest.json)):
```json
{
  "archetype": "code_engine",
  "folder_name": "services",
  "ignore_dirs": [".git", "__pycache__", "node_modules", "third_party"],
  "readonly_paths": ["third_party", "legacy"]
}
```

### CLI Commands (`akl-gateway`)
```bash
akl-gateway . discover
akl-gateway ./services help
akl-gateway ./services query_slice query="session token" max_tokens=400
akl-gateway ./services move_module src=auth/token_store.py dst=core/session_store.py dry_run=true
akl-gateway ./services move_module src=auth/token_store.py dst=core/session_store.py dry_run=false
akl-gateway ./services undo
```

### MCP Client Configuration (`akl-mcp`)
See [examples/mcp_client_config.json](examples/mcp_client_config.json):
```json
{
  "mcpServers": {
    "akl-context-engine": {
      "command": "akl-mcp"
    }
  }
}
```

### Python Store API
```python
from akl_engine import AKLStoreV2

store = AKLStoreV2("project_memory.akl.jsonl")
old_id = store.add_invariant("session_ttl<=900s", "src/auth/cache.py", rev=1, author="agent_a")
new_id = store.add_invariant("session_ttl<=600s", "src/auth/cache.py", rev=2, author="agent_a")
store.invalidate(old_id, at_rev=2, superseded_by=new_id)
store.save()

print(store.render_wire_slice(proj="my_app", focus_paths=["src/auth/cache.py"], max_tokens=350))
```

---

## Verification & Invariants

All 16 system invariants are documented in [INVARIANTS.md](INVARIANTS.md) and verified by [tests/test_formal_suite.py](tests/test_formal_suite.py):
```bash
python -m unittest discover -s tests -v
```

License: [MIT](LICENSE). Contribution guidelines: [CONTRIBUTING.md](CONTRIBUTING.md).
