"""Single-Gateway Dispatcher v0.3 for Folder-Scoped Subengines.

Supports 3 archetypes (`code_engine`, `knowledge_engine`, `polyglot_engine`) with
BM25 -> PPR `query_slice`, opt-in `allow_qualified_rewrite`, and an in-memory warm
engine registry used by the persistent 2-tool MCP server (`mcp_server.py`).
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

from akl_engine.code_engine import CodeSubengine
from akl_engine.base import EngineConfig, SubengineError
from akl_engine.knowledge_engine import KnowledgeSubengine
from akl_engine.polyglot_engine import PolyglotSubengine


# In-memory warm engine cache (eliminates re-instantiation in persistent MCP server mode)
_ENGINE_CACHE: dict[tuple[str, str], Any] = {}


def _as_bool(val: Any, default: bool = True) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return default
    s = str(val).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    raise SubengineError(f"Invalid boolean value: {val!r}")


def _as_int(val: Any, default: int) -> int:
    if val is None:
        return default
    try:
        n = int(val)
    except ValueError as exc:
        raise SubengineError(f"Invalid integer value: {val!r}") from exc
    if n < 80:
        raise SubengineError(f"max_tokens must be >= 80, got {n}")
    return n


def _get_engine(root: Path, cfg: EngineConfig) -> Any:
    key = (str(root), cfg.archetype)
    eng = _ENGINE_CACHE.get(key)
    if eng is not None and eng.cfg == cfg:
        return eng
    if cfg.archetype == "code_engine":
        eng = CodeSubengine(root, cfg)
    elif cfg.archetype == "knowledge_engine":
        eng = KnowledgeSubengine(root, cfg)
    elif cfg.archetype == "polyglot_engine":
        eng = PolyglotSubengine(root, cfg)
    else:
        raise SubengineError(f"Unsupported archetype '{cfg.archetype}'")
    _ENGINE_CACHE[key] = eng
    return eng


def discover_subengines(workspace: Path) -> str:
    """List all folders containing a `.subengine.json` manifest in compact AKL."""
    ws = workspace.resolve()
    rows: list[str] = []
    for cfg_file in sorted(ws.rglob(".subengine.json")):
        folder = cfg_file.parent
        cfg = EngineConfig.load(folder)
        rel = folder.relative_to(ws).as_posix()
        rows.append(f"  {rel},{cfg.archetype},{';'.join(cfg.readonly_paths)}")
    lines = [
        f"@subengines root:{ws.name} | count:{len(rows)}",
        f"engines[{len(rows)}]{{folder,archetype,readonly}}:",
    ] + rows
    return "\n".join(lines) + "\n"


def dispatch(folder: str | Path, op: str, **kwargs: Any) -> str:
    """Route a single gateway call to the folder's declared subengine archetype."""
    root = Path(folder).resolve()
    cfg = EngineConfig.load(root)
    eng = _get_engine(root, cfg)

    if cfg.archetype == "code_engine":
        if op == "help":
            return eng.help_akl()
        if op == "backends":
            return eng.op_backends()
        if op == "map":
            return eng.op_map(
                filter_substr=str(kwargs.get("filter", "")),
                focus=str(kwargs.get("focus", "")),
                max_tokens=_as_int(kwargs.get("max_tokens"), 600),
            )
        if op == "slice":
            focus = kwargs.get("focus") or kwargs.get("target") or kwargs.get("path")
            if not focus:
                raise SubengineError("slice requires focus=<pN|path>")
            return eng.op_slice(focus=str(focus), max_tokens=_as_int(kwargs.get("max_tokens"), 400))
        if op == "query_slice":
            q = kwargs.get("query") or kwargs.get("q")
            if not q:
                raise SubengineError("query_slice requires query=<natural_language>")
            return eng.op_query_slice(query=str(q), max_tokens=_as_int(kwargs.get("max_tokens"), 400))
        if op == "deps":
            tgt = kwargs.get("target") or kwargs.get("path")
            if not tgt:
                raise SubengineError("deps requires target=<pN|path> (or path=<pN|path>)")
            return eng.op_deps(target=str(tgt))
        if op == "find_symbol":
            name = kwargs.get("name") or kwargs.get("query")
            if not name:
                raise SubengineError("find_symbol requires name=<substr>")
            return eng.op_find_symbol(name=str(name))
        if op == "move_module":
            return eng.op_move_module(
                src=str(kwargs["src"]),
                dst=str(kwargs["dst"]),
                dry_run=_as_bool(kwargs.get("dry_run"), default=True),
                allow_qualified_rewrite=_as_bool(kwargs.get("allow_qualified_rewrite"), default=False),
            )
        if op == "verify":
            return eng.op_verify()
        if op == "undo":
            return eng.op_undo(force=_as_bool(kwargs.get("force"), default=False))
        raise SubengineError(f"Unknown code_engine op '{op}'. Run op='help'.")

    if cfg.archetype == "knowledge_engine":
        if op == "help":
            return eng.help_akl()
        if op == "map":
            return eng.op_map(
                filter_substr=str(kwargs.get("filter", "")),
                focus=str(kwargs.get("focus", "")),
                max_tokens=_as_int(kwargs.get("max_tokens"), 600),
            )
        if op == "slice":
            focus = kwargs.get("focus") or kwargs.get("target") or kwargs.get("path")
            if not focus:
                raise SubengineError("slice requires focus=<dN|path>")
            return eng.op_slice(focus=str(focus), max_tokens=_as_int(kwargs.get("max_tokens"), 400))
        if op == "query_slice":
            q = kwargs.get("query") or kwargs.get("q")
            if not q:
                raise SubengineError("query_slice requires query=<natural_language>")
            return eng.op_query_slice(query=str(q), max_tokens=_as_int(kwargs.get("max_tokens"), 400))
        if op == "backlinks":
            tgt = kwargs.get("target") or kwargs.get("path")
            if not tgt:
                raise SubengineError("backlinks requires target=<dN|path> (or path=<dN|path>)")
            return eng.op_backlinks(target=str(tgt))
        if op == "find_heading":
            q = kwargs.get("query") or kwargs.get("name")
            if not q:
                raise SubengineError("find_heading requires query=<substr>")
            return eng.op_find_heading(query=str(q))
        if op == "check_links":
            return eng.op_check_links()
        if op == "move_doc":
            return eng.op_move_doc(
                src=str(kwargs["src"]),
                dst=str(kwargs["dst"]),
                dry_run=_as_bool(kwargs.get("dry_run"), default=True),
            )
        if op == "undo":
            return eng.op_undo(force=_as_bool(kwargs.get("force"), default=False))
        raise SubengineError(f"Unknown knowledge_engine op '{op}'. Run op='help'.")

    if cfg.archetype == "polyglot_engine":
        if op == "help":
            return eng.help_akl()
        if op == "map":
            return eng.op_map(
                filter_substr=str(kwargs.get("filter", "")),
                focus=str(kwargs.get("focus", "")),
                max_tokens=_as_int(kwargs.get("max_tokens"), 600),
            )
        if op == "slice":
            focus = kwargs.get("focus") or kwargs.get("target") or kwargs.get("path")
            if not focus:
                raise SubengineError("slice requires focus=<pN|path>")
            return eng.op_slice(focus=str(focus), max_tokens=_as_int(kwargs.get("max_tokens"), 400))
        if op == "query_slice":
            q = kwargs.get("query") or kwargs.get("q")
            if not q:
                raise SubengineError("query_slice requires query=<natural_language>")
            return eng.op_query_slice(query=str(q), max_tokens=_as_int(kwargs.get("max_tokens"), 400))
        if op == "deps":
            tgt = kwargs.get("target") or kwargs.get("path")
            if not tgt:
                raise SubengineError("deps requires target=<pN|path>")
            return eng.op_deps(target=str(tgt))
        raise SubengineError(f"Unknown polyglot_engine op '{op}'. Run op='help'.")

    raise SubengineError(f"Unsupported archetype '{cfg.archetype}'")


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) < 2:
        print(
            "Usage:\n"
            "  akl-gateway <workspace_root> discover\n"
            "  akl-gateway <folder_path> <op> [key=value ...]",
            file=sys.stderr,
        )
        return 2

    target, op = args[0], args[1]
    try:
        if op == "discover":
            print(discover_subengines(Path(target)), end="")
            return 0
        kv: dict[str, str] = {}
        for tok in args[2:]:
            if "=" not in tok:
                raise SubengineError(f"Expected key=value argument, got: {tok!r}")
            k, v = tok.split("=", 1)
            kv[k] = v
        print(dispatch(target, op, **kv), end="")
        return 0
    except (SubengineError, KeyError) as exc:
        print(f"@error {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
