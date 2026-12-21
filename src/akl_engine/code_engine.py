"""Hardened Code Subengine v0.2 (Python AST + WAL SQLite Cache + PPR Slicing +
Fail-Closed Import Rewriter + FolderLock + Write-Ahead Hash-Checked Undo).
"""

from __future__ import annotations

import ast
from pathlib import Path
import shutil
from typing import Any

from akl_engine.base import (
    EngineConfig,
    FolderLock,
    IncrementalSQLiteCache,
    SubengineError,
    UndoJournal,
    approx_tokens,
    check_writable,
    iter_managed_files,
    personalized_pagerank,
    resolve_safe_path,
    sha256_file,
)
from akl_engine.search import bm25_rank_docs
from akl_engine.refactor import detect_backends, rewrite_qualified_attrs_safe


def _path_to_module(rel_posix: str) -> str:
    no_ext = rel_posix[:-3] if rel_posix.endswith(".py") else rel_posix
    if no_ext.endswith("/__init__"):
        no_ext = no_ext[:-9]
    return no_ext.replace("/", ".")


def _resolve_relative_module(file_rel: str, level: int, module: str | None) -> str | None:
    cur_mod = _path_to_module(file_rel)
    parts = cur_mod.split(".")
    pkg_parts = parts if file_rel.endswith("/__init__.py") else parts[:-1]
    drop = level - 1
    if drop > len(pkg_parts):
        return None
    base = pkg_parts[: len(pkg_parts) - drop] if drop > 0 else pkg_parts
    if module:
        return ".".join(base + module.split(".")) if base else module
    return ".".join(base) if base else None


def _format_arg_list(args: ast.arguments) -> str:
    return ",".join(a.arg for a in args.args if a.arg != "self")


def _extract_attr_chain(node: ast.AST) -> str | None:
    """Extract dotted name from `a.b.c` AST Attribute/Name chain."""
    parts: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


def _find_qualified_attr_usages(tree: ast.AST, dotted_mod: str) -> list[int]:
    """Return line numbers where `dotted_mod.<attr>` appears as an AST Attribute chain."""
    prefix = dotted_mod + "."
    hits: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            chain = _extract_attr_chain(node)
            if chain and (chain == dotted_mod or chain.startswith(prefix)):
                hits.add(node.lineno)
    return sorted(hits)


def _trailing_comment(raw_line: str) -> str:
    """Extract trailing `# ...` comment from a single-line import statement if present."""
    if "#" not in raw_line:
        return ""
    idx = raw_line.index("#")
    return "  " + raw_line[idx:].rstrip("\r\n")


def _parse_python_file(path: Path, rel: str) -> dict[str, Any]:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=rel)
    sigs: list[str] = []
    raw_imports: list[str] = []

    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            ret = f"->{ast.unparse(node.returns)}" if node.returns else ""
            sigs.append(f"{node.name}({_format_arg_list(node.args)}){ret}")
        elif isinstance(node, ast.ClassDef):
            methods = [
                n.name for n in node.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("__")
            ]
            sigs.append(f"class {node.name}({','.join(methods)})")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                raw_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                resolved = _resolve_relative_module(rel, node.level, node.module)
                if resolved:
                    if node.module:
                        raw_imports.append(resolved)
                    else:
                        for alias in node.names:
                            raw_imports.append(f"{resolved}.{alias.name}")
            elif node.module:
                raw_imports.append(node.module)

    return {
        "rel": rel,
        "module": _path_to_module(rel),
        "loc": len(src.splitlines()),
        "sigs": sigs,
        "raw_imports": sorted(set(raw_imports)),
    }


def _rewrite_python_file_imports(
    src_text: str,
    file_rel: str,
    old_mod: str,
    new_mod: str,
    *,
    is_moved_file: bool = False,
    allow_qualified_rewrite: bool = False,
) -> tuple[str, int, list[tuple[int, str]], list[str]]:
    """Fail-closed, formatting-preserving AST-span import rewriter.

    Returns (updated_text, edit_count, string_ref_warnings, hard_blockers).
    When `allow_qualified_rewrite=True`, delegates unaliased `import old.mod` +
    `old.mod.<attr>` body calls to the shadow-checked qualified-attribute rewriter.
    """
    tree = ast.parse(src_text, filename=file_rel)
    lines = src_text.splitlines(keepends=True)
    edits: list[tuple[int, int, str]] = []
    string_warns: list[tuple[int, str]] = []
    blockers: list[str] = []
    needs_qual_rewrite = False

    def format_aliases(aliases: list[ast.alias]) -> str:
        return ", ".join(f"{a.name} as {a.asname}" if a.asname else a.name for a in aliases)

    def check_semicolon_safety(start_ln: int, end_ln: int) -> bool:
        for ln in range(start_ln, end_ln + 1):
            code_part = lines[ln - 1].split("#", 1)[0]
            if ";" in code_part:
                blockers.append(
                    f"SEMICOLON_IMPORT {file_rel}:L{ln} (split semicolon-chained import before moving)"
                )
                return False
        return True

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            changed = False
            new_names: list[ast.alias] = []
            for a in node.names:
                if a.name == old_mod:
                    if a.asname is None:
                        q_lines = _find_qualified_attr_usages(tree, old_mod)
                        if q_lines:
                            if allow_qualified_rewrite:
                                needs_qual_rewrite = True
                            else:
                                blockers.append(
                                    f"QUALIFIED_ATTR {file_rel}:L{q_lines[0]} "
                                    f"(unaliased 'import {old_mod}' used as '{old_mod}.*' in body; "
                                    f"pass allow_qualified_rewrite=true)"
                                )
                    new_names.append(ast.alias(name=new_mod, asname=a.asname))
                    changed = True
                else:
                    new_names.append(a)
            if changed:
                end_ln = node.end_lineno or node.lineno
                if check_semicolon_safety(node.lineno, end_ln):
                    indent = " " * node.col_offset
                    comment = _trailing_comment(lines[node.lineno - 1]) if end_ln == node.lineno else ""
                    repl = f"{indent}import {format_aliases(new_names)}{comment}\n"
                    edits.append((node.lineno, end_ln, repl))

        elif isinstance(node, ast.ImportFrom):
            indent = " " * node.col_offset
            end_ln = node.end_lineno or node.lineno
            comment = _trailing_comment(lines[node.lineno - 1]) if end_ln == node.lineno else ""

            if node.level and node.level > 0:
                resolved_base = _resolve_relative_module(file_rel, node.level, node.module)
                if not resolved_base:
                    continue
                if node.module:
                    if resolved_base == old_mod:
                        if check_semicolon_safety(node.lineno, end_ln):
                            repl = f"{indent}from {new_mod} import {format_aliases(node.names)}{comment}\n"
                            edits.append((node.lineno, end_ln, repl))
                    elif is_moved_file:
                        if check_semicolon_safety(node.lineno, end_ln):
                            repl = f"{indent}from {resolved_base} import {format_aliases(node.names)}{comment}\n"
                            edits.append((node.lineno, end_ln, repl))
                else:
                    old_leaf = old_mod.split(".")[-1]
                    hit_aliases = [
                        a for a in node.names if f"{resolved_base}.{a.name}" == old_mod
                    ]
                    other_aliases = [a for a in node.names if a not in hit_aliases]
                    if hit_aliases and check_semicolon_safety(node.lineno, end_ln):
                        parts_out = []
                        if other_aliases:
                            prefix_mod = resolved_base if is_moved_file else ("." * node.level)
                            parts_out.append(
                                f"{indent}from {prefix_mod} import {format_aliases(other_aliases)}\n"
                            )
                        new_pkg, new_leaf = (new_mod.rsplit(".", 1) if "." in new_mod else ("", new_mod))
                        for ha in hit_aliases:
                            as_name = ha.asname or (old_leaf if new_leaf != old_leaf else None)
                            alias_str = f"{new_leaf} as {as_name}" if as_name else new_leaf
                            if new_pkg:
                                parts_out.append(f"{indent}from {new_pkg} import {alias_str}{comment}\n")
                            else:
                                parts_out.append(f"{indent}import {alias_str}{comment}\n")
                        edits.append((node.lineno, end_ln, "".join(parts_out)))
                    elif is_moved_file and check_semicolon_safety(node.lineno, end_ln):
                        repl = f"{indent}from {resolved_base} import {format_aliases(node.names)}{comment}\n"
                        edits.append((node.lineno, end_ln, repl))
            elif node.module == old_mod and check_semicolon_safety(node.lineno, end_ln):
                repl = f"{indent}from {new_mod} import {format_aliases(node.names)}{comment}\n"
                edits.append((node.lineno, end_ln, repl))

        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            if old_mod in val and not (val.startswith("Module ") and val.endswith(".py.")):
                snippet = val if len(val) <= 64 else val[:61] + "..."
                string_warns.append((node.lineno, snippet))

    if not edits or blockers:
        return src_text, len(edits), string_warns, blockers

    edits.sort(key=lambda e: e[0], reverse=True)
    for start_ln, end_ln, repl in edits:
        lines[start_ln - 1 : end_ln] = [repl]
    updated_text = "".join(lines)
    total_edits = len(edits)

    if needs_qual_rewrite:
        updated_text, q_cnt, q_blockers = rewrite_qualified_attrs_safe(updated_text, old_mod, new_mod)
        if q_blockers:
            return src_text, total_edits, string_warns, q_blockers
        total_edits += q_cnt

    return updated_text, total_edits, string_warns, blockers


class CodeSubengine:
    """Hardened deterministic subengine v0.2 for Python source folders."""

    def __init__(self, root: Path, cfg: EngineConfig) -> None:
        self.root = root.resolve()
        self.cfg = cfg
        self.journal = UndoJournal(self.root)
        self.cache = IncrementalSQLiteCache(self.root, namespace="code_py")

    def _scan(self) -> dict[str, Any]:
        files = iter_managed_files(self.root, self.cfg, {".py"})
        parsed_map, cache_stats = self.cache.sync_parse(files, _parse_python_file)

        mod_to_rel = {info["module"]: rel for rel, info in parsed_map.items()}
        modules: dict[str, dict[str, Any]] = {}
        for idx, rel in enumerate(sorted(parsed_map.keys()), start=1):
            info = parsed_map[rel]
            internal_imps = sorted(m for m in info["raw_imports"] if m in mod_to_rel)
            modules[rel] = {
                "handle": f"p{idx}",
                "rel": rel,
                "module": info["module"],
                "loc": info["loc"],
                "sigs": info["sigs"],
                "imports": internal_imps,
                "raw_imports": info["raw_imports"],
            }

        callers: dict[str, list[str]] = {rel: [] for rel in modules}
        for rel, info in modules.items():
            for imp_mod in info["imports"]:
                target_rel = mod_to_rel.get(imp_mod)
                if target_rel and target_rel in callers:
                    callers[target_rel].append(rel)

        return {
            "modules": modules,
            "mod_to_rel": mod_to_rel,
            "callers": callers,
            "cache_stats": cache_stats,
        }

    def _resolve_handle_or_path(self, ref: str, scan: dict[str, Any]) -> str:
        for rel, info in scan["modules"].items():
            if ref == info["handle"] or ref == rel or ref == info["module"]:
                return rel
        raise SubengineError(f"Unknown module reference '{ref}' in {self.cfg.folder_name}")

    def help_akl(self) -> str:
        return (
            f"@subengine code_engine v0.2 | folder:{self.cfg.folder_name}\n"
            "#ops\n"
            "map [filter=substr] [focus=pN|path] [max_tokens=600] -> PPR-ranked budget-capped AKL map\n"
            "slice focus=<pN|path> [max_tokens=400] -> focused PPR neighborhood slice\n"
            "deps target=<pN|path> -> callers + callees of module\n"
            "find_symbol name=<substr> -> exact file+signature matches\n"
            "move_module src=<pN|path> dst=<rel_path> [dry_run=true|false] -> fail-closed atomic move\n"
            "verify -> check AST parse & internal import integrity\n"
            "undo [force=false|true] -> hash-checked byte-identical rollback\n"
        )

    def op_map(
        self,
        filter_substr: str = "",
        focus: str = "",
        max_tokens: int = 600,
        _scan: dict[str, Any] | None = None,
    ) -> str:
        scan = _scan if _scan is not None else self._scan()
        mods = scan["modules"]
        candidates = [rel for rel in mods if (not filter_substr or filter_substr in rel)]
        edges: list[tuple[str, str]] = []
        for rel in candidates:
            for imp_mod in mods[rel]["imports"]:
                dst_rel = scan["mod_to_rel"].get(imp_mod)
                if dst_rel and dst_rel in mods:
                    edges.append((rel, dst_rel))

        seeds: set[str] = set()
        if focus:
            for f_tok in focus.split(","):
                f_tok = f_tok.strip()
                if f_tok:
                    seeds.add(self._resolve_handle_or_path(f_tok, scan))

        scores = personalized_pagerank(candidates, edges, seeds=seeds)
        ranked = sorted(candidates, key=lambda r: (-scores.get(r, 0.0), r))

        chosen: list[str] = []
        used = 30
        for rel in ranked:
            m = mods[rel]
            est = approx_tokens(f"{m['handle']}={m['rel']} ({m['loc']}L)")
            if m["sigs"]:
                est += approx_tokens(f"{m['handle']}: {'; '.join(m['sigs'])}")
            if chosen and used + est > max_tokens - 60:
                break
            chosen.append(rel)
            used += est

        chosen_set = set(chosen)
        cs = scan["cache_stats"]
        lines = [
            f"@akl v0.2 | engine:code | folder:{self.cfg.folder_name} | shown:{len(chosen)}/{len(mods)} "
            f"| budget:{max_tokens} | cache:{cs['cache_hits']}h/{cs['cache_misses']}m",
            "#sym",
        ]
        for rel in chosen:
            m = mods[rel]
            lines.append(f"{m['handle']}={m['rel']} ({m['loc']}L)")

        sig_lines = [
            f"{mods[rel]['handle']}: {'; '.join(mods[rel]['sigs'])}"
            for rel in chosen
            if mods[rel]["sigs"]
        ]
        if sig_lines:
            lines.append("#sig")
            lines.extend(sig_lines)

        flow_lines: list[str] = []
        for rel in chosen:
            m = mods[rel]
            for imp_mod in m["imports"]:
                dst_rel = scan["mod_to_rel"].get(imp_mod)
                if dst_rel and dst_rel in chosen_set:
                    fl_str = f"{m['handle']} -> {mods[dst_rel]['handle']}"
                    if used + approx_tokens(fl_str) <= max_tokens - 18:
                        flow_lines.append(fl_str)
                        used += approx_tokens(fl_str)
        if flow_lines:
            lines.append("#flow")
            lines.extend(flow_lines)

        if len(chosen) < len(mods):
            lines.append(
                f"@truncated shown:{len(chosen)}/{len(mods)} | budget:{max_tokens} (pass filter= or focus=)"
            )
        return "\n".join(lines) + "\n"

    def op_slice(self, focus: str, max_tokens: int = 400) -> str:
        return self.op_map(filter_substr="", focus=focus, max_tokens=max_tokens)

    def op_query_slice(self, query: str, max_tokens: int = 400) -> str:
        """Single-scan BM25 natural-language seed discovery -> Personalized PageRank AKL slice."""
        scan = self._scan()
        corpus = {
            rel: f"{rel} {' '.join(info['sigs'])}" for rel, info in scan["modules"].items()
        }
        hits = bm25_rank_docs(query, corpus, top_k=3)
        if not hits:
            return f"@query_slice query:{query!r} | seeds:0\n"
        seed_csv = ",".join(rel for rel, _ in hits)
        seed_handles = ",".join(f"{scan['modules'][rel]['handle']}({sc})" for rel, sc in hits)
        return f"@seeds bm25:{seed_handles}\n" + self.op_map(
            focus=seed_csv, max_tokens=max_tokens, _scan=scan
        )

    def op_backends(self) -> str:
        b = detect_backends()
        return "@backends " + " | ".join(f"{k}:{str(v).lower()}" for k, v in b.items()) + "\n"

    def op_deps(self, target: str) -> str:
        scan = self._scan()
        rel = self._resolve_handle_or_path(target, scan)
        info = scan["modules"][rel]
        callers = scan["callers"][rel]
        callees = [scan["mod_to_rel"][m] for m in info["imports"] if m in scan["mod_to_rel"]]
        lines = [
            f"@deps target:{info['handle']}={rel} | loc:{info['loc']}",
            f"sigs: {'; '.join(info['sigs']) or 'none'}",
            f"imports({len(callees)}): {', '.join(callees) or 'none'}",
            f"imported_by({len(callers)}): {', '.join(callers) or 'none'}",
        ]
        return "\n".join(lines) + "\n"

    def op_find_symbol(self, name: str) -> str:
        scan = self._scan()
        hits = []
        for rel, info in scan["modules"].items():
            for s in info["sigs"]:
                if name.lower() in s.lower():
                    hits.append(f"{info['handle']}={rel} | {s}")
        return "\n".join([f"@find_symbol query:{name} | hits:{len(hits)}"] + hits) + "\n"

    def op_verify(self) -> str:
        files = iter_managed_files(self.root, self.cfg, {".py"})
        mod_set = {_path_to_module(f.relative_to(self.root).as_posix()) for f in files}
        top_pkgs = {m.split(".")[0] for m in mod_set if "." in m}
        broken: list[str] = []
        for f in files:
            rel = f.relative_to(self.root).as_posix()
            try:
                info = _parse_python_file(f, rel)
            except SyntaxError as exc:
                broken.append(f"SYNTAX {rel}:{exc.lineno}")
                continue
            for imp_mod in info["raw_imports"]:
                if imp_mod.split(".")[0] in top_pkgs and imp_mod not in mod_set:
                    broken.append(f"BROKEN_IMPORT {rel} -> {imp_mod}")
        status = "true" if not broken else "false"
        return "\n".join(
            [f"@verify engine:code | ok:{status} | files:{len(files)} | broken:{len(broken)}"] + broken
        ) + "\n"

    def op_move_module(
        self,
        src: str,
        dst: str,
        dry_run: bool = True,
        allow_qualified_rewrite: bool = False,
    ) -> str:
        scan = self._scan()
        src_rel = self._resolve_handle_or_path(src, scan)
        src_path = check_writable(self.root, src_rel, self.cfg)
        dst_path = check_writable(self.root, dst, self.cfg)
        dst_rel = dst_path.relative_to(self.root).as_posix()

        if src_path.name == "__init__.py" or dst_path.name == "__init__.py":
            raise SubengineError("Cannot move package marker '__init__.py' with move_module")
        if not dst_rel.endswith(".py"):
            raise SubengineError("Destination must be a .py file")
        if dst_path.exists():
            raise SubengineError(f"Destination already exists: '{dst_rel}'")

        old_mod = _path_to_module(src_rel)
        new_mod = _path_to_module(dst_rel)

        rewrites: dict[str, tuple[str, str, int]] = {}
        all_warnings: list[str] = []
        all_blockers: list[str] = []

        for f in iter_managed_files(self.root, self.cfg, {".py"}):
            rel = f.relative_to(self.root).as_posix()
            orig = f.read_text(encoding="utf-8")
            is_moved = rel == src_rel
            updated, cnt, warns, blockers = _rewrite_python_file_imports(
                orig,
                rel,
                old_mod,
                new_mod,
                is_moved_file=is_moved,
                allow_qualified_rewrite=allow_qualified_rewrite,
            )
            all_blockers.extend(blockers)
            if cnt > 0:
                rewrites[rel] = (orig, updated, cnt)
            for ln, snip in warns:
                all_warnings.append(f"@warn string_ref: {rel}:L{ln} | {snip}")

        if all_blockers:
            raise SubengineError(
                "Unsafe move blocked (fail-closed): " + "; ".join(all_blockers)
            )

        if dry_run:
            lines = [
                f"@plan op:move_module | dry_run:true | ok:true | ref_files:{len(rewrites)} | warnings:{len(all_warnings)}",
                f"move: {src_rel} -> {dst_rel} ({old_mod} -> {new_mod})",
            ]
            for r_rel, (_, _, cnt) in sorted(rewrites.items()):
                tag = "rewrite_self" if r_rel == src_rel else "rewrite"
                lines.append(f"{tag}: {r_rel} ({cnt} import)")
            lines.extend(all_warnings)
            return "\n".join(lines) + "\n"

        with FolderLock(self.root):
            # Compute which package __init__.py stubs will need creation BEFORE mutating
            created_files: list[str] = []
            cur_dir = dst_path.parent
            while cur_dir != self.root:
                init_file = cur_dir / "__init__.py"
                if not init_file.exists():
                    created_files.append(init_file.relative_to(self.root).as_posix())
                cur_dir = cur_dir.parent

            before_map = {r_rel: orig for r_rel, (orig, _, _) in rewrites.items()}
            # Write-Ahead Journal BEFORE touching disk
            tx_id = self.journal.begin_tx(
                "move_module", (src_rel, dst_rel), before_map, created_files=created_files
            )
            try:
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                for rel_stub in created_files:
                    resolve_safe_path(self.root, rel_stub).write_text("", encoding="utf-8")
                shutil.move(str(src_path), str(dst_path))
                for r_rel, (_, updated, _) in rewrites.items():
                    target_disk = dst_path if r_rel == src_rel else resolve_safe_path(self.root, r_rel)
                    target_disk.write_text(updated, encoding="utf-8")

                # Record post-move SHA-256 hashes for intervening-edit protection on undo
                post_hashes: dict[str, str] = {dst_rel: sha256_file(dst_path)}
                for r_rel in rewrites:
                    if r_rel != src_rel:
                        post_hashes[r_rel] = sha256_file(resolve_safe_path(self.root, r_rel))
                self.journal.commit_tx(tx_id, post_hashes)
            except Exception:
                self.journal.abort_tx(tx_id)
                raise

        verify_out = self.op_verify().splitlines()[0]
        warn_suffix = "\n" + "\n".join(all_warnings) if all_warnings else ""
        return (
            f"@applied op:move_module | tx:{tx_id} | moved:{src_rel}->{dst_rel} "
            f"| rewrote_files:{len(rewrites)} | created_stubs:{len(created_files)}\n"
            f"{verify_out}{warn_suffix}\n"
        )

    def op_undo(self, force: bool = False) -> str:
        with FolderLock(self.root):
            res = self.journal.undo_last(force=force)
        verify_out = self.op_verify().splitlines()[0]
        return (
            f"@undo tx:{res['undone_tx']} | restored:{res['restored']} "
            f"| reverted_files:{res['reverted_files']} | removed_stubs:{res['removed_created']}\n"
            f"{verify_out}\n"
        )
