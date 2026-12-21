"""Polyglot Subengine v0.3 (`polyglot_engine` archetype).

Indexes multi-language repos (`.py`, `.sv`, `.v`, `.ts`, `.tsx`, `.js`, `.c`, `.cpp`, `.h`, `.hpp`)
using IncrementalSQLiteCache + Okapi BM25 natural-language seed discovery + Personalized PageRank
token-clamped AKL slicing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from akl_engine.base import (
    EngineConfig,
    IncrementalSQLiteCache,
    SubengineError,
    approx_tokens,
    iter_managed_files,
    personalized_pagerank,
)
from akl_engine.search import bm25_rank_docs, parse_polyglot_file, tree_sitter_available


POLYGLOT_EXTS = {".py", ".sv", ".v", ".svh", ".ts", ".tsx", ".js", ".jsx", ".c", ".cpp", ".cc", ".h", ".hpp"}


class PolyglotSubengine:
    """Multi-language structural subengine speaking AKL v0.2 with BM25 -> PPR slicing."""

    def __init__(self, root: Path, cfg: EngineConfig) -> None:
        self.root = root.resolve()
        self.cfg = cfg
        self.cache = IncrementalSQLiteCache(self.root, namespace="polyglot")

    def _scan(self) -> dict[str, Any]:
        files = iter_managed_files(self.root, self.cfg, POLYGLOT_EXTS)
        parsed_map, cache_stats = self.cache.sync_parse(files, parse_polyglot_file)

        # Build lookup maps from module/file stems and defined module names -> rel path
        stem_to_rel: dict[str, str] = {}
        name_to_rel: dict[str, str] = {}
        sym_to_rel: dict[str, str] = {}
        for rel, info in parsed_map.items():
            p = Path(rel)
            stem_to_rel[p.stem] = rel
            name_to_rel[p.name] = rel
            if rel.endswith(".py"):
                name_to_rel[rel[:-3].replace("/", ".")] = rel
            for s in info["sigs"]:
                if s.startswith("module "):
                    sym_to_rel[s.split(" ", 1)[1]] = rel

        nodes: dict[str, dict[str, Any]] = {}
        for idx, rel in enumerate(sorted(parsed_map.keys()), start=1):
            info = parsed_map[rel]
            resolved_deps: list[str] = []
            for dep in info["raw_deps"]:
                # Resolve relative TS/JS imports (`./foo`, `../bar/baz`)
                if dep.startswith("."):
                    cand_base = (Path(rel).parent / dep).as_posix()
                    for ext in (".ts", ".tsx", ".js", ".jsx", "/index.ts"):
                        norm = Path(cand_base + ext).as_posix()
                        # Resolve `..` cleanly
                        try:
                            full = (self.root / norm).resolve().relative_to(self.root).as_posix()
                        except ValueError:
                            continue
                        if full in parsed_map:
                            resolved_deps.append(full)
                            break
                    continue
                # Resolve exact filename, Python module, SV instantiated module, or header stem
                dep_name = Path(dep).name
                dep_stem = Path(dep).stem
                target = (
                    name_to_rel.get(dep)
                    or sym_to_rel.get(dep)
                    or name_to_rel.get(dep_name)
                    or stem_to_rel.get(dep_stem)
                )
                if target and target != rel:
                    resolved_deps.append(target)

            nodes[rel] = {
                "handle": f"p{idx}",
                "rel": rel,
                "lang": info["lang"],
                "loc": info["loc"],
                "sigs": info["sigs"],
                "deps": sorted(set(resolved_deps)),
                "search_text": info["search_text"],
            }

        callers: dict[str, list[str]] = {rel: [] for rel in nodes}
        for rel, info in nodes.items():
            for d in info["deps"]:
                if d in callers:
                    callers[d].append(rel)

        return {"nodes": nodes, "callers": callers, "cache_stats": cache_stats}

    def _resolve(self, ref: str, scan: dict[str, Any]) -> str:
        for rel, info in scan["nodes"].items():
            if ref == info["handle"] or ref == rel:
                return rel
        raise SubengineError(f"Unknown file reference '{ref}' in {self.cfg.folder_name}")

    def help_akl(self) -> str:
        ts_flag = "tree_sitter" if tree_sitter_available() else "lexical_ast"
        return (
            f"@subengine polyglot_engine v0.3 | folder:{self.cfg.folder_name} | parser:{ts_flag}\n"
            "#ops\n"
            "map [filter=substr] [focus=pN|path] [max_tokens=600] -> PPR-ranked polyglot AKL map\n"
            "slice focus=<pN|path> [max_tokens=400] -> focused PPR neighborhood slice\n"
            "query_slice query=<natural_lang> [max_tokens=400] -> BM25 seed discovery -> PPR AKL slice\n"
            "deps target=<pN|path> -> incoming & outgoing cross-file deps\n"
        )

    def op_map(
        self,
        filter_substr: str = "",
        focus: str = "",
        max_tokens: int = 600,
        _scan: dict[str, Any] | None = None,
    ) -> str:
        scan = _scan if _scan is not None else self._scan()
        nodes = scan["nodes"]
        candidates = [rel for rel in nodes if (not filter_substr or filter_substr in rel)]
        edges = [(rel, d) for rel in candidates for d in nodes[rel]["deps"] if d in nodes]

        seeds: set[str] = set()
        if focus:
            for tok in focus.split(","):
                tok = tok.strip()
                if tok:
                    seeds.add(self._resolve(tok, scan))

        scores = personalized_pagerank(candidates, edges, seeds=seeds)
        ranked_cand = [r for r in candidates if scores.get(r, 0.0) > 0.0] if seeds else candidates
        ranked = sorted(ranked_cand, key=lambda r: (-scores.get(r, 0.0), r))

        chosen: list[str] = []
        used = 32
        for rel in ranked:
            n = nodes[rel]
            est = approx_tokens(f"{n['handle']}={n['rel']} [{n['lang']},{n['loc']}L]")
            if n["sigs"]:
                est += approx_tokens(f"{n['handle']}: {'; '.join(n['sigs'][:6])}")
            if chosen and used + est > max_tokens - 60:
                break
            chosen.append(rel)
            used += est

        chosen_set = set(chosen)
        cs = scan["cache_stats"]
        lines = [
            f"@akl v0.3 | engine:polyglot | folder:{self.cfg.folder_name} | shown:{len(chosen)}/{len(nodes)} "
            f"| budget:{max_tokens} | cache:{cs['cache_hits']}h/{cs['cache_misses']}m",
            "#sym",
        ]
        for rel in chosen:
            n = nodes[rel]
            lines.append(f"{n['handle']}={n['rel']} [{n['lang']},{n['loc']}L]")

        sig_lines = [
            f"{nodes[rel]['handle']}: {'; '.join(nodes[rel]['sigs'][:6])}"
            for rel in chosen
            if nodes[rel]["sigs"]
        ]
        if sig_lines:
            lines.append("#sig")
            lines.extend(sig_lines)

        flow_lines = []
        for rel in chosen:
            for d in nodes[rel]["deps"]:
                if d in chosen_set:
                    fl = f"{nodes[rel]['handle']} -> {nodes[d]['handle']}"
                    if used + approx_tokens(fl) <= max_tokens - 18:
                        flow_lines.append(fl)
                        used += approx_tokens(fl)
        if flow_lines:
            lines.append("#flow")
            lines.extend(flow_lines)

        if len(chosen) < len(nodes):
            lines.append(f"@truncated shown:{len(chosen)}/{len(nodes)} | budget:{max_tokens}")
        return "\n".join(lines) + "\n"

    def op_slice(self, focus: str, max_tokens: int = 400) -> str:
        return self.op_map(filter_substr="", focus=focus, max_tokens=max_tokens)

    def op_query_slice(self, query: str, max_tokens: int = 400) -> str:
        """Single-scan LocAgent-style BM25 cold-start seed finder -> PPR AKL slice."""
        scan = self._scan()
        corpus = {rel: info["search_text"] for rel, info in scan["nodes"].items()}
        hits = bm25_rank_docs(query, corpus, top_k=3)
        if not hits:
            return f"@query_slice query:{query!r} | seeds:0\n"
        seed_csv = ",".join(rel for rel, _ in hits)
        seed_handles = ",".join(f"{scan['nodes'][rel]['handle']}({sc})" for rel, sc in hits)
        sliced = self.op_map(focus=seed_csv, max_tokens=max_tokens, _scan=scan)
        return f"@seeds bm25:{seed_handles}\n{sliced}"

    def op_deps(self, target: str) -> str:
        scan = self._scan()
        rel = self._resolve(target, scan)
        n = scan["nodes"][rel]
        inc = scan["callers"][rel]
        return (
            f"@deps target:{n['handle']}={rel} [{n['lang']},{n['loc']}L]\n"
            f"sigs: {'; '.join(n['sigs']) or 'none'}\n"
            f"depends_on({len(n['deps'])}): {', '.join(n['deps']) or 'none'}\n"
            f"depended_by({len(inc)}): {', '.join(inc) or 'none'}\n"
        )
