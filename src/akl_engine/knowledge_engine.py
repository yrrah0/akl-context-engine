"""Hardened Knowledge/Research Subengine v0.2:
  - Code-fence & inline-backtick aware Markdown link scanner/rewriter (zero false positives)
  - WAL SQLite incremental cache + PPR token-budgeted slicing
  - FolderLock + Write-Ahead Hash-Checked UndoJournal
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
from typing import Any, Callable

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


MD_LINK_RE = re.compile(r"(\[[^\]]+\]\()([^)#\s]+)(#[^)\s]*)?(\))")
INLINE_CODE_RE = re.compile(r"`[^`]*`")
FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")


def _rel_posix(from_dir: Path, to_file: Path) -> str:
    return Path(os.path.relpath(to_file, start=from_dir)).as_posix()


def _transform_non_code_line(line: str, fn: Callable[[str], str]) -> str:
    """Apply `fn` strictly to segments outside inline backtick spans."""
    out: list[str] = []
    last = 0
    for m in INLINE_CODE_RE.finditer(line):
        if m.start() > last:
            out.append(fn(line[last : m.start()]))
        out.append(m.group(0))  # preserve inline code byte-for-byte
        last = m.end()
    if last < len(line):
        out.append(fn(line[last:]))
    return "".join(out)


def _rewrite_md_outside_code(text: str, link_repl: Callable[[re.Match[str]], str]) -> str:
    """Rewrite Markdown links strictly outside fenced code blocks (``` / ~~~) and inline backticks."""
    out_lines: list[str] = []
    in_fence_char: str | None = None
    in_fence_len = 0

    for line in text.splitlines(keepends=True):
        mf = FENCE_RE.match(line)
        if mf:
            marker = mf.group(1)
            if in_fence_char is None:
                in_fence_char = marker[0]
                in_fence_len = len(marker)
            elif marker[0] == in_fence_char and len(marker) >= in_fence_len:
                in_fence_char = None
                in_fence_len = 0
            out_lines.append(line)
            continue

        if in_fence_char is not None:
            out_lines.append(line)
        else:
            out_lines.append(_transform_non_code_line(line, lambda seg: MD_LINK_RE.sub(link_repl, seg)))

    return "".join(out_lines)


def _parse_markdown_file(path: Path, rel: str) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    title = ""
    h2s: list[str] = []
    raw_links: list[str] = []

    in_fence_char: str | None = None
    in_fence_len = 0

    for line in text.splitlines():
        mf = FENCE_RE.match(line)
        if mf:
            marker = mf.group(1)
            if in_fence_char is None:
                in_fence_char = marker[0]
                in_fence_len = len(marker)
            elif marker[0] == in_fence_char and len(marker) >= in_fence_len:
                in_fence_char = None
                in_fence_len = 0
            continue
        if in_fence_char is not None:
            continue

        if line.startswith("# ") and not title:
            title = line[2:].strip()
        elif line.startswith("## "):
            h2s.append(line[3:].strip())

        def collect(seg: str) -> str:
            for m in MD_LINK_RE.finditer(seg):
                raw_target = m.group(2)
                if not raw_target.startswith(("http://", "https://", "mailto:", "file://")):
                    raw_links.append(raw_target)
            return seg

        _transform_non_code_line(line, collect)

    return {
        "rel": rel,
        "title": title or path.stem,
        "h2s": h2s,
        "raw_links": raw_links,
        "lines": len(text.splitlines()),
    }


class KnowledgeSubengine:
    """Hardened deterministic subengine v0.2 for Markdown research/spec folders."""

    def __init__(self, root: Path, cfg: EngineConfig) -> None:
        self.root = root.resolve()
        self.cfg = cfg
        self.journal = UndoJournal(self.root)
        self.cache = IncrementalSQLiteCache(self.root, namespace="knowledge_md")

    def _scan(self) -> dict[str, Any]:
        files = iter_managed_files(self.root, self.cfg, {".md"})
        parsed_map, cache_stats = self.cache.sync_parse(files, _parse_markdown_file)

        docs: dict[str, dict[str, Any]] = {}
        backlinks: dict[str, list[str]] = {rel: [] for rel in parsed_map}
        broken: list[str] = []

        for idx, rel in enumerate(sorted(parsed_map.keys()), start=1):
            info = parsed_map[rel]
            f_path = self.root / rel
            resolved_links: list[str] = []
            for raw_target in info["raw_links"]:
                resolved = (f_path.parent / raw_target).resolve()
                try:
                    t_rel = resolved.relative_to(self.root).as_posix()
                except ValueError:
                    # Legitimate sibling links (e.g. ../project/...) are valid if target exists on disk
                    if not resolved.exists():
                        broken.append(f"BROKEN_EXT {rel} -> {raw_target}")
                    continue
                if resolved.exists():
                    resolved_links.append(t_rel)
                else:
                    broken.append(f"BROKEN {rel} -> {raw_target}")

            docs[rel] = {
                "handle": f"d{idx}",
                "rel": rel,
                "title": info["title"],
                "h2s": info["h2s"],
                "links": sorted(set(resolved_links)),
                "lines": info["lines"],
            }

        for rel, info in docs.items():
            for tgt in info["links"]:
                if tgt in backlinks:
                    backlinks[tgt].append(rel)

        return {
            "docs": docs,
            "backlinks": backlinks,
            "broken": broken,
            "cache_stats": cache_stats,
        }

    def _resolve_doc(self, ref: str, scan: dict[str, Any]) -> str:
        for rel, info in scan["docs"].items():
            if ref == info["handle"] or ref == rel:
                return rel
        raise SubengineError(f"Unknown document reference '{ref}' in {self.cfg.folder_name}")

    def help_akl(self) -> str:
        return (
            f"@subengine knowledge_engine v0.2 | folder:{self.cfg.folder_name}\n"
            "#ops\n"
            "map [filter=substr] [focus=dN|path] [max_tokens=600] -> PPR-ranked budget-capped AKL doc index\n"
            "slice focus=<dN|path> [max_tokens=400] -> focused PPR neighborhood slice\n"
            "backlinks target=<dN|path> -> incoming & outgoing links\n"
            "find_heading query=<substr> -> docs/sections matching query\n"
            "check_links -> code-fence-aware broken-link audit\n"
            "move_doc src=<dN|path> dst=<rel_path> [dry_run=true|false] -> atomic move+bidirectional link rewrite\n"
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
        docs = scan["docs"]
        candidates = [rel for rel in docs if (not filter_substr or filter_substr in rel)]
        edges = [
            (rel, tgt)
            for rel in candidates
            for tgt in docs[rel]["links"]
            if tgt in docs
        ]
        seeds: set[str] = set()
        if focus:
            for f_tok in focus.split(","):
                f_tok = f_tok.strip()
                if f_tok:
                    seeds.add(self._resolve_doc(f_tok, scan))

        scores = personalized_pagerank(candidates, edges, seeds=seeds)
        ranked = sorted(candidates, key=lambda r: (-scores.get(r, 0.0), r))

        chosen: list[str] = []
        used = 30
        for rel in ranked:
            d = docs[rel]
            est = approx_tokens(f"{d['handle']}={d['rel']} ({d['lines']}L) | {d['title']}")
            if chosen and used + est > max_tokens - 60:
                break
            chosen.append(rel)
            used += est

        chosen_set = set(chosen)
        cs = scan["cache_stats"]
        lines = [
            f"@akl v0.2 | engine:knowledge | folder:{self.cfg.folder_name} | shown:{len(chosen)}/{len(docs)} "
            f"| budget:{max_tokens} | cache:{cs['cache_hits']}h/{cs['cache_misses']}m",
            "#sym",
        ]
        for rel in chosen:
            d = docs[rel]
            lines.append(f"{d['handle']}={d['rel']} ({d['lines']}L) | {d['title']}")

        flow_lines: list[str] = []
        for rel in chosen:
            d = docs[rel]
            for tgt in d["links"]:
                if tgt in chosen_set:
                    fl_str = f"{d['handle']} -> {docs[tgt]['handle']}"
                    if used + approx_tokens(fl_str) <= max_tokens - 18:
                        flow_lines.append(fl_str)
                        used += approx_tokens(fl_str)
        if flow_lines:
            lines.append("#flow")
            lines.extend(flow_lines)

        if len(chosen) < len(docs):
            lines.append(
                f"@truncated shown:{len(chosen)}/{len(docs)} | budget:{max_tokens} (pass filter= or focus=)"
            )
        return "\n".join(lines) + "\n"

    def op_slice(self, focus: str, max_tokens: int = 400) -> str:
        return self.op_map(filter_substr="", focus=focus, max_tokens=max_tokens)

    def op_query_slice(self, query: str, max_tokens: int = 400) -> str:
        """Single-scan BM25 natural-language seed discovery -> Personalized PageRank doc slice."""
        scan = self._scan()
        corpus = {
            rel: f"{rel} {d['title']} {' '.join(d['h2s'])}" for rel, d in scan["docs"].items()
        }
        hits = bm25_rank_docs(query, corpus, top_k=3)
        if not hits:
            return f"@query_slice query:{query!r} | seeds:0\n"
        seed_csv = ",".join(rel for rel, _ in hits)
        seed_handles = ",".join(f"{scan['docs'][rel]['handle']}({sc})" for rel, sc in hits)
        return f"@seeds bm25:{seed_handles}\n" + self.op_map(
            focus=seed_csv, max_tokens=max_tokens, _scan=scan
        )

    def op_backlinks(self, target: str) -> str:
        scan = self._scan()
        rel = self._resolve_doc(target, scan)
        d = scan["docs"][rel]
        inc = scan["backlinks"][rel]
        return (
            f"@backlinks target:{d['handle']}={rel} | title:{d['title']}\n"
            f"outgoing({len(d['links'])}): {', '.join(d['links']) or 'none'}\n"
            f"incoming({len(inc)}): {', '.join(inc) or 'none'}\n"
        )

    def op_find_heading(self, query: str) -> str:
        scan = self._scan()
        q = query.lower()
        hits = []
        for rel, d in scan["docs"].items():
            if q in d["title"].lower():
                hits.append(f"{d['handle']}={rel} | H1:{d['title']}")
            for h2 in d["h2s"]:
                if q in h2.lower():
                    hits.append(f"{d['handle']}={rel} | H2:{h2}")
        return "\n".join([f"@find_heading query:{query} | hits:{len(hits)}"] + hits) + "\n"

    def op_check_links(self) -> str:
        scan = self._scan()
        ok = "true" if not scan["broken"] else "false"
        return "\n".join(
            [f"@check_links engine:knowledge | ok:{ok} | docs:{len(scan['docs'])} | broken:{len(scan['broken'])}"]
            + scan["broken"]
        ) + "\n"

    def op_move_doc(self, src: str, dst: str, dry_run: bool = True) -> str:
        scan = self._scan()
        src_rel = self._resolve_doc(src, scan)
        src_path = check_writable(self.root, src_rel, self.cfg)
        dst_path = check_writable(self.root, dst, self.cfg)
        dst_rel = dst_path.relative_to(self.root).as_posix()

        if not dst_rel.endswith(".md"):
            raise SubengineError("Destination must be a .md file")
        if dst_path.exists():
            raise SubengineError(f"Destination already exists: '{dst_rel}'")

        rewrites: dict[str, tuple[str, str, int]] = {}
        for f in iter_managed_files(self.root, self.cfg, {".md"}):
            rel = f.relative_to(self.root).as_posix()
            if rel == src_rel:
                continue
            orig = f.read_text(encoding="utf-8")
            count = 0

            def repl_in(m: re.Match[str]) -> str:
                nonlocal count
                raw = m.group(2)
                if raw.startswith(("http://", "https://", "mailto:", "file://")):
                    return m.group(0)
                if (f.parent / raw).resolve() == src_path:
                    count += 1
                    new_rel = _rel_posix(f.parent, dst_path)
                    return f"{m.group(1)}{new_rel}{m.group(3) or ''}{m.group(4)}"
                return m.group(0)

            updated = _rewrite_md_outside_code(orig, repl_in)
            if count > 0:
                rewrites[rel] = (orig, updated, count)

        orig_moved = src_path.read_text(encoding="utf-8")
        out_count = 0

        def repl_out(m: re.Match[str]) -> str:
            nonlocal out_count
            raw = m.group(2)
            if raw.startswith(("http://", "https://", "mailto:", "file://")):
                return m.group(0)
            target_abs = (src_path.parent / raw).resolve()
            if target_abs.exists():
                new_rel = _rel_posix(dst_path.parent, target_abs)
                if new_rel != raw:
                    out_count += 1
                    return f"{m.group(1)}{new_rel}{m.group(3) or ''}{m.group(4)}"
            return m.group(0)

        updated_moved = _rewrite_md_outside_code(orig_moved, repl_out)

        if dry_run:
            total_links = sum(v[2] for v in rewrites.values()) + out_count
            lines = [
                f"@plan op:move_doc | dry_run:true | ok:true | incoming_files:{len(rewrites)} | link_rewrites:{total_links}",
                f"move: {src_rel} -> {dst_rel}",
            ]
            for r_rel, (_, _, cnt) in sorted(rewrites.items()):
                lines.append(f"rewrite_in: {r_rel} ({cnt} link)")
            if out_count:
                lines.append(f"rewrite_out: {dst_rel} ({out_count} link)")
            return "\n".join(lines) + "\n"

        with FolderLock(self.root):
            before_map: dict[str, str] = {}
            if out_count > 0:
                before_map[src_rel] = orig_moved
            for r_rel, (orig, _, _) in rewrites.items():
                before_map[r_rel] = orig

            tx_id = self.journal.begin_tx("move_doc", (src_rel, dst_rel), before_map)
            try:
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src_path), str(dst_path))
                if out_count > 0:
                    dst_path.write_text(updated_moved, encoding="utf-8")
                for r_rel, (_, updated, _) in rewrites.items():
                    resolve_safe_path(self.root, r_rel).write_text(updated, encoding="utf-8")

                post_hashes: dict[str, str] = {dst_rel: sha256_file(dst_path)}
                for r_rel in rewrites:
                    post_hashes[r_rel] = sha256_file(resolve_safe_path(self.root, r_rel))
                self.journal.commit_tx(tx_id, post_hashes)
            except Exception:
                self.journal.abort_tx(tx_id)
                raise

        check_out = self.op_check_links().splitlines()[0]
        return (
            f"@applied op:move_doc | tx:{tx_id} | moved:{src_rel}->{dst_rel} "
            f"| incoming_rewrites:{len(rewrites)} | outgoing_rewrites:{out_count}\n{check_out}\n"
        )

    def op_undo(self, force: bool = False) -> str:
        with FolderLock(self.root):
            res = self.journal.undo_last(force=force)
        check_out = self.op_check_links().splitlines()[0]
        return (
            f"@undo tx:{res['undone_tx']} | restored:{res['restored']} "
            f"| reverted_files:{res['reverted_files']}\n{check_out}\n"
        )
