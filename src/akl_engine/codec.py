"""AKL v0.1 (Agentic Knowledge Language) lossless encoder, decoder, validator, and patch engine.

Zero external dependencies (Python 3 stdlib only). Designed as a deterministic
inter-agent boundary preventing multi-hop semantic drift ("telephone game")
while maximizing BPE token density via frequency-optimal symbol interning,
ASCII relational notation, and TOON-style uniform tables.
"""

from __future__ import annotations

from collections import Counter
import csv
import io
import re
from typing import Any


HEADER_RE = re.compile(r"^@akl v0\.1 \| proj:([A-Za-z0-9_.\-]+) \| rev:(\d+)$")
SYM_RE = re.compile(r"^(p\d+)=(.+)$")
INV_RE = re.compile(r"^(I\d+): (.+) @([^\s@]+)$")
TAB_HDR_RE = re.compile(r"^([A-Za-z0-9_.\-]+)\[(\d+)\]\{([^}]+)\}:$")
FLOW_RE = re.compile(r"^([^\s]+)\s*->\s*([^\s]+)(?:\s+\[([^\]]+)\])?$")
PATCH_HDR_RE = re.compile(r"^@akl-patch base:(\d+)$")

# Compact cached system-prompt grammar summary (~155 tokens)
AKL_PROMPT_CHEATSHEET = (
    "AKL v0.1 format:\n"
    "#sym maps pN=exact/path. Resolve pN before ':' or after '@' (or $pN in tables).\n"
    "#sig lists pN:signature. #flow lists src -> dst [cond].\n"
    "#inv lists ID: rule @pN (! means forbidden).\n"
    "#tab uses name[N]{cols}: followed by N comma rows.\n"
    "#state tracks G(goal), own(agent), done, next, blk(blocker).\n"
    "To update, emit @akl-patch base:<rev> with +sym, +sig, +flow, +inv, -inv, +row, ~state."
)


class AKLValidationError(ValueError):
    """Raised when an AKL document or patch fails deterministic validation."""


def _split_endpoint(ep: str) -> tuple[str, str]:
    """Split 'path:member' into (path, member); member is '' if absent."""
    if ":" in ep:
        left, right = ep.split(":", 1)
        return left, right
    return ep, ""


def _approx_token_cost(text: str) -> int:
    """Fast local heuristic used strictly inside interning cost-benefit ranking."""
    return max(1, (len(text) + 3) // 4)


def _collect_path_frequencies(ir: dict[str, Any]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for item in ir.get("signatures", []):
        counts[item["loc"]] += 1
    for fl in ir.get("flows", []):
        src_p, _ = _split_endpoint(fl["src"])
        dst_p, _ = _split_endpoint(fl["dst"])
        counts[src_p] += 1
        counts[dst_p] += 1
    for inv in ir.get("invariants", []):
        counts[inv["anchor"]] += 1
    for tab in ir.get("tables", []):
        for row in tab.get("rows", []):
            for cell in row:
                if "/" in str(cell) and "." in str(cell):
                    counts[str(cell)] += 1
    state = ir.get("state", {})
    for done_item in state.get("done", []):
        p, _ = _split_endpoint(done_item)
        if "/" in p or "." in p:
            counts[p] += 1
    return counts


def _build_symbol_table(
    ir: dict[str, Any],
    intern: bool = True,
    pinned_syms: dict[str, str] | None = None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Build (handle->path, path->handle) using frequency-optimal cost-benefit analysis.

    If `pinned_syms` is supplied (e.g., from a previous revision), existing handle
    bindings are preserved to maintain KV prefix-cache stability across edits.
    """
    if not intern:
        return {}, {}

    h2p: dict[str, str] = {}
    p2h: dict[str, str] = {}
    used_nums: set[int] = set()

    if pinned_syms:
        for h, p in pinned_syms.items():
            h2p[h] = p
            p2h[p] = h
            used_nums.add(int(h[1:]))

    counts = _collect_path_frequencies(ir)
    scored: list[tuple[int, str]] = []
    for path, freq in counts.items():
        if path in p2h or freq < 2:
            continue
        # Net savings: freq * (cost(path) - cost("p1")) - cost("p1=path\n")
        path_toks = _approx_token_cost(path)
        header_cost = path_toks + 2
        savings = freq * (path_toks - 1) - header_cost
        if savings > 0:
            scored.append((savings, path))

    scored.sort(key=lambda x: (-x[0], x[1]))
    next_id = 1
    for _, path in scored:
        while next_id in used_nums:
            next_id += 1
        handle = f"p{next_id}"
        used_nums.add(next_id)
        h2p[handle] = path
        p2h[path] = handle

    return h2p, p2h


def _format_csv_row(row: list[Any], p2h: dict[str, str]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="")
    out_cells = []
    for cell in row:
        s = str(cell)
        if s in p2h:
            out_cells.append(f"${p2h[s]}")
        else:
            out_cells.append(s)
    writer.writerow(out_cells)
    return buf.getvalue()


def encode_akl(
    ir: dict[str, Any],
    *,
    intern: bool = True,
    pinned_syms: dict[str, str] | None = None,
) -> str:
    """Compile canonical project knowledge IR into AKL v0.1 text."""
    meta = ir["meta"]
    h2p, p2h = _build_symbol_table(ir, intern=intern, pinned_syms=pinned_syms)

    def ref(path: str) -> str:
        return p2h.get(path, path)

    def enc_ep(ep: str) -> str:
        p, m = _split_endpoint(ep)
        rp = ref(p)
        return f"{rp}:{m}" if m else rp

    lines: list[str] = [f"@akl v0.1 | proj:{meta['proj']} | rev:{meta['rev']}"]

    if h2p:
        lines.append("#sym")
        for h in sorted(h2p.keys(), key=lambda x: int(x[1:])):
            lines.append(f"{h}={h2p[h]}")

    sigs = ir.get("signatures", [])
    if sigs:
        lines.append("#sig")
        for item in sigs:
            lines.append(f"{ref(item['loc'])}:{item['sig']}")

    flows = ir.get("flows", [])
    if flows:
        lines.append("#flow")
        for fl in flows:
            cond = f" [{fl['cond']}]" if fl.get("cond") else ""
            lines.append(f"{enc_ep(fl['src'])} -> {enc_ep(fl['dst'])}{cond}")

    invs = ir.get("invariants", [])
    if invs:
        lines.append("#inv")
        for inv in invs:
            lines.append(f"{inv['id']}: {inv['rule']} @{ref(inv['anchor'])}")

    tabs = ir.get("tables", [])
    if tabs:
        lines.append("#tab")
        for tab in tabs:
            cols = ",".join(tab["cols"])
            rows = tab["rows"]
            lines.append(f"{tab['name']}[{len(rows)}]{{{cols}}}:")
            for row in rows:
                lines.append(f"  {_format_csv_row(row, p2h)}")

    st = ir.get("state")
    if st:
        done_list = ",".join(enc_ep(d) for d in st.get("done", [])) or "none"
        lines.append("#state")
        lines.append(
            f"G:{st['goal']} | own:{st['owner']} | done:{done_list} "
            f"| next:{st['next']} | blk:{st['blocker']}"
        )

    return "\n".join(lines) + "\n"


def decode_akl(text: str) -> tuple[dict[str, Any], dict[str, str]]:
    """Parse and strictly validate AKL v0.1 text back into (canonical_ir, sym_map)."""
    raw_lines = [ln.rstrip("\r") for ln in text.strip().splitlines() if ln.strip()]
    if not raw_lines:
        raise AKLValidationError("Empty AKL document")

    m_hdr = HEADER_RE.match(raw_lines[0])
    if not m_hdr:
        raise AKLValidationError(f"Invalid header: {raw_lines[0]!r}")

    ir: dict[str, Any] = {
        "meta": {"proj": m_hdr.group(1), "rev": int(m_hdr.group(2))},
        "signatures": [],
        "flows": [],
        "invariants": [],
        "tables": [],
        "state": None,
    }
    sym_map: dict[str, str] = {}
    seen_inv_ids: set[str] = set()
    section: str | None = None
    idx = 1

    def resolve(token: str, lineno: int) -> str:
        if re.fullmatch(r"p\d+", token):
            if token not in sym_map:
                raise AKLValidationError(f"Line {lineno}: dangling symbol handle '{token}'")
            return sym_map[token]
        return token

    def resolve_ep(ep: str, lineno: int) -> str:
        p, member = _split_endpoint(ep)
        rp = resolve(p, lineno)
        return f"{rp}:{member}" if member else rp

    while idx < len(raw_lines):
        line = raw_lines[idx]
        lineno = idx + 1
        if line in ("#sym", "#sig", "#flow", "#inv", "#tab", "#state"):
            section = line
            idx += 1
            continue
        if section is None:
            raise AKLValidationError(f"Line {lineno}: content outside section: {line!r}")

        if section == "#sym":
            ms = SYM_RE.match(line)
            if not ms:
                raise AKLValidationError(f"Line {lineno}: malformed #sym entry: {line!r}")
            h, path = ms.group(1), ms.group(2)
            if h in sym_map:
                raise AKLValidationError(f"Line {lineno}: duplicate symbol handle '{h}'")
            sym_map[h] = path
            idx += 1

        elif section == "#sig":
            if ":" not in line:
                raise AKLValidationError(f"Line {lineno}: malformed #sig entry: {line!r}")
            loc_tok, sig = line.split(":", 1)
            ir["signatures"].append({"loc": resolve(loc_tok, lineno), "sig": sig})
            idx += 1

        elif section == "#flow":
            mf = FLOW_RE.match(line)
            if not mf:
                raise AKLValidationError(f"Line {lineno}: malformed #flow edge: {line!r}")
            fl_obj: dict[str, Any] = {
                "src": resolve_ep(mf.group(1), lineno),
                "dst": resolve_ep(mf.group(2), lineno),
            }
            if mf.group(3):
                fl_obj["cond"] = mf.group(3)
            ir["flows"].append(fl_obj)
            idx += 1

        elif section == "#inv":
            mi = INV_RE.match(line)
            if not mi:
                raise AKLValidationError(f"Line {lineno}: malformed #inv line: {line!r}")
            inv_id, rule, anchor_tok = mi.group(1), mi.group(2), mi.group(3)
            if inv_id in seen_inv_ids:
                raise AKLValidationError(f"Line {lineno}: duplicate invariant ID '{inv_id}'")
            seen_inv_ids.add(inv_id)
            ir["invariants"].append(
                {"id": inv_id, "rule": rule, "anchor": resolve(anchor_tok, lineno)}
            )
            idx += 1

        elif section == "#tab":
            mt = TAB_HDR_RE.match(line)
            if not mt:
                raise AKLValidationError(f"Line {lineno}: malformed #tab header: {line!r}")
            tname = mt.group(1)
            expected_n = int(mt.group(2))
            cols = [c.strip() for c in mt.group(3).split(",")]
            idx += 1
            rows: list[list[str]] = []
            while idx < len(raw_lines) and raw_lines[idx].startswith("  "):
                rline = raw_lines[idx][2:]
                parsed = next(csv.reader([rline]))
                if len(parsed) != len(cols):
                    raise AKLValidationError(
                        f"Line {idx + 1}: table '{tname}' expected {len(cols)} cols, got {len(parsed)}"
                    )
                resolved_row = []
                for cell in parsed:
                    if cell.startswith("$") and re.fullmatch(r"p\d+", cell[1:]):
                        resolved_row.append(resolve(cell[1:], idx + 1))
                    else:
                        resolved_row.append(cell)
                rows.append(resolved_row)
                idx += 1
            if len(rows) != expected_n:
                raise AKLValidationError(
                    f"Table '{tname}': declared [{expected_n}] rows, found {len(rows)}"
                )
            ir["tables"].append({"name": tname, "cols": cols, "rows": rows})

        elif section == "#state":
            parts = [p.strip() for p in line.split("|")]
            kv: dict[str, str] = {}
            for p in parts:
                if ":" not in p:
                    raise AKLValidationError(f"Line {lineno}: malformed #state field: {p!r}")
                k, v = p.split(":", 1)
                kv[k.strip()] = v.strip()
            required = {"G", "own", "done", "next", "blk"}
            missing = required - set(kv.keys())
            if missing:
                raise AKLValidationError(f"Line {lineno}: #state missing fields {sorted(missing)}")
            done_raw = kv["done"]
            done_list = (
                []
                if done_raw == "none"
                else [resolve_ep(x.strip(), lineno) for x in done_raw.split(",") if x.strip()]
            )
            ir["state"] = {
                "goal": kv["G"],
                "owner": kv["own"],
                "done": done_list,
                "next": kv["next"],
                "blk_raw": None,
                "blocker": kv["blk"],
            }
            del ir["state"]["blk_raw"]
            idx += 1

    return ir, sym_map


def validate_akl(text: str) -> tuple[bool, str]:
    """Validate AKL text; returns (ok, message)."""
    try:
        ir, syms = decode_akl(text)
        return (
            True,
            f"OK rev={ir['meta']['rev']} syms={len(syms)} sigs={len(ir['signatures'])} "
            f"flows={len(ir['flows'])} invs={len(ir['invariants'])} tabs={len(ir['tables'])}",
        )
    except AKLValidationError as exc:
        return False, str(exc)


def apply_patch(akl_text: str, patch_text: str) -> str:
    """Deterministically validate & apply an incremental @akl-patch to an AKL document.

    Preserves existing #sym bindings for prefix-cache stability and increments rev.
    """
    ir, sym_map = decode_akl(akl_text)
    plines = [ln.strip() for ln in patch_text.strip().splitlines() if ln.strip()]
    if not plines:
        raise AKLValidationError("Empty patch")

    mh = PATCH_HDR_RE.match(plines[0])
    if not mh:
        raise AKLValidationError(f"Invalid patch header: {plines[0]!r}")
    base_rev = int(mh.group(1))
    if base_rev != ir["meta"]["rev"]:
        raise AKLValidationError(
            f"Patch base rev {base_rev} != document rev {ir['meta']['rev']}"
        )

    def resolve(tok: str, lineno: int) -> str:
        if re.fullmatch(r"p\d+", tok):
            if tok not in sym_map:
                raise AKLValidationError(f"Patch line {lineno}: unknown handle '{tok}'")
            return sym_map[tok]
        return tok

    def resolve_ep(ep: str, lineno: int) -> str:
        p, m = _split_endpoint(ep)
        rp = resolve(p, lineno)
        return f"{rp}:{m}" if m else rp

    inv_ids = {i["id"] for i in ir["invariants"]}

    for idx, line in enumerate(plines[1:], start=2):
        if line.startswith("+sym "):
            ms = SYM_RE.match(line[5:].strip())
            if not ms:
                raise AKLValidationError(f"Patch line {idx}: malformed +sym: {line!r}")
            h, path = ms.group(1), ms.group(2)
            if h in sym_map and sym_map[h] != path:
                raise AKLValidationError(f"Patch line {idx}: cannot rebind existing handle '{h}'")
            sym_map[h] = path

        elif line.startswith("+sig "):
            body = line[5:].strip()
            if ":" not in body:
                raise AKLValidationError(f"Patch line {idx}: malformed +sig: {line!r}")
            loc_tok, sig = body.split(":", 1)
            ir["signatures"].append({"loc": resolve(loc_tok, idx), "sig": sig})

        elif line.startswith("+flow "):
            mf = FLOW_RE.match(line[6:].strip())
            if not mf:
                raise AKLValidationError(f"Patch line {idx}: malformed +flow: {line!r}")
            fl: dict[str, Any] = {
                "src": resolve_ep(mf.group(1), idx),
                "dst": resolve_ep(mf.group(2), idx),
            }
            if mf.group(3):
                fl["cond"] = mf.group(3)
            ir["flows"].append(fl)

        elif line.startswith("+inv "):
            mi = INV_RE.match(line[5:].strip())
            if not mi:
                raise AKLValidationError(f"Patch line {idx}: malformed +inv: {line!r}")
            iid, rule, anch = mi.group(1), mi.group(2), mi.group(3)
            if iid in inv_ids:
                raise AKLValidationError(f"Patch line {idx}: duplicate invariant ID '{iid}'")
            inv_ids.add(iid)
            ir["invariants"].append({"id": iid, "rule": rule, "anchor": resolve(anch, idx)})

        elif line.startswith("-inv "):
            iid = line[5:].strip()
            if iid not in inv_ids:
                raise AKLValidationError(f"Patch line {idx}: cannot remove missing '{iid}'")
            inv_ids.remove(iid)
            ir["invariants"] = [i for i in ir["invariants"] if i["id"] != iid]

        elif line.startswith("+row "):
            body = line[5:].strip()
            if ":" not in body:
                raise AKLValidationError(f"Patch line {idx}: malformed +row: {line!r}")
            tname, row_csv = body.split(":", 1)
            tname = tname.strip()
            target = next((t for t in ir["tables"] if t["name"] == tname), None)
            if target is None:
                raise AKLValidationError(f"Patch line {idx}: unknown table '{tname}'")
            cells = next(csv.reader([row_csv.strip()]))
            if len(cells) != len(target["cols"]):
                raise AKLValidationError(
                    f"Patch line {idx}: table '{tname}' expects {len(target['cols'])} cols, got {len(cells)}"
                )
            resolved = [
                resolve(c[1:], idx) if c.startswith("$") and re.fullmatch(r"p\d+", c[1:]) else c
                for c in cells
            ]
            target["rows"].append(resolved)

        elif line.startswith("~state "):
            if ir["state"] is None:
                ir["state"] = {"goal": "", "owner": "", "done": [], "next": "", "blocker": "none"}
            ops = [p.strip() for p in line[7:].split("|") if p.strip()]
            key_map = {"G": "goal", "own": "owner", "next": "next", "blk": "blocker"}
            for op in ops:
                if op.startswith("done+="):
                    for item in op[6:].split(","):
                        if item.strip():
                            ep = resolve_ep(item.strip(), idx)
                            if ep not in ir["state"]["done"]:
                                ir["state"]["done"].append(ep)
                elif ":" in op or "=" in op:
                    sep = ":" if ":" in op and ("=" not in op or op.index(":") < op.index("=")) else "="
                    k, v = op.split(sep, 1)
                    k, v = k.strip(), v.strip()
                    if k not in key_map:
                        raise AKLValidationError(f"Patch line {idx}: unknown ~state key '{k}'")
                    ir["state"][key_map[k]] = v
                else:
                    raise AKLValidationError(f"Patch line {idx}: malformed ~state op: {op!r}")
        else:
            raise AKLValidationError(f"Patch line {idx}: unknown patch op: {line!r}")

    ir["meta"]["rev"] += 1
    return encode_akl(ir, intern=True, pinned_syms=sym_map)
