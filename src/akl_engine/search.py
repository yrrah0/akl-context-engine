"""Zero-dependency Okapi BM25 natural-language seed finder + polyglot structural extractors.

Supports `.py`, `.sv`/`.v` (SystemVerilog/Verilog), `.ts`/`.tsx`/`.js`, and `.c`/`.cpp`/`.h`/`.hpp`.
Auto-detects `tree_sitter` if installed and falls back cleanly to lexical/AST extractors.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import re
from typing import Any


CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")
TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "where", "when",
    "what", "how", "does", "are", "was", "were", "have", "has", "not", "all", "any",
    "can", "will", "def", "return", "none", "true", "false", "self", "import", "class",
}


def tokenize_code_text(text: str) -> list[str]:
    """Identifier-aware tokenizer splitting camelCase, snake_case, paths, and prose."""
    expanded = CAMEL_RE.sub(r"\1 \2", text).replace("_", " ").replace("/", " ").replace(".", " ")
    return [t for t in TOKEN_RE.findall(expanded.lower()) if len(t) >= 2 and t not in STOPWORDS]


def bm25_rank_docs(
    query: str,
    docs: dict[str, str],
    *,
    top_k: int = 3,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[str, float]]:
    """Okapi BM25 ranking over `{doc_id: searchable_text}` for cold-start seed discovery."""
    q_terms = tokenize_code_text(query)
    if not q_terms or not docs:
        return []

    doc_tokens: dict[str, list[str]] = {did: tokenize_code_text(txt) for did, txt in docs.items()}
    n_docs = len(doc_tokens)
    avgdl = sum(len(toks) for toks in doc_tokens.values()) / max(1, n_docs)

    df: dict[str, int] = {}
    for toks in doc_tokens.values():
        for term in set(toks):
            df[term] = df.get(term, 0) + 1

    scored: list[tuple[str, float]] = []
    for did, toks in doc_tokens.items():
        if not toks:
            continue
        tf: dict[str, int] = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        dl = len(toks)
        score = 0.0
        for qt in q_terms:
            # Match exact term or prefix stem (e.g., 'retry'/'retries' -> 'retr', 'payment'/'payments')
            matched_terms = [
                t for t in tf if t == qt or (len(qt) >= 4 and len(t) >= 4 and (t.startswith(qt[:4]) or qt.startswith(t[:4])))
            ]
            if not matched_terms:
                continue
            best_t = max(matched_terms, key=lambda t: (t == qt, tf[t]))
            freq = tf[best_t]
            doc_freq = df.get(best_t, 0)
            idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
            weight = 1.0 if best_t == qt else 0.7
            score += weight * idf * (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * dl / max(1.0, avgdl)))
        if score > 0.0:
            scored.append((did, round(score, 4)))

    scored.sort(key=lambda x: (-x[1], x[0]))
    return scored[:top_k]


# --- Polyglot Structural Extractors (.py, .sv/.v, .ts/.tsx/.js, .c/.cpp/.h/.hpp) ---

SV_MOD_RE = re.compile(r"\bmodule[ \t]+([A-Za-z_][A-Za-z0-9_]*)\b")
SV_INC_RE = re.compile(r'`include[ \t]+"([^"]+)"')
SV_INST_RE = re.compile(
    r"^[ \t]*([A-Za-z_][A-Za-z0-9_]*)[ \t]+(?:#[ \t]*\([^;\n]*\)[ \t]*)?([A-Za-z_][A-Za-z0-9_]*)[ \t]*\(",
    re.MULTILINE,
)
SV_KEYWORDS = {"module", "endmodule", "if", "else", "for", "while", "case", "always", "always_ff", "always_comb", "assign", "function", "task", "begin", "end", "input", "output", "inout", "logic", "wire", "reg", "localparam", "parameter"}

TS_IMPORT_RE = re.compile(r"""import\s+.*?\s+from\s+['"]([^'"]+)['"]""")
TS_DEF_RE = re.compile(r"\b(?:export\s+)?(?:async\s+)?(function|class|interface|type)\s+([A-Za-z_][A-Za-z0-9_]*)")

CPP_INC_RE = re.compile(r'#include\s+"([^"]+)"')
CPP_CLASS_RE = re.compile(r"\b(?:class|struct)\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?::|\{)")
CPP_FN_RE = re.compile(r"^[ \t]*(?:[\w:<>~*&]+\s+)+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^;{}]*)\)\s*(?:const\s*)?\{", re.MULTILINE)
CPP_KEYWORDS = {"if", "for", "while", "switch", "catch", "else"}


def tree_sitter_available() -> bool:
    try:
        __import__("tree_sitter")
        return True
    except ImportError:
        return False


MAX_PARSE_BYTES = 512_000
LARGE_FILE_HEAD_BYTES = 65_536


def parse_polyglot_file(path: Path, rel: str) -> dict[str, Any]:
    """Extract structural signatures, dependency refs, and BM25 search text for any supported language.

    Enforces `MAX_PARSE_BYTES` guardrail so multi-megabyte generated netlists/bundles
    cannot stall regex extraction; parses only the first 64 KB for module headers.
    """
    ext = path.suffix.lower()
    raw_size = path.stat().st_size
    truncated_large = raw_size > MAX_PARSE_BYTES
    if truncated_large:
        with path.open("rb") as fh:
            src = fh.read(LARGE_FILE_HEAD_BYTES).decode("utf-8", errors="replace")
    else:
        src = path.read_text(encoding="utf-8", errors="replace")
    loc = len(src.splitlines())
    sigs: list[str] = []
    deps: list[str] = []
    lang = ext.lstrip(".")

    if ext == ".py":
        try:
            tree = ast.parse(src, filename=rel)
            for node in tree.body:
                if isinstance(node, ast.FunctionDef):
                    args = ",".join(a.arg for a in node.args.args if a.arg != "self")
                    sigs.append(f"{node.name}({args})")
                elif isinstance(node, ast.ClassDef):
                    sigs.append(f"class {node.name}")
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    deps.extend(a.name for a in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    deps.append(node.module)
        except SyntaxError:
            pass

    elif ext in (".sv", ".v", ".svh"):
        lang = "sv"
        mods = SV_MOD_RE.findall(src)
        sigs.extend(f"module {m}" for m in mods)
        deps.extend(SV_INC_RE.findall(src))
        own_mods = set(mods)
        for mtype, _inst in SV_INST_RE.findall(src):
            if mtype not in SV_KEYWORDS and mtype not in own_mods:
                deps.append(mtype)

    elif ext in (".ts", ".tsx", ".js", ".jsx"):
        lang = "ts"
        for kind, name in TS_DEF_RE.findall(src):
            sigs.append(f"{kind} {name}")
        deps.extend(TS_IMPORT_RE.findall(src))

    elif ext in (".c", ".cpp", ".cc", ".h", ".hpp"):
        lang = "cpp"
        deps.extend(CPP_INC_RE.findall(src))
        sigs.extend(f"class {c}" for c in CPP_CLASS_RE.findall(src))
        for fn, args in CPP_FN_RE.findall(src):
            if fn not in CPP_KEYWORDS:
                clean_args = re.sub(r"\s+", " ", args.strip())[:40]
                sigs.append(f"{fn}({clean_args})")

    # Build compact BM25 searchable text (path + signatures + first 25 comment/docstring lines)
    comment_lines = [
        ln.strip()
        for ln in src.splitlines()[:40]
        if ln.strip().startswith(("#", "//", "/*", "*", '"""', "'''"))
    ]
    search_text = " ".join([rel] + sigs + comment_lines[:15])

    return {
        "rel": rel,
        "lang": lang,
        "loc": loc,
        "truncated_large": truncated_large,
        "sigs": sigs[:20],
        "raw_deps": sorted(set(deps)),
        "search_text": search_text,
    }
