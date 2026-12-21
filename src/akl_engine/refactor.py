"""Optional LibCST / LSP Delegation Hooks & Safe Qualified-Attribute Rewriter (v0.3).

Detects installed refactoring backends (`libcst`, `basedpyright`, `pyright-langserver`,
`typescript-language-server`) without failing if absent, and provides a shadow-checked
AST qualified-attribute rewriter for unaliased `import old.mod` + `old.mod.attr` calls.
"""

from __future__ import annotations

import ast
import shutil
from typing import Any


def detect_backends() -> dict[str, bool]:
    """Probe available semantic/LSP refactoring backends on the local machine."""
    def has_py(pkg: str) -> bool:
        try:
            __import__(pkg)
            return True
        except ImportError:
            return False

    return {
        "libcst": has_py("libcst"),
        "tree_sitter": has_py("tree_sitter"),
        "basedpyright_lsp": shutil.which("basedpyright-langserver") is not None,
        "pyright_lsp": shutil.which("pyright-langserver") is not None,
        "tsserver_lsp": shutil.which("typescript-language-server") is not None,
        "marksman_lsp": shutil.which("marksman") is not None,
    }


def build_lsp_will_rename_payload(src_uri: str, dst_uri: str) -> dict[str, Any]:
    """Construct standard LSP 3.17 `workspace/willRenameFiles` JSON-RPC request."""
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "workspace/willRenameFiles",
        "params": {"files": [{"oldUri": src_uri, "newUri": dst_uri}]},
    }


def _collect_shadowed_scopes(tree: ast.AST, root_name: str) -> set[int]:
    """Return function/method node IDs where `root_name` is shadowed as a parameter or local assignment."""
    shadowed_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            params = {a.arg for a in node.args.args + node.args.kwonlyargs}
            assigned: set[str] = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assign):
                    for tgt in sub.targets:
                        if isinstance(tgt, ast.Name):
                            assigned.add(tgt.id)
            if root_name in params or root_name in assigned:
                for ln in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                    shadowed_lines.add(ln)
    return shadowed_lines


def _extract_attr_chain(node: ast.AST) -> str | None:
    parts: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


def rewrite_qualified_attrs_safe(
    src_text: str,
    old_mod: str,
    new_mod: str,
) -> tuple[str, int, list[str]]:
    """Safely rewrite unambiguous `old_mod.<attr>` AST attribute spans -> `new_mod.<attr>`.

    Fails closed if `old_mod`'s root identifier is shadowed in any function scope where
    `old_mod` is referenced, or if post-rewrite AST validation fails.
    """
    tree = ast.parse(src_text)
    root_name = old_mod.split(".", 1)[0]
    shadowed = _collect_shadowed_scopes(tree, root_name)

    lines = src_text.splitlines(keepends=True)
    # Collect exact (lineno, col_offset, end_col_offset) spans of the `old_mod` prefix node
    spans: list[tuple[int, int, int]] = []
    blockers: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            chain = _extract_attr_chain(node)
            if chain == old_mod:
                if node.lineno in shadowed:
                    blockers.append(f"SHADOWED_SCOPE L{node.lineno}: '{root_name}' shadowed locally")
                elif node.end_lineno == node.lineno and node.end_col_offset is not None:
                    spans.append((node.lineno, node.col_offset, node.end_col_offset))
                else:
                    blockers.append(f"MULTILINE_ATTR L{node.lineno}: cannot safely span-rewrite")

    if blockers or not spans:
        return src_text, 0, blockers

    # Deduplicate and apply right-to-left per line so column offsets remain exact
    by_line: dict[int, list[tuple[int, int]]] = {}
    for ln, c0, c1 in sorted(set(spans)):
        by_line.setdefault(ln, []).append((c0, c1))

    count = 0
    for ln, cols in by_line.items():
        raw = lines[ln - 1]
        for c0, c1 in sorted(cols, key=lambda x: x[0], reverse=True):
            raw = raw[:c0] + new_mod + raw[c1:]
            count += 1
        lines[ln - 1] = raw

    updated = "".join(lines)
    # Formal post-condition: rewritten source MUST parse cleanly as valid Python AST
    ast.parse(updated)
    return updated, count, []
