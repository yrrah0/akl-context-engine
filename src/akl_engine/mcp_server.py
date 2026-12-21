"""Persistent 2-Tool Stdio MCP Server (JSON-RPC 2.0, MCP 2024-11-05, Zero External Deps).

Matches Cloudflare Code Mode / Anthropic Tool Search architecture:
  - Fixed Turn-0 schema footprint (~240 tokens total for BOTH tools regardless of repo size)
  - In-memory warm subengine instances eliminating CLI process-spawn latency
  - Strictly 2 tools:
      1. `folder_discover(workspace)` -> AKL table of subengine-enabled folders
      2. `folder_exec(folder, op, args)` -> executes any domain op returning AKL output
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

from akl_engine.base import SubengineError, approx_tokens
from akl_engine.gateway import discover_subengines, dispatch


PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "folder-subengine-mcp", "version": "0.3.0"}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "folder_discover",
        "description": "Discover folders with .subengine.json manifests in a workspace (returns compact AKL).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace": {"type": "string", "description": "Workspace root directory path."},
            },
            "required": ["workspace"],
        },
    },
    {
        "name": "folder_exec",
        "description": (
            "Execute a subengine op (help, map, slice, query_slice, deps, backlinks, verify, "
            "check_links, move_module, move_doc, undo) on a managed folder. Returns compact AKL."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "folder": {"type": "string", "description": "Managed folder path."},
                "op": {"type": "string", "description": "Subengine operation name (use 'help' to list)."},
                "args": {
                    "type": "object",
                    "description": "Optional key-value operation arguments (e.g. query, focus, max_tokens, src, dst, dry_run).",
                    "additionalProperties": True,
                },
            },
            "required": ["folder", "op"],
        },
    },
]


def measure_schema_footprint() -> dict[str, int]:
    """Measure Turn-0 tool definition footprint to enforce zero-bloat invariant."""
    compact = json.dumps(TOOL_SCHEMAS, separators=(",", ":"))
    return {
        "tool_count": len(TOOL_SCHEMAS),
        "schema_chars": len(compact),
        "schema_est_tokens": approx_tokens(compact),
    }


def handle_rpc_request(req: dict[str, Any]) -> dict[str, Any] | None:
    """Process a single MCP JSON-RPC 2.0 request and return response dict (or None for notifications)."""
    method = req.get("method", "")
    req_id = req.get("id")
    params = req.get("params") or {}

    if method == "notifications/initialized":
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_SCHEMAS}}

    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}
        try:
            if name == "folder_discover":
                out = discover_subengines(Path(arguments["workspace"]))
            elif name == "folder_exec":
                op_args = arguments.get("args") or {}
                out = dispatch(arguments["folder"], arguments["op"], **op_args)
            else:
                raise SubengineError(f"Unknown MCP tool '{name}'")
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": out}], "isError": False},
            }
        except (SubengineError, KeyError, TypeError) as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": f"@error {exc}"}], "isError": True},
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_stdio() -> None:
    """Run persistent line-delimited JSON-RPC 2.0 MCP server over stdin/stdout."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue
        resp = handle_rpc_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    serve_stdio()
