"""``zerkalo ontology``: a command line over the agent surface (tools, call, serve).

Every command goes through :class:`OntologyAgentAPI`, so policies, validation, dry-run and
the audit log behave exactly as they do for an agent. The operator picks the caller role
with ``--role`` (default ``viewer``, which has no write or audit rights).
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List, Optional

from .agent_api import TOOLS, OntologyAgentAPI, make_server, open_api

DEFAULT_ROLE = "viewer"


def add_parser(sub) -> argparse.ArgumentParser:
    o = sub.add_parser("ontology", help="query and act on the governed ontology (agent surface)")
    o.add_argument("--store", help="ontology store file (default: a fresh seeded ontology, nothing saved)")
    o.add_argument("--role", default=DEFAULT_ROLE, help=f"caller role (default: {DEFAULT_ROLE})")
    o.add_argument("--user", help="caller name recorded in the audit log")
    osub = o.add_subparsers(dest="ontology_cmd", required=True)

    osub.add_parser("tools", help="list the MCP-style tool descriptors as JSON")

    c = osub.add_parser("call", help="call one tool, e.g. `call ontology.search --args '{\"type\": \"Run\"}'`")
    c.add_argument("tool", help="tool name, e.g. ontology.describe")
    c.add_argument("--args", default="{}", help="tool arguments as a JSON object (default: {})")

    s = osub.add_parser("serve", help="serve the REST surface on loopback (127.0.0.1)")
    s.add_argument("--port", type=int, default=8765)
    return o


def _context(a) -> Dict[str, Any]:
    ctx: Dict[str, Any] = {"role": a.role}
    if a.user:
        ctx["user"] = a.user
    return ctx


def cmd_ontology(a, out=None) -> int:
    out = out or sys.stdout
    cmd = a.ontology_cmd
    if cmd == "tools":
        print(json.dumps({"tools": TOOLS}, indent=2, sort_keys=True), file=out)
        return 0
    api: OntologyAgentAPI = open_api(a.store) if a.store else OntologyAgentAPI()
    ctx = _context(a)
    if cmd == "call":
        try:
            arguments = json.loads(a.args)
        except ValueError as exc:
            print(f"error: --args must be JSON: {exc}", file=sys.stderr)
            return 2
        if not isinstance(arguments, dict):
            print("error: --args must be a JSON object", file=sys.stderr)
            return 2
        result = api.call_tool(a.tool, arguments, ctx)
        print(json.dumps(result, indent=2, sort_keys=True, default=str), file=out)
        return 0 if result.get("ok") else 1
    if cmd == "serve":
        if not (0 <= a.port <= 65535):
            print("error: --port must be 0..65535", file=sys.stderr)
            return 2
        # Every caller shares the operator-chosen context: the server is loopback-only and
        # headers are never trusted as roles.
        server = make_server(api, "127.0.0.1", a.port, context_provider=lambda _headers: dict(ctx))
        host, port = server.server_address[:2]
        print(f"ontology REST surface on http://{host}:{port}/ as role {a.role} (Ctrl-C to stop)", file=out)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0
    print(f"error: unknown ontology command {cmd!r}", file=sys.stderr)
    return 2
