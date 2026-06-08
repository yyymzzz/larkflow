"""MCP (Model Context Protocol) adapter — expose / consume tools over the MCP shape.

MCP standardizes how an agent discovers and calls external tools. This is a minimal but
*real* implementation of MCP's core verbs over JSON-RPC 2.0:
  • initialize  → handshake (protocol version + capabilities)
  • tools/list  → advertise a ToolRegistry's tools (name + description + inputSchema)
  • tools/call  → run a tool, return MCP content blocks ({type:"text", text}, isError)

Both directions, both offline-testable (in-process transport, no network):
  • MCPServer(registry)   — expose YOUR tools so any MCP client can use them
  • MCPClient(transport)  — consume a remote MCP server; `mcp_registry()` wraps it back into a
                            ToolRegistry, so the AgentLoop drives MCP tools with ZERO changes.

Interview line: "MCP is just a JSON-RPC contract for tool discovery + invocation; I expose my
ToolRegistry as an MCP server and consume remote MCP tools by proxying them back into the same
registry the loop already understands — so MCP tools and local tools are indistinguishable to the agent."
"""
from __future__ import annotations
import json
from typing import Any, Callable, Optional

from .tools import ToolRegistry

PROTOCOL_VERSION = "2024-11-05"


class MCPError(Exception):
    pass


class MCPServer:
    """Serve a ToolRegistry over the MCP JSON-RPC shape."""

    def __init__(self, registry: ToolRegistry, name: str = "larkflow-mcp") -> None:
        self.registry = registry
        self.name = name

    def list_tools(self) -> list[dict]:
        # MCP advertises `inputSchema` (raw JSON Schema), vs OpenAI's nested function.parameters
        tools = []
        for spec in self.registry.specs():
            fn = spec["function"]
            tools.append({"name": fn["name"], "description": fn["description"],
                          "inputSchema": fn["parameters"]})
        return tools

    def call_tool(self, name: str, arguments: Optional[dict] = None) -> dict:
        result = self.registry.call(name, arguments or {})
        is_error = not result.get("ok", True)
        payload = result.get("value", result) if not is_error else result.get("error", "tool failed")
        text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
        return {"content": [{"type": "text", "text": text}], "isError": is_error}

    def handle(self, request: dict) -> dict:
        """Dispatch one JSON-RPC 2.0 request → response. Wire `handle` to any transport (stdio/HTTP)."""
        rid = request.get("id")
        method = request.get("method")
        params = request.get("params") or {}
        try:
            if method == "initialize":
                res: Any = {"protocolVersion": PROTOCOL_VERSION,
                            "serverInfo": {"name": self.name},
                            "capabilities": {"tools": {}}}
            elif method == "tools/list":
                res = {"tools": self.list_tools()}
            elif method == "tools/call":
                res = self.call_tool(params.get("name"), params.get("arguments"))
            else:
                return {"jsonrpc": "2.0", "id": rid,
                        "error": {"code": -32601, "message": f"method not found: {method}"}}
            return {"jsonrpc": "2.0", "id": rid, "result": res}
        except Exception as e:  # a server bug must not crash the transport — surface a JSON-RPC error
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32000, "message": str(e)}}


# A transport is just callable(request_dict) -> response_dict. Swap in stdio/HTTP in production.
Transport = Callable[[dict], dict]


def inprocess_transport(server: MCPServer) -> Transport:
    """Zero-network transport — the request goes straight into the server. Ideal for tests/demos."""
    def _t(request: dict) -> dict:
        return server.handle(request)
    return _t


class MCPClient:
    """Consume an MCP server over any Transport (in-process here; stdio/HTTP in prod)."""

    def __init__(self, transport: Transport) -> None:
        self.transport = transport
        self._id = 0

    def _rpc(self, method: str, params: Optional[dict] = None) -> Any:
        self._id += 1
        resp = self.transport({"jsonrpc": "2.0", "id": self._id, "method": method, "params": params or {}})
        if "error" in resp:
            raise MCPError(resp["error"].get("message", "MCP error"))
        return resp.get("result")

    def initialize(self) -> dict:
        return self._rpc("initialize")

    def list_tools(self) -> list[dict]:
        return self._rpc("tools/list")["tools"]

    def call_tool(self, name: str, arguments: Optional[dict] = None) -> dict:
        return self._rpc("tools/call", {"name": name, "arguments": arguments or {}})


def mcp_registry(client: MCPClient) -> ToolRegistry:
    """Wrap a remote MCP server's tools back into a ToolRegistry, so AgentLoop drives them natively."""
    reg = ToolRegistry()
    for t in client.list_tools():
        name = t["name"]

        def _proxy(__name: str = name, **kwargs: Any) -> Any:
            out = client.call_tool(__name, kwargs)
            text = "".join(c.get("text", "") for c in out.get("content", []))
            if out.get("isError"):
                raise MCPError(text or f"MCP tool {__name} failed")
            try:
                return json.loads(text)
            except (json.JSONDecodeError, TypeError):
                return text  # tool returned a plain string, not JSON

        reg.add(name, _proxy, t.get("description", ""), t.get("inputSchema", {}))
    return reg
