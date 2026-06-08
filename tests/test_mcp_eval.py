"""Offline tests for the MCP adapter (server / client / registry bridge) and the eval loop."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from larkflow import (  # noqa: E402
    ToolRegistry, AgentLoop, MockLLM, LLMResponse,
    MCPServer, MCPClient, inprocess_transport, mcp_registry,
    Case, KeywordJudge, LLMJudge, run_eval,
)


def _registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.add("add", lambda a, b: a + b, "add two numbers",
            {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}})
    return reg


def test_mcp_server_protocol():
    server = MCPServer(_registry())
    tools = server.list_tools()
    assert tools[0]["name"] == "add" and "inputSchema" in tools[0]      # MCP advertises inputSchema
    res = server.call_tool("add", {"a": 2, "b": 3})
    assert res["content"][0]["text"] == "5" and res["isError"] is False
    assert "error" in server.handle({"jsonrpc": "2.0", "id": 1, "method": "no/such"})  # unknown method
    assert server.call_tool("add", {"a": 1})["isError"] is True         # missing arg → tool errors, contained


def test_mcp_client_bridge_drives_remote_tool():
    server = MCPServer(_registry())
    client = MCPClient(inprocess_transport(server))
    assert client.initialize()["protocolVersion"]
    assert client.call_tool("add", {"a": 4, "b": 1})["content"][0]["text"] == "5"
    # the bridge: a remote MCP tool wrapped back into a ToolRegistry the AgentLoop drives unchanged
    proxied = mcp_registry(client)
    assert "add" in proxied.names()

    def policy(messages, _tools):
        if any(m["role"] == "tool" for m in messages):
            return LLMResponse(text="done")
        return LLMResponse(tool_call={"name": "add", "args": {"a": 7, "b": 8}})

    out = AgentLoop(MockLLM(policy), proxied, max_iters=3).run("add 7 and 8")
    assert out["success"] and out["output"] == "done"


def test_eval_keyword_and_llm_judge():
    cases = [Case("what is RAG", "retrieval", "c1"), Case("2+2", "4", "c2")]

    def agent(q):
        return "retrieval augmented generation" if "RAG" in q else "the answer is 4"

    assert run_eval(agent, cases, KeywordJudge())["pass_rate"] == 1.0
    assert run_eval(lambda q: "no idea", cases, KeywordJudge())["pass_rate"] == 0.0
    # LLM-as-Judge via a deterministic MockLLM
    judge_llm = MockLLM(lambda msgs, tools: LLMResponse(text="PASS correct"))
    assert run_eval(agent, cases, LLMJudge(judge_llm))["pass_rate"] == 1.0

    def boom(q):
        raise ValueError("x")

    r = run_eval(boom, cases, KeywordJudge())          # a crashing agent → failed cases, eval survives
    assert r["pass_rate"] == 0.0 and r["passed"] == 0
