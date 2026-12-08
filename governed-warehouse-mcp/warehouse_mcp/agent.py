"""A minimal Claude agent that talks to the warehouse through MCP (stdio).

    export ANTHROPIC_API_KEY=...
    python -m warehouse_mcp.agent "Which contract type churns the most, and how much MRR does it lose?"

No framework: the loop is short enough to read, which is the point.
"""
import asyncio
import json
import sys
from contextlib import AsyncExitStack

import anthropic
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SYSTEM = """You are a data analyst. Answer using the warehouse tools; never invent numbers.
Start with list_metrics. Use query_metric when it can answer, run_sql otherwise.
If a tool returns an error, read it and fix your call.
End with a short answer in plain English, then on the last line a JSON object
{"answer": <number, string or list of [label, value] pairs>}."""


class Agent:
    def __init__(self, model="claude-sonnet-5-5", server_args=(), allowed_tools=None, max_turns=12):
        self.model, self.max_turns = model, max_turns
        self.server = StdioServerParameters(command=sys.executable, args=["-m", "warehouse_mcp.server", *server_args])
        self.allowed = set(allowed_tools) if allowed_tools else None
        self.client = anthropic.AsyncAnthropic()

    async def __aenter__(self):
        self._stack = AsyncExitStack()
        read, write = await self._stack.enter_async_context(stdio_client(self.server))
        self.session = await self._stack.enter_async_context(ClientSession(read, write))
        await self.session.initialize()
        tools = (await self.session.list_tools()).tools
        self.tools = [{"name": t.name, "description": t.description, "input_schema": t.inputSchema}
                      for t in tools if self.allowed is None or t.name in self.allowed]
        return self

    async def __aexit__(self, *exc):
        await self._stack.aclose()

    async def ask(self, question):
        messages = [{"role": "user", "content": question}]
        trace = {"tool_calls": 0, "tool_errors": 0, "input_tokens": 0, "output_tokens": 0}
        for _ in range(self.max_turns):
            resp = await self.client.messages.create(model=self.model, max_tokens=2000, system=SYSTEM,
                                                     tools=self.tools, messages=messages)
            trace["input_tokens"] += resp.usage.input_tokens
            trace["output_tokens"] += resp.usage.output_tokens
            messages.append({"role": "assistant", "content": resp.content})
            if resp.stop_reason != "tool_use":
                text = "".join(b.text for b in resp.content if b.type == "text")
                return text, trace
            results = []
            for block in resp.content:
                if block.type != "tool_use":
                    continue
                trace["tool_calls"] += 1
                res = await self.session.call_tool(block.name, block.input)
                payload = "\n".join(c.text for c in res.content if c.type == "text")
                if '"error"' in payload[:20]:
                    trace["tool_errors"] += 1
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": payload})
            messages.append({"role": "user", "content": results})
        return "Stopped: too many turns.", trace


def final_json(text):
    for line in reversed(text.strip().splitlines()):
        line = line.strip().strip("`")
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                return None
    return None


async def _main(question):
    async with Agent() as agent:
        text, trace = await agent.ask(question)
    print(text)
    print(trace, file=sys.stderr)


if __name__ == "__main__":
    asyncio.run(_main(" ".join(sys.argv[1:]) or "What is the churn rate by contract type?"))
