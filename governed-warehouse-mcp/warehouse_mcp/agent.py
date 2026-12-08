"""A minimal Claude agent that talks to the warehouse through MCP (stdio).

    export ANTHROPIC_API_KEY=...
    python -m warehouse_mcp.agent "Which contract type churns the most, and how much MRR does it lose?"

    LLM_BACKEND=openai python -m warehouse_mcp.agent "..."     # local model through Ollama

No framework: the loop is short enough to read, which is the point.
"""
import asyncio
import json
import os
import sys
from contextlib import AsyncExitStack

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
        self.client = self._client()

    def _client(self):
        import anthropic
        return anthropic.AsyncAnthropic()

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


class OpenAIAgent(Agent):
    """Same loop for any OpenAI-compatible endpoint that supports tool calling
    (Ollama, vLLM, LM Studio...). Default: a local Ollama server."""

    def __init__(self, model="qwen2.5:7b", base_url=None, **kw):
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")).rstrip("/")
        super().__init__(model=model, **kw)

    def _client(self):
        import httpx
        return httpx.AsyncClient(timeout=600)

    async def ask(self, question):
        tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                   "parameters": t["input_schema"]}} for t in self.tools]
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
        trace = {"tool_calls": 0, "tool_errors": 0, "input_tokens": 0, "output_tokens": 0}
        for _ in range(self.max_turns):
            r = await self.client.post(f"{self.base_url}/chat/completions", json={
                "model": self.model, "temperature": 0, "max_tokens": 1500, "messages": messages, "tools": tools})
            r.raise_for_status()
            body = r.json()
            usage = body.get("usage", {})
            trace["input_tokens"] += usage.get("prompt_tokens", 0)
            trace["output_tokens"] += usage.get("completion_tokens", 0)
            msg = body["choices"][0]["message"]
            calls = msg.get("tool_calls") or []
            messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls} if calls
                            else {"role": "assistant", "content": msg.get("content") or ""})
            if not calls:
                return msg.get("content") or "", trace
            for call in calls:
                trace["tool_calls"] += 1
                fn = call["function"]
                try:
                    args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
                    res = await self.session.call_tool(fn["name"], args or {})
                    payload = "\n".join(c.text for c in res.content if c.type == "text")
                except Exception as e:  # bad JSON or unknown tool: tell the model, let it retry
                    payload = json.dumps({"error": str(e)})
                if '"error"' in payload[:20]:
                    trace["tool_errors"] += 1
                messages.append({"role": "tool", "tool_call_id": call.get("id", fn["name"]), "content": payload})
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
    agent_cls = OpenAIAgent if os.getenv("LLM_BACKEND") == "openai" else Agent
    async with agent_cls() as agent:
        text, trace = await agent.ask(question)
    print(text)
    print(trace, file=sys.stderr)


if __name__ == "__main__":
    asyncio.run(_main(" ".join(sys.argv[1:]) or "What is the churn rate by contract type?"))
