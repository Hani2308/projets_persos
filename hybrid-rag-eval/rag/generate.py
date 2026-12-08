"""Answer generation with citations and an explicit "I don't know".

The model gets the top-k passages, numbered, and must return JSON:
    {"answer": str | null, "citations": [int], "evidence": str}
answer=null means the passages do not contain the answer. The evidence string must be
copied verbatim from a cited passage; `check_grounding` verifies that, so an answer whose
quote cannot be found is treated as an abstention rather than shown to a user.

Two backends:
- anthropic: Claude through the official SDK (ANTHROPIC_API_KEY)
- openai-compatible: anything speaking /v1/chat/completions, e.g. Ollama
  (base_url=http://localhost:11434/v1, model=qwen2.5:7b), vLLM, LM Studio
"""
import json
import os
import re

SYSTEM = """You answer questions using only the numbered passages provided.
Rules:
- If the passages do not contain the answer, set "answer" to null. Do not guess.
- Keep the answer short: the exact span (a name, date, number or short phrase), not a sentence.
- "evidence" is a sentence copied word for word from the passage you used.
- "citations" lists the passage numbers you used.
Reply with a single JSON object and nothing else:
{"answer": string or null, "citations": [int], "evidence": string}"""


def build_prompt(question, passages):
    blocks = [f"[{i}] ({p.title}) {p.text}" for i, p in enumerate(passages, 1)]
    return "Passages:\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def parse(raw):
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return {"answer": None, "citations": [], "evidence": "", "parse_error": True}
    try:
        out = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {"answer": None, "citations": [], "evidence": "", "parse_error": True}
    out.setdefault("citations", [])
    out.setdefault("evidence", "")
    if isinstance(out.get("answer"), str) and not out["answer"].strip():
        out["answer"] = None
    return out


def _squash(s):
    return re.sub(r"\s+", " ", s).strip().lower()


def check_grounding(out, passages):
    """True if the evidence quote appears in one of the cited passages."""
    if out.get("answer") is None:
        return True
    ev = _squash(out.get("evidence", ""))
    if len(ev) < 10:
        return False
    cited = [passages[c - 1] for c in out["citations"] if isinstance(c, int) and 1 <= c <= len(passages)]
    return any(ev in _squash(p.text) for p in cited)


class Claude:
    def __init__(self, model="claude-haiku-5-5", max_tokens=300):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model, self.max_tokens = model, max_tokens

    def __call__(self, question, passages):
        msg = self.client.messages.create(
            model=self.model, max_tokens=self.max_tokens, system=SYSTEM,
            messages=[{"role": "user", "content": build_prompt(question, passages)}],
        )
        text = "".join(b.text for b in msg.content if b.type == "text")
        return text, {"input_tokens": msg.usage.input_tokens, "output_tokens": msg.usage.output_tokens}


class OpenAICompatible:
    def __init__(self, model, base_url=None, api_key=None, max_tokens=300):
        import httpx
        self.url = (base_url or os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")).rstrip("/") + "/chat/completions"
        self.headers = {"Authorization": f"Bearer {api_key or os.getenv('LLM_API_KEY', 'none')}"}
        self.model, self.max_tokens = model, max_tokens
        self.http = httpx.Client(timeout=120)

    def __call__(self, question, passages):
        r = self.http.post(self.url, headers=self.headers, json={
            "model": self.model, "temperature": 0, "max_tokens": self.max_tokens,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": build_prompt(question, passages)}],
        })
        r.raise_for_status()
        body = r.json()
        return body["choices"][0]["message"]["content"], body.get("usage", {})


def answer(llm, question, passages):
    raw, usage = llm(question, passages)
    out = parse(raw)
    out["grounded"] = check_grounding(out, passages)
    if not out["grounded"]:
        out["answer"] = None
    out["usage"] = usage
    return out
