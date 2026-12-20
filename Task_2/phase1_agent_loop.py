
import argparse
import json
import os
import re
from types import SimpleNamespace
from dotenv import load_dotenv
load_dotenv()

# ---------------------------------------------------------------------------
# 1. A tiny fake "document collection" (stand-in for the real retriever later)
# ---------------------------------------------------------------------------
DOCS = {
    "doc1": "Acme Robotics is a warehouse automation company founded in 2015. "
            "Its CEO is Priya Nair. Acme Robotics announced Project Falcon in 2022, "
            "a joint venture to build autonomous delivery vehicles.",
    "doc2": "Bluewave Logistics is a freight company based in Rotterdam. "
            "Its COO is Daniel Okafor. Bluewave Logistics is the logistics partner on Project Falcon.",
    "doc3": "Project Falcon is led by engineer Rahul Mehta, who joined from Acme Robotics in 2021 "
            "and now consults for Bluewave Logistics on fleet integration.",
    "doc4": "Cedar Foods is a grocery chain that signed a supply contract with Bluewave Logistics in 2023.",
    "doc5": "Orbit Labs is a satellite startup with no known partnerships.",
}


def search_documents(query: str, top_k: int = 3) -> str:
    """Toy keyword search: score = number of query words found in the doc.
    (In Phase 2 this becomes real hybrid retrieval. The agent won't know the difference.)"""
    words = set(re.findall(r"\w+", query.lower()))
    scored = []
    for doc_id, text in DOCS.items():
        score = len(words & set(re.findall(r"\w+", text.lower())))
        if score:
            scored.append((score, doc_id, text))
    scored.sort(reverse=True)
    if not scored:
        return "No documents matched."
    return "\n".join(f"[{doc_id}] {text}" for _, doc_id, text in scored[:top_k])


# Registry: tool name -> python function. The loop looks tools up here.
TOOL_FUNCS = {"search_documents": search_documents}

# The tool "menu" the LLM sees. The LLM never runs code; it only picks a name
# and arguments from this menu. THE DESCRIPTION IS PROMPT ENGINEERING: the model
# decides when to call the tool based on it.
TOOLS = [{
    "type": "function",
    "function": {
        "name": "search_documents",
        "description": "Search the document collection. Returns the most relevant passages, "
                       "each prefixed with its [doc_id]. Call it several times with different "
                       "queries to follow connections between entities.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Keywords or a short question."}},
            "required": ["query"],
        },
    },
}]

SYSTEM_PROMPT = (
    "You are a research agent. Answer ONLY from documents you retrieve with the search tool. "
    "Plan what you need, search (several times if needed), and cite doc ids like [doc1]. "
    "If the documents do not contain enough information, say so instead of guessing."
)


# ---------------------------------------------------------------------------
# 2. THE LOOP: this function is the whole idea of an agent
# ---------------------------------------------------------------------------
def run_agent(client, model: str, question: str, max_steps: int = 6) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    for step in range(1, max_steps + 1):
        # (a) Ask the LLM. It sees the WHOLE conversation so far, every time.
        response = client.chat.completions.create(model=model, messages=messages, tools=TOOLS)
        msg = response.choices[0].message

        # (b) No tool requested -> the LLM decided it is done. Return its answer.
        if not msg.tool_calls:
            print(f"\n--- step {step}: final answer ---")
            return msg.content

        # (c) Record the assistant's tool request in the history (the API requires this).
        tool_calls = []
        for c in msg.tool_calls:
            tc = {"id": c.id, "type": "function",
                  "function": {"name": c.function.name, "arguments": c.function.arguments}}
            # Gemini: echo back any provider-specific extras (thought signature)
            extra = (getattr(c, "model_extra", None) or {}).get("extra_content")
            if extra:
                tc["extra_content"] = extra
            tool_calls.append(tc)
        messages.append({"role": "assistant", "content": msg.content, "tool_calls": tool_calls})

        # (d) Actually run each requested tool, and feed results back as "tool" messages.
        for call in msg.tool_calls:
            args = json.loads(call.function.arguments)
            print(f"\n--- step {step}: LLM calls {call.function.name}({args}) ---")
            func = TOOL_FUNCS.get(call.function.name)
            result = func(**args) if func else f"Error: unknown tool {call.function.name}"
            print(result)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
        # loop back to (a): the LLM now sees the tool results and decides what to do next

    # Safety net: never let an agent loop forever (costs money, burns rate limits).
    return "Stopped: reached the step limit without a final answer."


# ---------------------------------------------------------------------------
# 3. Clients: a scripted fake LLM (no key needed) and the real thing
# ---------------------------------------------------------------------------
class FakeLLM:
    """Replays a fixed script shaped like real API responses. It does NOT reason;
    it exists so you can watch the loop mechanics without an API key.
    Notice that it never sees our code run: it only ever sees messages."""

    def __init__(self):
        self.script = [
            ("search_documents", {"query": "Acme Robotics"}),
            ("search_documents", {"query": "Bluewave Logistics"}),
            ("search_documents", {"query": "Project Falcon Rahul Mehta"}),
            ("FINAL", "Acme Robotics and Bluewave Logistics are connected in two ways: "
                      "(1) both are partners on Project Falcon [doc1][doc2]; "
                      "(2) engineer Rahul Mehta, formerly at Acme Robotics, now consults for "
                      "Bluewave Logistics and leads Project Falcon [doc3]."),
        ]
        self.i = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, model, messages, tools):
        kind, payload = self.script[self.i]
        self.i += 1
        if kind == "FINAL":
            msg = SimpleNamespace(content=payload, tool_calls=None)
        else:
            call = SimpleNamespace(
                id=f"call_{self.i}",
                function=SimpleNamespace(name=kind, arguments=json.dumps(payload)),
            )
            msg = SimpleNamespace(content=None, tool_calls=[call])
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


PROVIDERS = {
    # name: (base_url, env var holding the key, default model -- override with --model)
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "llama-3.3-70b-versatile"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY", "gemini-3.5-flash-lite"),
    "openai": (None, "OPENAI_API_KEY", "gpt-4o-mini"),
}


def make_client(provider: str, model_override: str | None):
    if provider == "fake":
        return FakeLLM(), "fake-model"
    from openai import OpenAI  # imported here so fake mode needs no install

    base_url, key_var, default_model = PROVIDERS[provider]
    return OpenAI(base_url=base_url, api_key=os.environ[key_var]), model_override or default_model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="fake", choices=["fake", *PROVIDERS])
    ap.add_argument("--model", default=None)
    ap.add_argument("--question", default="What is the connection between Acme Robotics and Bluewave Logistics? "
                                          "Any shared projects or people?")
    args = ap.parse_args()

    client, model = make_client(args.provider, args.model)
    print(f"Question: {args.question}")
    print("\nANSWER:\n" + run_agent(client, model, args.question))
