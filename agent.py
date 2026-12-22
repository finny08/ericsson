"""A minimal agentic loop: a corpus-refresh agent for Ericsson.

The agent's job: add N diverse AI-written samples to the corpus, then re-run
the eval and report what changed. You own the loop; Claude owns the decisions.

    pip3 install anthropic
    export ANTHROPIC_API_KEY=sk-ant-...
    python3 agent.py --target 5

The loop itself is ~20 lines; everything else is tools, guardrails, and stop
conditions.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

import anthropic

from corpus import add_sample, stats

MODEL = "claude-sonnet-5"
MAX_ITERATIONS = 25          # hard stop: an agent without one can loop forever
MAX_SAMPLE_WORDS = 400       # cost guard

SYSTEM = """You are a corpus-curation agent for an AI-writing detector.
Your goal: add {target} NEW AI-written text samples to the 'ai' side of the corpus.
Diversity is the point — vary genre (essay, review, story, explainer, email),
topic, tone, and length (60-{max_words} words). Write each sample yourself, then
add it with the add_ai_sample tool. Check corpus_stats first to see what exists.
When you have added {target} samples, call run_eval once, then summarize:
what you added and how the eval numbers moved. Then stop."""

TOOLS = [
    {
        "name": "corpus_stats",
        "description": "Current corpus counts and sources per label.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "add_ai_sample",
        "description": "Add one AI-written sample (label=ai) to the corpus. "
                       "Rejects duplicates and texts under 40 words.",
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "genre": {"type": "string", "description": "e.g. essay, story, review"},
            },
            "required": ["text", "genre"],
        },
    },
    {
        "name": "run_eval",
        "description": "Retrain the model and return the eval report (test-set numbers).",
        "input_schema": {"type": "object", "properties": {}},
    },
]


def execute_tool(name: str, args: dict) -> str:
    """Every tool returns a STRING the model will read. Errors are returned,
    not raised — the agent should see failures and adapt, not crash the loop."""
    try:
        if name == "corpus_stats":
            return json.dumps(stats())
        if name == "add_ai_sample":
            words = len(args["text"].split())
            if words > MAX_SAMPLE_WORDS:
                return f"error: sample too long ({words} words, max {MAX_SAMPLE_WORDS})"
            s = add_sample(args["text"], "ai", f"agent:{args.get('genre', 'unknown')}")
            return f"added {s['id']} ({s['n_words']} words, genre={args.get('genre')})"
        if name == "run_eval":
            r = subprocess.run([sys.executable, "evaluate.py"],
                               capture_output=True, text=True, timeout=120)
            return (r.stdout + r.stderr)[-2000:]
        return f"error: unknown tool {name}"
    except (ValueError, OSError, subprocess.SubprocessError) as e:
        return f"error: {e}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", type=int, default=5)
    args = p.parse_args()

    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    messages: list[dict] = [{"role": "user", "content": "Begin."}]
    system = SYSTEM.format(target=args.target, max_words=MAX_SAMPLE_WORDS)

    # ---------------------- THE AGENTIC LOOP ----------------------
    for iteration in range(1, MAX_ITERATIONS + 1):
        response = client.messages.create(
            model=MODEL, system=system, messages=messages,
            tools=TOOLS, max_tokens=2000,
        )
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            # no tool call = the agent thinks it's done
            final = "".join(b.text for b in response.content if b.type == "text")
            print(f"\n=== agent finished after {iteration} iterations ===\n{final}")
            return 0

        # execute every tool call, feed results back as the next user turn
        results = []
        for block in response.content:
            if block.type == "tool_use":
                print(f"[{iteration}] {block.name}({json.dumps(block.input)[:80]}...)")
                output = execute_tool(block.name, block.input)
                print(f"    -> {output[:100]}")
                results.append({"type": "tool_result",
                                "tool_use_id": block.id, "content": output})
        messages.append({"role": "user", "content": results})
    # ---------------------------------------------------------------

    print(f"\nSTOPPED: hit MAX_ITERATIONS ({MAX_ITERATIONS}) without finishing. "
          "Inspect the log above — this is the 'fail loudly' guardrail firing.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
