"""LLM agent loop (OpenAI Responses API): plan -> call signal tools -> write a diagnosis report.

The packyapi relay implements the Responses protocol but rejects `previous_response_id`
("only supported on Responses WebSocket v2"), so we rebuild the conversation history
ourselves and resend it in `input` on every turn.
"""
from __future__ import annotations

import json
import os

from openai import OpenAI

from .tools import SignalContext, TOOLS, call_tool

SYSTEM_PROMPT = (
    "You are SignalDoctor, a machinery fault-diagnosis agent. A rotating machine's "
    "vibration signal is available through tools. Inspect the time-domain statistics, "
    "examine the frequency spectrum and the Hilbert envelope spectrum, and reason about "
    "which fault is present (e.g. unbalance, misalignment, bearing inner/outer-race, "
    "looseness). Call tools as needed, then write a structured report with sections: "
    "1) observations, 2) fault hypothesis, 3) supporting evidence, 4) recommended action. "
    "Be concise and quantitative."
)


def run_diagnosis(x, fs, model=None, max_steps=6):
    """Run the agent over a 1-D signal sampled at `fs` Hz; return the report text."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set (see .env.example)")
    client = OpenAI(api_key=api_key, base_url=os.getenv("OPENAI_BASE_URL") or None)
    model = model or os.getenv("OPENAI_MODEL", "gpt-5.5")

    ctx = SignalContext(x, fs)
    history = [
        {
            "type": "message",
            "role": "user",
            "content": f"Diagnose this vibration signal (length {len(ctx.x)}, fs={fs} Hz).",
        }
    ]

    resp = client.responses.create(
        model=model, instructions=SYSTEM_PROMPT, input=history, tools=TOOLS
    )

    for _ in range(max_steps):
        calls = [it for it in resp.output if getattr(it, "type", "") == "function_call"]
        if not calls:
            return _extract_text(resp) or "Diagnosis produced no text."

        history.extend(_output_to_input(resp.output))
        for fc in calls:
            args = json.loads(getattr(fc, "arguments", None) or "{}")
            result = call_tool(ctx, fc.name, args)
            history.append(
                {
                    "type": "function_call_output",
                    "call_id": fc.call_id,
                    "output": json.dumps(result, ensure_ascii=False),
                }
            )
        resp = client.responses.create(
            model=model, instructions=SYSTEM_PROMPT, input=history, tools=TOOLS
        )

    return "Diagnosis did not converge within the step budget."


def _output_to_input(output):
    """Convert response output items back into Response-input items."""
    items = []
    for it in output:
        t = getattr(it, "type", "")
        if t == "function_call":
            items.append(
                {
                    "type": "function_call",
                    "call_id": it.call_id,
                    "name": it.name,
                    "arguments": it.arguments,
                }
            )
        elif t == "message":
            content = []
            for cp in getattr(it, "content", []) or []:
                if getattr(cp, "type", "") == "output_text":
                    content.append({"type": "input_text", "text": cp.text})
            if content:
                items.append({"type": "message", "role": it.role, "content": content})
    return items


def _extract_text(resp) -> str:
    parts = []
    for item in resp.output:
        if getattr(item, "type", "") == "message":
            for cp in getattr(item, "content", []) or []:
                if getattr(cp, "type", "") == "output_text":
                    parts.append(cp.text)
    return "\n".join(parts).strip()
