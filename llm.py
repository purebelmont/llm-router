"""
llm.py — shared LLM router (drop-in, stdlib only)
------------------------------------------------------------------
Python twin of llm.ts. One entry point for every Claude/Gemini call in the
Python tools (cursorfill, watda scripts).

- Primary: Anthropic (Claude). Fallback: Google Gemini (free tier).
- tier="cheap" flips the order so trivial tasks hit the free model first.
- Out-of-credit / rate-limit / missing-key on one provider transparently
  falls back to the other instead of raising.
- Pure stdlib (urllib) — no `anthropic` or `google-generativeai` dependency.

env vars (same names as llm.ts):
  ANTHROPIC_API_KEY, GEMINI_API_KEY
  LLM_DISABLE_ANTHROPIC=1        # set while Claude credit is out
  LLM_FORCE_PROVIDER=gemini      # pin one provider
  ANTHROPIC_QUALITY_MODEL / ANTHROPIC_CHEAP_MODEL
  GEMINI_QUALITY_MODEL / GEMINI_CHEAP_MODEL
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
import urllib.error
from typing import Callable, Optional

# ---------- config ----------

def _models():
    return {
        "anthropic": {
            "quality": os.environ.get("ANTHROPIC_QUALITY_MODEL", "claude-sonnet-4-6"),
            "cheap": os.environ.get("ANTHROPIC_CHEAP_MODEL", "claude-haiku-4-5"),
        },
        "gemini": {
            # NOTE: gemini-2.5-pro is NOT on the free tier (verified: returns limit:0).
            # Free tier = flash / flash-lite only. Set GEMINI_QUALITY_MODEL=gemini-2.5-pro
            # if/when you add Google billing.
            "quality": os.environ.get("GEMINI_QUALITY_MODEL", "gemini-2.5-flash"),
            "cheap": os.environ.get("GEMINI_CHEAP_MODEL", "gemini-2.5-flash-lite"),
        },
    }

_FALLBACK_STATUS = {401, 402, 403, 429, 500, 502, 503, 529}
_FALLBACK_RE = re.compile(
    r"credit|quota|rate.?limit|overloaded|insufficient|exceeded|unauthorized|api key", re.I
)


class ProviderError(Exception):
    def __init__(self, provider, status, msg):
        super().__init__(msg)
        self.provider = provider
        self.status = status


def _is_fallbackable(status, msg) -> bool:
    if status in _FALLBACK_STATUS:
        return True
    return bool(_FALLBACK_RE.search(msg or ""))


def _provider_order(tier: str, provider: Optional[str]) -> list:
    if provider:
        return [provider]
    forced = os.environ.get("LLM_FORCE_PROVIDER")
    if forced:
        return [forced]
    has_anthropic = bool(os.environ.get("ANTHROPIC_API_KEY")) and os.environ.get("LLM_DISABLE_ANTHROPIC") != "1"
    has_gemini = bool(os.environ.get("GEMINI_API_KEY"))
    order = ["gemini", "anthropic"] if tier == "cheap" else ["anthropic", "gemini"]
    return [p for p in order if (has_anthropic if p == "anthropic" else has_gemini)]


# ---------- normalization ----------

def _as_blocks(content):
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return content


def _anthropic_body(messages, system, max_tokens, temperature, stop, model, stream):
    body = {"model": model, "max_tokens": max_tokens, "stream": stream, "messages": []}
    if temperature is not None:
        body["temperature"] = temperature
    if stop:
        body["stop_sequences"] = stop
    if system:
        body["system"] = system
    for m in messages:
        blocks = []
        for b in _as_blocks(m["content"]):
            if b["type"] == "text":
                blocks.append({"type": "text", "text": b["text"]})
            else:
                blocks.append({"type": "image", "source": {
                    "type": "base64", "media_type": b["mime_type"], "data": b["data"]}})
        body["messages"].append({"role": m["role"], "content": blocks})
    return body


def _gemini_body(messages, system, max_tokens, temperature, stop):
    body = {"contents": [], "generationConfig": {"maxOutputTokens": max_tokens}}
    # 2.5 flash/flash-lite are "thinking" models: with a small token budget they can
    # spend ALL of it on hidden reasoning and return empty text. Default thinking OFF
    # for predictable output; set GEMINI_THINKING_BUDGET>0 to re-enable.
    budget = int(os.environ.get("GEMINI_THINKING_BUDGET", "0"))
    body["generationConfig"]["thinkingConfig"] = {"thinkingBudget": budget}
    if temperature is not None:
        body["generationConfig"]["temperature"] = temperature
    if stop:
        body["generationConfig"]["stopSequences"] = stop
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    for m in messages:
        parts = []
        for b in _as_blocks(m["content"]):
            if b["type"] == "text":
                parts.append({"text": b["text"]})
            else:
                parts.append({"inline_data": {"mime_type": b["mime_type"], "data": b["data"]}})
        body["contents"].append({"role": "model" if m["role"] == "assistant" else "user", "parts": parts})
    return body


def _post(url, headers, body, stream=False):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    return urllib.request.urlopen(req, timeout=300)  # caller wraps HTTPError


# ---------- per-provider calls ----------

def _anthropic_call(messages, system, max_tokens, temperature, stop, model, on_delta):
    headers = {
        "x-api-key": os.environ["ANTHROPIC_API_KEY"],
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    body = _anthropic_body(messages, system, max_tokens, temperature, stop, model, bool(on_delta))
    try:
        resp = _post("https://api.anthropic.com/v1/messages", headers, body)
    except urllib.error.HTTPError as e:
        raise ProviderError("anthropic", e.code, e.read().decode(errors="replace"))
    if not on_delta:
        j = json.loads(resp.read())
        text = "".join(c.get("text", "") for c in j.get("content", []) if c.get("type") == "text")
        return text, {"input": j.get("usage", {}).get("input_tokens"),
                      "output": j.get("usage", {}).get("output_tokens")}
    full = ""
    for raw in resp:
        line = raw.decode(errors="replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        try:
            evt = json.loads(data)
        except Exception:
            continue
        delta = (evt.get("delta") or {}).get("text")
        if delta:
            full += delta
            on_delta(delta)
    return full, {}


def _gemini_call(messages, system, max_tokens, temperature, stop, model, on_delta):
    key = os.environ["GEMINI_API_KEY"]
    body = _gemini_body(messages, system, max_tokens, temperature, stop)
    headers = {"content-type": "application/json"}
    verb = "streamGenerateContent?alt=sse&key=" if on_delta else "generateContent?key="
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:{verb}{key}"
    try:
        resp = _post(url, headers, body)
    except urllib.error.HTTPError as e:
        raise ProviderError("gemini", e.code, e.read().decode(errors="replace"))
    if not on_delta:
        j = json.loads(resp.read())
        cand = (j.get("candidates") or [{}])[0]
        text = "".join(p.get("text", "") for p in (cand.get("content", {}).get("parts") or []))
        um = j.get("usageMetadata", {})
        return text, {"input": um.get("promptTokenCount"), "output": um.get("candidatesTokenCount")}
    full = ""
    for raw in resp:
        line = raw.decode(errors="replace").strip()
        if not line.startswith("data:"):
            continue
        try:
            evt = json.loads(line[5:].strip())
        except Exception:
            continue
        cand = (evt.get("candidates") or [{}])[0]
        delta = "".join(p.get("text", "") for p in (cand.get("content", {}).get("parts") or []))
        if delta:
            full += delta
            on_delta(delta)
    return full, {}


# ---------- public API ----------

# assign llm.on_result = lambda r: ... for logging/metrics
on_result: Optional[Callable[[dict], None]] = None


def _run(task, messages, system, tier, max_tokens, temperature, stop, provider, on_delta):
    order = _provider_order(tier, provider)
    if not order:
        raise RuntimeError("llm: no provider available — set ANTHROPIC_API_KEY and/or GEMINI_API_KEY")
    models = _models()
    fell_back = []
    last = None
    for i, p in enumerate(order):
        model = models[p][tier]
        is_last = i == len(order) - 1
        try:
            call = _anthropic_call if p == "anthropic" else _gemini_call
            text, usage = call(messages, system, max_tokens, temperature, stop, model, on_delta)
            result = {"text": text, "provider": p, "model": model,
                      "fell_back_from": list(fell_back), "usage": usage, "task": task}
            if on_result:
                on_result(result)
            return result
        except ProviderError as e:
            last = e
            # for streaming we can't recover once deltas were emitted, but ProviderError
            # is raised before the stream opens, so fallback is still safe here.
            if not is_last and _is_fallbackable(e.status, str(e)):
                fell_back.append(p)
                continue
            raise
    raise RuntimeError(f'llm: all providers failed for task "{task}". last: {last}')


def complete(task, messages, system=None, tier="quality", max_tokens=1024,
             temperature=None, stop=None, provider=None) -> dict:
    """Non-streaming completion with provider fallback. Returns a result dict."""
    return _run(task, messages, system, tier, max_tokens, temperature, stop, provider, None)


def stream(task, messages, on_delta, system=None, tier="quality", max_tokens=1024,
           temperature=None, stop=None, provider=None) -> dict:
    """Streaming completion; calls on_delta(text) per chunk. Returns the final result dict."""
    return _run(task, messages, system, tier, max_tokens, temperature, stop, provider, on_delta)
