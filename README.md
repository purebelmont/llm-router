# llm-router — one switch for every Claude/Gemini call

A drop-in router so the Anthropic API stops being a single point of failure.
Primary provider = **Claude**; automatic fallback = **Gemini free tier**. When Claude
is out of credit / rate-limited / keyless, calls transparently fall back instead of 500ing.

- `llm.ts` — for the Next.js apps + `watda-cli` (Node ≥18, zero deps, uses `fetch`)
- `llm.py` — for `cursorfill` + watda Python scripts (stdlib `urllib`, zero deps)

Both share the **same env vars** and the **same behavior**.

---

## 1. Setup (per app)

Copy the relevant file into the project (e.g. `src/lib/llm.ts`, or `import llm` next to `brain.py`)
and set env vars. In each app's `.env.local` (and Vercel project settings):

```
ANTHROPIC_API_KEY=sk-ant-...          # optional; skipped automatically if missing/disabled
GEMINI_API_KEY=AIza...                # free key: https://aistudio.google.com/apikey
# while Claude credit is out, flip this and everything runs on free Gemini:
LLM_DISABLE_ANTHROPIC=1
```

> ⚠️ The Google key currently in `watda-cli/config.json` works but is **free-tier only**
> (verified: `gemini-2.5-pro` returns `limit:0`). For real traffic, make a fresh key per
> project at aistudio.google.com so you don't share one quota across all apps.

### Verified gotchas (found during testing — don't undo these)
- **`gemini-2.5-pro` is NOT free.** Free tier = `gemini-2.5-flash` (quality) and
  `gemini-2.5-flash-lite` (cheap). Defaults already set to these.
- **2.5 models "think" by default** and can spend a whole small token budget on hidden
  reasoning, returning *empty text*. The router sets `thinkingBudget: 0` by default.
  Set `GEMINI_THINKING_BUDGET=2048` to re-enable for hard reasoning tasks.

---

## 2. The API

```ts
import { complete, stream } from "@/lib/llm";

const r = await complete({
  task: "sns.generate",       // label for logs
  tier: "cheap",              // "cheap" => Gemini first (free); "quality" => Claude first
  system: "You are ...",
  messages: [{ role: "user", content: "..." }],
  maxTokens: 1024,
});
r.text; r.provider; r.fellBackFrom;   // who answered, who was skipped

// streaming:
for await (const delta of stream({ task: "chat", messages })) process.stdout.write(delta);
```

```py
import llm
r = llm.complete(task="fill.form", tier="quality", system=sys,
                 messages=[{"role":"user","content":"..."}], max_tokens=8000)
llm.stream(task="wand", on_delta=lambda d: ui.append(d),
           messages=msgs, tier="quality")   # streaming via callback
```

Image input (vision) — same shape both languages:
```
content: [{ type:"text", text:"..." },
          { type:"image", mimeType:"image/png", data: base64 }]   # ts
{"type":"image","mime_type":"image/png","data": b64}              # py
```

---

## 3. Migrating a call site

### Next.js route (Anthropic SDK → router)
```ts
// BEFORE
import Anthropic from "@anthropic-ai/sdk";
const a = new Anthropic({ apiKey: process.env.ANTHROPIC_API_KEY });
const msg = await a.messages.create({
  model: "claude-sonnet-4-6", max_tokens: 1024, system, messages,
});
const text = msg.content[0].text;

// AFTER
import { complete } from "@/lib/llm";
const { text } = await complete({ task: "bizplan", tier: "quality", system, messages, maxTokens: 1024 });
```

### cursorfill `brain.py` (SDK stream → router stream)
```py
# BEFORE
with self._client().messages.stream(model=MODEL, max_tokens=..., system=..., messages=msgs) as s:
    for t in s.text_stream: on_delta(t)

# AFTER
import llm
llm.stream(task="compose", tier="quality", system=..., messages=msgs,
           max_tokens=COMPOSE_MAX_TOKENS, on_delta=on_delta)
```

Model name is gone from the call site — the router maps `tier` → the right model per provider.

---

## 4. Task tiering — what to set per app

Set `tier:"cheap"` (free Gemini first, Claude only on fallback) for high-volume / low-stakes:
| App · task | tier |
|---|---|
| ilproai · SNS copy generation | **cheap** |
| watda · script + image-prompt generation | **cheap** |
| thanos · bulk grant scoring | **cheap** |
| cursorfill · idea brief | **cheap** |

Keep `tier:"quality"` (Claude first, Gemini fallback) for high-stakes reasoning:
| App · task | tier |
|---|---|
| ilpro-real-estate · 등기부등본 legal analysis | quality |
| hyundai-voice · drawing / spec-change review | quality |
| hq · agentic tool loop | quality |
| cursorfill · whole-form fill, vision wand | quality |

Either way, when Claude credit is out you set `LLM_DISABLE_ANTHROPIC=1` and **everything keeps
working on Gemini** — quality tiers just degrade gracefully instead of failing.

---

## 5. Not handled here (different services)
- **ElevenLabs TTS/STT** (jarvis/javis/thanos/hyundai-voice, watda) — separate concern; free
  fallbacks already exist in code (`/api/gtts`, browser Web Speech API). Worth a second router.
- **DALL-E 3 images** (ilproai, ilpro-real-estate) — watda already has a free image path
  (Pollinations / Together free tier) that could be reused.
- **OpenAI** is only used for DALL-E, nowhere else.

---

## 6. Tests

The Python router has a stdlib-only test suite (`test_llm.py`, no dependencies) covering the
pure functions and the fallback loop itself — provider HTTP calls are monkeypatched, so no
network is touched. Run it:

```
python -m unittest test_llm -v      # 35 tests
```

What's covered:
- **`_is_fallbackable`** — every fallback status code falls back; a `400`/`404` does **not** (that's our bug, not the provider being down); message-regex matches (quota/rate-limit/unauthorized…).
- **`_provider_order`** — tier ordering (quality→Claude first, cheap→Gemini first), the `LLM_DISABLE_ANTHROPIC` kill switch, `LLM_FORCE_PROVIDER`, and missing-key filtering.
- **request normalization** — `_anthropic_body` / `_gemini_body` for text, images, system, stop, temperature, and the `thinkingBudget:0` default.
- **the fallback loop (`_run`)** — primary succeeds (no fallback); falls back to Gemini on a 429; a non-fallbackable 400 raises instead of falling back; both-down raises; no-providers raises; streaming delivers deltas; the `on_result` metrics hook fires.
