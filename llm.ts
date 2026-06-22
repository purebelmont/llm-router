/**
 * llm.ts — shared LLM router (drop-in, zero dependencies)
 * ------------------------------------------------------------------
 * One entry point for every Claude/Gemini call across the portfolio.
 * - Primary provider: Anthropic (Claude). Fallback: Google Gemini (free tier).
 * - `tier: "cheap"` flips the order so trivial tasks hit the free model first.
 * - If a provider is out of credit / rate-limited / has no key, it transparently
 *   falls back to the other one instead of throwing a 500.
 *
 * Talks to both APIs over plain `fetch` — no @anthropic-ai/sdk, no google sdk.
 * Works in Next.js route handlers (Node runtime) and in plain node scripts (>=18).
 *
 * ----- env vars -----
 *   ANTHROPIC_API_KEY            Claude key (optional — skipped if missing)
 *   GEMINI_API_KEY               Google AI Studio key (free: aistudio.google.com/apikey)
 *   LLM_DISABLE_ANTHROPIC=1      hard-skip Anthropic (set this while credit is out)
 *   LLM_FORCE_PROVIDER=gemini    pin every call to one provider (debug/test)
 *   ANTHROPIC_QUALITY_MODEL      default claude-sonnet-4-6
 *   ANTHROPIC_CHEAP_MODEL        default claude-haiku-4-5
 *   GEMINI_QUALITY_MODEL         default gemini-2.5-pro
 *   GEMINI_CHEAP_MODEL           default gemini-2.5-flash
 */

// ---------- public types ----------

export type Tier = "quality" | "cheap";
export type Provider = "anthropic" | "gemini";

export interface ImageBlock {
  type: "image";
  mimeType: string; // e.g. "image/png", "image/jpeg"
  data: string; // base64, no data: prefix
}
export interface TextBlock {
  type: "text";
  text: string;
}
export type Block = TextBlock | ImageBlock;

export interface Message {
  role: "user" | "assistant";
  content: string | Block[];
}

export interface LLMRequest {
  /** short label for logs/metrics, e.g. "sns.generate" */
  task: string;
  /** "quality" => Claude first; "cheap" => Gemini first. Default "quality". */
  tier?: Tier;
  system?: string;
  messages: Message[];
  maxTokens?: number;
  temperature?: number;
  stop?: string[];
  /** force a single provider for this call (overrides tier) */
  provider?: Provider;
}

export interface LLMResult {
  text: string;
  provider: Provider;
  model: string;
  /** providers that were tried and failed before this one succeeded */
  fellBackFrom: Provider[];
  usage?: { inputTokens?: number; outputTokens?: number };
}

// ---------- config ----------

const env = (k: string) => process.env[k];

const MODELS: Record<Provider, Record<Tier, string>> = {
  anthropic: {
    quality: env("ANTHROPIC_QUALITY_MODEL") || "claude-sonnet-4-6",
    cheap: env("ANTHROPIC_CHEAP_MODEL") || "claude-haiku-4-5",
  },
  gemini: {
    // NOTE: gemini-2.5-pro is NOT on the free tier (verified: returns limit:0).
    // Free tier = flash / flash-lite only. Set GEMINI_QUALITY_MODEL=gemini-2.5-pro
    // if/when you add Google billing.
    quality: env("GEMINI_QUALITY_MODEL") || "gemini-2.5-flash",
    cheap: env("GEMINI_CHEAP_MODEL") || "gemini-2.5-flash-lite",
  },
};

/** Decide provider order for a request. */
function providerOrder(req: LLMRequest): Provider[] {
  if (req.provider) return [req.provider];
  if (env("LLM_FORCE_PROVIDER"))
    return [env("LLM_FORCE_PROVIDER") as Provider];

  const hasAnthropic = !!env("ANTHROPIC_API_KEY") && env("LLM_DISABLE_ANTHROPIC") !== "1";
  const hasGemini = !!env("GEMINI_API_KEY");

  const tier = req.tier || "quality";
  let order: Provider[] = tier === "cheap" ? ["gemini", "anthropic"] : ["anthropic", "gemini"];

  // drop providers we have no key for (or that are disabled)
  order = order.filter((p) => (p === "anthropic" ? hasAnthropic : hasGemini));
  return order;
}

/** Errors that should trigger fallback to the next provider rather than bubbling up. */
function isFallbackable(status?: number, msg?: string): boolean {
  if (status && [401, 402, 403, 429, 500, 502, 503, 529].includes(status)) return true;
  const m = (msg || "").toLowerCase();
  return /credit|quota|rate.?limit|overloaded|insufficient|exceeded|unauthorized|api key/.test(m);
}

class ProviderError extends Error {
  constructor(public provider: Provider, public status: number | undefined, msg: string) {
    super(msg);
  }
}

// ---------- normalization helpers ----------

function asBlocks(content: string | Block[]): Block[] {
  return typeof content === "string" ? [{ type: "text", text: content }] : content;
}

// ---------- Anthropic ----------

function toAnthropicBody(req: LLMRequest, model: string, stream: boolean) {
  return {
    model,
    max_tokens: req.maxTokens ?? 1024,
    ...(req.temperature != null ? { temperature: req.temperature } : {}),
    ...(req.stop ? { stop_sequences: req.stop } : {}),
    ...(req.system ? { system: req.system } : {}),
    stream,
    messages: req.messages.map((m) => ({
      role: m.role,
      content: asBlocks(m.content).map((b) =>
        b.type === "text"
          ? { type: "text", text: b.text }
          : { type: "image", source: { type: "base64", media_type: b.mimeType, data: b.data } }
      ),
    })),
  };
}

async function anthropicComplete(req: LLMRequest, model: string): Promise<LLMResult> {
  const res = await fetch("https://api.anthropic.com/v1/messages", {
    method: "POST",
    headers: {
      "x-api-key": env("ANTHROPIC_API_KEY")!,
      "anthropic-version": "2023-06-01",
      "content-type": "application/json",
    },
    body: JSON.stringify(toAnthropicBody(req, model, false)),
  });
  if (!res.ok) throw new ProviderError("anthropic", res.status, await res.text());
  const j = await res.json();
  const text = (j.content || []).filter((c: any) => c.type === "text").map((c: any) => c.text).join("");
  return {
    text,
    provider: "anthropic",
    model,
    fellBackFrom: [],
    usage: { inputTokens: j.usage?.input_tokens, outputTokens: j.usage?.output_tokens },
  };
}

// ---------- Gemini ----------

function toGeminiBody(req: LLMRequest, _model: string) {
  return {
    ...(req.system ? { systemInstruction: { parts: [{ text: req.system }] } } : {}),
    contents: req.messages.map((m) => ({
      role: m.role === "assistant" ? "model" : "user",
      parts: asBlocks(m.content).map((b) =>
        b.type === "text"
          ? { text: b.text }
          : { inline_data: { mime_type: b.mimeType, data: b.data } }
      ),
    })),
    generationConfig: {
      maxOutputTokens: req.maxTokens ?? 1024,
      // 2.5 flash/flash-lite are "thinking" models: with a small token budget they can
      // spend ALL of it on hidden reasoning and return empty text. Default thinking OFF
      // for predictable output; set GEMINI_THINKING_BUDGET>0 to re-enable.
      thinkingConfig: { thinkingBudget: parseInt(env("GEMINI_THINKING_BUDGET") || "0", 10) },
      ...(req.temperature != null ? { temperature: req.temperature } : {}),
      ...(req.stop ? { stopSequences: req.stop } : {}),
    },
  };
}

async function geminiComplete(req: LLMRequest, model: string): Promise<LLMResult> {
  const url = `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent?key=${env("GEMINI_API_KEY")}`;
  const res = await fetch(url, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(toGeminiBody(req, model)),
  });
  if (!res.ok) throw new ProviderError("gemini", res.status, await res.text());
  const j = await res.json();
  const text = (j.candidates?.[0]?.content?.parts || []).map((p: any) => p.text || "").join("");
  return {
    text,
    provider: "gemini",
    model,
    fellBackFrom: [],
    usage: {
      inputTokens: j.usageMetadata?.promptTokenCount,
      outputTokens: j.usageMetadata?.candidatesTokenCount,
    },
  };
}

// ---------- public API ----------

/** optional hook for logging/metrics; assign llm.onResult = (r) => {...} */
export const hooks: { onResult?: (r: LLMResult & { task: string }) => void } = {};

/**
 * Run a completion with automatic provider fallback.
 * @throws if every available provider fails.
 */
export async function complete(req: LLMRequest): Promise<LLMResult> {
  const order = providerOrder(req);
  if (order.length === 0)
    throw new Error("llm: no provider available — set ANTHROPIC_API_KEY and/or GEMINI_API_KEY");

  const tier = req.tier || "quality";
  const fellBackFrom: Provider[] = [];
  let lastErr: unknown;

  for (const p of order) {
    const model = MODELS[p][tier];
    try {
      const r = p === "anthropic" ? await anthropicComplete(req, model) : await geminiComplete(req, model);
      r.fellBackFrom = [...fellBackFrom];
      hooks.onResult?.({ ...r, task: req.task });
      return r;
    } catch (e) {
      lastErr = e;
      const status = e instanceof ProviderError ? e.status : undefined;
      if (isFallbackable(status, (e as Error).message)) {
        fellBackFrom.push(p);
        continue; // try next provider
      }
      throw e; // genuine bug (bad request etc.) — don't mask it
    }
  }
  throw new Error(`llm: all providers failed for task "${req.task}". last: ${(lastErr as Error)?.message}`);
}

// ---------- streaming ----------

async function* parseSSE(res: Response): AsyncGenerator<string> {
  const reader = res.body!.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    const lines = buf.split("\n");
    buf = lines.pop() || "";
    for (const line of lines) {
      const t = line.trim();
      if (t.startsWith("data:")) yield t.slice(5).trim();
    }
  }
}

/**
 * Stream text deltas with fallback *before the first token*.
 * (Once tokens start flowing on one provider we can't switch mid-stream.)
 */
export async function* stream(req: LLMRequest): AsyncGenerator<string, LLMResult> {
  const order = providerOrder(req);
  if (order.length === 0)
    throw new Error("llm: no provider available — set ANTHROPIC_API_KEY and/or GEMINI_API_KEY");

  const tier = req.tier || "quality";
  const fellBackFrom: Provider[] = [];

  for (let i = 0; i < order.length; i++) {
    const p = order[i];
    const model = MODELS[p][tier];
    const isLast = i === order.length - 1;
    let full = "";
    let started = false;

    try {
      if (p === "anthropic") {
        const res = await fetch("https://api.anthropic.com/v1/messages", {
          method: "POST",
          headers: {
            "x-api-key": env("ANTHROPIC_API_KEY")!,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
          },
          body: JSON.stringify(toAnthropicBody(req, model, true)),
        });
        if (!res.ok) throw new ProviderError("anthropic", res.status, await res.text());
        for await (const data of parseSSE(res)) {
          if (data === "[DONE]") break;
          let evt: any;
          try { evt = JSON.parse(data); } catch { continue; }
          const delta = evt?.delta?.text;
          if (delta) { started = true; full += delta; yield delta; }
        }
      } else {
        const url = `https://generativelanguage.googleapis.com/v1beta/models/${model}:streamGenerateContent?alt=sse&key=${env("GEMINI_API_KEY")}`;
        const res = await fetch(url, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify(toGeminiBody(req, model)),
        });
        if (!res.ok) throw new ProviderError("gemini", res.status, await res.text());
        for await (const data of parseSSE(res)) {
          let evt: any;
          try { evt = JSON.parse(data); } catch { continue; }
          const delta = (evt?.candidates?.[0]?.content?.parts || []).map((x: any) => x.text || "").join("");
          if (delta) { started = true; full += delta; yield delta; }
        }
      }

      const result: LLMResult = { text: full, provider: p, model, fellBackFrom: [...fellBackFrom] };
      hooks.onResult?.({ ...result, task: req.task });
      return result;
    } catch (e) {
      const status = e instanceof ProviderError ? e.status : undefined;
      // only safe to fall back if nothing was emitted yet and another provider remains
      if (!started && !isLast && isFallbackable(status, (e as Error).message)) {
        fellBackFrom.push(p);
        continue;
      }
      throw e;
    }
  }
  throw new Error(`llm: all providers failed (stream) for task "${req.task}"`);
}
