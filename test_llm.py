"""
test_llm.py — unit tests for the Python LLM router (llm.py).

Stdlib only (unittest + unittest.mock) to match the router's zero-dependency design.
No network calls: the provider HTTP functions are monkeypatched, so the fallback
loop is tested without ever hitting Anthropic or Gemini.

Run from this directory:
    python -m unittest test_llm -v
"""

import os
import unittest
from unittest import mock

import llm


# ---------------------------------------------------------------------------
# _is_fallbackable — what counts as a "try the other provider" error
# ---------------------------------------------------------------------------
class TestIsFallbackable(unittest.TestCase):
    def test_all_fallback_status_codes(self):
        for status in (401, 402, 403, 429, 500, 502, 503, 529):
            self.assertTrue(llm._is_fallbackable(status, ""), f"{status} should fall back")

    def test_non_fallback_status_codes(self):
        # A 400 (bad request) or 404 is OUR bug, not the provider being down — don't fall back.
        for status in (200, 400, 404, 422):
            self.assertFalse(llm._is_fallbackable(status, "totally fine"), f"{status} should NOT fall back")

    def test_message_regex_matches(self):
        for msg in (
            "You have insufficient credit",
            "monthly quota exceeded",
            "rate limit reached",
            "rate-limit hit",        # the optional hyphen in rate.?limit
            "model is overloaded",
            "Unauthorized request",
            "invalid api key",
        ):
            self.assertTrue(llm._is_fallbackable(None, msg), f"{msg!r} should fall back on message")

    def test_message_regex_is_case_insensitive(self):
        self.assertTrue(llm._is_fallbackable(None, "QUOTA EXCEEDED"))

    def test_benign_message_does_not_fall_back(self):
        self.assertFalse(llm._is_fallbackable(None, "the model returned a normal answer"))

    def test_none_message_is_safe(self):
        self.assertFalse(llm._is_fallbackable(None, None))


# ---------------------------------------------------------------------------
# _provider_order — who gets tried, and in what order
# ---------------------------------------------------------------------------
class TestProviderOrder(unittest.TestCase):
    def _order(self, tier="quality", provider=None, env=None):
        with mock.patch.dict(os.environ, env or {}, clear=True):
            return llm._provider_order(tier, provider)

    def test_explicit_provider_arg_overrides_everything(self):
        # Even with no keys and a force flag pointing elsewhere, the explicit arg wins.
        order = self._order(provider="gemini", env={"LLM_FORCE_PROVIDER": "anthropic"})
        self.assertEqual(order, ["gemini"])

    def test_force_provider_env(self):
        order = self._order(env={"LLM_FORCE_PROVIDER": "gemini"})
        self.assertEqual(order, ["gemini"])

    def test_quality_tier_tries_claude_first(self):
        order = self._order(tier="quality", env={"ANTHROPIC_API_KEY": "x", "GEMINI_API_KEY": "y"})
        self.assertEqual(order, ["anthropic", "gemini"])

    def test_cheap_tier_tries_gemini_first(self):
        order = self._order(tier="cheap", env={"ANTHROPIC_API_KEY": "x", "GEMINI_API_KEY": "y"})
        self.assertEqual(order, ["gemini", "anthropic"])

    def test_disable_anthropic_flag_drops_claude(self):
        order = self._order(env={"ANTHROPIC_API_KEY": "x", "GEMINI_API_KEY": "y", "LLM_DISABLE_ANTHROPIC": "1"})
        self.assertEqual(order, ["gemini"])

    def test_missing_gemini_key_drops_gemini(self):
        order = self._order(env={"ANTHROPIC_API_KEY": "x"})
        self.assertEqual(order, ["anthropic"])

    def test_no_keys_means_no_providers(self):
        self.assertEqual(self._order(env={}), [])


# ---------------------------------------------------------------------------
# _as_blocks — string vs. structured content
# ---------------------------------------------------------------------------
class TestAsBlocks(unittest.TestCase):
    def test_string_becomes_text_block(self):
        self.assertEqual(llm._as_blocks("hi"), [{"type": "text", "text": "hi"}])

    def test_list_passes_through(self):
        blocks = [{"type": "text", "text": "a"}, {"type": "image", "mime_type": "image/png", "data": "b64"}]
        self.assertIs(llm._as_blocks(blocks), blocks)


# ---------------------------------------------------------------------------
# _anthropic_body — request normalization for Claude
# ---------------------------------------------------------------------------
class TestAnthropicBody(unittest.TestCase):
    def test_basic_text_body(self):
        body = llm._anthropic_body(
            messages=[{"role": "user", "content": "hello"}],
            system="be terse", max_tokens=100, temperature=None, stop=None,
            model="claude-x", stream=False,
        )
        self.assertEqual(body["model"], "claude-x")
        self.assertEqual(body["max_tokens"], 100)
        self.assertFalse(body["stream"])
        self.assertEqual(body["system"], "be terse")
        self.assertEqual(body["messages"], [{"role": "user", "content": [{"type": "text", "text": "hello"}]}])

    def test_temperature_omitted_when_none(self):
        body = llm._anthropic_body([{"role": "user", "content": "x"}], None, 10, None, None, "m", False)
        self.assertNotIn("temperature", body)

    def test_temperature_included_when_set(self):
        body = llm._anthropic_body([{"role": "user", "content": "x"}], None, 10, 0.7, None, "m", False)
        self.assertEqual(body["temperature"], 0.7)

    def test_stop_becomes_stop_sequences(self):
        body = llm._anthropic_body([{"role": "user", "content": "x"}], None, 10, None, ["END"], "m", False)
        self.assertEqual(body["stop_sequences"], ["END"])

    def test_image_block_maps_to_base64_source(self):
        msg = {"role": "user", "content": [{"type": "image", "mime_type": "image/png", "data": "BASE64"}]}
        body = llm._anthropic_body([msg], None, 10, None, None, "m", False)
        self.assertEqual(
            body["messages"][0]["content"][0],
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "BASE64"}},
        )


# ---------------------------------------------------------------------------
# _gemini_body — request normalization for Gemini (different shape entirely)
# ---------------------------------------------------------------------------
class TestGeminiBody(unittest.TestCase):
    def test_thinking_budget_defaults_to_zero(self):
        # The whole reason this default exists: 2.5 models otherwise burn the token
        # budget on hidden reasoning and return empty text.
        with mock.patch.dict(os.environ, {}, clear=True):
            body = llm._gemini_body([{"role": "user", "content": "x"}], None, 50, None, None)
        self.assertEqual(body["generationConfig"]["thinkingConfig"]["thinkingBudget"], 0)
        self.assertEqual(body["generationConfig"]["maxOutputTokens"], 50)

    def test_thinking_budget_override_from_env(self):
        with mock.patch.dict(os.environ, {"GEMINI_THINKING_BUDGET": "2048"}, clear=True):
            body = llm._gemini_body([{"role": "user", "content": "x"}], None, 50, None, None)
        self.assertEqual(body["generationConfig"]["thinkingConfig"]["thinkingBudget"], 2048)

    def test_assistant_role_maps_to_model(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            body = llm._gemini_body([{"role": "assistant", "content": "prior"}], None, 10, None, None)
        self.assertEqual(body["contents"][0]["role"], "model")

    def test_system_becomes_system_instruction(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            body = llm._gemini_body([{"role": "user", "content": "x"}], "sys text", 10, None, None)
        self.assertEqual(body["systemInstruction"], {"parts": [{"text": "sys text"}]})

    def test_stop_becomes_stop_sequences(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            body = llm._gemini_body([{"role": "user", "content": "x"}], None, 10, None, ["STOP"])
        self.assertEqual(body["generationConfig"]["stopSequences"], ["STOP"])

    def test_image_block_maps_to_inline_data(self):
        msg = {"role": "user", "content": [{"type": "image", "mime_type": "image/jpeg", "data": "B64"}]}
        with mock.patch.dict(os.environ, {}, clear=True):
            body = llm._gemini_body([msg], None, 10, None, None)
        self.assertEqual(body["contents"][0]["parts"][0], {"inline_data": {"mime_type": "image/jpeg", "data": "B64"}})


# ---------------------------------------------------------------------------
# _models — defaults and env overrides
# ---------------------------------------------------------------------------
class TestModels(unittest.TestCase):
    def test_defaults(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            m = llm._models()
        self.assertEqual(m["anthropic"]["quality"], "claude-sonnet-4-6")
        self.assertEqual(m["anthropic"]["cheap"], "claude-haiku-4-5")
        self.assertEqual(m["gemini"]["quality"], "gemini-2.5-flash")
        self.assertEqual(m["gemini"]["cheap"], "gemini-2.5-flash-lite")

    def test_env_override(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_QUALITY_MODEL": "claude-custom"}, clear=True):
            m = llm._models()
        self.assertEqual(m["anthropic"]["quality"], "claude-custom")


# ---------------------------------------------------------------------------
# _run — the fallback loop itself (the heart of the router)
# Provider HTTP calls are monkeypatched so no network is touched.
# ---------------------------------------------------------------------------
class TestRunFallback(unittest.TestCase):
    BOTH_KEYS = {"ANTHROPIC_API_KEY": "a", "GEMINI_API_KEY": "g"}

    def setUp(self):
        # Make sure the optional metrics hook never leaks between tests.
        llm.on_result = None

    def _ok(self, text):
        def _call(messages, system, max_tokens, temperature, stop, model, on_delta):
            if on_delta:
                on_delta(text)
            return text, {"input": 1, "output": 2}
        return _call

    def _fail(self, status, msg="boom"):
        def _call(*args, **kwargs):
            raise llm.ProviderError("anthropic", status, msg)
        return _call

    def test_primary_succeeds_no_fallback(self):
        with mock.patch.dict(os.environ, self.BOTH_KEYS, clear=True), \
             mock.patch.object(llm, "_anthropic_call", self._ok("claude says hi")), \
             mock.patch.object(llm, "_gemini_call", self._fail(500)):
            r = llm.complete(task="t", messages=[{"role": "user", "content": "x"}])
        self.assertEqual(r["text"], "claude says hi")
        self.assertEqual(r["provider"], "anthropic")
        self.assertEqual(r["fell_back_from"], [])

    def test_falls_back_to_gemini_on_429(self):
        with mock.patch.dict(os.environ, self.BOTH_KEYS, clear=True), \
             mock.patch.object(llm, "_anthropic_call", self._fail(429, "rate limit")), \
             mock.patch.object(llm, "_gemini_call", self._ok("gemini saves the day")):
            r = llm.complete(task="t", messages=[{"role": "user", "content": "x"}])
        self.assertEqual(r["text"], "gemini saves the day")
        self.assertEqual(r["provider"], "gemini")
        self.assertEqual(r["fell_back_from"], ["anthropic"])

    def test_non_fallbackable_error_raises_immediately(self):
        # A 400 from the primary is a real bug — it must NOT silently fall back.
        with mock.patch.dict(os.environ, self.BOTH_KEYS, clear=True), \
             mock.patch.object(llm, "_anthropic_call", self._fail(400, "bad request")), \
             mock.patch.object(llm, "_gemini_call", self._ok("should never run")):
            with self.assertRaises(llm.ProviderError):
                llm.complete(task="t", messages=[{"role": "user", "content": "x"}])

    def test_both_providers_down_raises_runtime_error(self):
        with mock.patch.dict(os.environ, self.BOTH_KEYS, clear=True), \
             mock.patch.object(llm, "_anthropic_call", self._fail(503)), \
             mock.patch.object(llm, "_gemini_call", self._fail(503)):
            with self.assertRaises(Exception):
                llm.complete(task="t", messages=[{"role": "user", "content": "x"}])

    def test_no_providers_configured_raises(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                llm.complete(task="t", messages=[{"role": "user", "content": "x"}])

    def test_streaming_delivers_deltas_and_returns_result(self):
        chunks = []
        with mock.patch.dict(os.environ, self.BOTH_KEYS, clear=True), \
             mock.patch.object(llm, "_anthropic_call", self._ok("streamed")):
            r = llm.stream(task="t", on_delta=chunks.append,
                           messages=[{"role": "user", "content": "x"}])
        self.assertEqual(chunks, ["streamed"])
        self.assertEqual(r["text"], "streamed")

    def test_on_result_hook_is_called(self):
        seen = {}
        llm.on_result = lambda res: seen.update(res)
        try:
            with mock.patch.dict(os.environ, self.BOTH_KEYS, clear=True), \
                 mock.patch.object(llm, "_anthropic_call", self._ok("hi")):
                llm.complete(task="metrics-test", messages=[{"role": "user", "content": "x"}])
        finally:
            llm.on_result = None
        self.assertEqual(seen.get("task"), "metrics-test")
        self.assertEqual(seen.get("provider"), "anthropic")


if __name__ == "__main__":
    unittest.main(verbosity=2)
