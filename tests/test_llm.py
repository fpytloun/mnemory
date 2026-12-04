"""Tests for mnemory.llm — LLM client helpers."""

from __future__ import annotations

import json
from unittest.mock import patch

import httpx
import pytest
from openai import BadRequestError, OpenAI

from mnemory.config import LLMConfig
from mnemory.llm import LLMClient, _clean_response, parse_json_response

# ── _clean_response ──────────────────────────────────────────────────


class TestCleanResponse:
    def test_plain_json(self):
        assert _clean_response('{"key": "value"}') == '{"key": "value"}'

    def test_strips_markdown_json_fence(self):
        text = '```json\n{"key": "value"}\n```'
        assert _clean_response(text) == '{"key": "value"}'

    def test_strips_markdown_fence_no_language(self):
        text = '```\n{"key": "value"}\n```'
        assert _clean_response(text) == '{"key": "value"}'

    def test_strips_think_blocks(self):
        text = '<think>Some reasoning here</think>{"key": "value"}'
        assert _clean_response(text) == '{"key": "value"}'

    def test_strips_multiline_think_blocks(self):
        text = '<think>\nStep 1\nStep 2\n</think>\n{"key": "value"}'
        result = _clean_response(text)
        assert '"key"' in result
        assert "<think>" not in result

    def test_strips_whitespace(self):
        assert _clean_response("  hello  ") == "hello"

    def test_empty_string(self):
        assert _clean_response("") == ""


# ── parse_json_response ──────────────────────────────────────────────


class TestParseJsonResponse:
    def test_valid_json(self):
        result = parse_json_response('{"key": "value"}')
        assert result == {"key": "value"}

    def test_json_in_markdown_fence(self):
        text = '```json\n{"key": "value"}\n```'
        result = parse_json_response(text)
        assert result == {"key": "value"}

    def test_json_with_surrounding_text(self):
        text = 'Here is the result: {"key": "value"} done.'
        result = parse_json_response(text)
        assert result == {"key": "value"}

    def test_invalid_json_raises(self):
        with pytest.raises(ValueError, match="Could not parse JSON"):
            parse_json_response("not json at all")

    def test_array_json_raises(self):
        """parse_json_response expects a dict, not a list."""
        with pytest.raises(ValueError, match="Could not parse JSON"):
            parse_json_response("[1, 2, 3]")

    def test_nested_json(self):
        text = '{"memories": [{"text": "hello", "action": "ADD"}]}'
        result = parse_json_response(text)
        assert "memories" in result
        assert len(result["memories"]) == 1

    def test_json_with_think_block(self):
        text = '<think>reasoning</think>{"key": "value"}'
        result = parse_json_response(text)
        assert result == {"key": "value"}


# ── LLMClient._build_params reasoning_effort ────────────────────────


class TestBuildParamsReasoningEffort:
    """Test per-call reasoning_effort override in _build_params."""

    @staticmethod
    def _make_client(reasoning_effort: str | None = None) -> LLMClient:
        config = LLMConfig(
            model="test-model",
            base_url="http://localhost",
            api_key="test-key",
            reasoning_effort=reasoning_effort,
        )
        with patch("mnemory.llm.OpenAI"):
            return LLMClient(config)

    def test_no_effort_set(self):
        """No instance or per-call effort → param not in output."""
        client = self._make_client(reasoning_effort=None)
        params = client._build_params([], None, 0.1, 2000)
        assert "reasoning_effort" not in params

    def test_instance_effort_used(self):
        """Instance-level effort is used when no per-call override."""
        client = self._make_client(reasoning_effort="minimal")
        params = client._build_params([], None, 0.1, 2000)
        assert params["reasoning_effort"] == "minimal"

    def test_per_call_overrides_instance(self):
        """Per-call effort overrides instance-level effort."""
        client = self._make_client(reasoning_effort="minimal")
        params = client._build_params([], None, 0.1, 2000, reasoning_effort="high")
        assert params["reasoning_effort"] == "high"

    def test_per_call_with_no_instance(self):
        """Per-call effort works even when instance has no default."""
        client = self._make_client(reasoning_effort=None)
        params = client._build_params([], None, 0.1, 2000, reasoning_effort="medium")
        assert params["reasoning_effort"] == "medium"

    def test_param_fix_suppresses_effort(self):
        """If model rejected reasoning_effort, it's omitted even if set."""
        client = self._make_client(reasoning_effort="high")
        client._param_fixes["reasoning_effort"] = "remove"
        params = client._build_params([], None, 0.1, 2000)
        assert "reasoning_effort" not in params

    def test_param_fix_suppresses_per_call_effort(self):
        """If model rejected reasoning_effort, per-call override is also omitted."""
        client = self._make_client(reasoning_effort=None)
        client._param_fixes["reasoning_effort"] = "remove"
        params = client._build_params([], None, 0.1, 2000, reasoning_effort="high")
        assert "reasoning_effort" not in params


# ── Open-weight servers (vLLM, Ollama) ──────────────────────────────


def _client_with_server(handler, monkeypatch, **config) -> LLMClient:
    """LLMClient whose OpenAI SDK talks to an in-process fake server."""
    real_openai = OpenAI

    def make_openai(**kwargs):
        return real_openai(
            **kwargs,
            max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )

    monkeypatch.setattr("mnemory.llm.OpenAI", make_openai)
    return LLMClient(
        LLMConfig(model="qwen", base_url="http://vllm/v1", api_key="none", **config)
    )


def _completion(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "c",
            "object": "chat.completion",
            "created": 0,
            "model": "qwen",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": content},
                }
            ],
        },
    )


class TestOpenWeightServers:
    def test_strips_reasoning_without_opening_think_tag(self):
        # Qwen3 on vLLM without a reasoning parser: <think> is in the prompt.
        text = (
            'I must return {"key": ...}.\nLet me check.\n</think>\n\n{"key": "value"}'
        )
        assert parse_json_response(text) == {"key": "value"}

    def test_keeps_json_that_mentions_think_tag(self):
        text = '{"text": "User wrote </think> in a prompt"}'
        assert parse_json_response(text) == {"text": "User wrote </think> in a prompt"}

    def test_keeps_think_tag_in_answer_after_reasoning(self):
        text = 'Let me check.\n</think>\n{"text": "User wrote <think>x</think>"}'
        assert parse_json_response(text) == {"text": "User wrote <think>x</think>"}

    def test_keeps_plain_text_answer_with_think_tag(self):
        assert _clean_response("The closing tag is </think>.") == (
            "The closing tag is </think>."
        )

    def test_drops_reasoning_effort_rejected_by_ollama(self, monkeypatch):
        requests = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            requests.append(body)
            if "reasoning_effort" in body:
                return httpx.Response(
                    400,
                    json={
                        "error": {
                            # Ollama; the model label can look like a field.
                            "message": '"temperature" does not support thinking',
                            "type": "invalid_request_error",
                            "param": None,
                            "code": None,
                        }
                    },
                )
            return _completion('{"ok": true}')

        client = _client_with_server(handler, monkeypatch, reasoning_effort="low")
        messages = [{"role": "user", "content": "hi"}]

        assert client.generate(messages) == '{"ok": true}'
        assert client.generate(messages) == '{"ok": true}'
        assert [("reasoning_effort" in r) for r in requests] == [True, False, False]
        assert all(r["temperature"] == 0.1 for r in requests)

    def test_sends_extra_body_and_max_tokens_from_env(self, monkeypatch):
        monkeypatch.setenv(
            "LLM_EXTRA_BODY", '{"chat_template_kwargs": {"enable_thinking": false}}'
        )
        monkeypatch.setenv("LLM_MAX_TOKENS", "4096")
        requests = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(json.loads(request.content))
            return _completion('{"ok": true}')

        client = _client_with_server(handler, monkeypatch)
        client.generate([{"role": "user", "content": "hi"}])

        assert requests[0]["chat_template_kwargs"] == {"enable_thinking": False}
        assert requests[0]["max_tokens"] == 4096

    def test_fixes_parameter_named_in_reasoning_model_error(self, monkeypatch):
        requests = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            requests.append(body)
            if "max_tokens" in body:
                return httpx.Response(
                    400,
                    json={
                        "error": {
                            "message": "Unsupported parameter 'max_tokens' "
                            "for this reasoning model",
                            "param": None,
                            "code": None,
                        }
                    },
                )
            return _completion('{"ok": true}')

        client = _client_with_server(handler, monkeypatch, reasoning_effort="low")
        client.generate([{"role": "user", "content": "hi"}])

        assert requests[-1]["reasoning_effort"] == "low"
        assert requests[-1]["max_completion_tokens"] == 16384

    def test_unrelated_bad_request_keeps_parameters(self, monkeypatch):
        requests = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(json.loads(request.content))
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "This model's maximum context length is 8192 "
                        "tokens. However, you requested 16484 tokens "
                        "(100 in the messages, 16384 in the completion).",
                        "type": "BadRequestError",
                        "param": None,
                        "code": 400,
                    }
                },
            )

        client = _client_with_server(handler, monkeypatch, reasoning_effort="low")

        with pytest.raises(BadRequestError):
            client.generate([{"role": "user", "content": "hi"}])
        assert len(requests) == 1

    def test_rejects_extra_body_overriding_request_fields(self, monkeypatch):
        monkeypatch.setenv("LLM_EXTRA_BODY", '{"reasoning_effort": "high"}')
        with pytest.raises(ValueError, match="reasoning_effort"):
            LLMConfig()

    def test_rejects_non_object_extra_body(self, monkeypatch):
        monkeypatch.setenv("LLM_EXTRA_BODY", "[1]")
        with pytest.raises(ValueError, match="LLM_EXTRA_BODY"):
            LLMConfig()
