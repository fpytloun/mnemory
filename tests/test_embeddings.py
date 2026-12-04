"""Tests for mnemory.embeddings against OpenAI-compatible servers."""

from __future__ import annotations

import json

import httpx
import pytest
from openai import BadRequestError, OpenAI

from mnemory.config import EmbedConfig
from mnemory.embeddings import EmbeddingClient


def _client(handler, monkeypatch, dims: int) -> EmbeddingClient:
    real_openai = OpenAI

    def make_openai(**kwargs):
        return real_openai(
            **kwargs,
            max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )

    monkeypatch.setattr("mnemory.embeddings.OpenAI", make_openai)
    return EmbeddingClient(
        EmbedConfig(
            model="BAAI/bge-m3", base_url="http://vllm/v1", api_key="x", dims=dims
        )
    )


def _embeddings(count: int, size: int) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "object": "list",
            "model": "BAAI/bge-m3",
            "data": [
                {"object": "embedding", "index": i, "embedding": [float(i)] * size}
                for i in range(count)
            ],
            "usage": {"prompt_tokens": 1, "total_tokens": 1},
        },
    )


def test_omits_dimensions_for_model_without_matryoshka(monkeypatch):
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        if "dimensions" in body:
            # vLLM response for a model without Matryoshka support.
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": 'Model "BAAI/bge-m3" does not support matryoshka '
                        "representation, changing output dimensions will lead "
                        "to poor results.",
                        "type": "BadRequestError",
                        "param": None,
                        "code": 400,
                    }
                },
            )
        return _embeddings(len(body["input"]), 1024)

    client = _client(handler, monkeypatch, dims=1024)

    assert client.embed("a") == [0.0] * 1024
    assert client.embed_batch(["a", "b"]) == [[0.0] * 1024, [1.0] * 1024]
    assert [("dimensions" in r) for r in requests] == [True, False, False]


def test_sends_dimensions_when_supported(monkeypatch):
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        return _embeddings(1, body["dimensions"])

    client = _client(handler, monkeypatch, dims=256)

    assert len(client.embed("a")) == 256
    assert requests[0]["dimensions"] == 256


def test_unrelated_bad_request_keeps_dimensions(monkeypatch):
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        if body["input"] == ["too long text about dimensions"]:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Input 'too long text about dimensions' exceeds "
                        "the maximum context length",
                        "type": "BadRequestError",
                        "param": None,
                        "code": 400,
                    }
                },
            )
        return _embeddings(1, body["dimensions"])

    client = _client(handler, monkeypatch, dims=256)

    with pytest.raises(BadRequestError):
        client.embed("too long text about dimensions")
    assert len(client.embed("ok")) == 256
    assert [("dimensions" in r) for r in requests] == [True, True]


def test_reports_dimension_mismatch(monkeypatch):
    # Servers that ignore dimensions return the model's native size.
    client = _client(lambda request: _embeddings(1, 1024), monkeypatch, dims=1536)

    with pytest.raises(ValueError, match="returned 1024 dimensions but EMBED_DIMS"):
        client.embed("a")
