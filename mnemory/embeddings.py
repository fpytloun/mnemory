"""Embedding client wrapper for mnemory.

Provides a thin, cached OpenAI-compatible embedding client with
batch support for efficient multi-text embedding.
"""

from __future__ import annotations

import logging
import time

from openai import BadRequestError, OpenAI

from mnemory.config import EmbedConfig

logger = logging.getLogger(__name__)


def _observe_embedding(method: str, duration: float) -> None:
    """Record embedding timing in Prometheus (if enabled)."""
    from mnemory.metrics import get_collector

    collector = get_collector()
    if collector:
        collector.observe_embedding_duration("dense", method, duration)


def _rejects_dimensions(error: BadRequestError) -> bool:
    """True when the provider explicitly rejects the dimensions parameter."""
    body = error.body if isinstance(error.body, dict) else {}
    if body.get("param"):
        return body["param"] == "dimensions"
    message = str(body.get("message") or "").lower()
    # vLLM: 'Model "BAAI/bge-m3" does not support matryoshka representation'
    return "matryoshka" in message or (
        "dimensions" in message
        and ("not support" in message or "unsupported" in message)
    )


class EmbeddingClient:
    """Cached OpenAI-compatible embedding client.

    Reuses a single HTTP connection pool across calls. Supports both
    single-text and batch embedding.
    """

    def __init__(self, config: EmbedConfig):
        self._client = OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
        )
        self._model = config.model
        self._dims = config.dims
        # Models without Matryoshka support (e.g. bge-m3 on vLLM) reject
        # the dimensions parameter. Cleared on the first such rejection.
        self._send_dimensions = True

    @property
    def dims(self) -> int:
        """Embedding dimensions."""
        return self._dims

    def embed(self, text: str) -> list[float]:
        """Embed a single text string.

        Returns the embedding vector as a list of floats.
        """
        t0 = time.monotonic()
        text = text.replace("\n", " ")
        response = self._create([text])
        duration = time.monotonic() - t0
        logger.debug(
            "Embedding: method=embed model=%s duration_ms=%d",
            self._model,
            int(duration * 1000),
        )
        _observe_embedding("embed", duration)
        return response[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple texts in a single API call.

        More efficient than calling embed() in a loop — uses one HTTP
        request instead of N.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors, one per input text, in the same order.
        """
        if not texts:
            return []

        t0 = time.monotonic()
        # OpenAI supports up to ~2048 inputs per batch call, but we
        # typically have <10 facts per add_memory call.
        cleaned = [t.replace("\n", " ") for t in texts]
        response = self._create(cleaned)
        duration = time.monotonic() - t0
        logger.debug(
            "Embedding: method=embed_batch model=%s count=%d duration_ms=%d",
            self._model,
            len(texts),
            int(duration * 1000),
        )
        _observe_embedding("embed_batch", duration)
        return response

    def _create(self, texts: list[str]) -> list[list[float]]:
        """Call the embeddings API and return vectors in input order."""
        if not self._send_dimensions:
            return self._request(texts)
        try:
            return self._request(texts, dimensions=self._dims)
        except BadRequestError as e:
            if not _rejects_dimensions(e):
                raise
        vectors = self._request(texts)
        logger.info(
            "Embedding model %s does not accept dimensions, using its native size",
            self._model,
        )
        self._send_dimensions = False
        return vectors

    def _request(self, texts: list[str], **kwargs: int) -> list[list[float]]:
        response = self._client.embeddings.create(
            input=texts, model=self._model, **kwargs
        )
        vectors = [d.embedding for d in sorted(response.data, key=lambda d: d.index)]
        for vector in vectors:
            if len(vector) != self._dims:
                raise ValueError(
                    f"Embedding model {self._model} returned {len(vector)} "
                    f"dimensions but EMBED_DIMS is {self._dims}. Set EMBED_DIMS "
                    "to the model's output size."
                )
        return vectors
