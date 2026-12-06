"""LLM transport backend adapters for QuantumEdge (lazy-loaded to avoid package import cycles)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from quantum_edge_ml.model_router.backends.local_llamacpp import LocalLlamaCppTransport
    from quantum_edge_ml.model_router.backends.transport import (
        AgyDirectCliTransport,
        AgyProxyTransport,
        CodexDirectCliTransport,
        ImageAttachment,
        LLMRequest,
        LLMResponse,
        LLMTransport,
    )

__all__ = [
    "AgyDirectCliTransport",
    "AgyProxyTransport",
    "CodexDirectCliTransport",
    "ImageAttachment",
    "LLMRequest",
    "LLMResponse",
    "LLMTransport",
    "LocalLlamaCppTransport",
]


def __getattr__(name: str) -> Any:
    if name == "LocalLlamaCppTransport":
        from quantum_edge_ml.model_router.backends.local_llamacpp import LocalLlamaCppTransport

        return LocalLlamaCppTransport
    if name in {
        "AgyDirectCliTransport",
        "AgyProxyTransport",
        "CodexDirectCliTransport",
        "ImageAttachment",
        "LLMRequest",
        "LLMResponse",
        "LLMTransport",
    }:
        from quantum_edge_ml.model_router.backends import transport as _tr

        return getattr(_tr, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
