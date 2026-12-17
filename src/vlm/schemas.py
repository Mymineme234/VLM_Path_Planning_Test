"""Typed, JSON-serializable records for the Phase-1 pipeline."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any

@dataclass(frozen=True)
class VLMRequest:
    model_alias: str
    system_prompt: str
    user_prompt: str
    image_png: bytes
    temperature: float = 0.0
    max_output_tokens: int = 320

@dataclass
class VLMResponse:
    text: str
    provider: str
    model_id: str
    latency_s: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    request_id: str | None = None
    raw_usage: dict[str, Any] = field(default_factory=dict)
    attempts: int = 1

    def public_dict(self) -> dict:
        return asdict(self)

@dataclass(frozen=True)
class ParsedChoice:
    selected_path: int | None
    valid: bool
    explanation: str = ""
    error: str = ""
