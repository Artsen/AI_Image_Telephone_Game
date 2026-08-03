from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal

from app.domain.models import PromptUsageTelemetry

TEXT_PRICING_VERSION = "openai-text-2026-08-03"
TEXT_PRICING_VERIFIED_AT = "2026-08-03"


@dataclass(frozen=True)
class TextPricing:
    provider: str = "OpenAI"
    model: str = "gpt-5.6-luna"
    version: str = TEXT_PRICING_VERSION
    effective_date: str = "2026-08-03"
    verified_at: str = TEXT_PRICING_VERIFIED_AT
    input_usd_per_million: Decimal = Decimal("1.00")
    cached_input_usd_per_million: Decimal = Decimal("0.10")
    output_usd_per_million: Decimal = Decimal("6.00")
    source_note: str = "OpenAI GPT-5.6 Luna model pricing; image input is tokenized as input."


def prompt_cost(usage: PromptUsageTelemetry, catalog: TextPricing | None = None) -> int | None:
    pricing = catalog or TextPricing()
    if usage.inputTokens is None or usage.outputTokens is None:
        return None
    cached = min(usage.inputTokens, usage.cachedInputTokens or 0)
    uncached = usage.inputTokens - cached
    usd = (
        Decimal(uncached) * pricing.input_usd_per_million
        + Decimal(cached) * pricing.cached_input_usd_per_million
        + Decimal(usage.outputTokens) * pricing.output_usd_per_million
    ) / Decimal(1_000_000)
    return int((usd * Decimal(1_000_000)).to_integral_value(rounding=ROUND_CEILING))
