from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

from app.domain.models import (
    CostBasis,
    CostEstimate,
    CostEstimateRequest,
    PricingCatalogSummary,
    UsageTelemetry,
)
from app.services.errors import public_error

MICRO_USD = Decimal("1000000")


def format_micro_usd(value: int | None) -> str | None:
    if value is None:
        return None
    return str((Decimal(value) / MICRO_USD).quantize(Decimal("0.000001")))


@dataclass(frozen=True)
class ModelPricing:
    provider: str
    model: str
    version: str
    currency: str
    effective_date: str
    verified_at: str
    text_input_micro_usd_per_million: int
    cached_text_input_micro_usd_per_million: int
    image_input_micro_usd_per_million: int
    cached_image_input_micro_usd_per_million: int
    image_output_micro_usd_per_million: int
    output_costs: dict[str, dict[str, int]]
    source_note: str


GPT_IMAGE_2_2026_08_02 = ModelPricing(
    provider="openai",
    model="gpt-image-2",
    version="openai-gpt-image-2-2026-08-02",
    currency="USD",
    effective_date="2026-08-02",
    verified_at="2026-08-02",
    text_input_micro_usd_per_million=5_000_000,
    cached_text_input_micro_usd_per_million=1_250_000,
    image_input_micro_usd_per_million=8_000_000,
    cached_image_input_micro_usd_per_million=2_000_000,
    image_output_micro_usd_per_million=30_000_000,
    output_costs={
        "low": {"1024x1024": 6_000, "1024x1536": 5_000, "1536x1024": 5_000},
        "medium": {
            "1024x1024": 53_000,
            "1024x1536": 41_000,
            "1536x1024": 41_000,
        },
        "high": {
            "1024x1024": 211_000,
            "1024x1536": 165_000,
            "1536x1024": 165_000,
        },
    },
    source_note=(
        "Verified against the OpenAI API pricing and image generation documentation. "
        "Approximate output costs exclude text and input-image tokens."
    ),
)

CATALOG = {GPT_IMAGE_2_2026_08_02.version: GPT_IMAGE_2_2026_08_02}
CURRENT_BY_MODEL = {GPT_IMAGE_2_2026_08_02.model: GPT_IMAGE_2_2026_08_02.version}


class PricingService:
    def resolve(self, model: str, version: str | None = None) -> ModelPricing:
        key = version or CURRENT_BY_MODEL.get(model)
        pricing = CATALOG.get(key or "")
        if pricing is None or pricing.model != model:
            raise public_error("unsupported_pricing", "Pricing is unavailable for this model.")
        return pricing

    def estimate(self, request: CostEstimateRequest) -> CostEstimate:
        pricing = self.resolve(request.model)
        if request.mock:
            minimum = maximum = 0
            basis = CostBasis.MOCK
            warning = "Mock estimate. No provider request will occur."
        else:
            minimum, maximum = self.output_range(pricing, request.size, request.quality)
            basis = CostBasis.CATALOG_ESTIMATE
            warning = (
                "Estimated output cost excludes prompt and input-image token usage. "
                "Provider billing may differ."
            )
        per_step = minimum if minimum == maximum else None
        total = per_step * request.iterations if per_step is not None else None
        total_min = minimum * request.iterations
        total_max = maximum * request.iterations
        assumptions = [
            "One output image per logical iteration.",
            "Input token usage is not estimated before the provider request.",
        ]
        if request.originType.value == "textPrompt":
            assumptions.append(
                f"Operation mix: 1 generate and {max(0, request.iterations - 1)} edits."
            )
        else:
            assumptions.append(f"Operation mix: {request.iterations} edits.")
        if request.size == "auto" or request.quality == "auto":
            assumptions.append("Auto settings are represented as a catalog range.")
        return CostEstimate(
            pricingVersion=pricing.version,
            currency=pricing.currency,
            iterations=request.iterations,
            perStepEstimateMicroUsd=per_step,
            perStepEstimateUsd=format_micro_usd(per_step),
            totalEstimateMicroUsd=total,
            totalEstimateUsd=format_micro_usd(total),
            minimumEstimateMicroUsd=total_min,
            minimumEstimateUsd=format_micro_usd(total_min) or "0.000000",
            maximumEstimateMicroUsd=total_max,
            maximumEstimateUsd=format_micro_usd(total_max) or "0.000000",
            newEstimatedTotalMicroUsd=request.completedCostMicroUsd + total_max,
            newEstimatedTotalUsd=(
                format_micro_usd(request.completedCostMicroUsd + total_max) or "0.000000"
            ),
            estimateBasis=basis,
            includesInputTokenEstimate=False,
            assumptions=assumptions,
            warning=warning,
            catalog=self.summary(pricing),
        )

    def output_range(self, pricing: ModelPricing, size: str, quality: str) -> tuple[int, int]:
        sizes = {item for values in pricing.output_costs.values() for item in values}
        custom_pixels: int | None = None
        if size != "auto" and size not in sizes:
            try:
                width, height = (int(value) for value in size.split("x"))
                custom_pixels = width * height
            except (TypeError, ValueError):
                raise public_error(
                    "validation_error", "The selected output size is not supported."
                ) from None
        if quality != "auto" and quality not in pricing.output_costs:
            raise public_error("validation_error", "The selected quality is not supported.")
        qualities = (
            pricing.output_costs if quality == "auto" else {quality: pricing.output_costs[quality]}
        )
        if custom_pixels is None:
            values = [
                cost
                for costs in qualities.values()
                for candidate, cost in costs.items()
                if size == "auto" or candidate == size
            ]
        else:
            values = []
            for costs in qualities.values():
                square = costs["1024x1024"]
                scaled = Decimal(square) * Decimal(custom_pixels) / Decimal(1024 * 1024)
                values.append(int(scaled.quantize(Decimal("1"), rounding=ROUND_HALF_UP)))
        return min(values), max(values)

    def usage_cost(self, pricing: ModelPricing, usage: UsageTelemetry) -> int | None:
        fields = (
            usage.inputTextTokens,
            usage.cachedInputTextTokens,
            usage.inputImageTokens,
            usage.cachedInputImageTokens,
            usage.outputImageTokens,
        )
        if all(value is None for value in fields):
            return None
        rates = (
            pricing.text_input_micro_usd_per_million,
            pricing.cached_text_input_micro_usd_per_million,
            pricing.image_input_micro_usd_per_million,
            pricing.cached_image_input_micro_usd_per_million,
            pricing.image_output_micro_usd_per_million,
        )
        total = sum(
            Decimal(value or 0) * Decimal(rate) / Decimal(1_000_000)
            for value, rate in zip(fields, rates, strict=True)
        )
        return int(total.quantize(Decimal("1"), rounding=ROUND_HALF_UP))

    @staticmethod
    def summary(pricing: ModelPricing) -> PricingCatalogSummary:
        return PricingCatalogSummary(
            provider=pricing.provider,
            model=pricing.model,
            version=pricing.version,
            currency=pricing.currency,
            effectiveDate=pricing.effective_date,
            verifiedAt=pricing.verified_at,
            sourceNote=pricing.source_note,
        )
