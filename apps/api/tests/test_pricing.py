from __future__ import annotations

import pytest

from app.domain.models import CostEstimateRequest, UsageTelemetry
from app.services.errors import AppError
from app.services.pricing import PricingService


def test_catalog_resolves_current_gpt_image_2_and_stable_version() -> None:
    pricing = PricingService()
    current = pricing.resolve("gpt-image-2")
    historical = pricing.resolve("gpt-image-2", "openai-gpt-image-2-2026-08-02")
    assert current is historical
    assert current.image_output_micro_usd_per_million == 30_000_000
    assert current.verified_at == "2026-08-02"


def test_unknown_model_is_rejected() -> None:
    with pytest.raises(AppError) as caught:
        PricingService().resolve("missing")
    assert caught.value.code == "unsupported_pricing"


def test_explicit_and_auto_estimates_use_integer_micro_usd() -> None:
    pricing = PricingService()
    explicit = pricing.estimate(
        CostEstimateRequest(model="gpt-image-2", size="1024x1024", quality="medium", iterations=3)
    )
    assert explicit.perStepEstimateMicroUsd == 53_000
    assert explicit.totalEstimateMicroUsd == 159_000
    automatic = pricing.estimate(
        CostEstimateRequest(model="gpt-image-2", size="auto", quality="auto", iterations=3)
    )
    assert automatic.totalEstimateMicroUsd is None
    assert automatic.minimumEstimateMicroUsd == 15_000
    assert automatic.maximumEstimateMicroUsd == 633_000


def test_usage_cost_uses_precise_token_rates_and_mock_is_zero() -> None:
    pricing = PricingService()
    model = pricing.resolve("gpt-image-2")
    usage = UsageTelemetry(inputTextTokens=1, inputImageTokens=2, outputImageTokens=3)
    assert pricing.usage_cost(model, usage) == 111
    mock = pricing.estimate(
        CostEstimateRequest(
            model="gpt-image-2",
            size="1024x1024",
            quality="high",
            iterations=10,
            mock=True,
        )
    )
    assert mock.maximumEstimateMicroUsd == 0
    assert mock.estimateBasis.value == "mock"
