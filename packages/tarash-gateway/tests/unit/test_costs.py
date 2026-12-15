"""Tests for cost estimation module."""

import pytest

import tarash.tarash_gateway.mock  # noqa: F401
from tarash.tarash_gateway.costs import CostEstimate, estimate_cost
from tarash.tarash_gateway.models import (
    ImageGenerationConfig,
    VideoGenerationConfig,
)


# ==================== CostEstimate Tests ====================


def test_cost_estimate_avg():
    est = CostEstimate(min_usd=0.10, max_usd=0.30, model="m", provider="p")
    assert est.avg_usd == 0.20


def test_cost_estimate_frozen():
    est = CostEstimate(min_usd=0.10, max_usd=0.30, model="m", provider="p")
    try:
        est.min_usd = 0.50  # type: ignore[misc]
        assert False, "Should be frozen"
    except AttributeError:
        pass


# ==================== Video Cost Estimation Tests ====================


def test_fal_video_exact_match():
    config = VideoGenerationConfig(provider="fal", model="fal-ai/minimax")
    result = estimate_cost(config)
    assert result is not None
    assert result.min_usd == 0.21
    assert result.max_usd == 0.21
    assert result.model == "fal-ai/minimax"
    assert result.provider == "fal"


def test_fal_video_prefix_match():
    config = VideoGenerationConfig(provider="fal", model="fal-ai/veo3.1/fast")
    result = estimate_cost(config)
    assert result is not None
    assert result.min_usd == 0.25
    assert result.max_usd == 0.50


def test_fal_video_longest_prefix_wins():
    """veo3.1 prefix should match over veo3 prefix."""
    config = VideoGenerationConfig(provider="fal", model="fal-ai/veo3.1/image-to-video")
    result = estimate_cost(config)
    assert result is not None
    assert result.model == "fal-ai/veo3.1/image-to-video"
    # Should match veo3.1 cost, not veo3
    assert result.min_usd == 0.25


def test_fal_veo3_prefix_match():
    config = VideoGenerationConfig(provider="fal", model="fal-ai/veo3/preview")
    result = estimate_cost(config)
    assert result is not None
    assert result.min_usd == 0.25


def test_openai_video():
    config = VideoGenerationConfig(provider="openai", model="sora")
    result = estimate_cost(config)
    assert result is not None
    assert result.min_usd == 0.20
    assert result.max_usd == 0.60


def test_google_video():
    config = VideoGenerationConfig(provider="google", model="veo-3")
    result = estimate_cost(config)
    assert result is not None
    assert result.min_usd == 0.25
    assert result.max_usd == 0.50


# ==================== Image Cost Estimation Tests ====================


def test_fal_image_exact_match():
    config = ImageGenerationConfig(provider="fal", model="fal-ai/flux-2")
    result = estimate_cost(config)
    assert result is not None
    assert result.min_usd == 0.03
    assert result.max_usd == 0.06


def test_fal_image_prefix_match():
    config = ImageGenerationConfig(provider="fal", model="fal-ai/flux/dev")
    result = estimate_cost(config)
    assert result is not None
    assert result.min_usd == 0.01
    assert result.max_usd == 0.05


def test_openai_image_dall_e_3():
    config = ImageGenerationConfig(provider="openai", model="dall-e-3")
    result = estimate_cost(config)
    assert result is not None
    assert result.min_usd == 0.04
    assert result.max_usd == 0.12


def test_openai_image_gpt_image():
    config = ImageGenerationConfig(provider="openai", model="gpt-image-1.5")
    result = estimate_cost(config)
    assert result is not None
    assert result.min_usd == 0.02
    assert result.max_usd == 0.19


def test_google_image_imagen3():
    config = ImageGenerationConfig(provider="google", model="imagen-3.0-generate-002")
    result = estimate_cost(config)
    assert result is not None
    assert result.min_usd == 0.02
    assert result.max_usd == 0.04


def test_google_image_prefix_match():
    config = ImageGenerationConfig(provider="google", model="imagen-3")
    result = estimate_cost(config)
    assert result is not None
    assert result.min_usd == 0.02


def test_google_image_gemini_flash():
    config = ImageGenerationConfig(
        provider="google", model="gemini-2.5-flash-image-preview"
    )
    result = estimate_cost(config)
    assert result is not None
    assert result.min_usd == 0.01
    assert result.max_usd == 0.04


# ==================== Unknown Model/Provider Tests ====================


def test_unknown_provider_returns_none():
    config = VideoGenerationConfig(provider="unknown-provider", model="some-model")
    result = estimate_cost(config)
    assert result is None


def test_unknown_model_returns_none():
    config = VideoGenerationConfig(provider="fal", model="fal-ai/nonexistent-model")
    result = estimate_cost(config)
    assert result is None


def test_unknown_image_model_returns_none():
    config = ImageGenerationConfig(provider="openai", model="nonexistent-model")
    result = estimate_cost(config)
    assert result is None


# ==================== Per-Second Cost Estimation Tests ====================

HEYGEN_PRECISION = "fal-ai/heygen/v3/lipsync/precision"
HEYGEN_SPEED = "fal-ai/heygen/v3/lipsync/speed"
SYNC_V3 = "fal-ai/sync-lipsync/v3"


@pytest.mark.parametrize(
    ("model", "duration", "expected_usd"),
    [
        pytest.param(HEYGEN_PRECISION, 12, 1.2, id="precision-12s"),
        pytest.param(HEYGEN_SPEED, 12, 0.6, id="speed-12s"),
        pytest.param(SYNC_V3, 12, 1.6, id="sync3-12s"),
        pytest.param(f"{SYNC_V3}/image-to-video", 12, 1.5996, id="sync3-avatar-12s"),
        pytest.param(HEYGEN_PRECISION, 7.5, 0.75, id="precision-7.5s"),
    ],
)
def test_sc11_per_second_model_with_duration_prices_rate_times_seconds(
    model: str, duration: float, expected_usd: float
) -> None:
    """SC11: A known clip length on a per-second model prices exactly."""
    config = VideoGenerationConfig(provider="fal", model=model)
    result = estimate_cost(config, duration_seconds=duration)
    assert result == CostEstimate(
        min_usd=expected_usd, max_usd=expected_usd, model=model, provider="fal"
    )


@pytest.mark.parametrize(
    ("model", "expected_min", "expected_max"),
    [
        pytest.param(HEYGEN_PRECISION, 0.50, 3.00, id="precision"),
        pytest.param(HEYGEN_SPEED, 0.25, 1.50, id="speed"),
        pytest.param(SYNC_V3, 0.6667, 4.0, id="sync3"),
        pytest.param(f"{SYNC_V3}/image-to-video", 0.6665, 3.999, id="sync3-avatar"),
    ],
)
def test_sc12_per_second_model_without_duration_returns_5_to_30s_range(
    model: str, expected_min: float, expected_max: float
) -> None:
    """SC12: Without a duration a per-second model returns its 5-30 s range."""
    result = estimate_cost(VideoGenerationConfig(provider="fal", model=model))
    assert result is not None
    assert (result.min_usd, result.max_usd) == (expected_min, expected_max)


@pytest.mark.parametrize(
    ("model", "expected_range"),
    [
        pytest.param("fal-ai/sync-lipsync/v2", (0.10, 0.20), id="sync-lipsync-v2"),
        pytest.param("fal-ai/minimax", (0.21, 0.21), id="minimax"),
        pytest.param("fal-ai/nonexistent-model", None, id="unknown-model"),
        pytest.param("fal-ai/heygen/v3/video-translate", None, id="heygen-translate"),
    ],
)
def test_sc13_duration_leaves_flat_priced_models_unchanged(
    model: str, expected_range: tuple[float, float] | None
) -> None:
    """SC13: A duration does not change the price of a model without a per-second rate."""
    config = VideoGenerationConfig(provider="fal", model=model)
    with_duration = estimate_cost(config, duration_seconds=12)
    assert with_duration == estimate_cost(config)
    if expected_range is None:
        assert with_duration is None
        return
    assert with_duration is not None
    assert (with_duration.min_usd, with_duration.max_usd) == expected_range


def test_sc14_zero_and_negative_duration_on_per_second_model() -> None:
    """SC14: A zero or negative duration is handled, not priced as a real job."""
    config = VideoGenerationConfig(provider="fal", model=HEYGEN_PRECISION)

    zero = estimate_cost(config, duration_seconds=0)
    assert zero is not None
    assert (zero.min_usd, zero.max_usd) == (0.0, 0.0)

    with pytest.raises(ValueError, match="duration_seconds must be >= 0"):
        estimate_cost(config, duration_seconds=-1)


@pytest.mark.parametrize(
    ("model", "duration"),
    [
        pytest.param(HEYGEN_PRECISION, float("nan"), id="per-second-nan"),
        pytest.param(HEYGEN_PRECISION, float("inf"), id="per-second-inf"),
        pytest.param("fal-ai/minimax", -1, id="flat-priced-negative"),
        pytest.param("fal-ai/nonexistent-model", -1, id="unknown-model-negative"),
        pytest.param("fal-ai/minimax", float("nan"), id="flat-priced-nan"),
        pytest.param("fal-ai/nonexistent-model", float("inf"), id="unknown-model-inf"),
    ],
)
def test_sc15_invalid_duration_raises_value_error_instead_of_pricing(
    model: str, duration: float
) -> None:
    """SC15: A negative, NaN or infinite duration raises instead of returning a price."""
    config = VideoGenerationConfig(provider="fal", model=model)
    with pytest.raises(ValueError, match="duration_seconds must be"):
        estimate_cost(config, duration_seconds=duration)
