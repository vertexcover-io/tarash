"""Tests for FalProviderHandler."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fal_client.client import FalClientHTTPError
# from pydantic import ValidationError as Pydantic ValidationError  # Not used with FieldMapper approach

from tarash.tarash_gateway.exceptions import (
    ContentModerationError,
    GenerationFailedError,
    HTTPError,
    TarashException,
    ValidationError,
    handle_video_generation_errors,
)
from tarash.tarash_gateway.models import (
    ImageGenerationConfig,
    ImageGenerationRequest,
    VideoGenerationConfig,
    VideoGenerationRequest,
)
from tarash.tarash_gateway.providers.fal import (
    FalProviderHandler,
    get_field_mappers,
    get_image_field_mappers,
    KLING_O3_FIELD_MAPPERS,
    WAN_VIDEO_GENERATION_MAPPERS,
    WAN_ANIMATE_MAPPERS,
    WAN_V22_A14B_FIELD_MAPPERS,
    BYTEDANCE_SEEDANCE_FIELD_MAPPERS,
    BYTEDANCE_SEEDANCE_V2_FIELD_MAPPERS,
    PIXVERSE_FIELD_MAPPERS,
    SYNC_LIPSYNC_FIELD_MAPPERS,
    SYNC_LIPSYNC_V3_FIELD_MAPPERS,
    SYNC_LIPSYNC_V3_IMAGE_TO_VIDEO_FIELD_MAPPERS,
    HEYGEN_LIPSYNC_FIELD_MAPPERS,
    GENERIC_FIELD_MAPPERS,
    PIXVERSE_LIPSYNC_FIELD_MAPPERS,
    OMNIHUMAN_FIELD_MAPPERS,
    HEYGEN_TRANSLATE_FIELD_MAPPERS,
    SEEDREAM_V5_LITE_FIELD_MAPPERS,
    parse_fal_status,
    parse_fal_image_status,
    HAPPY_HORSE_EDIT_FIELD_MAPPERS,
    HAPPY_HORSE_I2V_FIELD_MAPPERS,
    HAPPY_HORSE_R2V_FIELD_MAPPERS,
    HAPPY_HORSE_T2V_FIELD_MAPPERS,
)


# ==================== Fixtures ====================


@pytest.fixture
def mock_sync_client():
    """Patch fal_client.SyncClient and provide mock."""
    mock = MagicMock()
    with patch(
        "tarash.tarash_gateway.providers.fal.fal_client.SyncClient",
        return_value=mock,
    ):
        yield mock


@pytest.fixture
def mock_async_client():
    """Patch fal_client.AsyncClient to return a configurable mock.

    Note: In production, AsyncClient is not cached and creates new instances.
    For testing, we use a single mock that can be configured per test.
    """
    mock = AsyncMock()
    with patch(
        "tarash.tarash_gateway.providers.fal.fal_client.AsyncClient",
        return_value=mock,
    ):
        yield mock


@pytest.fixture
def handler():
    """Create a FalProviderHandler instance."""
    return FalProviderHandler()


@pytest.fixture
def base_config():
    """Create a base VideoGenerationConfig."""
    return VideoGenerationConfig(
        model="fal-ai/veo3.1",
        provider="fal",
        api_key="test-api-key",
        timeout=600,
    )


@pytest.fixture
def base_request():
    """Create a base VideoGenerationRequest."""
    return VideoGenerationRequest(prompt="Test prompt")


# ==================== Client Management Tests ====================


def test_get_client_creates_new_async_client_each_time(handler, base_config):
    """Test async client creates new instance each time (not cached).

    AsyncClient is not cached to avoid "Event Loop closed" errors.
    Each async request gets a fresh client instance.
    """
    with patch(
        "tarash.tarash_gateway.providers.fal.fal_client.AsyncClient"
    ) as mock_constructor:
        # Configure mock to return new instances
        mock_constructor.side_effect = [AsyncMock(), AsyncMock()]

        client1 = handler._get_client(base_config, "async")
        client2 = handler._get_client(base_config, "async")

        # Each call creates a new instance (not cached)
        assert client1 is not client2

        # Verify AsyncClient was called twice
        assert mock_constructor.call_count == 2


@pytest.mark.parametrize(
    "api_key,base_url",
    [
        ("key1", None),
        ("key2", None),
        ("key1", "https://api1.example.com"),
        ("key1", "https://api2.example.com"),
    ],
)
def test_get_client_creates_different_clients_for_different_configs(
    handler, api_key, base_url
):
    """Test different clients for different API keys and base_urls."""
    mock_client1 = MagicMock()
    mock_client2 = MagicMock()

    config1 = VideoGenerationConfig(
        model="fal-ai/veo3.1",
        provider="fal",
        api_key=api_key,
        base_url=base_url,
        timeout=600,
    )
    config2 = VideoGenerationConfig(
        model="fal-ai/veo3.1",
        provider="fal",
        api_key="different-key",
        base_url="https://different.example.com",
        timeout=600,
    )

    with patch(
        "tarash.tarash_gateway.providers.fal.fal_client.SyncClient",
        side_effect=[mock_client1, mock_client2],
    ):
        client1 = handler._get_client(config1, "sync")
        client2 = handler._get_client(config2, "sync")

        assert client1 is not client2  # Different instances


# ==================== Request Conversion Tests ====================


def test_convert_request_with_minimal_fields(handler, base_config):
    """Test conversion with only prompt."""
    request = VideoGenerationRequest(prompt="A test video")
    result = handler._convert_request(base_config, request)

    assert result == {"prompt": "A test video"}


def test_convert_request_with_all_optional_fields(handler, base_config):
    """Test conversion with all optional fields and validated model_params."""
    request = VideoGenerationRequest(
        prompt="A test video",
        duration_seconds=6,  # Valid for veo3.1: 4, 6, or 8 seconds
        resolution="1080p",
        aspect_ratio="16:9",
        image_list=[{"image": "https://example.com/image.jpg", "type": "reference"}],
        extra_params={"seed": 42, "generate_audio": True, "auto_fix": True},
    )

    result = handler._convert_request(base_config, request)

    assert result["prompt"] == "A test video"
    assert result["duration"] == "6s"  # Veo3.1 uses string format like "6s"
    assert result["resolution"] == "1080p"
    assert result["aspect_ratio"] == "16:9"
    assert (
        result["image_url"] == "https://example.com/image.jpg"
    )  # Veo3.1 uses image_url, not image_urls
    assert result["seed"] == 42
    assert result["generate_audio"] is True
    assert result["auto_fix"] is True
    # None values should not be included
    assert "negative_prompt" not in result


def test_convert_request_propagates_validation_errors(handler):
    """Test that validation errors propagate from Pydantic models."""
    # Use a model that has specific validation (Minimax with duration limit)
    config = VideoGenerationConfig(
        model="fal-ai/minimax-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="test",
        duration_seconds=15,  # Invalid for Minimax (only supports 6 or 10 seconds)
    )

    with pytest.raises(ValidationError) as exc_info:
        handler._convert_request(config, request)

    assert "Invalid duration" in str(exc_info.value)
    assert "15 seconds" in str(exc_info.value)
    assert "6, 10" in str(exc_info.value)


def test_convert_request_veo31_duration_validation(handler):
    """Test that veo3.1 validates duration correctly."""
    config = VideoGenerationConfig(
        model="fal-ai/veo3.1/fast",
        provider="fal",
        api_key="test-key",
    )

    # Test invalid duration (5 seconds is not allowed)
    request_invalid = VideoGenerationRequest(
        prompt="test",
        duration_seconds=5,  # Invalid for veo3.1 (only supports 4, 6, or 8 seconds)
    )

    with pytest.raises(ValidationError) as exc_info:
        handler._convert_request(config, request_invalid)

    assert "Invalid duration" in str(exc_info.value)
    assert "5 seconds" in str(exc_info.value)
    assert "4, 6, 8" in str(exc_info.value)

    # Test valid durations (4, 6, 8 seconds)
    for valid_duration in [4, 6, 8]:
        request_valid = VideoGenerationRequest(
            prompt="test",
            duration_seconds=valid_duration,
        )
        result = handler._convert_request(config, request_valid)
        assert result["duration"] == f"{valid_duration}s"


def test_convert_request_veo31_first_last_frame(handler):
    """Test that veo3.1 supports first-last-frame-to-video."""
    config = VideoGenerationConfig(
        model="fal-ai/veo3.1/fast/first-last-frame-to-video",
        provider="fal",
        api_key="test-key",
    )

    request = VideoGenerationRequest(
        prompt="A woman looks into the camera",
        duration_seconds=6,
        image_list=[
            {
                "image": "https://example.com/first.jpg",
                "type": "first_frame",
            },
            {
                "image": "https://example.com/last.jpg",
                "type": "last_frame",
            },
        ],
        aspect_ratio="16:9",
        resolution="720p",
        generate_audio=True,
        auto_fix=True,
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "A woman looks into the camera"
    assert result["duration"] == "6s"
    assert result["first_frame_url"] == "https://example.com/first.jpg"
    assert result["last_frame_url"] == "https://example.com/last.jpg"
    assert result["aspect_ratio"] == "16:9"
    assert result["resolution"] == "720p"
    assert result["generate_audio"] is True
    assert result["auto_fix"] is True


def test_convert_request_veo31_video_to_video(handler):
    """Test that veo3.1 supports video-to-video (extend-video)."""
    config = VideoGenerationConfig(
        model="fal-ai/veo3.1/extend-video",
        provider="fal",
        api_key="test-key",
    )

    request = VideoGenerationRequest(
        prompt="Continue the scene naturally, maintaining the same style and motion",
        video="https://example.com/input-video.mp4",
        aspect_ratio="16:9",
        resolution="720p",
        generate_audio=True,
        auto_fix=False,
    )

    result = handler._convert_request(config, request)

    assert (
        result["prompt"]
        == "Continue the scene naturally, maintaining the same style and motion"
    )
    assert result["video_url"] == "https://example.com/input-video.mp4"
    assert result["aspect_ratio"] == "16:9"
    assert result["resolution"] == "720p"
    assert result["generate_audio"] is True
    assert result["auto_fix"] is False


def test_convert_request_veo31_fast_extend_video(handler):
    """Test fal-ai/veo3.1/fast/extend-video with specific API requirements."""
    config = VideoGenerationConfig(
        model="fal-ai/veo3.1/fast/extend-video",
        provider="fal",
        api_key="test-key",
    )

    request = VideoGenerationRequest(
        prompt="Continue the scene naturally, maintaining the same style and motion",
        video="https://example.com/input-video.mp4",
        aspect_ratio="16:9",
        duration_seconds=7,
        resolution="720p",
        generate_audio=True,
        auto_fix=False,
    )

    result = handler._convert_request(config, request)

    assert (
        result["prompt"]
        == "Continue the scene naturally, maintaining the same style and motion"
    )
    assert result["video_url"] == "https://example.com/input-video.mp4"
    assert result["aspect_ratio"] == "16:9"
    assert result["duration"] == "7s"
    assert result["resolution"] == "720p"
    assert result["generate_audio"] is True
    assert result["auto_fix"] is False


def test_convert_request_veo31_fast_extend_video_auto_aspect_ratio(handler):
    """Test extend-video with auto aspect ratio via extra_params."""
    config = VideoGenerationConfig(
        model="fal-ai/veo3.1/fast/extend-video",
        provider="fal",
        api_key="test-key",
    )

    # Use extra_params to pass "auto" aspect_ratio since it's not in the standard enum
    request = VideoGenerationRequest(
        prompt="Continue video",
        video="https://example.com/input.mp4",
        duration_seconds=7,
        extra_params={"aspect_ratio": "auto"},
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "Continue video"
    assert result["video_url"] == "https://example.com/input.mp4"
    assert result["aspect_ratio"] == "auto"  # Should come from extra_params
    assert result["duration"] == "7s"


def test_convert_request_veo31_fast_extend_video_9_16(handler):
    """Test extend-video with 9:16 aspect ratio."""
    config = VideoGenerationConfig(
        model="fal-ai/veo3.1/fast/extend-video",
        provider="fal",
        api_key="test-key",
    )

    request = VideoGenerationRequest(
        prompt="Continue vertical video",
        video="https://example.com/vertical.mp4",
        aspect_ratio="9:16",
        duration_seconds=7,
    )

    result = handler._convert_request(config, request)

    assert result["aspect_ratio"] == "9:16"
    assert result["video_url"] == "https://example.com/vertical.mp4"


def test_convert_request_veo31_fast_extend_video_without_video(handler):
    """Test that extend-video works without video_url (validation happens at API level).

    Note: The video_url field is required by the Fal API, but we don't enforce this
    at the field mapper level since VEO3_FIELD_MAPPERS is shared across all variants.
    The API will return an error if video_url is missing.
    """
    config = VideoGenerationConfig(
        model="fal-ai/veo3.1/fast/extend-video",
        provider="fal",
        api_key="test-key",
    )

    # Request without video - should map successfully but API will reject it
    request_no_video = VideoGenerationRequest(
        prompt="Continue video",
        duration_seconds=7,
    )

    result = handler._convert_request(config, request_no_video)

    # Should successfully map the fields we have
    assert result["prompt"] == "Continue video"
    assert result["duration"] == "7s"
    # video_url should not be in the result (will cause API error)
    assert "video_url" not in result


def test_convert_request_sora2_remix(handler):
    """Test Sora 2 video-to-video/remix endpoint."""
    config = VideoGenerationConfig(
        model="fal-ai/sora-2/video-to-video/remix",
        provider="fal",
        api_key="test-key",
    )

    request = VideoGenerationRequest(
        prompt="Change the cat's fur color to purple",
        extra_params={"video_id": "video_123"},
        delete_video=True,
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "Change the cat's fur color to purple"
    assert result["video_id"] == "video_123"
    assert result["delete_video"] is True
    # Should not include text-to-video fields
    assert "aspect_ratio" not in result
    assert "resolution" not in result
    assert "duration" not in result


def test_convert_request_sora2_text_to_video(handler):
    """Test Sora 2 text-to-video with all parameters."""
    config = VideoGenerationConfig(
        model="fal-ai/sora-2/text-to-video",
        provider="fal",
        api_key="test-key",
    )

    request = VideoGenerationRequest(
        prompt="A cat playing with a ball of yarn",
        aspect_ratio="16:9",
        resolution="1080p",
        duration_seconds=8,
        delete_video=False,
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "A cat playing with a ball of yarn"
    assert result["aspect_ratio"] == "16:9"
    assert result["resolution"] == "1080p"
    assert result["duration"] == 8
    assert result["delete_video"] is False


# ==================== Response Conversion Tests ====================


def test_convert_response_with_complete_dict_response(
    handler, base_config, base_request
):
    """Test conversion with complete dict response including all fields."""
    provider_response = {
        "video": {"url": "https://example.com/video.mp4"},
        "audio": {"url": "https://example.com/audio.mp3"},
        "duration": 5.5,
        "resolution": "1080p",
        "aspect_ratio": "16:9",
    }

    result = handler._convert_response(
        base_config, base_request, "req-123", provider_response
    )

    assert result.request_id == "req-123"
    assert result.video == "https://example.com/video.mp4"
    assert result.audio_url == "https://example.com/audio.mp3"
    assert result.duration == 5.5
    assert result.resolution == "1080p"
    assert result.aspect_ratio == "16:9"
    assert result.status == "completed"
    assert result.raw_response == provider_response


def test_convert_response_with_video_url_format(handler, base_config, base_request):
    """Test conversion with video_url format (flat structure)."""
    provider_response = {
        "video_url": "https://example.com/video.mp4",
        "duration": 5.5,
    }

    result = handler._convert_response(
        base_config, base_request, "req-123", provider_response
    )

    assert result.video == "https://example.com/video.mp4"
    assert result.request_id == "req-123"
    assert result.duration == 5.5
    assert result.status == "completed"
    assert result.raw_response == provider_response


def test_convert_response_with_audio_url_format(handler, base_config, base_request):
    """Test conversion with audio_url format (flat structure)."""
    provider_response = {
        "video": {"url": "https://example.com/video.mp4"},
        "audio_url": "https://example.com/audio.mp3",
    }

    result = handler._convert_response(
        base_config, base_request, "req-123", provider_response
    )

    assert result.video == "https://example.com/video.mp4"
    assert result.audio_url == "https://example.com/audio.mp3"
    assert result.status == "completed"


def test_convert_response_with_both_video_and_audio_nested_format(
    handler, base_config, base_request
):
    """Test conversion with both video.url and audio.url (nested structure)."""
    provider_response = {
        "video": {"url": "https://example.com/video.mp4"},
        "audio": {"url": "https://example.com/audio.mp3"},
        "duration": 8.0,
    }

    result = handler._convert_response(
        base_config, base_request, "req-456", provider_response
    )

    assert result.video == "https://example.com/video.mp4"
    assert result.audio_url == "https://example.com/audio.mp3"
    assert result.duration == 8.0


def test_convert_response_with_both_video_and_audio_flat_format(
    handler, base_config, base_request
):
    """Test conversion with both video_url and audio_url (flat structure)."""
    provider_response = {
        "video_url": "https://example.com/video.mp4",
        "audio_url": "https://example.com/audio.mp3",
        "resolution": "1080p",
        "aspect_ratio": "16:9",
    }

    result = handler._convert_response(
        base_config, base_request, "req-789", provider_response
    )

    assert result.video == "https://example.com/video.mp4"
    assert result.audio_url == "https://example.com/audio.mp3"
    assert result.resolution == "1080p"
    assert result.aspect_ratio == "16:9"


def test_convert_response_with_video_as_non_dict(handler, base_config, base_request):
    """Test conversion when 'video' key exists but is not a dict (edge case).

    Should fall through to video_url check.
    """
    provider_response = {
        "video": "some_string",  # Not a dict
        "video_url": "https://example.com/video.mp4",
    }

    result = handler._convert_response(
        base_config, base_request, "req-999", provider_response
    )

    assert result.video == "https://example.com/video.mp4"
    assert result.status == "completed"


def test_convert_response_with_audio_as_non_dict(handler, base_config, base_request):
    """Test conversion when 'audio' key exists but is not a dict (edge case).

    Should fall through to audio_url check.
    """
    provider_response = {
        "video": {"url": "https://example.com/video.mp4"},
        "audio": "some_string",  # Not a dict
        "audio_url": "https://example.com/audio.mp3",
    }

    result = handler._convert_response(
        base_config, base_request, "req-888", provider_response
    )

    assert result.video == "https://example.com/video.mp4"
    assert result.audio_url == "https://example.com/audio.mp3"


def test_convert_response_includes_all_optional_fields(
    handler, base_config, base_request
):
    """Test that all optional fields are extracted correctly."""
    provider_response = {
        "video": {"url": "https://example.com/video.mp4"},
        "audio": {"url": "https://example.com/audio.mp3"},
        "duration": 10.5,
        "resolution": "4k",
        "aspect_ratio": "21:9",
        "extra_field": "ignored",  # Should be preserved in raw_response
    }

    result = handler._convert_response(
        base_config, base_request, "req-complete", provider_response
    )

    assert result.video == "https://example.com/video.mp4"
    assert result.audio_url == "https://example.com/audio.mp3"
    assert result.duration == 10.5
    assert result.resolution == "4k"
    assert result.aspect_ratio == "21:9"
    assert result.request_id == "req-complete"
    assert result.status == "completed"
    assert result.raw_response == provider_response
    assert result.raw_response["extra_field"] == "ignored"


def test_convert_response_with_missing_video_url_raises_error(
    handler, base_config, base_request
):
    """Test missing video URL raises GenerationFailedError with proper error message and raw_response."""
    provider_response = {"some_field": "value"}

    with pytest.raises(GenerationFailedError, match="No video URL found") as exc_info:
        handler._convert_response(
            base_config, base_request, "req-789", provider_response
        )

    assert exc_info.value.provider == "fal"
    assert exc_info.value.raw_response == provider_response

    # Test with non-dict response (empty dict after extraction)
    with pytest.raises(GenerationFailedError, match="No video URL found"):
        handler._convert_response(base_config, base_request, "req-789", {})


def test_convert_response_with_video_dict_but_no_url_key(
    handler, base_config, base_request
):
    """Test when video is a dict but doesn't have 'url' key."""
    provider_response = {
        "video": {"other_key": "value"},  # Dict but no 'url'
        # No video_url either
    }

    with pytest.raises(GenerationFailedError, match="No video URL found") as exc_info:
        handler._convert_response(
            base_config, base_request, "req-no-url", provider_response
        )

    assert exc_info.value.provider == "fal"
    assert exc_info.value.model == base_config.model
    assert exc_info.value.raw_response == provider_response


def test_convert_response_preserves_raw_response(handler, base_config, base_request):
    """Test that raw_response is always preserved in the response."""
    provider_response = {
        "video_url": "https://example.com/video.mp4",
        "internal_id": "fal-12345",
        "processing_time": 45.2,
        "nested": {"data": "value"},
    }

    result = handler._convert_response(
        base_config, base_request, "req-preserve", provider_response
    )

    assert result.raw_response == provider_response
    assert result.raw_response["internal_id"] == "fal-12345"
    assert result.raw_response["processing_time"] == 45.2
    assert result.raw_response["nested"]["data"] == "value"


# ==================== Error Handling Tests ====================


def test_handle_error_with_video_generation_error(handler, base_config, base_request):
    """Test TarashException is returned as-is."""
    error = TarashException("Test error", provider="fal", model="test-model")
    result = handler._handle_error(base_config, base_request, "req-1", error)

    assert result is error


def test_handle_error_with_fal_client_http_error(handler, base_config, base_request):
    """Test FalClientHTTPError is converted to TarashException."""
    mock_response = MagicMock()
    mock_response.content = b"Error response"

    http_error = FalClientHTTPError(
        status_code=500,
        message="Internal Server Error",
        response_headers={"Content-Type": "application/json"},
        response=mock_response,
    )

    result = handler._handle_error(base_config, base_request, "req-2", http_error)

    assert isinstance(result, HTTPError)
    assert "500" in result.message
    assert result.provider == "fal"
    assert result.raw_response["status_code"] == 500
    assert result.raw_response["response_headers"] == {
        "Content-Type": "application/json"
    }


def test_handle_error_content_policy_violation(handler, base_config, base_request):
    """Test 422 with content_policy_violation is mapped to ContentModerationError."""
    mock_response = MagicMock()
    mock_response.content = b"Content policy violation"

    http_error = FalClientHTTPError(
        status_code=422,
        message="[{'type': 'content_policy_violation', 'msg': 'flagged by content checker'}]",
        response_headers={"Content-Type": "application/json"},
        response=mock_response,
    )

    result = handler._handle_error(base_config, base_request, "req-cp", http_error)

    assert isinstance(result, ContentModerationError)
    assert result.provider == "fal"
    assert result.raw_response["status_code"] == 422


def test_handle_error_422_validation_not_content_policy(
    handler, base_config, base_request
):
    """Test 422 without content_policy_violation is still mapped to ValidationError."""
    mock_response = MagicMock()
    mock_response.content = b"Validation error"

    http_error = FalClientHTTPError(
        status_code=422,
        message="[{'type': 'value_error', 'msg': 'Field required'}]",
        response_headers={"Content-Type": "application/json"},
        response=mock_response,
    )

    result = handler._handle_error(base_config, base_request, "req-val", http_error)

    assert isinstance(result, ValidationError)
    assert result.provider == "fal"
    assert result.raw_response["status_code"] == 422


def test_handle_error_with_unknown_exception(handler, base_config, base_request):
    """Test unknown exception is converted to GenerationFailedError."""
    unknown_error = ValueError("Something went wrong")

    result = handler._handle_error(base_config, base_request, "req-3", unknown_error)
    assert isinstance(result, GenerationFailedError)
    assert "Error while generating video" in str(result)


# ==================== Status Parsing Tests ====================


def test_parse_fal_status_completed():
    """Test parsing Completed status with metrics and logs."""

    # Create mock classes that will pass isinstance checks
    class MockCompleted:
        def __init__(self):
            self.metrics = {"duration": 5.0}
            self.logs = ["Log entry 1", "Log entry 2"]

    mock_status = MockCompleted()

    # Patch the Completed import in the fal module
    with patch("tarash.tarash_gateway.providers.fal.Completed", MockCompleted):
        result = parse_fal_status("req-1", mock_status)

    assert result.request_id == "req-1"
    assert result.status == "completed"
    assert result.update["metrics"] == {"duration": 5.0}
    assert result.update["logs"] == ["Log entry 1", "Log entry 2"]


def test_parse_fal_status_queued():
    """Test parsing Queued status with position."""

    class MockQueued:
        def __init__(self):
            self.position = 3

    mock_status = MockQueued()

    with patch("tarash.tarash_gateway.providers.fal.Queued", MockQueued):
        result = parse_fal_status("req-2", mock_status)

    assert result.request_id == "req-2"
    assert result.status == "queued"
    assert result.update["position"] == 3


def test_parse_fal_status_in_progress():
    """Test parsing InProgress status with logs."""

    class MockInProgress:
        def __init__(self):
            self.logs = ["Processing...", "Almost done"]

    mock_status = MockInProgress()

    with patch("tarash.tarash_gateway.providers.fal.InProgress", MockInProgress):
        result = parse_fal_status("req-3", mock_status)

    assert result.request_id == "req-3"
    assert result.status == "processing"
    assert result.update == {"logs": ["Processing...", "Almost done"]}


def test_parse_fal_status_unknown_raises_error():
    """Test parsing unknown status raises ValueError."""
    unknown_status = MagicMock()

    with pytest.raises(ValueError, match="Unknown status"):
        parse_fal_status("req-4", unknown_status)


# ==================== Image Status Parsing Tests ====================


def test_parse_fal_image_status_completed():
    """Test parsing Completed status for image generation."""

    class MockCompleted:
        def __init__(self):
            self.metrics = {"duration": 3.2}
            self.logs = ["Image generated successfully"]

    mock_status = MockCompleted()

    with patch("tarash.tarash_gateway.providers.fal.Completed", MockCompleted):
        result = parse_fal_image_status("req-img-1", mock_status)

    assert result.request_id == "req-img-1"
    assert result.status == "completed"
    assert result.progress_percent == 100
    assert result.update["metrics"] == {"duration": 3.2}
    assert result.update["logs"] == ["Image generated successfully"]


def test_parse_fal_image_status_queued():
    """Test parsing Queued status for image generation."""

    class MockQueued:
        def __init__(self):
            self.position = 5

    mock_status = MockQueued()

    with patch("tarash.tarash_gateway.providers.fal.Queued", MockQueued):
        result = parse_fal_image_status("req-img-2", mock_status)

    assert result.request_id == "req-img-2"
    assert result.status == "queued"
    assert result.progress_percent is None
    assert result.update["position"] == 5


def test_parse_fal_image_status_in_progress():
    """Test parsing InProgress status for image generation."""

    class MockInProgress:
        def __init__(self):
            self.logs = ["Generating image...", "Processing complete"]

    mock_status = MockInProgress()

    with patch("tarash.tarash_gateway.providers.fal.InProgress", MockInProgress):
        result = parse_fal_image_status("req-img-3", mock_status)

    assert result.request_id == "req-img-3"
    assert result.status == "processing"
    assert result.progress_percent is None
    assert result.update["logs"] == ["Generating image...", "Processing complete"]


def test_parse_fal_image_status_unknown_raises_error():
    """Test parsing unknown status raises ValueError for image generation."""
    unknown_status = MagicMock()

    with pytest.raises(ValueError, match="Unknown status"):
        parse_fal_image_status("req-img-4", unknown_status)


# ==================== Async Video Generation Tests ====================


@pytest.mark.asyncio
async def test_generate_video_async_success_with_progress_callbacks(
    handler, base_config, base_request
):
    """Test successful async generation with sync and async progress callbacks."""

    # Create mock status classes
    class MockQueued:
        def __init__(self):
            self.position = 1

    class MockInProgress:
        def __init__(self):
            self.logs = ["Processing"]

    class MockCompleted:
        def __init__(self):
            self.metrics = {}
            self.logs = []

    # Setup mock handler
    mock_handler = AsyncMock()
    mock_handler.request_id = "fal-req-123"

    # Mock iter_events to yield status updates
    async def mock_iter_events(with_logs, interval=None):
        yield MockQueued()
        yield MockInProgress()
        yield MockCompleted()

    mock_handler.iter_events = mock_iter_events
    mock_handler.get = AsyncMock(
        return_value={"video": {"url": "https://example.com/video.mp4"}}
    )

    # Setup mock async client
    mock_async_client = AsyncMock()
    mock_async_client.submit = AsyncMock(return_value=mock_handler)

    # Patch AsyncClient (not cached)
    with (
        patch(
            "tarash.tarash_gateway.providers.fal.fal_client.AsyncClient",
            return_value=mock_async_client,
        ),
        patch("tarash.tarash_gateway.providers.fal.Queued", MockQueued),
        patch("tarash.tarash_gateway.providers.fal.InProgress", MockInProgress),
        patch("tarash.tarash_gateway.providers.fal.Completed", MockCompleted),
    ):
        # Test with sync callback
        progress_calls = []

        def sync_callback(update):
            progress_calls.append(update)

        result = await handler.generate_video_async(
            base_config, base_request, on_progress=sync_callback
        )

        mock_async_client.submit.assert_called_once()
        call_args = mock_async_client.submit.call_args
        assert call_args.args[0] == "fal-ai/veo3.1"
        assert call_args.kwargs["arguments"]["prompt"] == "Test prompt"

        assert result.request_id == "fal-req-123"
        assert result.video == "https://example.com/video.mp4"
        assert len(progress_calls) == 3

        mock_async_client.submit.reset_mock()
        async_progress_calls = []

        async def async_callback(update):
            async_progress_calls.append(update)

        await handler.generate_video_async(
            base_config, base_request, on_progress=async_callback
        )

        assert len(async_progress_calls) == 3


@pytest.mark.asyncio
async def test_generate_video_async_propagates_known_errors(
    handler, base_config, base_request, mock_async_client
):
    """Test that ValidationError and GenerationFailedError propagate without wrapping."""
    # Test Pydantic ValidationError propagation from model validation
    # Use Minimax model with duration that exceeds limits
    minimax_config = VideoGenerationConfig(
        model="fal-ai/minimax-video",
        provider="fal",
        api_key="test-key",
    )
    request_invalid = VideoGenerationRequest(
        prompt="test",
        duration_seconds=15,  # Invalid for Minimax (only supports 6 or 10 seconds)
    )

    with pytest.raises(TarashException) as exc_info:
        await handler.generate_video_async(minimax_config, request_invalid)

    assert "Invalid duration" in str(exc_info.value)
    assert "15 seconds" in str(exc_info.value)

    mock_handler = AsyncMock()
    mock_handler.request_id = "req-1"

    # iter_events needs to be an async generator
    async def empty_iter_events(with_logs, interval=None):
        return
        yield  # Make it a generator

    mock_handler.iter_events = empty_iter_events
    mock_handler.get = AsyncMock(return_value={})  # No video URL
    mock_async_client.submit = AsyncMock(return_value=mock_handler)

    with pytest.raises(GenerationFailedError):
        await handler.generate_video_async(base_config, base_request)


@pytest.mark.asyncio
async def test_generate_video_async_handles_fal_http_error(
    handler, base_config, base_request, mock_async_client
):
    """Test FalClientHTTPError is handled by _handle_error."""
    mock_response = MagicMock()
    mock_response.content = b"Error"

    http_error = FalClientHTTPError(
        status_code=429,
        message="Rate limited",
        response_headers={},
        response=mock_response,
    )

    mock_async_client.submit = AsyncMock(side_effect=http_error)

    with pytest.raises(TarashException, match="Unknown error"):
        await handler.generate_video_async(base_config, base_request)


@pytest.mark.asyncio
async def test_generate_video_async_wraps_unknown_exceptions(
    handler, base_config, base_request, mock_async_client
):
    """Test unknown exceptions are wrapped by decorator."""
    mock_async_client.submit = AsyncMock(side_effect=RuntimeError("Unexpected error"))

    with pytest.raises(TarashException, match="Unknown error"):
        await handler.generate_video_async(base_config, base_request)


# ==================== Sync Video Generation Tests ====================


def test_generate_video_success_with_progress_callback(
    handler, base_config, base_request, mock_sync_client
):
    """Test successful sync generation with progress callback."""

    # Create mock status classes
    class MockQueued:
        def __init__(self):
            self.position = 1

    class MockCompleted:
        def __init__(self):
            self.metrics = {}
            self.logs = []

    mock_handler = MagicMock()
    mock_handler.request_id = "fal-req-456"

    def mock_iter_events(with_logs, interval=None):
        yield MockQueued()
        yield MockCompleted()

    mock_handler.iter_events = mock_iter_events
    mock_handler.get.return_value = {"video": {"url": "https://example.com/video.mp4"}}

    progress_calls = []

    def progress_callback(update):
        progress_calls.append(update)

    # Clear cache and patch
    mock_sync_client.submit.return_value = mock_handler
    with (
        patch("tarash.tarash_gateway.providers.fal.Queued", MockQueued),
        patch("tarash.tarash_gateway.providers.fal.Completed", MockCompleted),
    ):
        result = handler.generate_video(
            base_config, base_request, on_progress=progress_callback
        )

    mock_sync_client.submit.assert_called_once()
    call_args = mock_sync_client.submit.call_args
    assert call_args.args[0] == "fal-ai/veo3.1"
    assert call_args.kwargs["arguments"]["prompt"] == "Test prompt"

    assert result.request_id == "fal-req-456"
    assert result.video == "https://example.com/video.mp4"
    assert len(progress_calls) == 2


def test_generate_video_handles_exceptions(
    handler, base_config, base_request, mock_sync_client
):
    """Test exception handling in sync generation."""
    mock_response = MagicMock()
    mock_response.content = b"Error"

    http_error = FalClientHTTPError(
        status_code=500,
        message="Server error",
        response_headers={},
        response=mock_response,
    )

    mock_sync_client.submit.side_effect = http_error

    with pytest.raises(TarashException, match="Unknown error"):
        handler.generate_video(base_config, base_request)


# ==================== HappyHorse Field Mapper Tests ====================


def test_happy_horse_field_mapper_selection():
    """Each HappyHorse variant resolves to its own schema-specific mapper."""
    expected = {
        "alibaba/happy-horse/image-to-video": HAPPY_HORSE_I2V_FIELD_MAPPERS,
        "alibaba/happy-horse/text-to-video": HAPPY_HORSE_T2V_FIELD_MAPPERS,
        "alibaba/happy-horse/reference-to-video": HAPPY_HORSE_R2V_FIELD_MAPPERS,
        "alibaba/happy-horse/video-edit": HAPPY_HORSE_EDIT_FIELD_MAPPERS,
        # v1.1 shares the 1.0 schemas apart from a wider aspect_ratio enum.
        "alibaba/happy-horse/v1.1/image-to-video": HAPPY_HORSE_I2V_FIELD_MAPPERS,
        "alibaba/happy-horse/v1.1/text-to-video": HAPPY_HORSE_T2V_FIELD_MAPPERS,
        "alibaba/happy-horse/v1.1/reference-to-video": HAPPY_HORSE_R2V_FIELD_MAPPERS,
    }
    for model, mappers in expected.items():
        assert get_field_mappers(model) is mappers, f"Wrong mappers for {model}"


def test_happy_horse_image_to_video_mapping(handler):
    """image-to-video maps schema-accurate fields and omits unsupported ones."""
    config = VideoGenerationConfig(
        model="alibaba/happy-horse/image-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="A horse running across a meadow",
        duration_seconds=6,
        image_list=[{"image": "https://example.com/horse.jpg", "type": "reference"}],
        seed=123,
        resolution="720p",
        extra_params={"enable_safety_checker": False},
    )

    result = handler._convert_request(config, request)

    assert result["image_url"] == "https://example.com/horse.jpg"
    assert result["prompt"] == "A horse running across a meadow"
    # Schema requires an integer duration (3-15), not a "6s" string.
    assert result["duration"] == 6
    assert result["seed"] == 123
    assert result["resolution"] == "720p"
    assert result["enable_safety_checker"] is False
    # Fields absent from the image-to-video schema must not be sent.
    assert "aspect_ratio" not in result
    assert "video_url" not in result
    assert "negative_prompt" not in result
    assert "generate_audio" not in result


def test_happy_horse_image_to_video_requires_image(handler):
    """image-to-video rejects requests with no image input."""
    config = VideoGenerationConfig(
        model="alibaba/happy-horse/image-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(prompt="A horse running across a meadow")

    with pytest.raises(ValueError):
        handler._convert_request(config, request)


def test_happy_horse_text_to_video_mapping(handler):
    """text-to-video maps prompt and aspect_ratio, never sends an image_url."""
    config = VideoGenerationConfig(
        model="alibaba/happy-horse/text-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="A little girl walking on the road at sunset",
        duration_seconds=10,
        aspect_ratio="9:16",
        resolution="1080p",
        seed=7,
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "A little girl walking on the road at sunset"
    assert result["aspect_ratio"] == "9:16"
    assert result["resolution"] == "1080p"
    assert result["duration"] == 10
    assert result["seed"] == 7
    assert "image_url" not in result


def test_happy_horse_aspect_ratio_outside_literal_goes_through_extra_params(handler):
    """3:4 is not an AspectRatio literal, so it reaches Fal via extra_params."""
    config = VideoGenerationConfig(
        model="alibaba/happy-horse/text-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="A horse", extra_params={"aspect_ratio": "3:4"}
    )

    result = handler._convert_request(config, request)

    assert result["aspect_ratio"] == "3:4"


def test_happy_horse_text_to_video_rejects_out_of_range_duration(handler):
    """Durations outside Fal's 3-15s enum fail before any API call."""
    config = VideoGenerationConfig(
        model="alibaba/happy-horse/text-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(prompt="A horse", duration_seconds=16)

    with pytest.raises(ValidationError):
        handler._convert_request(config, request)


def test_happy_horse_reference_to_video_mapping(handler):
    """reference-to-video sends every reference image as image_urls."""
    config = VideoGenerationConfig(
        model="alibaba/happy-horse/reference-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="character1 rides a horse beside character2",
        image_list=[
            {"image": "https://example.com/rider.jpg", "type": "reference"},
            {"image": "https://example.com/friend.jpg", "type": "reference"},
        ],
        duration_seconds=5,
        aspect_ratio="1:1",
        resolution="720p",
        seed=9,
        extra_params={"enable_safety_checker": True},
    )

    result = handler._convert_request(config, request)

    assert result == {
        "prompt": "character1 rides a horse beside character2",
        "image_urls": [
            "https://example.com/rider.jpg",
            "https://example.com/friend.jpg",
        ],
        "duration": 5,
        "aspect_ratio": "1:1",
        "resolution": "720p",
        "seed": 9,
        "enable_safety_checker": True,
    }


def test_happy_horse_reference_to_video_requires_images(handler):
    """reference-to-video rejects requests with no reference images."""
    config = VideoGenerationConfig(
        model="alibaba/happy-horse/reference-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(prompt="character1 rides a horse")

    with pytest.raises(ValueError):
        handler._convert_request(config, request)


@pytest.mark.parametrize(
    ("model", "field"),
    [
        ("alibaba/happy-horse/reference-to-video", "image_urls"),
        ("alibaba/happy-horse/video-edit", "reference_image_urls"),
    ],
)
def test_happy_horse_image_lists_keep_every_image_type_in_order(handler, model, field):
    """Images typed other than "reference" are sent too, in image_list order."""
    config = VideoGenerationConfig(model=model, provider="fal", api_key="test-key")
    request = VideoGenerationRequest(
        prompt="character1 rides beside character2",
        video="https://example.com/horse.mp4",
        image_list=[
            {"image": "https://example.com/rider.jpg", "type": "first_frame"},
            {"image": "https://example.com/friend.jpg", "type": "reference"},
            {"image": "https://example.com/look.jpg", "type": "style"},
        ],
    )

    result = handler._convert_request(config, request)

    assert result[field] == [
        "https://example.com/rider.jpg",
        "https://example.com/friend.jpg",
        "https://example.com/look.jpg",
    ]


def test_happy_horse_video_edit_mapping(handler):
    """video-edit sends the source video, reference images and audio_setting."""
    config = VideoGenerationConfig(
        model="alibaba/happy-horse/video-edit",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="Turn the horse into a zebra like @Image1",
        video="https://example.com/horse.mp4",
        image_list=[{"image": "https://example.com/zebra.jpg", "type": "reference"}],
        duration_seconds=5,
        aspect_ratio="16:9",
        resolution="720p",
        seed=3,
        extra_params={"audio_setting": "origin"},
    )

    result = handler._convert_request(config, request)

    # Output length follows the source video; the edit schema has no
    # duration or aspect_ratio, so neither is sent.
    assert result == {
        "prompt": "Turn the horse into a zebra like @Image1",
        "video_url": "https://example.com/horse.mp4",
        "reference_image_urls": ["https://example.com/zebra.jpg"],
        "resolution": "720p",
        "seed": 3,
        "audio_setting": "origin",
    }


def test_happy_horse_video_edit_without_reference_images(handler):
    """video-edit reference images are optional and omitted when absent."""
    config = VideoGenerationConfig(
        model="alibaba/happy-horse/video-edit",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="Make it snow", video="https://example.com/horse.mp4"
    )

    result = handler._convert_request(config, request)

    assert result == {
        "prompt": "Make it snow",
        "video_url": "https://example.com/horse.mp4",
    }


def test_happy_horse_image_to_video_prompt_is_optional_at_fal():
    """Fal's image-to-video schema needs only image_url, so prompt stays optional."""
    assert HAPPY_HORSE_I2V_FIELD_MAPPERS["prompt"].required is False
    assert HAPPY_HORSE_I2V_FIELD_MAPPERS["image_url"].required is True


def test_happy_horse_video_edit_requires_video(handler):
    """video-edit rejects requests with no source video."""
    config = VideoGenerationConfig(
        model="alibaba/happy-horse/video-edit",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(prompt="Turn the horse into a zebra")

    with pytest.raises(ValueError):
        handler._convert_request(config, request)


# ==================== Wan Field Mapper Selection Tests ====================


def test_get_field_mappers_wan_v26_all_endpoints():
    """Test unified mapper for all Wan v2.6 endpoints."""
    # Text-to-video
    assert get_field_mappers("wan/v2.6/text-to-video") is WAN_VIDEO_GENERATION_MAPPERS
    # Image-to-video
    assert get_field_mappers("wan/v2.6/image-to-video") is WAN_VIDEO_GENERATION_MAPPERS
    # Reference-to-video
    assert (
        get_field_mappers("wan/v2.6/reference-to-video") is WAN_VIDEO_GENERATION_MAPPERS
    )


def test_get_field_mappers_wan_v25_all_endpoints():
    """Test unified mapper for all Wan v2.5 endpoints."""
    # Text-to-video
    assert (
        get_field_mappers("fal-ai/wan-25-preview/text-to-video")
        is WAN_VIDEO_GENERATION_MAPPERS
    )
    # Image-to-video
    assert (
        get_field_mappers("fal-ai/wan-25-preview/image-to-video")
        is WAN_VIDEO_GENERATION_MAPPERS
    )


def test_get_field_mappers_wan_v22_animate():
    """Test Wan v2.2-14b animate/move mapper."""
    mappers = get_field_mappers("fal-ai/wan/v2.2-14b/animate/move")
    assert mappers is WAN_ANIMATE_MAPPERS


# ==================== Wan Request Conversion Tests ====================


def test_wan_v26_text_to_video_conversion(handler):
    """Test Wan v2.6 text-to-video request conversion."""
    config = VideoGenerationConfig(
        model="wan/v2.6/text-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="A fox director making a movie",
        duration_seconds=10,
        aspect_ratio="16:9",
        resolution="1080p",
        seed=42,
        enhance_prompt=True,
        extra_params={
            "multi_shots": True,
            "audio_url": "https://example.com/audio.mp3",
        },
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "A fox director making a movie"
    assert result["duration"] == "10"  # String format without 's' suffix
    assert result["aspect_ratio"] == "16:9"
    assert result["resolution"] == "1080p"
    assert result["seed"] == 42
    assert result["enable_prompt_expansion"] is True  # Mapped from enhance_prompt
    assert result["multi_shots"] is True
    assert result["audio_url"] == "https://example.com/audio.mp3"


def test_wan_v26_image_to_video_conversion(handler):
    """Test Wan v2.6 image-to-video request conversion."""
    config = VideoGenerationConfig(
        model="wan/v2.6/image-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="Dragon warrior walking",
        image_list=[{"image": "https://example.com/dragon.jpg", "type": "reference"}],
        duration_seconds=15,
        negative_prompt="low quality, blurry",
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "Dragon warrior walking"
    assert result["image_url"] == "https://example.com/dragon.jpg"
    assert result["duration"] == "15"
    assert result["negative_prompt"] == "low quality, blurry"


def test_wan_v26_reference_to_video_conversion(handler):
    """Test Wan v2.6 reference-to-video request conversion with video_urls."""
    config = VideoGenerationConfig(
        model="wan/v2.6/reference-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="Dance battle between @Video1 and @Video2",
        duration_seconds=5,
        extra_params={
            "video_urls": [
                "https://example.com/video1.mp4",
                "https://example.com/video2.mp4",
            ]
        },
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "Dance battle between @Video1 and @Video2"
    assert result["duration"] == "5"
    assert result["video_urls"] == [
        "https://example.com/video1.mp4",
        "https://example.com/video2.mp4",
    ]


def test_wan_v25_text_to_video_conversion(handler):
    """Test Wan v2.5 text-to-video request conversion (uses same mapper as v2.6)."""
    config = VideoGenerationConfig(
        model="fal-ai/wan-25-preview/text-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="A white dragon warrior",
        duration_seconds=10,
        aspect_ratio="16:9",
        resolution="720p",
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "A white dragon warrior"
    assert result["duration"] == "10"
    assert result["aspect_ratio"] == "16:9"
    assert result["resolution"] == "720p"


def test_wan_v22_animate_move_conversion(handler):
    """Test Wan v2.2-14b animate/move conversion with video+image inputs."""
    config = VideoGenerationConfig(
        model="fal-ai/wan/v2.2-14b/animate/move",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="",  # Auto-generated by model
        video="https://example.com/input-video.mp4",
        image_list=[{"image": "https://example.com/style.jpg", "type": "reference"}],
        resolution="720p",
        seed=123,
        extra_params={
            "shift": 8,
            "guidance_scale": 1.5,
            "num_inference_steps": 20,
            "use_turbo": True,
            "video_quality": "high",
            "video_write_mode": "balanced",
        },
    )

    result = handler._convert_request(config, request)

    assert result["video_url"] == "https://example.com/input-video.mp4"
    assert result["image_url"] == "https://example.com/style.jpg"
    assert result["resolution"] == "720p"
    assert result["seed"] == 123
    assert result["shift"] == 8
    assert result["guidance_scale"] == 1.5
    assert result["num_inference_steps"] == 20
    assert result["use_turbo"] is True
    assert result["video_quality"] == "high"
    assert result["video_write_mode"] == "balanced"


# ==================== Wan v2.2-a14b Field Mapper Selection Tests ====================


def test_get_field_mappers_wan_v22_a14b_all_variants():
    """Test unified mapper for all Wan v2.2-a14b variants via prefix matching."""
    variants = [
        "fal-ai/wan/v2.2-a14b/image-to-video",
        "fal-ai/wan/v2.2-a14b/image-to-video/lora",
        "fal-ai/wan/v2.2-a14b/text-to-video/lora",
        "fal-ai/wan/v2.2-a14b/video-to-video",
    ]
    for variant in variants:
        mappers = get_field_mappers(variant)
        assert mappers is WAN_V22_A14B_FIELD_MAPPERS, (
            f"Expected WAN_V22_A14B_FIELD_MAPPERS for {variant}"
        )


# ==================== Wan v2.2-a14b Request Conversion Tests ====================


def test_wan_v22_a14b_text_to_video_lora_conversion(handler):
    """Test Wan v2.2-a14b text-to-video/lora request conversion with LoRA and generation params."""
    config = VideoGenerationConfig(
        model="fal-ai/wan/v2.2-a14b/text-to-video/lora",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="A cyberpunk cat walking through neon streets",
        aspect_ratio="16:9",
        resolution="720p",
        seed=42,
        negative_prompt="low quality, blurry",
        enhance_prompt=True,
        extra_params={
            "num_frames": 81,
            "frames_per_second": 16,
            "guidance_scale": 3.5,
            "guidance_scale_2": 4.0,
            "shift": 5.0,
            "num_inference_steps": 27,
            "acceleration": "regular",
            "loras": [{"path": "https://example.com/lora.safetensors", "scale": 0.8}],
            "reverse_video": True,
            "video_quality": "high",
            "video_write_mode": "balanced",
            "interpolator_model": "film",
            "num_interpolated_frames": 1,
        },
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "A cyberpunk cat walking through neon streets"
    assert result["aspect_ratio"] == "16:9"
    assert result["resolution"] == "720p"
    assert result["seed"] == 42
    assert result["negative_prompt"] == "low quality, blurry"
    assert result["enable_prompt_expansion"] is True
    assert result["num_frames"] == 81
    assert result["frames_per_second"] == 16
    assert result["guidance_scale"] == 3.5
    assert result["guidance_scale_2"] == 4.0
    assert result["shift"] == 5.0
    assert result["num_inference_steps"] == 27
    assert result["acceleration"] == "regular"
    assert result["loras"] == [
        {"path": "https://example.com/lora.safetensors", "scale": 0.8}
    ]
    assert result["reverse_video"] is True
    assert result["video_quality"] == "high"
    assert result["video_write_mode"] == "balanced"
    assert result["interpolator_model"] == "film"
    assert result["num_interpolated_frames"] == 1
    # Should not have image/video fields
    assert "image_url" not in result
    assert "video_url" not in result
    assert "end_image_url" not in result


def test_wan_v22_a14b_image_to_video_lora_conversion(handler):
    """Test Wan v2.2-a14b image-to-video/lora conversion with image and end_image."""
    config = VideoGenerationConfig(
        model="fal-ai/wan/v2.2-a14b/image-to-video/lora",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="Camera slowly orbiting around the subject",
        image_list=[
            {"image": "https://example.com/start.jpg", "type": "reference"},
            {"image": "https://example.com/end.jpg", "type": "last_frame"},
        ],
        seed=123,
        extra_params={
            "guidance_scale": 3.5,
            "loras": [{"path": "https://example.com/lora.safetensors", "scale": 1.0}],
            "enable_safety_checker": True,
            "enable_output_safety_checker": True,
        },
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "Camera slowly orbiting around the subject"
    assert result["image_url"] == "https://example.com/start.jpg"
    assert result["end_image_url"] == "https://example.com/end.jpg"
    assert result["seed"] == 123
    assert result["guidance_scale"] == 3.5
    assert result["loras"] == [
        {"path": "https://example.com/lora.safetensors", "scale": 1.0}
    ]
    assert result["enable_safety_checker"] is True
    assert result["enable_output_safety_checker"] is True
    # Should not have video fields
    assert "video_url" not in result


def test_wan_v22_a14b_video_to_video_conversion(handler):
    """Test Wan v2.2-a14b video-to-video conversion with video input and strength."""
    config = VideoGenerationConfig(
        model="fal-ai/wan/v2.2-a14b/video-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="Transform the scene into anime style",
        video="https://example.com/input-video.mp4",
        resolution="720p",
        aspect_ratio="16:9",
        seed=42,
        extra_params={
            "strength": 0.9,
            "resample_fps": True,
            "guidance_scale": 3.5,
            "num_frames": 81,
        },
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "Transform the scene into anime style"
    assert result["video_url"] == "https://example.com/input-video.mp4"
    assert result["resolution"] == "720p"
    assert result["aspect_ratio"] == "16:9"
    assert result["seed"] == 42
    assert result["strength"] == 0.9
    assert result["resample_fps"] is True
    assert result["guidance_scale"] == 3.5
    assert result["num_frames"] == 81
    # Should not have image fields
    assert "image_url" not in result
    assert "end_image_url" not in result


# ==================== ByteDance Seedance Field Mapper Selection Tests ====================


def test_get_field_mappers_bytedance_seedance():
    """Test ByteDance Seedance v1.5 Pro mapper selection."""
    # Full model path
    assert (
        get_field_mappers("fal-ai/bytedance/seedance/v1.5/pro/text-to-video")
        is BYTEDANCE_SEEDANCE_FIELD_MAPPERS
    )
    # Prefix match
    assert (
        get_field_mappers("fal-ai/bytedance/seedance")
        is BYTEDANCE_SEEDANCE_FIELD_MAPPERS
    )


# ==================== ByteDance Seedance Request Conversion Tests ====================


def test_bytedance_seedance_minimal_conversion(handler):
    """Test ByteDance Seedance with minimal parameters (prompt only)."""
    config = VideoGenerationConfig(
        model="fal-ai/bytedance/seedance/v1.5/pro/text-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="Defense attorney declaring 'Ladies and gentlemen, reasonable doubt isn't just a phrase'",
    )

    result = handler._convert_request(config, request)

    assert (
        result["prompt"]
        == "Defense attorney declaring 'Ladies and gentlemen, reasonable doubt isn't just a phrase'"
    )
    # No other fields should be present
    assert "duration" not in result
    assert "aspect_ratio" not in result
    assert "resolution" not in result


def test_bytedance_seedance_full_conversion(handler):
    """Test ByteDance Seedance with all parameters."""
    config = VideoGenerationConfig(
        model="fal-ai/bytedance/seedance/v1.5/pro/text-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="A cinematic courtroom drama scene",
        duration_seconds=10,
        aspect_ratio="16:9",
        resolution="720p",
        seed=42,
        generate_audio=True,
        extra_params={"camera_fixed": True, "enable_safety_checker": False},
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "A cinematic courtroom drama scene"
    assert result["duration"] == "10"  # String format, no suffix
    assert result["aspect_ratio"] == "16:9"
    assert result["resolution"] == "720p"
    assert result["seed"] == 42
    assert result["generate_audio"] is True
    assert result["camera_fixed"] is True
    assert result["enable_safety_checker"] is False


def test_bytedance_seedance_duration_validation(handler):
    """Test ByteDance Seedance duration validation (4-12 seconds)."""
    config = VideoGenerationConfig(
        model="fal-ai/bytedance/seedance/v1.5/pro/text-to-video",
        provider="fal",
        api_key="test-key",
    )

    # Test all valid durations (2-12 seconds for unified mapper - covers both v1 and v1.5)
    for valid_duration in [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]:
        request = VideoGenerationRequest(
            prompt="test",
            duration_seconds=valid_duration,
        )
        result = handler._convert_request(config, request)
        assert result["duration"] == str(valid_duration)

    # Test invalid durations
    for invalid_duration in [1, 13, 15, 20]:
        request_invalid = VideoGenerationRequest(
            prompt="test",
            duration_seconds=invalid_duration,
        )
        with pytest.raises(ValidationError) as exc_info:
            handler._convert_request(config, request_invalid)

        assert "Invalid duration" in str(exc_info.value)
        assert f"{invalid_duration} seconds" in str(exc_info.value)
        assert "2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12" in str(exc_info.value)


def test_bytedance_seedance_aspect_ratio_options(handler):
    """Test ByteDance Seedance supports various aspect ratios."""
    config = VideoGenerationConfig(
        model="fal-ai/bytedance/seedance/v1.5/pro/text-to-video",
        provider="fal",
        api_key="test-key",
    )

    # Test aspect ratios supported by VideoGenerationRequest
    # Note: ByteDance API supports "3:4" but VideoGenerationRequest doesn't include it
    for aspect_ratio in ["21:9", "16:9", "4:3", "1:1", "9:16"]:
        request = VideoGenerationRequest(
            prompt="test",
            aspect_ratio=aspect_ratio,
        )
        result = handler._convert_request(config, request)
        assert result["aspect_ratio"] == aspect_ratio


def test_bytedance_seedance_resolution_options(handler):
    """Test ByteDance Seedance resolution options."""
    config = VideoGenerationConfig(
        model="fal-ai/bytedance/seedance/v1.5/pro/text-to-video",
        provider="fal",
        api_key="test-key",
    )

    # Test both resolution options
    for resolution in ["480p", "720p"]:
        request = VideoGenerationRequest(
            prompt="test",
            resolution=resolution,
        )
        result = handler._convert_request(config, request)
        assert result["resolution"] == resolution


# ==================== ByteDance Seedance v1 Field Mapper Selection Tests ====================


def test_get_field_mappers_bytedance_seedance_v1():
    """Test ByteDance Seedance v1 mapper selection for all variants."""
    # Text-to-video
    assert (
        get_field_mappers("fal-ai/bytedance/seedance/v1/pro/fast/text-to-video")
        is BYTEDANCE_SEEDANCE_FIELD_MAPPERS
    )
    # Image-to-video
    assert (
        get_field_mappers("fal-ai/bytedance/seedance/v1/pro/image-to-video")
        is BYTEDANCE_SEEDANCE_FIELD_MAPPERS
    )
    # Reference-to-video
    assert (
        get_field_mappers("fal-ai/bytedance/seedance/v1/lite/reference-to-video")
        is BYTEDANCE_SEEDANCE_FIELD_MAPPERS
    )
    # Prefix match
    assert (
        get_field_mappers("fal-ai/bytedance/seedance/v1")
        is BYTEDANCE_SEEDANCE_FIELD_MAPPERS
    )


# ==================== ByteDance Seedance v1 Request Conversion Tests ====================


def test_bytedance_v1_text_to_video(handler):
    """Test ByteDance v1 pro/fast/text-to-video conversion."""
    config = VideoGenerationConfig(
        model="fal-ai/bytedance/seedance/v1/pro/fast/text-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="A martial artist moves with precision in a quiet dojo",
        duration_seconds=5,
        aspect_ratio="16:9",
        resolution="1080p",
        seed=42,
        extra_params={"camera_fixed": True, "enable_safety_checker": True},
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "A martial artist moves with precision in a quiet dojo"
    assert result["duration"] == "5"
    assert result["aspect_ratio"] == "16:9"
    assert result["resolution"] == "1080p"
    assert result["seed"] == 42
    assert result["camera_fixed"] is True
    assert result["enable_safety_checker"] is True


def test_bytedance_v1_image_to_video(handler):
    """Test ByteDance v1 pro/image-to-video conversion."""
    config = VideoGenerationConfig(
        model="fal-ai/bytedance/seedance/v1/pro/image-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="A skier glides over fresh snow, joyously smiling",
        image_list=[{"image": "https://example.com/skier.jpg", "type": "reference"}],
        duration_seconds=6,
        aspect_ratio="16:9",
        resolution="1080p",
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "A skier glides over fresh snow, joyously smiling"
    assert result["image_url"] == "https://example.com/skier.jpg"
    assert result["duration"] == "6"
    assert result["aspect_ratio"] == "16:9"
    assert result["resolution"] == "1080p"


def test_bytedance_v1_image_to_video_with_end_frame(handler):
    """Test ByteDance v1 image-to-video with first and last frame."""
    config = VideoGenerationConfig(
        model="fal-ai/bytedance/seedance/v1/pro/image-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="Smooth transition from start to end pose",
        image_list=[
            {"image": "https://example.com/start.jpg", "type": "reference"},
            {"image": "https://example.com/end.jpg", "type": "last_frame"},
        ],
        duration_seconds=8,
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "Smooth transition from start to end pose"
    assert result["image_url"] == "https://example.com/start.jpg"
    assert result["end_image_url"] == "https://example.com/end.jpg"
    assert result["duration"] == "8"


def test_bytedance_v1_reference_to_video(handler):
    """Test ByteDance v1 lite/reference-to-video conversion."""
    config = VideoGenerationConfig(
        model="fal-ai/bytedance/seedance/v1/lite/reference-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="The girl catches the puppy and hugs it",
        image_list=[
            {"image": "https://example.com/ref1.jpg", "type": "reference"},
            {"image": "https://example.com/ref2.jpg", "type": "reference"},
        ],
        duration_seconds=5,
        resolution="720p",
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "The girl catches the puppy and hugs it"
    assert result["reference_image_urls"] == [
        "https://example.com/ref1.jpg",
        "https://example.com/ref2.jpg",
    ]
    assert result["duration"] == "5"
    assert result["resolution"] == "720p"


def test_bytedance_v1_duration_validation(handler):
    """Test ByteDance v1 duration validation (2-12 seconds)."""
    config = VideoGenerationConfig(
        model="fal-ai/bytedance/seedance/v1/pro/fast/text-to-video",
        provider="fal",
        api_key="test-key",
    )

    # Test all valid durations (2-12 seconds)
    for valid_duration in [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]:
        request = VideoGenerationRequest(
            prompt="test",
            duration_seconds=valid_duration,
        )
        result = handler._convert_request(config, request)
        assert result["duration"] == str(valid_duration)

    # Test invalid durations
    for invalid_duration in [1, 13, 15]:
        request_invalid = VideoGenerationRequest(
            prompt="test",
            duration_seconds=invalid_duration,
        )
        with pytest.raises(ValidationError) as exc_info:
            handler._convert_request(config, request_invalid)

        assert "Invalid duration" in str(exc_info.value)
        assert f"{invalid_duration} seconds" in str(exc_info.value)


# ==================== ByteDance Seedance 2.0 Field Mapper Selection Tests ====================


def test_get_field_mappers_bytedance_seedance_v2_all_variants():
    """Test ByteDance Seedance 2.0 unified mapper for all variants via prefix matching."""
    variants = [
        "bytedance/seedance-2.0/image-to-video",
        "bytedance/seedance-2.0/text-to-video",
        "bytedance/seedance-2.0",
    ]
    for variant in variants:
        mappers = get_field_mappers(variant)
        assert mappers is BYTEDANCE_SEEDANCE_V2_FIELD_MAPPERS, (
            f"Expected BYTEDANCE_SEEDANCE_V2_FIELD_MAPPERS for {variant}"
        )


# ==================== ByteDance Seedance 2.0 Request Conversion Tests ====================


def test_seedance_v2_text_to_video_conversion(handler):
    """Test Seedance 2.0 text-to-video conversion with all common parameters."""
    config = VideoGenerationConfig(
        model="bytedance/seedance-2.0/text-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="A cinematic drone shot over snow-capped mountains at golden hour",
        duration_seconds=8,
        aspect_ratio="16:9",
        resolution="1080p",
        seed=42,
        generate_audio=True,
    )

    result = handler._convert_request(config, request)

    assert (
        result["prompt"]
        == "A cinematic drone shot over snow-capped mountains at golden hour"
    )
    assert result["duration"] == "8"
    assert result["aspect_ratio"] == "16:9"
    assert result["resolution"] == "1080p"
    assert result["seed"] == 42
    assert result["generate_audio"] is True
    # Image fields should not appear for text-only request
    assert "image_url" not in result
    assert "end_image_url" not in result


def test_seedance_v2_image_to_video_conversion(handler):
    """Test Seedance 2.0 image-to-video conversion with start and end frames."""
    config = VideoGenerationConfig(
        model="bytedance/seedance-2.0/image-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="A person walks forward with confident strides",
        image_list=[
            {"image": "https://example.com/start.jpg", "type": "reference"},
            {"image": "https://example.com/end.jpg", "type": "last_frame"},
        ],
        duration_seconds=5,
        resolution="720p",
        generate_audio=False,
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "A person walks forward with confident strides"
    assert result["image_url"] == "https://example.com/start.jpg"
    assert result["end_image_url"] == "https://example.com/end.jpg"
    assert result["duration"] == "5"
    assert result["resolution"] == "720p"
    assert result["generate_audio"] is False


def test_seedance_v2_duration_validation(handler):
    """Test Seedance 2.0 duration validation (4-15 seconds)."""
    config = VideoGenerationConfig(
        model="bytedance/seedance-2.0/text-to-video",
        provider="fal",
        api_key="test-key",
    )

    # All valid durations (4-15 seconds)
    for valid_duration in range(4, 16):
        request = VideoGenerationRequest(prompt="test", duration_seconds=valid_duration)
        result = handler._convert_request(config, request)
        assert result["duration"] == str(valid_duration)

    # Invalid durations (1-3, 16+)
    for invalid_duration in [1, 2, 3, 16, 20]:
        request_invalid = VideoGenerationRequest(
            prompt="test", duration_seconds=invalid_duration
        )
        with pytest.raises(ValidationError) as exc_info:
            handler._convert_request(config, request_invalid)

        assert "Invalid duration" in str(exc_info.value)
        assert f"{invalid_duration} seconds" in str(exc_info.value)
        assert "4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15" in str(exc_info.value)


def test_seedance_v2_extra_params(handler):
    """Test Seedance 2.0 end_user_id passes through via extra_params."""
    config = VideoGenerationConfig(
        model="bytedance/seedance-2.0/text-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="A tranquil forest scene with dappled light",
        extra_params={"end_user_id": "user-abc-123"},
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "A tranquil forest scene with dappled light"
    assert result["end_user_id"] == "user-abc-123"


# ==================== Pixverse Field Mapper Selection Tests ====================


def test_get_field_mappers_pixverse_v55_all_variants():
    """Test Pixverse v5.5 mapper selection for all variants."""
    # Text-to-video
    assert (
        get_field_mappers("fal-ai/pixverse/v5.5/text-to-video")
        is PIXVERSE_FIELD_MAPPERS
    )
    # Image-to-video
    assert (
        get_field_mappers("fal-ai/pixverse/v5.5/image-to-video")
        is PIXVERSE_FIELD_MAPPERS
    )
    # Transition
    assert (
        get_field_mappers("fal-ai/pixverse/v5.5/transition") is PIXVERSE_FIELD_MAPPERS
    )
    # Effects
    assert get_field_mappers("fal-ai/pixverse/v5.5/effects") is PIXVERSE_FIELD_MAPPERS
    # Swap (separate endpoint)
    assert get_field_mappers("fal-ai/pixverse/swap") is PIXVERSE_FIELD_MAPPERS
    # Prefix match
    assert get_field_mappers("fal-ai/pixverse/v5.5") is PIXVERSE_FIELD_MAPPERS


def test_get_field_mappers_pixverse_v5_all_variants():
    """Test Pixverse v5 mapper selection for all variants."""
    # Text-to-video
    assert (
        get_field_mappers("fal-ai/pixverse/v5/text-to-video") is PIXVERSE_FIELD_MAPPERS
    )
    # Image-to-video
    assert (
        get_field_mappers("fal-ai/pixverse/v5/image-to-video") is PIXVERSE_FIELD_MAPPERS
    )
    # Prefix match
    assert get_field_mappers("fal-ai/pixverse/v5") is PIXVERSE_FIELD_MAPPERS


# ==================== Pixverse Request Conversion Tests ====================


def test_pixverse_text_to_video_minimal(handler):
    """Test Pixverse text-to-video with minimal parameters."""
    config = VideoGenerationConfig(
        model="fal-ai/pixverse/v5.5/text-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="A serene lake at sunset with mountains in the background",
    )

    result = handler._convert_request(config, request)

    assert (
        result["prompt"] == "A serene lake at sunset with mountains in the background"
    )
    # No other fields should be present
    assert "duration" not in result
    assert "aspect_ratio" not in result
    assert "resolution" not in result


def test_pixverse_text_to_video_full(handler):
    """Test Pixverse text-to-video with all parameters."""
    config = VideoGenerationConfig(
        model="fal-ai/pixverse/v5.5/text-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="Epic cinematic scene of a warrior",
        duration_seconds=10,
        aspect_ratio="16:9",
        resolution="1080p",
        seed=42,
        negative_prompt="blurry, low quality",
        extra_params={
            "style": "anime",
            "thinking_type": "enabled",
            "generate_audio_switch": True,
            "generate_multi_clip_switch": True,
        },
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "Epic cinematic scene of a warrior"
    assert result["duration"] == "10"
    assert result["aspect_ratio"] == "16:9"
    assert result["resolution"] == "1080p"
    assert result["seed"] == 42
    assert result["negative_prompt"] == "blurry, low quality"
    assert result["style"] == "anime"
    assert result["thinking_type"] == "enabled"
    assert result["generate_audio_switch"] is True
    assert result["generate_multi_clip_switch"] is True


def test_pixverse_image_to_video(handler):
    """Test Pixverse image-to-video conversion."""
    config = VideoGenerationConfig(
        model="fal-ai/pixverse/v5.5/image-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="A woman warrior walking with her wolf",
        image_list=[{"image": "https://example.com/warrior.jpg", "type": "reference"}],
        duration_seconds=8,
        resolution="720p",
        extra_params={
            "style": "3d_animation",
            "generate_audio_switch": True,
            "generate_multi_clip_switch": False,
        },
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "A woman warrior walking with her wolf"
    assert result["image_url"] == "https://example.com/warrior.jpg"
    assert result["duration"] == "8"
    assert result["resolution"] == "720p"
    assert result["style"] == "3d_animation"
    assert result["generate_audio_switch"] is True
    assert result["generate_multi_clip_switch"] is False


def test_pixverse_transition(handler):
    """Test Pixverse transition with first and end frames."""
    config = VideoGenerationConfig(
        model="fal-ai/pixverse/v5.5/transition",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="Scene slowly transitions from day to night",
        image_list=[
            {"image": "https://example.com/day.jpg", "type": "first_frame"},
            {"image": "https://example.com/night.jpg", "type": "last_frame"},
        ],
        duration_seconds=5,
        aspect_ratio="16:9",
        extra_params={
            "style": "cyberpunk",
            "generate_audio_switch": False,
        },
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "Scene slowly transitions from day to night"
    assert result["first_image_url"] == "https://example.com/day.jpg"
    assert result["end_image_url"] == "https://example.com/night.jpg"
    assert result["duration"] == "5"
    assert result["aspect_ratio"] == "16:9"
    assert result["style"] == "cyberpunk"
    assert result["generate_audio_switch"] is False


def test_pixverse_transition_first_frame_only(handler):
    """Test Pixverse transition with only first frame (end frame optional)."""
    config = VideoGenerationConfig(
        model="fal-ai/pixverse/v5.5/transition",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="Animate from this starting frame",
        image_list=[
            {"image": "https://example.com/start.jpg", "type": "first_frame"},
        ],
        duration_seconds=8,
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "Animate from this starting frame"
    assert result["first_image_url"] == "https://example.com/start.jpg"
    assert "end_image_url" not in result
    assert result["duration"] == "8"


def test_pixverse_effects(handler):
    """Test Pixverse effects variant."""
    config = VideoGenerationConfig(
        model="fal-ai/pixverse/v5.5/effects",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="",  # Prompt not required for effects (empty string is valid)
        image_list=[{"image": "https://example.com/person.jpg", "type": "reference"}],
        duration_seconds=5,
        resolution="720p",
        extra_params={
            "effect": "Zombie Mode",
            "thinking_type": "disabled",
        },
    )

    result = handler._convert_request(config, request)

    assert result["image_url"] == "https://example.com/person.jpg"
    assert result["duration"] == "5"
    assert result["resolution"] == "720p"
    assert result["effect"] == "Zombie Mode"
    assert result["thinking_type"] == "disabled"
    # Empty string prompt is included (valid value)
    assert result["prompt"] == ""


def test_pixverse_swap(handler):
    """Test Pixverse swap variant (person/object/background swap)."""
    config = VideoGenerationConfig(
        model="fal-ai/pixverse/swap",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="",  # Prompt not required for swap (empty string is valid)
        video="https://example.com/original.mp4",
        image_list=[{"image": "https://example.com/target.jpg", "type": "reference"}],
        resolution="720p",
        extra_params={
            "mode": "person",
            "keyframe_id": 1,
            "original_sound_switch": True,
        },
    )

    result = handler._convert_request(config, request)

    assert result["video_url"] == "https://example.com/original.mp4"
    assert result["image_url"] == "https://example.com/target.jpg"
    assert result["resolution"] == "720p"
    assert result["mode"] == "person"
    assert result["keyframe_id"] == 1
    assert result["original_sound_switch"] is True
    # Empty string prompt is included (valid value)
    assert result["prompt"] == ""


def test_pixverse_duration_validation(handler):
    """Test Pixverse duration validation (5, 8, 10 seconds)."""
    config = VideoGenerationConfig(
        model="fal-ai/pixverse/v5.5/text-to-video",
        provider="fal",
        api_key="test-key",
    )

    # Test all valid durations
    for valid_duration in [5, 8, 10]:
        request = VideoGenerationRequest(
            prompt="test",
            duration_seconds=valid_duration,
        )
        result = handler._convert_request(config, request)
        assert result["duration"] == str(valid_duration)

    # Test invalid durations
    for invalid_duration in [3, 4, 6, 7, 9, 12, 15]:
        request_invalid = VideoGenerationRequest(
            prompt="test",
            duration_seconds=invalid_duration,
        )
        with pytest.raises(ValidationError) as exc_info:
            handler._convert_request(config, request_invalid)

        assert "Invalid duration" in str(exc_info.value)
        assert f"{invalid_duration} seconds" in str(exc_info.value)
        assert "5, 8, 10" in str(exc_info.value)


def test_pixverse_v5_same_mapper_as_v55(handler):
    """Test that Pixverse v5 uses same mapper as v5.5."""
    config_v5 = VideoGenerationConfig(
        model="fal-ai/pixverse/v5/text-to-video",
        provider="fal",
        api_key="test-key",
    )
    config_v55 = VideoGenerationConfig(
        model="fal-ai/pixverse/v5.5/text-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="test",
        duration_seconds=5,
        aspect_ratio="16:9",
    )

    result_v5 = handler._convert_request(config_v5, request)
    result_v55 = handler._convert_request(config_v55, request)

    # Both versions should produce identical results
    assert result_v5 == result_v55
    assert result_v5["prompt"] == "test"
    assert result_v5["duration"] == "5"
    assert result_v5["aspect_ratio"] == "16:9"


# ==================== Error Decorator Tests ====================


@pytest.mark.asyncio
async def test_handle_video_generation_errors_async_propagates_known_errors():
    """Test decorator propagates ValidationError, GenerationFailedError, TarashException."""

    @handle_video_generation_errors
    async def async_func(self, config, request, on_progress=None):
        if request.prompt == "validation":
            raise ValidationError("Invalid", provider="fal")
        elif request.prompt == "provider":
            raise GenerationFailedError("API error", provider="fal")
        elif request.prompt == "video":
            raise TarashException("Gen error", provider="fal")
        else:
            raise RuntimeError("Unknown")

    config = VideoGenerationConfig(model="test-model", provider="fal", api_key="key")

    # Test ValidationError propagates
    with pytest.raises(ValidationError):
        await async_func(None, config, VideoGenerationRequest(prompt="validation"))

    # Test GenerationFailedError propagates
    with pytest.raises(GenerationFailedError):
        await async_func(None, config, VideoGenerationRequest(prompt="provider"))

    # Test TarashException propagates
    with pytest.raises(TarashException):
        await async_func(None, config, VideoGenerationRequest(prompt="video"))

    # Test unknown exception is wrapped
    with pytest.raises(TarashException, match="Unknown error") as exc_info:
        await async_func(None, config, VideoGenerationRequest(prompt="unknown"))

    assert exc_info.value.provider == "fal"
    assert exc_info.value.model == "test-model"
    assert "error" in exc_info.value.raw_response


def test_handle_video_generation_errors_sync_propagates_known_errors():
    """Test decorator propagates known errors for sync functions."""

    @handle_video_generation_errors
    def sync_func(self, config, request, on_progress=None):
        if request.prompt == "validation":
            raise ValidationError("Invalid", provider="fal")
        elif request.prompt == "unknown":
            raise RuntimeError("Unknown")

    config = VideoGenerationConfig(model="test-model", provider="fal", api_key="key")

    # Test ValidationError propagates
    with pytest.raises(ValidationError):
        sync_func(None, config, VideoGenerationRequest(prompt="validation"))

    # Test unknown exception is wrapped
    with pytest.raises(TarashException, match="Unknown error"):
        sync_func(None, config, VideoGenerationRequest(prompt="unknown"))


# ==================== Kling O1 Field Mapper Selection Tests ====================


def test_get_field_mappers_kling_o1_all_variants():
    """Test Kling O1 mapper selection for all three variants."""
    from tarash.tarash_gateway.providers.fal import KLING_O1_FIELD_MAPPERS

    # Image-to-video
    assert (
        get_field_mappers("fal-ai/kling-video/o1/image-to-video")
        is KLING_O1_FIELD_MAPPERS
    )
    # Reference-to-video
    assert (
        get_field_mappers("fal-ai/kling-video/o1/reference-to-video")
        is KLING_O1_FIELD_MAPPERS
    )
    # Video-to-video/edit
    assert (
        get_field_mappers("fal-ai/kling-video/o1/standard/video-to-video/edit")
        is KLING_O1_FIELD_MAPPERS
    )
    # Prefix match
    assert get_field_mappers("fal-ai/kling-video/o1") is KLING_O1_FIELD_MAPPERS


# ==================== Kling O1 Request Conversion Tests ====================


def test_kling_o1_image_to_video_conversion(handler):
    """Test Kling O1 image-to-video request conversion."""
    config = VideoGenerationConfig(
        model="fal-ai/kling-video/o1/image-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="Animate this winter scene with @Image1 as start frame",
        image_list=[
            {"image": "https://example.com/winter.jpg", "type": "first_frame"},
        ],
        duration_seconds=5,
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "Animate this winter scene with @Image1 as start frame"
    assert result["start_image_url"] == "https://example.com/winter.jpg"
    assert "end_image_url" not in result
    assert result["duration"] == "5"  # No "s" suffix
    assert "aspect_ratio" not in result


def test_kling_o1_image_to_video_with_end_frame(handler):
    """Test Kling O1 image-to-video with both start and end frames."""
    config = VideoGenerationConfig(
        model="fal-ai/kling-video/o1/image-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="Transition from @Image1 to @Image2",
        image_list=[
            {"image": "https://example.com/start.jpg", "type": "first_frame"},
            {"image": "https://example.com/end.jpg", "type": "last_frame"},
        ],
        duration_seconds=10,
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "Transition from @Image1 to @Image2"
    assert result["start_image_url"] == "https://example.com/start.jpg"
    assert result["end_image_url"] == "https://example.com/end.jpg"
    assert result["duration"] == "10"


def test_kling_o1_reference_to_video_conversion(handler):
    """Test Kling O1 reference-to-video with elements and reference images."""
    config = VideoGenerationConfig(
        model="fal-ai/kling-video/o1/reference-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="Show @Element1 walking through a forest with style of @Image1",
        image_list=[
            # Reference image for style
            {"image": "https://example.com/forest-style.jpg", "type": "reference"},
        ],
        duration_seconds=5,
        aspect_ratio="16:9",
        extra_params={
            "elements": [
                {
                    "frontal_image_url": "https://example.com/char-front.jpg",
                    "reference_image_urls": ["https://example.com/char-side.jpg"],
                }
            ]
        },
    )

    result = handler._convert_request(config, request)

    assert (
        result["prompt"]
        == "Show @Element1 walking through a forest with style of @Image1"
    )
    assert result["duration"] == "5"
    assert result["aspect_ratio"] == "16:9"

    # Check elements structure
    assert "elements" in result
    assert len(result["elements"]) == 1
    assert (
        result["elements"][0]["frontal_image_url"]
        == "https://example.com/char-front.jpg"
    )
    assert result["elements"][0]["reference_image_urls"] == [
        "https://example.com/char-side.jpg"
    ]

    # Check reference images
    assert "image_urls" in result
    assert result["image_urls"] == ["https://example.com/forest-style.jpg"]


def test_kling_o1_reference_to_video_multiple_elements(handler):
    """Test Kling O1 reference-to-video with multiple elements."""
    config = VideoGenerationConfig(
        model="fal-ai/kling-video/o1/reference-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="@Element1 and @Element2 standing together in style of @Image1",
        image_list=[
            # Style reference
            {"image": "https://example.com/style.jpg", "type": "reference"},
        ],
        duration_seconds=10,
        aspect_ratio="1:1",
        extra_params={
            "elements": [
                {"frontal_image_url": "https://example.com/char1.jpg"},
                {
                    "frontal_image_url": "https://example.com/char2-front.jpg",
                    "reference_image_urls": ["https://example.com/char2-back.jpg"],
                },
            ]
        },
    )

    result = handler._convert_request(config, request)

    # Check elements
    assert len(result["elements"]) == 2

    # Element 1 (single image)
    elem1 = next(
        e
        for e in result["elements"]
        if e["frontal_image_url"] == "https://example.com/char1.jpg"
    )
    assert "reference_image_urls" not in elem1

    # Element 2 (multiple images)
    elem2 = next(
        e
        for e in result["elements"]
        if e["frontal_image_url"] == "https://example.com/char2-front.jpg"
    )
    assert elem2["reference_image_urls"] == ["https://example.com/char2-back.jpg"]


def test_kling_o1_video_to_video_edit_conversion(handler):
    """Test Kling O1 video-to-video/edit request conversion."""
    config = VideoGenerationConfig(
        model="fal-ai/kling-video/o1/standard/video-to-video/edit",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="Replace character with @Element1 and apply style from @Image1",
        video="https://example.com/input-video.mp4",
        image_list=[
            # Style reference
            {"image": "https://example.com/new-style.jpg", "type": "reference"},
        ],
        extra_params={
            "elements": [{"frontal_image_url": "https://example.com/new-char.jpg"}],
            "keep_audio": True,
        },
    )

    result = handler._convert_request(config, request)

    assert (
        result["prompt"]
        == "Replace character with @Element1 and apply style from @Image1"
    )
    assert result["video_url"] == "https://example.com/input-video.mp4"
    assert result["keep_audio"] is True
    assert "duration" not in result  # video-to-video/edit doesn't use duration

    # Check elements
    assert "elements" in result
    assert len(result["elements"]) == 1
    assert (
        result["elements"][0]["frontal_image_url"] == "https://example.com/new-char.jpg"
    )

    # Check reference images
    assert result["image_urls"] == ["https://example.com/new-style.jpg"]


def test_kling_o1_duration_validation(handler):
    """Test Kling O1 duration validation (only 5 or 10 seconds allowed)."""
    config = VideoGenerationConfig(
        model="fal-ai/kling-video/o1/image-to-video",
        provider="fal",
        api_key="test-key",
    )

    # Valid durations
    for valid_duration in [5, 10]:
        request = VideoGenerationRequest(
            prompt="Test",
            image_list=[
                {"image": "https://example.com/img.jpg", "type": "first_frame"}
            ],
            duration_seconds=valid_duration,
        )
        result = handler._convert_request(config, request)
        assert result["duration"] == str(valid_duration)

    # Invalid duration
    request_invalid = VideoGenerationRequest(
        prompt="Test",
        image_list=[{"image": "https://example.com/img.jpg", "type": "first_frame"}],
        duration_seconds=7,  # Not allowed
    )

    with pytest.raises(ValidationError) as exc_info:
        handler._convert_request(config, request_invalid)

    assert "Invalid duration" in str(exc_info.value)
    assert "7 seconds" in str(exc_info.value)
    assert "kling-o1" in str(exc_info.value).lower()


def test_kling_o1_no_elements_in_extra_params(handler):
    """Test Kling O1 without elements in extra_params."""
    config = VideoGenerationConfig(
        model="fal-ai/kling-video/o1/reference-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="Test with only reference images",
        image_list=[
            {"image": "https://example.com/ref1.jpg", "type": "reference"},
            {"image": "https://example.com/ref2.jpg", "type": "reference"},
        ],
    )

    result = handler._convert_request(config, request)

    # No elements field when not in extra_params
    assert "elements" not in result
    # But reference images should be present
    assert result["image_urls"] == [
        "https://example.com/ref1.jpg",
        "https://example.com/ref2.jpg",
    ]


# ==================== Kling V3 Request Conversion Tests ====================


def test_kling_v3_text_to_video_basic(handler):
    """Test Kling V3 text-to-video basic request conversion."""
    config = VideoGenerationConfig(
        model="fal-ai/kling-video/v3/pro/text-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="A serene lake at sunset with mountains",
        duration_seconds=5,
        aspect_ratio="16:9",
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "A serene lake at sunset with mountains"
    assert result["duration"] == "5"  # No "s" suffix
    assert result["aspect_ratio"] == "16:9"


def test_kling_v3_text_to_video_with_audio(handler):
    """Test Kling V3 text-to-video with audio generation and voice IDs."""
    config = VideoGenerationConfig(
        model="fal-ai/kling-video/v3/pro/text-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="Two people having a conversation",
        duration_seconds=10,
        generate_audio=True,
        extra_params={
            "voice_ids": ["voice_abc123", "voice_def456"],
        },
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "Two people having a conversation"
    assert result["duration"] == "10"
    assert result["generate_audio"] is True
    assert result["voice_ids"] == ["voice_abc123", "voice_def456"]


def test_kling_v3_text_to_video_with_shot_type(handler):
    """Test Kling V3 text-to-video with shot_type parameter."""
    config = VideoGenerationConfig(
        model="fal-ai/kling-video/v3/standard/text-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="A fast-paced action sequence",
        duration_seconds=8,
        extra_params={
            "shot_type": "intelligent",
        },
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "A fast-paced action sequence"
    assert result["duration"] == "8"
    assert result["shot_type"] == "intelligent"


def test_kling_v3_text_to_video_with_multi_prompt(handler, caplog):
    """Test Kling V3 text-to-video with multi_prompt for multi-shot videos.

    When both prompt and multi_prompt are provided:
    - prompt should be excluded from the API request
    - A warning should be logged about the mutual exclusivity
    - Only multi_prompt should be sent to the API
    """
    config = VideoGenerationConfig(
        model="fal-ai/kling-video/v3/pro/text-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="Multi-shot video",
        extra_params={
            "multi_prompt": [
                {"prompt": "Scene 1: A sunrise over the ocean", "duration": "5"},
                {"prompt": "Scene 2: Waves crashing on the shore", "duration": "5"},
            ],
        },
    )

    result = handler._convert_request(config, request)

    # prompt should be excluded when multi_prompt is present
    assert "prompt" not in result
    # multi_prompt should be included
    assert "multi_prompt" in result
    assert len(result["multi_prompt"]) == 2
    assert result["multi_prompt"][0]["prompt"] == "Scene 1: A sunrise over the ocean"
    assert result["multi_prompt"][1]["duration"] == "5"
    # Warning should be logged about mutual exclusivity
    assert any(
        "prompt" in record.message and "multi_prompt" in record.message
        for record in caplog.records
        if record.levelname == "WARNING"
    )


def test_kling_v3_image_to_video_conversion(handler):
    """Test Kling V3 image-to-video request conversion."""
    config = VideoGenerationConfig(
        model="fal-ai/kling-video/v3/pro/image-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="Animate this winter scene with gentle snowfall",
        duration_seconds=8,
        image_list=[
            {"image": "https://example.com/winter-scene.jpg", "type": "first_frame"},
        ],
        aspect_ratio="16:9",
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "Animate this winter scene with gentle snowfall"
    assert result["start_image_url"] == "https://example.com/winter-scene.jpg"
    assert result["duration"] == "8"


@pytest.mark.parametrize("tier", ["pro", "standard", "4k"])
def test_kling_v3_image_to_video_omits_aspect_ratio(handler, tier):
    """Fal's V3 image-to-video endpoints have no aspect_ratio field."""
    config = VideoGenerationConfig(
        model=f"fal-ai/kling-video/v3/{tier}/image-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="Animate this winter scene",
        duration_seconds=5,
        aspect_ratio="16:9",
        image_list=[
            {"image": "https://example.com/winter-scene.jpg", "type": "first_frame"},
        ],
    )

    result = handler._convert_request(config, request)

    assert "aspect_ratio" not in result
    assert result["start_image_url"] == "https://example.com/winter-scene.jpg"


@pytest.mark.parametrize("tier", ["pro", "standard", "4k"])
def test_kling_v3_text_to_video_keeps_aspect_ratio(handler, tier):
    """Fal's V3 text-to-video endpoints accept aspect_ratio."""
    config = VideoGenerationConfig(
        model=f"fal-ai/kling-video/v3/{tier}/text-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="A serene lake at sunset",
        duration_seconds=5,
        aspect_ratio="9:16",
    )

    result = handler._convert_request(config, request)

    assert result["aspect_ratio"] == "9:16"


def test_kling_v3_image_to_video_with_end_frame(handler):
    """Test Kling V3 image-to-video with both start and end frames."""
    config = VideoGenerationConfig(
        model="fal-ai/kling-video/v3/standard/image-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="Transition from day to night",
        duration_seconds=12,
        image_list=[
            {"image": "https://example.com/day.jpg", "type": "first_frame"},
            {"image": "https://example.com/night.jpg", "type": "last_frame"},
        ],
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "Transition from day to night"
    assert result["start_image_url"] == "https://example.com/day.jpg"
    assert result["end_image_url"] == "https://example.com/night.jpg"
    assert result["duration"] == "12"


def test_kling_v3_image_to_video_with_elements(handler):
    """Test Kling V3 image-to-video with custom elements."""
    config = VideoGenerationConfig(
        model="fal-ai/kling-video/v3/pro/image-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="Show @Element1 walking through the scene",
        duration_seconds=10,
        image_list=[
            {"image": "https://example.com/scene.jpg", "type": "first_frame"},
        ],
        extra_params={
            "elements": [
                {
                    "frontal_image_url": "https://example.com/char-front.jpg",
                    "reference_image_urls": [
                        "https://example.com/char-side.jpg",
                    ],
                }
            ],
        },
    )

    result = handler._convert_request(config, request)

    assert "elements" in result
    assert len(result["elements"]) == 1
    assert (
        result["elements"][0]["frontal_image_url"]
        == "https://example.com/char-front.jpg"
    )
    assert len(result["elements"][0]["reference_image_urls"]) == 1


def test_kling_v3_duration_extended_range(handler):
    """Test Kling V3 supports extended duration range (3-15 seconds)."""
    config = VideoGenerationConfig(
        model="fal-ai/kling-video/v3/pro/text-to-video",
        provider="fal",
        api_key="test-key",
    )

    # Test 3 seconds (minimum for V3)
    request_3s = VideoGenerationRequest(prompt="Short video", duration_seconds=3)
    result = handler._convert_request(config, request_3s)
    assert result["duration"] == "3"

    # Test 15 seconds (maximum for V3)
    request_15s = VideoGenerationRequest(prompt="Long video", duration_seconds=15)
    result = handler._convert_request(config, request_15s)
    assert result["duration"] == "15"

    # Test intermediate values (7, 11, 13 - not available in O1)
    for duration in [7, 11, 13]:
        request = VideoGenerationRequest(prompt="Video", duration_seconds=duration)
        result = handler._convert_request(config, request)
        assert result["duration"] == str(duration)


def test_kling_v3_duration_invalid(handler):
    """Test Kling V3 duration validation rejects invalid values."""
    config = VideoGenerationConfig(
        model="fal-ai/kling-video/v3/pro/text-to-video",
        provider="fal",
        api_key="test-key",
    )

    # Test invalid duration (2 seconds - below minimum)
    request_2s = VideoGenerationRequest(prompt="Too short", duration_seconds=2)
    with pytest.raises(ValidationError) as exc_info:
        handler._convert_request(config, request_2s)
    assert "Invalid duration" in str(exc_info.value)

    # Test invalid duration (20 seconds - above maximum)
    request_20s = VideoGenerationRequest(prompt="Too long", duration_seconds=20)
    with pytest.raises(ValidationError) as exc_info:
        handler._convert_request(config, request_20s)
    assert "Invalid duration" in str(exc_info.value)


def test_kling_v3_negative_prompt_and_cfg_scale(handler):
    """Test Kling V3 with negative_prompt and cfg_scale parameters."""
    config = VideoGenerationConfig(
        model="fal-ai/kling-video/v3/pro/text-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="A beautiful sunset",
        duration_seconds=5,
        negative_prompt="blur, distorted, low quality",
        extra_params={
            "cfg_scale": 0.7,
        },
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "A beautiful sunset"
    assert result["negative_prompt"] == "blur, distorted, low quality"
    assert result["cfg_scale"] == 0.7


def test_get_field_mappers_kling_v3_all_variants():
    """Test unified mapper covers all V3 variants (pro, standard, 4k) via prefix matching."""
    from tarash.tarash_gateway.providers.fal import KLING_V3_FIELD_MAPPERS

    variants = [
        "fal-ai/kling-video/v3/pro/text-to-video",
        "fal-ai/kling-video/v3/pro/image-to-video",
        "fal-ai/kling-video/v3/standard/text-to-video",
        "fal-ai/kling-video/v3/standard/image-to-video",
        "fal-ai/kling-video/v3/4k/text-to-video",
        "fal-ai/kling-video/v3/4k/image-to-video",
    ]
    for variant in variants:
        assert get_field_mappers(variant) is KLING_V3_FIELD_MAPPERS, (
            f"Expected KLING_V3_FIELD_MAPPERS for {variant}"
        )


def test_kling_v3_4k_text_to_video_conversion(handler):
    """Test Kling V3 4K tier request conversion (verifies prefix match to unified mapper)."""
    config = VideoGenerationConfig(
        model="fal-ai/kling-video/v3/4k/text-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="A cinematic aerial shot of a mountain range",
        duration_seconds=10,
        aspect_ratio="16:9",
        generate_audio=True,
        negative_prompt="blur, low quality",
        extra_params={"cfg_scale": 0.5},
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "A cinematic aerial shot of a mountain range"
    assert result["duration"] == "10"
    assert result["aspect_ratio"] == "16:9"
    assert result["generate_audio"] is True
    assert result["negative_prompt"] == "blur, low quality"
    assert result["cfg_scale"] == 0.5


def test_kling_v3_4k_image_to_video_conversion(handler):
    """Test Kling V3 4K image-to-video conversion with start/end frames."""
    config = VideoGenerationConfig(
        model="fal-ai/kling-video/v3/4k/image-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="Cinematic dolly shot through a forest",
        duration_seconds=8,
        image_list=[
            {"image": "https://example.com/frame-start.jpg", "type": "first_frame"},
            {"image": "https://example.com/frame-end.jpg", "type": "last_frame"},
        ],
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "Cinematic dolly shot through a forest"
    assert result["start_image_url"] == "https://example.com/frame-start.jpg"
    assert result["end_image_url"] == "https://example.com/frame-end.jpg"
    assert result["duration"] == "8"


# ==================== Image Generation Field Mapper Tests ====================


def test_get_image_field_mappers_flux2_pro():
    """Test that FLUX.2 Pro models use correct field mappers."""
    from tarash.tarash_gateway.providers.fal import (
        FLUX2_PRO_IMAGE_FIELD_MAPPERS,
    )

    # Test all three FLUX.2 variants
    assert get_image_field_mappers("fal-ai/flux-2/pro") is FLUX2_PRO_IMAGE_FIELD_MAPPERS
    assert get_image_field_mappers("fal-ai/flux-2/dev") is FLUX2_PRO_IMAGE_FIELD_MAPPERS
    assert (
        get_image_field_mappers("fal-ai/flux-2/flex") is FLUX2_PRO_IMAGE_FIELD_MAPPERS
    )


def test_flux2_pro_field_mappers_basic():
    """Test FLUX.2 Pro field mappers with basic parameters."""
    from tarash.tarash_gateway.providers.fal import get_image_field_mappers
    from tarash.tarash_gateway.providers.field_mappers import apply_field_mappers

    mappers = get_image_field_mappers("fal-ai/flux-2/pro")

    request = ImageGenerationRequest(
        prompt="A futuristic cityscape at night",
        seed=42,
        n=2,
    )

    result = apply_field_mappers(mappers, request)

    assert result["prompt"] == "A futuristic cityscape at night"
    assert result["seed"] == 42
    assert result["n"] == 2


def test_flux2_pro_multi_reference_images():
    """Test FLUX.2 Pro with multiple reference images."""
    from tarash.tarash_gateway.providers.fal import get_image_field_mappers
    from tarash.tarash_gateway.providers.field_mappers import apply_field_mappers

    mappers = get_image_field_mappers("fal-ai/flux-2/pro")

    request = ImageGenerationRequest(
        prompt="A character in this style",
        image_list=[
            {"image": "https://example.com/ref1.jpg", "type": "reference"},
            {"image": "https://example.com/ref2.jpg", "type": "reference"},
            {"image": "https://example.com/ref3.jpg", "type": "reference"},
        ],
    )

    result = apply_field_mappers(mappers, request)

    assert result["prompt"] == "A character in this style"
    assert result["reference_images"] == [
        "https://example.com/ref1.jpg",
        "https://example.com/ref2.jpg",
        "https://example.com/ref3.jpg",
    ]


def test_flux2_pro_guidance_scale():
    """Test FLUX.2 Pro with guidance_scale parameter (1.0-20.0)."""
    from tarash.tarash_gateway.providers.fal import get_image_field_mappers
    from tarash.tarash_gateway.providers.field_mappers import apply_field_mappers

    mappers = get_image_field_mappers("fal-ai/flux-2/pro")

    request = ImageGenerationRequest(
        prompt="Test image",
        extra_params={"guidance_scale": 7.5},
    )

    result = apply_field_mappers(mappers, request)

    assert result["guidance_scale"] == 7.5


def test_flux2_pro_num_inference_steps():
    """Test FLUX.2 Pro with num_inference_steps parameter (1-50)."""
    from tarash.tarash_gateway.providers.fal import get_image_field_mappers
    from tarash.tarash_gateway.providers.field_mappers import apply_field_mappers

    mappers = get_image_field_mappers("fal-ai/flux-2/pro")

    request = ImageGenerationRequest(
        prompt="Test image",
        extra_params={"num_inference_steps": 30},
    )

    result = apply_field_mappers(mappers, request)

    assert result["num_inference_steps"] == 30


def test_flux2_pro_all_parameters():
    """Test FLUX.2 Pro with all parameters combined."""
    from tarash.tarash_gateway.providers.fal import get_image_field_mappers
    from tarash.tarash_gateway.providers.field_mappers import apply_field_mappers

    mappers = get_image_field_mappers("fal-ai/flux-2/pro")

    request = ImageGenerationRequest(
        prompt="A stylized portrait",
        seed=12345,
        n=1,
        size="landscape_4_3",
        image_list=[
            {"image": "https://example.com/style1.jpg", "type": "reference"},
            {"image": "https://example.com/style2.jpg", "type": "reference"},
        ],
        extra_params={
            "guidance_scale": 5.0,
            "num_inference_steps": 25,
        },
    )

    result = apply_field_mappers(mappers, request)

    assert result["prompt"] == "A stylized portrait"
    assert result["seed"] == 12345
    assert result["n"] == 1
    assert result["size"] == "landscape_4_3"
    assert result["reference_images"] == [
        "https://example.com/style1.jpg",
        "https://example.com/style2.jpg",
    ]
    assert result["guidance_scale"] == 5.0
    assert result["num_inference_steps"] == 25


def test_get_image_field_mappers_zimage_turbo():
    """Test that Z-Image-Turbo model uses correct field mappers."""
    from tarash.tarash_gateway.providers.fal import (
        ZIMAGE_TURBO_FIELD_MAPPERS,
    )

    assert get_image_field_mappers("fal-ai/z-image-turbo") is ZIMAGE_TURBO_FIELD_MAPPERS


def test_zimage_turbo_basic_parameters():
    """Test Z-Image-Turbo with basic parameters."""
    from tarash.tarash_gateway.providers.fal import get_image_field_mappers
    from tarash.tarash_gateway.providers.field_mappers import apply_field_mappers

    mappers = get_image_field_mappers("fal-ai/z-image-turbo")

    request = ImageGenerationRequest(
        prompt="A fast distilled image generation",
        seed=777,
    )

    result = apply_field_mappers(mappers, request)

    assert result["prompt"] == "A fast distilled image generation"
    assert result["seed"] == 777


def test_zimage_turbo_num_inference_steps():
    """Test Z-Image-Turbo with num_inference_steps (default 8 for distilled model)."""
    from tarash.tarash_gateway.providers.fal import get_image_field_mappers
    from tarash.tarash_gateway.providers.field_mappers import apply_field_mappers

    mappers = get_image_field_mappers("fal-ai/z-image-turbo")

    # Test with custom inference steps
    request = ImageGenerationRequest(
        prompt="Quick generation",
        extra_params={"num_inference_steps": 8},
    )

    result = apply_field_mappers(mappers, request)

    assert result["num_inference_steps"] == 8


def test_zimage_turbo_negative_prompt():
    """Test Z-Image-Turbo with negative_prompt support."""
    from tarash.tarash_gateway.providers.fal import get_image_field_mappers
    from tarash.tarash_gateway.providers.field_mappers import apply_field_mappers

    mappers = get_image_field_mappers("fal-ai/z-image-turbo")

    request = ImageGenerationRequest(
        prompt="Beautiful landscape",
        negative_prompt="blurry, low quality, distorted",
    )

    result = apply_field_mappers(mappers, request)

    assert result["prompt"] == "Beautiful landscape"
    assert result["negative_prompt"] == "blurry, low quality, distorted"


def test_zimage_turbo_enable_safety_checker():
    """Test Z-Image-Turbo with enable_safety_checker boolean."""
    from tarash.tarash_gateway.providers.fal import get_image_field_mappers
    from tarash.tarash_gateway.providers.field_mappers import apply_field_mappers

    mappers = get_image_field_mappers("fal-ai/z-image-turbo")

    # Test with safety checker disabled
    request = ImageGenerationRequest(
        prompt="Artistic content",
        extra_params={"enable_safety_checker": False},
    )

    result = apply_field_mappers(mappers, request)

    assert result["enable_safety_checker"] is False


def test_zimage_turbo_all_parameters():
    """Test Z-Image-Turbo with all parameters combined."""
    from tarash.tarash_gateway.providers.fal import get_image_field_mappers
    from tarash.tarash_gateway.providers.field_mappers import apply_field_mappers

    mappers = get_image_field_mappers("fal-ai/z-image-turbo")

    request = ImageGenerationRequest(
        prompt="Fast distilled generation with high quality",
        seed=12345,
        negative_prompt="blur, artifacts, noise",
        size="landscape_4_3",
        extra_params={
            "num_inference_steps": 8,
            "enable_safety_checker": True,
        },
    )

    result = apply_field_mappers(mappers, request)

    assert result["prompt"] == "Fast distilled generation with high quality"
    assert result["seed"] == 12345
    assert result["negative_prompt"] == "blur, artifacts, noise"
    assert result["size"] == "landscape_4_3"
    assert result["num_inference_steps"] == 8
    assert result["enable_safety_checker"] is True


# ==================== Reve Image Generation Field Mapper Tests ====================


def test_get_image_field_mappers_reve_all_variants():
    """Test that all Reve variants resolve to the unified REVE_FIELD_MAPPERS via prefix matching."""
    from tarash.tarash_gateway.providers.fal import REVE_FIELD_MAPPERS

    variants = [
        "fal-ai/reve/edit",
        "fal-ai/reve/fast/edit",
        "fal-ai/reve/remix",
        "fal-ai/reve/fast/remix",
        "fal-ai/reve/text-to-image",
    ]
    for variant in variants:
        mappers = get_image_field_mappers(variant)
        assert mappers is REVE_FIELD_MAPPERS, (
            f"Expected REVE_FIELD_MAPPERS for {variant}, got {mappers}"
        )


def test_reve_text_to_image_conversion():
    """Test Reve text-to-image with prompt, aspect_ratio, n, and output_format."""
    from tarash.tarash_gateway.providers.field_mappers import apply_field_mappers

    mappers = get_image_field_mappers("fal-ai/reve/text-to-image")

    request = ImageGenerationRequest(
        prompt="A serene mountain lake at sunset",
        seed=42,
        aspect_ratio="16:9",
        n=2,
        extra_params={"output_format": "png"},
    )

    result = apply_field_mappers(mappers, request)

    assert result["prompt"] == "A serene mountain lake at sunset"
    assert result["aspect_ratio"] == "16:9"
    assert result["num_images"] == 2
    assert result["output_format"] == "png"
    # No image fields should be present for text-to-image
    assert "image_url" not in result
    assert "image_urls" not in result


def test_reve_edit_single_image_conversion():
    """Test Reve edit with single reference image for image editing."""
    from tarash.tarash_gateway.providers.field_mappers import apply_field_mappers

    mappers = get_image_field_mappers("fal-ai/reve/edit")

    request = ImageGenerationRequest(
        prompt="Make the sky more dramatic with stormy clouds",
        image_list=[
            {"image": "https://example.com/photo.jpg", "type": "reference"},
        ],
        extra_params={"output_format": "jpeg"},
    )

    result = apply_field_mappers(mappers, request)

    assert result["prompt"] == "Make the sky more dramatic with stormy clouds"
    assert result["image_url"] == "https://example.com/photo.jpg"
    assert result["output_format"] == "jpeg"
    # Single image: image_urls should also include it
    assert result["image_urls"] == ["https://example.com/photo.jpg"]


def test_reve_remix_multiple_images_conversion():
    """Test Reve remix with multiple reference images (1-6 images required by API)."""
    from tarash.tarash_gateway.providers.field_mappers import apply_field_mappers

    mappers = get_image_field_mappers("fal-ai/reve/remix")

    request = ImageGenerationRequest(
        prompt="Reimagine this scene with a futuristic twist",
        image_list=[
            {"image": "https://example.com/img1.jpg", "type": "reference"},
            {"image": "https://example.com/img2.jpg", "type": "reference"},
            {"image": "https://example.com/img3.jpg", "type": "reference"},
        ],
        aspect_ratio="1:1",
        n=1,
        extra_params={"output_format": "webp"},
    )

    result = apply_field_mappers(mappers, request)

    assert result["prompt"] == "Reimagine this scene with a futuristic twist"
    # Multiple images: image_url is None (strict=False returns None for >1 image)
    assert "image_url" not in result
    assert result["image_urls"] == [
        "https://example.com/img1.jpg",
        "https://example.com/img2.jpg",
        "https://example.com/img3.jpg",
    ]
    assert result["aspect_ratio"] == "1:1"
    assert result["num_images"] == 1
    assert result["output_format"] == "webp"


# ==================== Grok Imagine Image Field Mapper Tests ====================


def test_get_image_field_mappers_grok_imagine_all_variants():
    """Test that all Grok Imagine variants resolve to unified GROK_IMAGINE_FIELD_MAPPERS."""
    from tarash.tarash_gateway.providers.fal import GROK_IMAGINE_FIELD_MAPPERS

    variants = [
        "xai/grok-imagine-image",
        "xai/grok-imagine-image/edit",
    ]
    for variant in variants:
        mappers = get_image_field_mappers(variant)
        assert mappers is GROK_IMAGINE_FIELD_MAPPERS, (
            f"Expected GROK_IMAGINE_FIELD_MAPPERS for {variant}, got {mappers}"
        )


def test_grok_imagine_text_to_image_conversion():
    """Test Grok Imagine text-to-image with prompt, n, and aspect_ratio."""
    from tarash.tarash_gateway.providers.field_mappers import apply_field_mappers

    mappers = get_image_field_mappers("xai/grok-imagine-image")

    request = ImageGenerationRequest(
        prompt="A futuristic city skyline at night with neon lights",
        n=2,
        aspect_ratio="16:9",
        extra_params={"output_format": "png"},
    )

    result = apply_field_mappers(mappers, request)

    assert result["prompt"] == "A futuristic city skyline at night with neon lights"
    assert result["num_images"] == 2
    assert result["aspect_ratio"] == "16:9"
    assert result["output_format"] == "png"
    # No image fields for text-to-image
    assert "image_urls" not in result


def test_grok_imagine_edit_image_conversion():
    """Test Grok Imagine image editing with reference images, n, and output_format."""
    from tarash.tarash_gateway.providers.field_mappers import apply_field_mappers

    mappers = get_image_field_mappers("xai/grok-imagine-image/edit")

    request = ImageGenerationRequest(
        prompt="Make the sky a vibrant purple sunset",
        n=1,
        image_list=[
            {"image": "https://example.com/landscape.jpg", "type": "reference"},
            {"image": "https://example.com/style.jpg", "type": "reference"},
        ],
        extra_params={"output_format": "jpeg"},
    )

    result = apply_field_mappers(mappers, request)

    assert result["prompt"] == "Make the sky a vibrant purple sunset"
    assert result["num_images"] == 1
    assert result["image_urls"] == [
        "https://example.com/landscape.jpg",
        "https://example.com/style.jpg",
    ]
    assert result["output_format"] == "jpeg"
    # No aspect_ratio for edit (not in request)
    assert "aspect_ratio" not in result


# ==================== Sync Lipsync Tests ====================


def test_sync_lipsync_conversion(handler):
    """Test Sync Lipsync request conversion with video, audio, and sync_mode."""
    config = VideoGenerationConfig(
        model="fal-ai/sync-lipsync/v2/pro",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="unused",  # Lipsync doesn't use prompt
        video="https://example.com/video.mp4",
        extra_params={
            "audio_url": "https://example.com/audio.mp3",
            "sync_mode": "loop",
        },
    )

    result = handler._convert_request(config, request)

    assert result["video_url"] == "https://example.com/video.mp4"
    assert result["audio_url"] == "https://example.com/audio.mp3"
    assert result["sync_mode"] == "loop"
    # Prompt should not be in the result (not mapped)
    assert "prompt" not in result


def test_sync_lipsync_conversion_minimal(handler):
    """Test Sync Lipsync with only required fields (video + audio)."""
    config = VideoGenerationConfig(
        model="fal-ai/sync-lipsync/v2",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="unused",
        video="https://example.com/video.mp4",
        extra_params={
            "audio_url": "https://example.com/audio.mp3",
        },
    )

    result = handler._convert_request(config, request)

    assert result["video_url"] == "https://example.com/video.mp4"
    assert result["audio_url"] == "https://example.com/audio.mp3"
    # Optional fields should not appear
    assert "sync_mode" not in result
    assert "model" not in result


def test_sync_lipsync_missing_audio_url_raises(handler):
    """Test that missing audio_url raises ValueError."""
    config = VideoGenerationConfig(
        model="fal-ai/sync-lipsync/v2/pro",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="unused",
        video="https://example.com/video.mp4",
        # No audio_url in extra_params
    )

    with pytest.raises(ValueError, match="Required field 'audio_url' cannot be None"):
        handler._convert_request(config, request)


def test_sync_lipsync_missing_video_raises(handler):
    """Test that missing video raises ValueError."""
    config = VideoGenerationConfig(
        model="fal-ai/sync-lipsync/v2/pro",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="unused",
        # No video
        extra_params={
            "audio_url": "https://example.com/audio.mp3",
        },
    )

    with pytest.raises(ValueError, match="Required field 'video' is missing"):
        handler._convert_request(config, request)


# ==================== Sync Lipsync v3 (sync-3) and HeyGen Lipsync Tests ====================


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("fal-ai/sync-lipsync", SYNC_LIPSYNC_FIELD_MAPPERS),
        ("fal-ai/sync-lipsync/v2", SYNC_LIPSYNC_FIELD_MAPPERS),
        ("fal-ai/sync-lipsync/v2/pro", SYNC_LIPSYNC_FIELD_MAPPERS),
        ("fal-ai/sync-lipsync/v3", SYNC_LIPSYNC_V3_FIELD_MAPPERS),
        (
            "fal-ai/sync-lipsync/v3/image-to-video",
            SYNC_LIPSYNC_V3_IMAGE_TO_VIDEO_FIELD_MAPPERS,
        ),
        ("fal-ai/heygen/v3/lipsync/precision", HEYGEN_LIPSYNC_FIELD_MAPPERS),
        ("fal-ai/heygen/v3/lipsync/speed", HEYGEN_LIPSYNC_FIELD_MAPPERS),
        ("fal-ai/heygen/v3/video-translate", GENERIC_FIELD_MAPPERS),
    ],
)
def test_sc7_lipsync_model_names_resolve_to_their_mapper_and_old_names_keep_v2_mapper(
    model, expected
):
    """SC7: v1/v2 keep SYNC_LIPSYNC_FIELD_MAPPERS; v3, avatar and HeyGen lipsync get
    their own; a HeyGen translate name falls back to GENERIC_FIELD_MAPPERS."""
    assert get_field_mappers(model) is expected


def _fal_config(model: str) -> VideoGenerationConfig:
    return VideoGenerationConfig(model=model, provider="fal", api_key="test-key")


def test_sc1_sync3_request_maps_video_audio_and_options_and_drops_prompt(handler):
    """SC1: sync-3 payload holds video_url, audio_url and every option sent, never prompt;
    with only video and audio it holds just those two."""
    config = _fal_config("fal-ai/sync-lipsync/v3")
    options = {"model_mode": "lips", "temperature": 0.5, "sync_mode": "loop"}
    full = VideoGenerationRequest(
        prompt="unused",
        video="https://example.com/v.mp4",
        extra_params={
            "audio_url": "https://example.com/a.mp3",
            "sync_mode": "bounce",
            "enable_safety_checker": False,
            "options": options,
        },
    )
    minimal = VideoGenerationRequest(
        prompt="unused",
        video="https://example.com/v.mp4",
        extra_params={"audio_url": "https://example.com/a.mp3"},
    )

    full_payload = handler._convert_request(config, full)
    minimal_payload = handler._convert_request(config, minimal)

    assert full_payload == {
        "video_url": "https://example.com/v.mp4",
        "audio_url": "https://example.com/a.mp3",
        "sync_mode": "bounce",
        "enable_safety_checker": False,
        "options": options,
    }
    assert minimal_payload == {
        "video_url": "https://example.com/v.mp4",
        "audio_url": "https://example.com/a.mp3",
    }


@pytest.mark.parametrize(
    ("video", "extra_params", "error"),
    [
        (
            None,
            {"audio_url": "https://example.com/a.mp3"},
            "Required field 'video' is missing",
        ),
        ("https://example.com/v.mp4", {}, "Required field 'audio_url' cannot be None"),
    ],
    ids=["no_video", "no_audio"],
)
def test_sc2_sync3_request_without_video_or_audio_raises_value_error(
    handler, video, extra_params, error
):
    """SC2: sync-3 refuses a request missing its video or its audio_url."""
    request = VideoGenerationRequest(
        prompt="unused", video=video, extra_params=extra_params
    )

    with pytest.raises(ValueError, match=error):
        handler._convert_request(_fal_config("fal-ai/sync-lipsync/v3"), request)


def test_sc3_sync3_avatar_request_sends_image_and_audio_and_never_video_or_prompt(
    handler,
):
    """SC3: avatar payload holds image_url, audio_url and enable_safety_checker, and
    no video_url or prompt even though the request set video."""
    request = VideoGenerationRequest(
        prompt="unused",
        video="https://example.com/v.mp4",
        image_list=[{"type": "reference", "image": "https://example.com/face.png"}],
        extra_params={
            "audio_url": "https://example.com/a.mp3",
            "enable_safety_checker": True,
        },
    )

    payload = handler._convert_request(
        _fal_config("fal-ai/sync-lipsync/v3/image-to-video"), request
    )

    assert payload == {
        "image_url": "https://example.com/face.png",
        "audio_url": "https://example.com/a.mp3",
        "enable_safety_checker": True,
    }


@pytest.mark.parametrize(
    ("image_list", "extra_params", "error"),
    [
        (
            [],
            {"audio_url": "https://example.com/a.mp3"},
            "Required field 'image_url' cannot be None",
        ),
        (
            [{"type": "reference", "image": "https://example.com/face.png"}],
            {},
            "Required field 'audio_url' cannot be None",
        ),
    ],
    ids=["no_image", "no_audio"],
)
def test_sc4_sync3_avatar_request_without_image_or_audio_raises_value_error(
    handler, image_list, extra_params, error
):
    """SC4: avatar refuses a request missing its reference image or its audio_url."""
    request = VideoGenerationRequest(
        prompt="unused", image_list=image_list, extra_params=extra_params
    )

    with pytest.raises(ValueError, match=error):
        handler._convert_request(
            _fal_config("fal-ai/sync-lipsync/v3/image-to-video"), request
        )


@pytest.mark.parametrize(
    "model",
    ["fal-ai/heygen/v3/lipsync/precision", "fal-ai/heygen/v3/lipsync/speed"],
)
def test_sc5_heygen_lipsync_passes_all_options_through_keeping_falsy_values(
    handler, model
):
    """SC5: each HeyGen tier sends video_url, audio_url and all seven options as sent,
    keeping enable_dynamic_duration=False and start_time=0, and never prompt."""
    options = {
        "title": "t",
        "enable_caption": True,
        "enable_dynamic_duration": False,
        "disable_music_track": True,
        "enable_speech_enhancement": True,
        "start_time": 0,
        "end_time": 9.0,
    }
    request = VideoGenerationRequest(
        prompt="unused",
        video="https://example.com/v.mp4",
        extra_params={"audio_url": "https://example.com/a.mp3", **options},
    )

    payload = handler._convert_request(_fal_config(model), request)

    assert payload == {
        "video_url": "https://example.com/v.mp4",
        "audio_url": "https://example.com/a.mp3",
        **options,
    }


@pytest.mark.parametrize(
    ("video", "extra_params", "error"),
    [
        (
            None,
            {"audio_url": "https://example.com/a.mp3"},
            "Required field 'video' is missing",
        ),
        ("https://example.com/v.mp4", {}, "Required field 'audio_url' cannot be None"),
    ],
    ids=["no_video", "no_audio"],
)
def test_sc6_heygen_lipsync_without_video_or_audio_raises_value_error(
    handler, video, extra_params, error
):
    """SC6: HeyGen speed refuses a request missing its video or its audio_url."""
    request = VideoGenerationRequest(
        prompt="unused", video=video, extra_params=extra_params
    )

    with pytest.raises(ValueError, match=error):
        handler._convert_request(_fal_config("fal-ai/heygen/v3/lipsync/speed"), request)


# ==================== HeyGen Translate Tests ====================


@pytest.mark.parametrize(
    "model",
    ["fal-ai/heygen/v2/translate/precision", "fal-ai/heygen/v2/translate/speed"],
)
def test_get_field_mappers_heygen_translate_returns_heygen_mapper_not_generic(model):
    """SC1: both HeyGen translate models resolve to HEYGEN_TRANSLATE_FIELD_MAPPERS."""
    mappers = get_field_mappers(model)

    assert mappers is HEYGEN_TRANSLATE_FIELD_MAPPERS
    assert mappers is not GENERIC_FIELD_MAPPERS


@pytest.mark.parametrize(
    ("model", "request_kwargs", "expected_payload"),
    [
        pytest.param(
            "fal-ai/heygen/v2/translate/speed",
            {"extra_params": {"output_language": "Spanish"}},
            {
                "video_url": "https://example.com/video.mp4",
                "output_language": "Spanish",
            },
            id="minimal",
        ),
        pytest.param(
            "fal-ai/heygen/v2/translate/precision",
            {
                "seed": 7,
                "aspect_ratio": "16:9",
                "extra_params": {
                    "output_language": "French (Canada)",
                    "translate_audio_only": False,
                    "speaker_num": 2,
                    "enable_dynamic_duration": False,
                    "brand_glossary_id": "gloss-1",
                    "srt_url": "https://example.com/subs.srt",
                    "srt_role": "input",
                    "enable_caption": True,
                },
            },
            {
                "video_url": "https://example.com/video.mp4",
                "output_language": "French (Canada)",
                "translate_audio_only": False,
                "speaker_num": 2,
                "enable_dynamic_duration": False,
                "brand_glossary_id": "gloss-1",
                "srt_url": "https://example.com/subs.srt",
                "srt_role": "input",
                "enable_caption": True,
            },
            id="full",
        ),
        pytest.param(
            "fal-ai/heygen/v2/translate/speed",
            {"extra_params": {"output_language": "Klingon"}},
            {
                "video_url": "https://example.com/video.mp4",
                "output_language": "Klingon",
            },
            id="unknown-language",
        ),
    ],
)
def test_heygen_translate_request_maps_to_exact_fal_payload_without_prompt(
    handler, model, request_kwargs, expected_payload
):
    """SC2: video + extra_params become exactly the HeyGen payload; prompt and other
    request fields are dropped, False values and unlisted languages kept."""
    config = VideoGenerationConfig(model=model, provider="fal", api_key="test-key")
    request = VideoGenerationRequest(
        prompt="unused", video="https://example.com/video.mp4", **request_kwargs
    )

    assert handler._convert_request(config, request) == expected_payload


@pytest.mark.parametrize(
    ("request_kwargs", "missing_field"),
    [
        pytest.param(
            {"extra_params": {"output_language": "Spanish"}}, "video", id="no-video"
        ),
        pytest.param(
            {"video": "https://example.com/video.mp4"},
            "output_language",
            id="no-language",
        ),
    ],
)
async def test_heygen_translate_missing_input_raises_tarash_exception_before_submit(
    handler, mock_sync_client, mock_async_client, request_kwargs, missing_field
):
    """SC3: a translate request missing video or output_language fails on sync and async
    paths with a TarashException naming the field, and fal's submit is never called."""
    config = VideoGenerationConfig(
        model="fal-ai/heygen/v2/translate/speed", provider="fal", api_key="test-key"
    )
    request = VideoGenerationRequest(prompt="unused", **request_kwargs)

    with pytest.raises(TarashException, match=f"Required field '{missing_field}'"):
        handler.generate_video(config, request)
    with pytest.raises(TarashException, match=f"Required field '{missing_field}'"):
        await handler.generate_video_async(config, request)

    mock_sync_client.submit.assert_not_called()
    mock_async_client.submit.assert_not_called()


def test_heygen_translate_precision_submits_mapped_payload_to_full_model_id(
    handler, mock_sync_client
):
    """SC4: a valid precision request is submitted under its full model id with exactly
    video_url + output_language, and the returned video URL is parsed."""
    mock_handler = MagicMock()
    mock_handler.request_id = "fal-req-heygen"
    mock_handler.iter_events = lambda with_logs, interval=None: iter(())
    mock_handler.get.return_value = {"video": {"url": "https://example.com/out.mp4"}}
    mock_sync_client.submit.return_value = mock_handler
    config = VideoGenerationConfig(
        model="fal-ai/heygen/v2/translate/precision",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="unused",
        video="https://example.com/video.mp4",
        extra_params={"output_language": "Spanish"},
    )

    result = handler.generate_video(config, request)

    mock_sync_client.submit.assert_called_once()
    call_args = mock_sync_client.submit.call_args
    assert call_args.args[0] == "fal-ai/heygen/v2/translate/precision"
    assert call_args.kwargs["arguments"] == {
        "video_url": "https://example.com/video.mp4",
        "output_language": "Spanish",
    }
    assert result.video == "https://example.com/out.mp4"


@pytest.mark.parametrize(
    ("caption_fields", "expected_caption_url"),
    [
        pytest.param(
            {"caption_file": {"url": "https://example.com/out.srt"}},
            "https://example.com/out.srt",
            id="with-captions",
        ),
        pytest.param({}, None, id="without"),
        pytest.param({"caption_file": {}}, None, id="empty"),
        pytest.param({"caption_file": None}, None, id="null"),
    ],
)
def test_convert_response_caption_file_url_lands_in_caption_url_else_none(
    handler, base_config, base_request, caption_fields, expected_caption_url
):
    """SC5: fal's caption_file.url becomes caption_url; a missing, empty or null
    caption_file gives caption_url=None and the video still parses."""
    reply = {"video": {"url": "https://example.com/out.mp4"}, **caption_fields}

    result = handler._convert_response(base_config, base_request, "req-123", reply)

    assert result.caption_url == expected_caption_url
    assert result.video == "https://example.com/out.mp4"


@pytest.mark.asyncio
async def test_heygen_translate_unknown_language_rejected_at_run_time_raises_validation_error(
    handler, mock_sync_client, mock_async_client
):
    """fal accepts the submit and rejects an unknown output_language from the result call
    with a 422; sync and async both raise ValidationError carrying the request id."""
    http_error = FalClientHTTPError(
        status_code=422,
        message="Invalid language: Klingon. Check GET /v3/video-translations/languages",
        response_headers={},
        response=MagicMock(content=b"Error"),
    )

    async def no_events(with_logs, interval=None):
        return
        yield

    sync_handler = MagicMock()
    sync_handler.request_id = "fal-req-klingon"
    sync_handler.iter_events = lambda with_logs, interval=None: iter(())
    sync_handler.get.side_effect = http_error
    mock_sync_client.submit.return_value = sync_handler
    async_handler = AsyncMock()
    async_handler.request_id = "fal-req-klingon"
    async_handler.iter_events = no_events
    async_handler.get = AsyncMock(side_effect=http_error)
    mock_async_client.submit = AsyncMock(return_value=async_handler)
    config = VideoGenerationConfig(
        model="fal-ai/heygen/v2/translate/speed", provider="fal", api_key="test-key"
    )
    request = VideoGenerationRequest(
        prompt="unused",
        video="https://example.com/video.mp4",
        extra_params={"output_language": "Klingon"},
    )

    with pytest.raises(ValidationError, match="Invalid language: Klingon") as sync_exc:
        handler.generate_video(config, request)
    with pytest.raises(ValidationError, match="Invalid language: Klingon") as async_exc:
        await handler.generate_video_async(config, request)

    assert sync_exc.value.request_id == "fal-req-klingon"
    assert async_exc.value.request_id == "fal-req-klingon"


# ==================== PixVerse Lipsync Tests ====================


def test_get_field_mappers_pixverse_lipsync():
    """Test that pixverse/lipsync resolves to PIXVERSE_LIPSYNC_FIELD_MAPPERS."""
    mappers = get_field_mappers("fal-ai/pixverse/lipsync")
    assert mappers is PIXVERSE_LIPSYNC_FIELD_MAPPERS


def test_pixverse_lipsync_audio_conversion(handler):
    """Test PixVerse lipsync with audio_url input."""
    config = VideoGenerationConfig(
        model="fal-ai/pixverse/lipsync",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="unused",
        video="https://example.com/video.mp4",
        extra_params={
            "audio_url": "https://example.com/audio.mp3",
        },
    )

    result = handler._convert_request(config, request)

    assert result["video_url"] == "https://example.com/video.mp4"
    assert result["audio_url"] == "https://example.com/audio.mp3"
    assert "text" not in result
    assert "voice_id" not in result
    assert "prompt" not in result


def test_pixverse_lipsync_tts_conversion(handler):
    """Test PixVerse lipsync with text + voice_id for TTS."""
    config = VideoGenerationConfig(
        model="fal-ai/pixverse/lipsync",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="unused",
        video="https://example.com/video.mp4",
        extra_params={
            "text": "Hello, how are you today?",
            "voice_id": "Emily",
        },
    )

    result = handler._convert_request(config, request)

    assert result["video_url"] == "https://example.com/video.mp4"
    assert result["text"] == "Hello, how are you today?"
    assert result["voice_id"] == "Emily"
    assert "audio_url" not in result


def test_pixverse_lipsync_missing_video_raises(handler):
    """Test that missing video raises ValueError."""
    config = VideoGenerationConfig(
        model="fal-ai/pixverse/lipsync",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="unused",
        extra_params={
            "audio_url": "https://example.com/audio.mp3",
        },
    )

    with pytest.raises(ValueError, match="Required field 'video' is missing"):
        handler._convert_request(config, request)


# ==================== ByteDance OmniHuman Tests ====================


def test_get_field_mappers_omnihuman_all_variants():
    """Test unified mapper for all OmniHuman variants via prefix matching."""
    variants = [
        "fal-ai/bytedance/omnihuman",
        "fal-ai/bytedance/omnihuman/v1.5",
    ]
    for variant in variants:
        mappers = get_field_mappers(variant)
        assert mappers is OMNIHUMAN_FIELD_MAPPERS, (
            f"Expected OMNIHUMAN_FIELD_MAPPERS for {variant}"
        )


def test_omnihuman_conversion(handler):
    """Test OmniHuman request conversion with image, audio, prompt, resolution, and turbo_mode."""
    config = VideoGenerationConfig(
        model="fal-ai/bytedance/omnihuman/v1.5",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="A person speaking naturally",
        image_list=[{"type": "reference", "image": "https://example.com/person.jpg"}],
        extra_params={
            "audio_url": "https://example.com/speech.mp3",
            "turbo_mode": True,
        },
        resolution="720p",
    )

    result = handler._convert_request(config, request)

    assert result["image_url"] == "https://example.com/person.jpg"
    assert result["audio_url"] == "https://example.com/speech.mp3"
    assert result["prompt"] == "A person speaking naturally"
    assert result["resolution"] == "720p"
    assert result["turbo_mode"] is True


def test_omnihuman_conversion_minimal(handler):
    """Test OmniHuman with only required fields (image + audio)."""
    config = VideoGenerationConfig(
        model="fal-ai/bytedance/omnihuman/v1.5",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="unused",
        image_list=[{"type": "reference", "image": "https://example.com/person.jpg"}],
        extra_params={
            "audio_url": "https://example.com/speech.mp3",
        },
    )

    result = handler._convert_request(config, request)

    assert result["image_url"] == "https://example.com/person.jpg"
    assert result["audio_url"] == "https://example.com/speech.mp3"
    # Optional fields should not appear
    assert "turbo_mode" not in result


def test_omnihuman_missing_audio_url_raises(handler):
    """Test that missing audio_url raises ValueError."""
    config = VideoGenerationConfig(
        model="fal-ai/bytedance/omnihuman/v1.5",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="unused",
        image_list=[{"type": "reference", "image": "https://example.com/person.jpg"}],
    )

    with pytest.raises(ValueError, match="Required field 'audio_url' cannot be None"):
        handler._convert_request(config, request)


def test_omnihuman_missing_image_raises(handler):
    """Test that missing image raises ValueError."""
    config = VideoGenerationConfig(
        model="fal-ai/bytedance/omnihuman/v1.5",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="unused",
        extra_params={
            "audio_url": "https://example.com/speech.mp3",
        },
    )

    with pytest.raises(ValueError, match="Required field 'image_url' cannot be None"):
        handler._convert_request(config, request)


# ==================== Seedream V5 Lite Image Tests ====================


def test_get_image_field_mappers_seedream_v5_lite_all_variants():
    """Test unified mapper for all Seedream V5 Lite variants via prefix matching."""
    variants = [
        "fal-ai/bytedance/seedream/v5/lite",
        "fal-ai/bytedance/seedream/v5/lite/text-to-image",
        "fal-ai/bytedance/seedream/v5/lite/edit",
    ]
    for variant in variants:
        mappers = get_image_field_mappers(variant)
        assert mappers is SEEDREAM_V5_LITE_FIELD_MAPPERS, (
            f"Expected SEEDREAM_V5_LITE_FIELD_MAPPERS for {variant}"
        )


def test_seedream_v5_lite_text_to_image_conversion(handler):
    """Test Seedream V5 Lite text-to-image request conversion (prompt only, no images)."""
    config = ImageGenerationConfig(
        model="fal-ai/bytedance/seedream/v5/lite/text-to-image",
        provider="fal",
        api_key="test-key",
    )
    request = ImageGenerationRequest(
        prompt="A beautiful sunset over mountains",
        n=2,
        size="landscape_16_9",
        extra_params={
            "max_images": 3,
            "enable_safety_checker": False,
        },
    )

    result = handler._convert_image_request(config, request)

    assert result["prompt"] == "A beautiful sunset over mountains"
    assert result["num_images"] == 2
    assert result["image_size"] == "landscape_16_9"
    assert result["max_images"] == 3
    assert result["enable_safety_checker"] is False
    # No image fields in text-to-image
    assert "image_urls" not in result


def test_seedream_v5_lite_edit_conversion(handler):
    """Test Seedream V5 Lite edit request conversion with reference images."""
    config = ImageGenerationConfig(
        model="fal-ai/bytedance/seedream/v5/lite/edit",
        provider="fal",
        api_key="test-key",
    )
    request = ImageGenerationRequest(
        prompt="Add a rainbow to the sky",
        image_list=[
            {"image": "https://example.com/photo1.jpg", "type": "reference"},
            {"image": "https://example.com/photo2.jpg", "type": "reference"},
        ],
        n=1,
        size="auto_2K",
    )

    result = handler._convert_image_request(config, request)

    assert result["prompt"] == "Add a rainbow to the sky"
    assert result["image_urls"] == [
        "https://example.com/photo1.jpg",
        "https://example.com/photo2.jpg",
    ]
    assert result["num_images"] == 1
    assert result["image_size"] == "auto_2K"


# ==================== Kling O3 Tests ====================


def test_get_field_mappers_kling_o3_all_variants():
    """Test unified mapper for all Kling O3 variants via prefix matching."""
    variants = [
        "fal-ai/kling-video/o3/pro/text-to-video",
        "fal-ai/kling-video/o3/pro/image-to-video",
        "fal-ai/kling-video/o3/standard/text-to-video",
        "fal-ai/kling-video/o3/standard/image-to-video",
        "fal-ai/kling-video/o3/",
    ]
    for variant in variants:
        mappers = get_field_mappers(variant)
        assert mappers is KLING_O3_FIELD_MAPPERS, (
            f"Expected KLING_O3_FIELD_MAPPERS for {variant}"
        )


def test_kling_o3_text_to_video_basic(handler):
    """Test Kling O3 text-to-video basic conversion with prompt, duration, aspect_ratio."""
    config = VideoGenerationConfig(
        model="fal-ai/kling-video/o3/pro/text-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="A mecha lands on the ground to save the city",
        duration_seconds=5,
        aspect_ratio="16:9",
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "A mecha lands on the ground to save the city"
    assert result["duration"] == "5"  # No "s" suffix
    assert result["aspect_ratio"] == "16:9"
    # No image fields for text-to-video
    assert "image_url" not in result
    assert "end_image_url" not in result


def test_kling_o3_text_to_video_with_audio_and_multi_prompt(handler):
    """Test Kling O3 text-to-video with generate_audio, voice_ids, multi_prompt, shot_type."""
    config = VideoGenerationConfig(
        model="fal-ai/kling-video/o3/standard/text-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="Two characters talking in a park",
        duration_seconds=10,
        generate_audio=True,
        extra_params={
            "voice_ids": ["voice_abc123", "voice_def456"],
            "multi_prompt": [
                {"prompt": "Scene 1: Characters meet", "duration": "5"},
                {"prompt": "Scene 2: They shake hands", "duration": "5"},
            ],
            "shot_type": "customize",
        },
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "Two characters talking in a park"
    assert result["duration"] == "10"
    assert result["generate_audio"] is True
    assert result["voice_ids"] == ["voice_abc123", "voice_def456"]
    assert len(result["multi_prompt"]) == 2
    assert result["multi_prompt"][0]["prompt"] == "Scene 1: Characters meet"
    assert result["shot_type"] == "customize"


def test_kling_o3_image_to_video_conversion(handler):
    """Test Kling O3 image-to-video with reference image mapped to image_url."""
    config = VideoGenerationConfig(
        model="fal-ai/kling-video/o3/pro/image-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="The character walks forward slowly",
        duration_seconds=8,
        image_list=[
            {"image": "https://example.com/start-frame.png", "type": "reference"},
        ],
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "The character walks forward slowly"
    assert result["duration"] == "8"
    # reference image maps to image_url (o3 API field for start frame)
    assert result["image_url"] == "https://example.com/start-frame.png"
    assert "end_image_url" not in result
    # No aspect_ratio for image-to-video
    assert "aspect_ratio" not in result


def test_kling_o3_image_to_video_with_end_frame(handler):
    """Test Kling O3 image-to-video with both start (reference) and end (last_frame) images."""
    config = VideoGenerationConfig(
        model="fal-ai/kling-video/o3/standard/image-to-video",
        provider="fal",
        api_key="test-key",
    )
    request = VideoGenerationRequest(
        prompt="Transition from sunrise to sunset",
        duration_seconds=10,
        generate_audio=False,
        image_list=[
            {"image": "https://example.com/start.png", "type": "reference"},
            {"image": "https://example.com/end.png", "type": "last_frame"},
        ],
    )

    result = handler._convert_request(config, request)

    assert result["prompt"] == "Transition from sunrise to sunset"
    assert result["duration"] == "10"
    assert result["image_url"] == "https://example.com/start.png"
    assert result["end_image_url"] == "https://example.com/end.png"
    assert result["generate_audio"] is False


def test_kling_o3_duration_extended_range(handler):
    """Test Kling O3 supports full duration range 3-15 seconds."""
    config = VideoGenerationConfig(
        model="fal-ai/kling-video/o3/pro/text-to-video",
        provider="fal",
        api_key="test-key",
    )

    # Boundary values
    for duration in [3, 7, 11, 15]:
        request = VideoGenerationRequest(prompt="Test video", duration_seconds=duration)
        result = handler._convert_request(config, request)
        assert result["duration"] == str(duration), (
            f"Expected duration '{duration}' for {duration}s input"
        )


def test_kling_o3_duration_invalid(handler):
    """Test Kling O3 duration validation rejects values outside 3-15 seconds."""
    config = VideoGenerationConfig(
        model="fal-ai/kling-video/o3/pro/text-to-video",
        provider="fal",
        api_key="test-key",
    )

    for invalid_duration in [2, 16, 20]:
        request = VideoGenerationRequest(
            prompt="Test", duration_seconds=invalid_duration
        )
        with pytest.raises(ValidationError) as exc_info:
            handler._convert_request(config, request)
        assert "Invalid duration" in str(exc_info.value), (
            f"Expected ValidationError for duration {invalid_duration}s"
        )
