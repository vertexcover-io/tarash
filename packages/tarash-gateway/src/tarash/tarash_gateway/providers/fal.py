"""Fal.ai provider handler."""

import asyncio
import base64
import time
import traceback
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast, Literal, overload

from fal_client import AsyncRequestHandle, SyncRequestHandle
from fal_client.client import FalClientHTTPError

import httpx
from tarash.tarash_gateway.logging import ProviderLogger, log_error, log_warning
from tarash.tarash_gateway.exceptions import (
    ContentModerationError,
    GenerationFailedError,
    HTTPConnectionError,
    HTTPError,
    TarashException,
    TimeoutError,
    ValidationError,
    handle_audio_generation_errors,
    handle_video_generation_errors,
)
from tarash.tarash_gateway.models import (
    AnyDict,
    AudioGenerationConfig,
    AudioOutputFormat,
    AudioType,
    ImageGenerationConfig,
    ImageGenerationRequest,
    ImageGenerationResponse,
    ImageType,
    ImageGenerationUpdate,
    ImageProgressCallback,
    ProgressCallback,
    SyncImageProgressCallback,
    SyncProgressCallback,
    TTSProgressCallback,
    TTSRequest,
    TTSResponse,
    TTSUpdate,
    VideoGenerationConfig,
    VideoGenerationRequest,
    VideoGenerationResponse,
    VideoGenerationUpdate,
    format_to_content_type,
)
from tarash.tarash_gateway.utils import (
    download_media_from_url,
    download_media_from_url_async,
)
from tarash.tarash_gateway.image_format import ImageInputFormat
from tarash.tarash_gateway.providers.field_mappers import (
    FieldMapper,
    GenerationRequest,
    apply_field_mappers,
    audio_list_field_mapper,
    duration_field_mapper,
    extra_params_field_mapper,
    get_field_mappers_from_registry,
    image_list_field_mapper,
    keyframe_list,
    media_to_url,
    passthrough_field_mapper,
    single_image_field_mapper,
    video_list_field_mapper,
    video_url_field_mapper,
)

try:
    import fal_client
    import httpx
    from fal_client import (
        AsyncClient,
        Status,
        SyncClient,
        Completed,
        Queued,
        InProgress,
    )

    has_fal_client = True
except ImportError:
    has_fal_client = False

if TYPE_CHECKING:
    import fal_client
    from fal_client import (
        AsyncClient,
        SyncClient,
        Status,
        Completed,
        Queued,
        InProgress,
    )

# Logger name constant
_LOGGER_NAME = "tarash.tarash_gateway.providers.fal"

# Provider name constant
_PROVIDER_NAME = "fal"

# ==================== Model Field Mappings ====================

# Fal accepts both URL and BASE64 formats for all its models
_FAL_ACCEPTED_FORMATS = [ImageInputFormat.URL, ImageInputFormat.BASE64]

# Minimax models field mappings
MINIMAX_FIELD_MAPPERS: dict[str, FieldMapper] = {
    "prompt": passthrough_field_mapper("prompt", required=True),
    "duration": duration_field_mapper(
        field_type="str", allowed_values=["6s", "10s"], provider="fal", model="minimax"
    ),
    "image_url": single_image_field_mapper(
        accepted_formats=_FAL_ACCEPTED_FORMATS, provider="fal"
    ),
    "prompt_optimizer": passthrough_field_mapper("enhance_prompt"),
}

# Kling Video v2.6 models field mappings
# Supports both image-to-video and motion-control variants
KLING_VIDEO_V26_FIELD_MAPPERS: dict[str, FieldMapper] = {
    # Required for image-to-video
    "prompt": passthrough_field_mapper("prompt", required=True),
    "image_url": single_image_field_mapper(
        required=True,
        image_type="reference",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    # Optional for image-to-video
    "duration": duration_field_mapper(field_type="str", allowed_values=["5", "10"]),
    "generate_audio": passthrough_field_mapper("generate_audio"),
    "negative_prompt": passthrough_field_mapper("negative_prompt"),
    "tail_image_url": single_image_field_mapper(
        required=False,
        image_type="last_frame",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    "cfg_scale": extra_params_field_mapper("cfg_scale"),
    "voice_ids": extra_params_field_mapper("voice_ids"),
    # Motion control specific fields
    "video_url": video_url_field_mapper(),
    "character_orientation": extra_params_field_mapper("character_orientation"),
    "keep_original_sound": extra_params_field_mapper("keep_original_sound"),
}


# Kling Video O1 - Unified mapper for all variants
# Supports: image-to-video, reference-to-video, video-to-video/edit
# Reference: https://fal.ai/models/fal-ai/kling-video/o1/*
#
# Usage for elements (reference-to-video and video-to-video/edit):
#   Pass elements directly via extra_params in the exact format expected by Fal:
#   extra_params={
#       "elements": [
#           {
#               "frontal_image_url": "url",
#               "reference_image_urls": ["url1", "url2"]  # Optional, 1-4 additional angles
#           }
#       ]
#   }
KLING_O1_FIELD_MAPPERS: dict[str, FieldMapper] = {
    # Core required field (all variants)
    "prompt": passthrough_field_mapper("prompt", required=True),
    # Image-to-video: start/end frame support
    "start_image_url": single_image_field_mapper(
        required=False,
        image_type="first_frame",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    "end_image_url": single_image_field_mapper(
        required=False,
        image_type="last_frame",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    # Reference-to-video and video-to-video/edit: elements support (passed via extra_params)
    "elements": extra_params_field_mapper("elements"),
    "image_urls": image_list_field_mapper(
        image_type="reference",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    # Optional parameters (variant-specific)
    "duration": duration_field_mapper(
        field_type="str",
        allowed_values=["5", "10"],
        provider="fal",
        model="kling-o1",
        add_suffix=False,  # o1 uses "5", "10" without "s" suffix
    ),
    "aspect_ratio": passthrough_field_mapper("aspect_ratio"),
    # Video-to-video/edit specific
    "video_url": video_url_field_mapper(required=False),
    "keep_audio": passthrough_field_mapper("keep_audio"),
}

# Kling Video V3 - Unified mapper for all V3 variants (Pro, Standard and 4K tiers)
# Supports: text-to-video, image-to-video
# Reference: https://fal.ai/models/fal-ai/kling-video/v3/*
#
# Key differences from O1:
# - Duration supports "3" to "15" seconds (vs O1's "5", "10")
# - Multi-prompt support for multi-shot videos (pass via extra_params)
# - Shot type control: "customize" or "intelligent"
# - Voice IDs for audio control (max 2 voices, reference as <<<voice_1>>>, <<<voice_2>>>)
#
# Usage for multi_prompt (multi-shot videos):
#   extra_params={
#       "multi_prompt": [
#           {"prompt": "Scene 1 description", "duration": "5"},
#           {"prompt": "Scene 2 description", "duration": "5"}
#       ]
#   }
#
# Usage for elements (character/object references):
#   extra_params={
#       "elements": [
#           {
#               "frontal_image_url": "url",
#               "reference_image_urls": ["url1", "url2"],  # Optional
#               "video_url": "url"  # Optional, for motion reference
#           }
#       ]
#   }
#   Reference in prompt as @Element1, @Element2, etc.


def _kling_multi_prompt_converter(
    request: GenerationRequest, val: object
) -> str | None:
    """Convert prompt for Kling V3 and V4, excluding it when multi_prompt is used.

    The Kling API requires either prompt OR multi_prompt, not both.
    Returns None (excluded from API request) when multi_prompt is present.
    Logs a warning if prompt is excluded.
    """
    has_multi_prompt = (
        isinstance(request, VideoGenerationRequest)
        and request.extra_params.get("multi_prompt") is not None
    )
    has_prompt = isinstance(val, str) and val

    if has_multi_prompt and has_prompt:
        log_warning(
            "Kling: 'prompt' excluded because 'multi_prompt' is present. "
            "These parameters are mutually exclusive.",
            context={"provider": "fal", "model": "kling"},
        )
        return None

    if has_prompt:
        return str(val)
    return None


def _kling_v3_aspect_ratio_converter(request: GenerationRequest, val: object) -> object:
    """Drop aspect_ratio for image-to-video, whose Fal endpoints have no such field."""
    has_start_frame = isinstance(request, VideoGenerationRequest) and any(
        img["type"] == "first_frame" for img in request.image_list
    )
    if not has_start_frame or val is None:
        return val

    log_warning(
        "Kling V3: 'aspect_ratio' excluded because the image-to-video endpoints "
        "do not accept it.",
        context={"provider": "fal", "model": "kling-v3"},
    )
    return None


KLING_V3_FIELD_MAPPERS: dict[str, FieldMapper] = {
    # Core field (text-to-video)
    # Either prompt or multi_prompt is required (mutually exclusive)
    # Uses custom converter to exclude prompt when multi_prompt is present
    "prompt": FieldMapper(
        source_field="prompt",
        converter=_kling_multi_prompt_converter,
        required=False,
    ),
    # Duration: V3 supports 3-15 seconds (more granular than O1)
    "duration": duration_field_mapper(
        field_type="str",
        allowed_values=[
            "3",
            "4",
            "5",
            "6",
            "7",
            "8",
            "9",
            "10",
            "11",
            "12",
            "13",
            "14",
            "15",
        ],
        provider="fal",
        model="kling-v3",
        add_suffix=False,  # V3 uses "5", "10" without "s" suffix
    ),
    # Video configuration
    # aspect_ratio exists only on the text-to-video endpoints
    "aspect_ratio": FieldMapper(
        source_field="aspect_ratio",
        converter=_kling_v3_aspect_ratio_converter,
    ),
    "negative_prompt": passthrough_field_mapper("negative_prompt"),
    "cfg_scale": extra_params_field_mapper("cfg_scale"),
    # Audio generation
    "generate_audio": passthrough_field_mapper("generate_audio"),
    "voice_ids": extra_params_field_mapper("voice_ids"),
    # Multi-shot and shot control
    "multi_prompt": extra_params_field_mapper("multi_prompt"),
    "shot_type": extra_params_field_mapper("shot_type"),
    # Image-to-video: start/end frame support
    "start_image_url": single_image_field_mapper(
        required=False, image_type="first_frame"
    ),
    "end_image_url": single_image_field_mapper(required=False, image_type="last_frame"),
    # Elements support for character/object references (passed via extra_params)
    "elements": extra_params_field_mapper("elements"),
}

# Kling Video O3 - Unified mapper for all variants
# Supports: text-to-video, image-to-video, reference-to-video (Pro and Standard tiers)
# Duration: 3-15 seconds (string format without "s" suffix)
#
# Image type conventions (controls which API field is used):
#   - image_type="reference" -> image_url (for I2V)
#   - image_type="first_frame" -> start_image_url (for R2V first frame)
#   - image_type="last_frame" -> end_image_url (for I2V/R2V end frame)
#
# Reference-to-video usage:
#   Pass elements via extra_params in Fal's expected format:
#   extra_params={
#       "elements": [
#           {
#               "frontal_image_url": "url",
#               "reference_image_urls": ["url1", "url2"]  # Optional, 1-3 additional angles
#           }
#       ]
#   }
KLING_O3_FIELD_MAPPERS: dict[str, FieldMapper] = {
    # Core required (all variants)
    "prompt": passthrough_field_mapper("prompt", required=True),
    # Image-to-video: uses image_url (user provides image_type="reference")
    # strict=False allows R2V to use multiple reference images without error
    "image_url": single_image_field_mapper(
        required=False,
        image_type="reference",
        strict=False,
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    # Reference-to-video: uses start_image_url (user provides image_type="first_frame")
    "start_image_url": single_image_field_mapper(
        required=False,
        image_type="first_frame",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    # End frame support (both I2V and R2V)
    "end_image_url": single_image_field_mapper(
        required=False,
        image_type="last_frame",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    # Reference-to-video: style/appearance references (max 4 total with elements)
    "image_urls": image_list_field_mapper(
        image_type="reference",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    # Reference-to-video: character/object definitions (passed via extra_params)
    "elements": extra_params_field_mapper("elements"),
    # Common optional parameters
    "aspect_ratio": passthrough_field_mapper("aspect_ratio"),
    "duration": duration_field_mapper(
        field_type="str",
        allowed_values=[str(i) for i in range(3, 16)],  # "3", "4", ..., "15"
        provider="fal",
        model="kling-o3",
        add_suffix=False,
    ),
    "generate_audio": passthrough_field_mapper("generate_audio"),
    # Text-to-video: voice support (max 2, reference as <<<voice_1>>> in prompt)
    "voice_ids": extra_params_field_mapper("voice_ids"),
    # Multi-shot support (all variants)
    "multi_prompt": extra_params_field_mapper("multi_prompt"),
    "shot_type": extra_params_field_mapper("shot_type"),
}

# Veo 3 and Veo 3.1 models field mappings
# Supports text-to-video, image-to-video, first-last-frame-to-video, and video-to-video (extend-video)
#
# Notes on extend-video:
# - The fal-ai/veo3.1/fast/extend-video endpoint has stricter constraints:
#   - Only supports 7s duration (vs 4s/6s/8s for other variants)
#   - Only supports 720p resolution
#   - Requires both prompt and video_url
# - These API-level constraints are enforced by Fal's API, not by field mappers
# - Use extra_params for extend-video specific values like aspect_ratio: "auto"
VEO3_FIELD_MAPPERS: dict[str, FieldMapper] = {
    "prompt": passthrough_field_mapper("prompt", required=True),
    "aspect_ratio": passthrough_field_mapper("aspect_ratio"),
    "duration": duration_field_mapper(
        field_type="str",
        allowed_values=["4s", "6s", "8s", "7s"],  # Added 7s for extend-video
        provider="fal",
        model="veo3",
    ),
    "generate_audio": passthrough_field_mapper("generate_audio"),
    "resolution": passthrough_field_mapper("resolution"),
    "auto_fix": passthrough_field_mapper("auto_fix"),
    "seed": passthrough_field_mapper("seed"),
    "negative_prompt": passthrough_field_mapper("negative_prompt"),
    # Image-to-video support
    "image_url": single_image_field_mapper(
        required=False,
        image_type="reference",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    # First-last-frame-to-video support
    "first_frame_url": single_image_field_mapper(
        required=False,
        image_type="first_frame",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    "last_frame_url": single_image_field_mapper(
        required=False,
        image_type="last_frame",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    # Video-to-video support (extend-video)
    "video_url": video_url_field_mapper(),
}

# Sora 2 models field mappings
# Supports text-to-video, image-to-video, and video-to-video/remix variants
#
# Notes on video-to-video/remix:
# - The fal-ai/sora-2/video-to-video/remix endpoint remixes Sora-generated videos
# - Requires video_id (not video_url) - can only remix Sora 2 generated videos
# - Pass video_id via extra_params: extra_params={"video_id": "video_123"}
# - Does not use aspect_ratio, resolution, duration (inherited from original video)
SORA2_FIELD_MAPPERS: dict[str, FieldMapper] = {
    "prompt": passthrough_field_mapper("prompt", required=True),
    "aspect_ratio": passthrough_field_mapper("aspect_ratio"),
    "resolution": passthrough_field_mapper("resolution"),
    "duration": duration_field_mapper(
        field_type="int", allowed_values=[4, 8, 12], provider="fal", model="sora-2"
    ),
    "delete_video": passthrough_field_mapper("delete_video"),
    # Image-to-video support (optional - required only for image-to-video variant)
    "image_url": single_image_field_mapper(
        required=False,
        image_type="reference",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    # Video-to-video/remix support (via extra_params)
    "video_id": extra_params_field_mapper("video_id"),
}

# Wan v2.6 and v2.5 - Unified mapper for all video generation endpoints
# Supports: text-to-video, image-to-video, reference-to-video
# Works with both v2.6 (wan/v2.6/*) and v2.5 (fal-ai/wan-25-preview/*)
WAN_VIDEO_GENERATION_MAPPERS: dict[str, FieldMapper] = {
    # Core parameters (all variants)
    "prompt": passthrough_field_mapper("prompt", required=True),
    "aspect_ratio": passthrough_field_mapper("aspect_ratio"),
    "resolution": passthrough_field_mapper("resolution"),
    "duration": duration_field_mapper(
        field_type="str", add_suffix=False
    ),  # Wan doesn't support "s" suffix
    "negative_prompt": passthrough_field_mapper("negative_prompt"),
    "seed": passthrough_field_mapper("seed"),
    # Image/Video inputs (optional - used by I2V and R2V variants)
    "image_url": single_image_field_mapper(
        required=False,
        image_type="reference",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    "video_urls": extra_params_field_mapper(
        "video_urls"
    ),  # For R2V with @Video1, @Video2, @Video3
    # Wan-specific features
    "audio_url": extra_params_field_mapper("audio_url"),
    "enable_prompt_expansion": passthrough_field_mapper("enhance_prompt"),
    "multi_shots": extra_params_field_mapper("multi_shots"),
    "enable_safety_checker": extra_params_field_mapper("enable_safety_checker"),
}

# Wan v2.2-14b Animate/Move - Video+Image to Video with motion control
WAN_ANIMATE_MAPPERS: dict[str, FieldMapper] = {
    # Required inputs
    "video_url": video_url_field_mapper(required=True),
    "image_url": single_image_field_mapper(
        required=True,
        image_type="reference",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    # Generation parameters
    "resolution": passthrough_field_mapper("resolution"),
    "seed": passthrough_field_mapper("seed"),
    # Motion control parameters (via extra_params)
    "guidance_scale": extra_params_field_mapper("guidance_scale"),
    "num_inference_steps": extra_params_field_mapper("num_inference_steps"),
    "shift": extra_params_field_mapper("shift"),
    # Quality/output parameters
    "video_quality": extra_params_field_mapper("video_quality"),
    "video_write_mode": extra_params_field_mapper("video_write_mode"),
    "use_turbo": extra_params_field_mapper("use_turbo"),
    "return_frames_zip": extra_params_field_mapper("return_frames_zip"),
    # Safety
    "enable_safety_checker": extra_params_field_mapper("enable_safety_checker"),
    "enable_output_safety_checker": extra_params_field_mapper(
        "enable_output_safety_checker"
    ),
}

# Wan v2.2-a14b - Unified mapper for all v2.2-a14b endpoints
# Supports: text-to-video/lora, image-to-video, image-to-video/lora, video-to-video
# Uses num_frames instead of duration; has LoRA, interpolation, and acceleration support
WAN_V22_A14B_FIELD_MAPPERS: dict[str, FieldMapper] = {
    # Core parameters (all variants)
    "prompt": passthrough_field_mapper("prompt", required=True),
    "negative_prompt": passthrough_field_mapper("negative_prompt"),
    "seed": passthrough_field_mapper("seed"),
    "resolution": passthrough_field_mapper("resolution"),
    "aspect_ratio": passthrough_field_mapper("aspect_ratio"),
    "enable_prompt_expansion": passthrough_field_mapper("enhance_prompt"),
    # Image inputs (optional - used by I2V variants)
    "image_url": single_image_field_mapper(
        required=False,
        image_type="reference",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    "end_image_url": single_image_field_mapper(
        required=False,
        image_type="last_frame",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    # Video input (optional - used by V2V variant)
    "video_url": video_url_field_mapper(required=False),
    # Frame control (via extra_params)
    "num_frames": extra_params_field_mapper("num_frames"),
    "frames_per_second": extra_params_field_mapper("frames_per_second"),
    # Generation parameters (via extra_params)
    "num_inference_steps": extra_params_field_mapper("num_inference_steps"),
    "guidance_scale": extra_params_field_mapper("guidance_scale"),
    "guidance_scale_2": extra_params_field_mapper("guidance_scale_2"),
    "shift": extra_params_field_mapper("shift"),
    "acceleration": extra_params_field_mapper("acceleration"),
    # Interpolation (via extra_params)
    "interpolator_model": extra_params_field_mapper("interpolator_model"),
    "num_interpolated_frames": extra_params_field_mapper("num_interpolated_frames"),
    "adjust_fps_for_interpolation": extra_params_field_mapper(
        "adjust_fps_for_interpolation"
    ),
    # Quality/output parameters (via extra_params)
    "video_quality": extra_params_field_mapper("video_quality"),
    "video_write_mode": extra_params_field_mapper("video_write_mode"),
    # LoRA support (via extra_params)
    "loras": extra_params_field_mapper("loras"),
    # Video-to-video specific (via extra_params)
    "reverse_video": extra_params_field_mapper("reverse_video"),
    "strength": extra_params_field_mapper("strength"),
    "resample_fps": extra_params_field_mapper("resample_fps"),
    # Safety
    "enable_safety_checker": extra_params_field_mapper("enable_safety_checker"),
    "enable_output_safety_checker": extra_params_field_mapper(
        "enable_output_safety_checker"
    ),
}

# ByteDance Seedance - Unified mapper for all versions and variants
# Supports v1 (text-to-video, image-to-video, reference-to-video) and v1.5 (text-to-video)
# Works with all ByteDance Seedance models regardless of version
BYTEDANCE_SEEDANCE_FIELD_MAPPERS: dict[str, FieldMapper] = {
    # Core required
    "prompt": passthrough_field_mapper("prompt", required=True),
    # Core optional (all variants)
    "aspect_ratio": passthrough_field_mapper("aspect_ratio"),
    "resolution": passthrough_field_mapper("resolution"),
    "duration": duration_field_mapper(
        field_type="str",
        allowed_values=["2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12"],
        provider="fal",
        model="bytedance-seedance",
        add_suffix=False,  # ByteDance uses "2", "3", etc. without "s" suffix
    ),
    "camera_fixed": passthrough_field_mapper("camera_fixed"),
    "seed": passthrough_field_mapper("seed"),
    "generate_audio": passthrough_field_mapper(
        "generate_audio"
    ),  # v1.5 only, ignored by v1
    "enable_safety_checker": extra_params_field_mapper("enable_safety_checker"),
    # Image-to-video support (v1/pro/image-to-video)
    # Using strict=False to allow reference-to-video with multiple reference images
    # When there's 1 reference image, both image_url and reference_image_urls work
    # When there are multiple, image_url returns None and reference_image_urls gets the list
    "image_url": single_image_field_mapper(
        required=False,
        image_type="reference",
        strict=False,
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    "end_image_url": single_image_field_mapper(
        required=False,
        image_type="last_frame",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    # Reference-to-video support (v1/lite/reference-to-video)
    "reference_image_urls": image_list_field_mapper(
        image_type="reference",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
}

# ByteDance Seedance 2.0 - Unified mapper for all v2.0 variants
# Supports image-to-video and text-to-video
# Key differences from v1/v1.5:
# - Duration range: 4-15 seconds (vs 2-12 for v1)
# - No reference-to-video variant or camera_fixed parameter
# - Model IDs use "bytedance/seedance-2.0" prefix (no fal-ai/ prefix)
BYTEDANCE_SEEDANCE_V2_FIELD_MAPPERS: dict[str, FieldMapper] = {
    # Core required
    "prompt": passthrough_field_mapper("prompt", required=True),
    # Core optional (all variants)
    "aspect_ratio": passthrough_field_mapper("aspect_ratio"),
    "resolution": passthrough_field_mapper("resolution"),
    "duration": duration_field_mapper(
        field_type="str",
        allowed_values=[
            "4",
            "5",
            "6",
            "7",
            "8",
            "9",
            "10",
            "11",
            "12",
            "13",
            "14",
            "15",
        ],
        provider="fal",
        model="bytedance-seedance-2.0",
        add_suffix=False,  # API uses "4", "5", etc. without "s" suffix
    ),
    "generate_audio": passthrough_field_mapper("generate_audio"),
    "seed": passthrough_field_mapper("seed"),
    # Image-to-video support (required by API for I2V variant)
    "image_url": single_image_field_mapper(
        required=False,
        image_type="reference",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    # End frame control (optional for I2V)
    "end_image_url": single_image_field_mapper(
        required=False,
        image_type="last_frame",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    # User tracking (via extra_params)
    "end_user_id": extra_params_field_mapper("end_user_id"),
}

# ==================== Per-endpoint mappers (Seedance 2.5, HappyWan, FLUX 3 Max, Kling 4.0, H3 Max) ====================
# Each of these families registers one mapper per fal endpoint, built from a shared family
# dict and listing only the fields that endpoint's fal schema takes. A request that sets
# anything else raises ValidationError before fal is called (docs/adr/0003). The family
# dict stays registered under the family prefix for endpoints fal adds later.


@dataclass(frozen=True)
class FalEndpoint:
    """A fal endpoint's field mappers and the image_list, video_list and audio_list types it takes."""

    mappers: dict[str, FieldMapper]
    image_types: frozenset[str] = frozenset()
    video_types: frozenset[str] = frozenset()
    audio_types: frozenset[str] = frozenset()


def _fields(family: dict[str, FieldMapper], *names: str) -> dict[str, FieldMapper]:
    return {name: family[name] for name in names}


def _family_endpoint(
    family: dict[str, FieldMapper], endpoints: dict[str, FalEndpoint]
) -> FalEndpoint:
    """The family-prefix fallback: every family field and every type some endpoint takes."""
    members = endpoints.values()
    return FalEndpoint(
        mappers=family,
        image_types=frozenset[str]().union(*(e.image_types for e in members)),
        video_types=frozenset[str]().union(*(e.video_types for e in members)),
        audio_types=frozenset[str]().union(*(e.audio_types for e in members)),
    )


def _under(prefix: str, endpoints: dict[str, FalEndpoint]) -> dict[str, FalEndpoint]:
    return {prefix + suffix: endpoint for suffix, endpoint in endpoints.items()}


# Request fields a fal endpoint takes only when one of its mappers reads them
_CHECKED_REQUEST_FIELDS = (
    "duration_seconds",
    "resolution",
    "aspect_ratio",
    "generate_audio",
    "seed",
    "number_of_videos",
    "negative_prompt",
    "enhance_prompt",
    "video",
)


def _unaccepted_types(
    list_name: str, types: set[str], accepted: frozenset[str]
) -> list[str]:
    return [f"{list_name} type '{t}'" for t in sorted(types) if t not in accepted]


def _unsupported_inputs(
    endpoint: FalEndpoint, request: VideoGenerationRequest
) -> list[str]:
    """Name each request field or list item type the caller set that the endpoint does not take."""
    mapped = {mapper.source_field for mapper in endpoint.mappers.values()}
    defaults = VideoGenerationRequest.model_fields
    fields = [
        name
        for name in _CHECKED_REQUEST_FIELDS
        if name not in mapped and getattr(request, name) != defaults[name].default
    ]
    images = {item["type"] for item in request.image_list}
    videos = {item["type"] for item in request.video_list}
    audios = {item["type"] for item in request.audio_list}
    return (
        fields
        + _unaccepted_types("image_list", images, endpoint.image_types)
        + _unaccepted_types("video_list", videos, endpoint.video_types)
        + _unaccepted_types("audio_list", audios, endpoint.audio_types)
    )


_FRAMES = frozenset({"first_frame", "last_frame"})
_REFERENCE = frozenset({"reference"})
_SOUNDTRACK = frozenset({"soundtrack"})

# ByteDance Seedance 2.5 - base, flash/ and us/ tiers
# Supports: text-to-video, image-to-video, reference-to-video
# Reference: https://fal.ai/models/bytedance/seedance-2.5/*
#
# - Reference-to-video takes up to 50 files in all: image_urls (30), video_urls (10),
#   audio_urls (10); refer to them in the prompt as @Image1, @Video1, @Audio1.
# - seed is reference-to-video only; the flash tier has no draft.
# - "auto" duration and aspect ratio, and 3:4, are not tarash values: pass them in extra_params.
# - The draft/complete endpoint (draft_id, no prompt) is not covered.
SEEDANCE_V25_FIELD_MAPPERS: dict[str, FieldMapper] = {
    "prompt": passthrough_field_mapper("prompt", required=True),
    "duration": duration_field_mapper(
        field_type="str",
        allowed_values=[str(i) for i in range(4, 31)],
        provider="fal",
        model="bytedance-seedance-2.5",
        add_suffix=False,
    ),
    "resolution": passthrough_field_mapper("resolution"),
    "aspect_ratio": passthrough_field_mapper("aspect_ratio"),
    "generate_audio": passthrough_field_mapper("generate_audio"),
    "seed": passthrough_field_mapper("seed"),
    "image_url": single_image_field_mapper(
        image_type="first_frame",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    "end_image_url": single_image_field_mapper(
        image_type="last_frame",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    "image_urls": image_list_field_mapper(
        image_type="reference",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    "video_urls": video_list_field_mapper("reference"),
    "audio_urls": audio_list_field_mapper("reference"),
    "task": extra_params_field_mapper("task"),
    "draft": extra_params_field_mapper("draft"),
    "bitrate_mode": extra_params_field_mapper("bitrate_mode"),
    "codec": extra_params_field_mapper("codec"),
    "output_format": extra_params_field_mapper("output_format"),
    "return_last_frame": extra_params_field_mapper("return_last_frame"),
    "end_user_id": extra_params_field_mapper("end_user_id"),
}


def _seedance_v25_endpoints(*common: str) -> dict[str, FalEndpoint]:
    family = SEEDANCE_V25_FIELD_MAPPERS
    return {
        "text-to-video": FalEndpoint(_fields(family, *common)),
        "image-to-video": FalEndpoint(
            _fields(family, *common, "image_url", "end_image_url"),
            image_types=_FRAMES,
        ),
        "reference-to-video": FalEndpoint(
            _fields(
                family,
                *common,
                "seed",
                "image_urls",
                "video_urls",
                "audio_urls",
                "task",
            ),
            image_types=_REFERENCE,
            video_types=_REFERENCE,
            audio_types=_REFERENCE,
        ),
    }


_SEEDANCE_V25_COMMON = (
    "prompt",
    "duration",
    "resolution",
    "aspect_ratio",
    "generate_audio",
    "bitrate_mode",
    "codec",
    "output_format",
    "return_last_frame",
    "end_user_id",
)
_SEEDANCE_V25_ENDPOINTS = _seedance_v25_endpoints(*_SEEDANCE_V25_COMMON, "draft")
_SEEDANCE_V25_FLASH_ENDPOINTS = _seedance_v25_endpoints(*_SEEDANCE_V25_COMMON)

# HappyWan (Alibaba Wan)
# Supports: text-to-video, image-to-video, reference-to-video, edit-video, extend-video
# Reference: https://fal.ai/models/alibaba/happy-wan/*
#
# - edit-video and extend-video take the source clip as `video` (sent as video_url);
#   edit-video has no duration or aspect_ratio, extend-video has no aspect_ratio.
# - "adaptive" aspect ratio and 3:4 are not tarash values: pass them in extra_params.
HAPPY_WAN_FIELD_MAPPERS: dict[str, FieldMapper] = {
    "prompt": passthrough_field_mapper("prompt", required=True),
    "duration": duration_field_mapper(
        field_type="int",
        allowed_values=list(range(2, 46)),
        provider="fal",
        model="happy-wan",
    ),
    "resolution": passthrough_field_mapper("resolution"),
    "aspect_ratio": passthrough_field_mapper("aspect_ratio"),
    "audio": passthrough_field_mapper("generate_audio"),
    "start_image_url": single_image_field_mapper(
        image_type="first_frame",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    "end_image_url": single_image_field_mapper(
        image_type="last_frame",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    "reference_image_urls": image_list_field_mapper(
        image_type="reference",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    "video_url": video_url_field_mapper(),
    "reference_video_urls": video_list_field_mapper("reference"),
    "reference_audio_urls": audio_list_field_mapper("reference"),
    "enable_safety_checker": extra_params_field_mapper("enable_safety_checker"),
}

_HAPPY_WAN_COMMON = ("prompt", "resolution", "audio", "enable_safety_checker")
_HAPPY_WAN_ENDPOINTS: dict[str, FalEndpoint] = {
    "text-to-video": FalEndpoint(
        _fields(HAPPY_WAN_FIELD_MAPPERS, *_HAPPY_WAN_COMMON, "duration", "aspect_ratio")
    ),
    "image-to-video": FalEndpoint(
        _fields(
            HAPPY_WAN_FIELD_MAPPERS,
            *_HAPPY_WAN_COMMON,
            "duration",
            "aspect_ratio",
            "start_image_url",
            "end_image_url",
        ),
        image_types=_FRAMES,
    ),
    "reference-to-video": FalEndpoint(
        _fields(
            HAPPY_WAN_FIELD_MAPPERS,
            *_HAPPY_WAN_COMMON,
            "duration",
            "aspect_ratio",
            "reference_image_urls",
            "reference_video_urls",
            "reference_audio_urls",
        ),
        image_types=_REFERENCE,
        video_types=_REFERENCE,
        audio_types=_REFERENCE,
    ),
    "edit-video": FalEndpoint(
        _fields(
            HAPPY_WAN_FIELD_MAPPERS,
            *_HAPPY_WAN_COMMON,
            "video_url",
            "reference_image_urls",
            "reference_video_urls",
            "reference_audio_urls",
        ),
        image_types=_REFERENCE,
        video_types=_REFERENCE,
        audio_types=_REFERENCE,
    ),
    "extend-video": FalEndpoint(
        _fields(
            HAPPY_WAN_FIELD_MAPPERS,
            *_HAPPY_WAN_COMMON,
            "duration",
            "video_url",
            "reference_video_urls",
        ),
        video_types=_REFERENCE,
    ),
}


# FLUX 3 Max (Black Forest Labs)
# Supports: text-to-video, image-to-video, keyframes-to-video
# Reference: https://fal.ai/models/blackforestlabs/flux-3-max/*
#
# - image-to-video sends first_frame as image_url and last_frame as end_image_url.
# - keyframes-to-video sends first_frame, keyframes and last_frame as
#   keyframes=[{"image_url": url, "frame_index": round(time_seconds * 24)}], with the
#   first frame at index 0 and the last frame at duration * 24.
_FLUX3_FPS = 24
_FLUX3_DEFAULT_DURATION = 5
_FLUX3_START_FRAME = single_image_field_mapper(
    image_type="first_frame", accepted_formats=_FAL_ACCEPTED_FORMATS, provider="fal"
)
_FLUX3_END_FRAME = single_image_field_mapper(
    image_type="last_frame", accepted_formats=_FAL_ACCEPTED_FORMATS, provider="fal"
)


def _flux3_keyframes_converter(
    request: GenerationRequest, _val: object
) -> list[dict[str, object]] | None:
    """Build FLUX `keyframes` from the start frame, keyframes and end frame."""
    if not isinstance(request, VideoGenerationRequest):
        return None
    frames: list[tuple[str, int]] = []
    for url, time_seconds in keyframe_list(request):
        if time_seconds is None:
            raise ValidationError(
                "FLUX 3 Max needs 'time_seconds' on every keyframe image",
                provider="fal",
                model="flux-3-max",
            )
        frames.append((url, round(time_seconds * _FLUX3_FPS)))
    start_url = _FLUX3_START_FRAME.converter(request, request.image_list)
    if isinstance(start_url, str):
        frames.insert(0, (start_url, 0))
    end_url = _FLUX3_END_FRAME.converter(request, request.image_list)
    if isinstance(end_url, str):
        # extra_params override the mapped duration in the payload, so the end frame follows them
        override = request.extra_params.get("duration")
        duration = (
            override
            if isinstance(override, int)
            else request.duration_seconds or _FLUX3_DEFAULT_DURATION
        )
        frames.append((end_url, duration * _FLUX3_FPS))
    indexes = [index for _url, index in frames]
    clashes = sorted({index for index in indexes if indexes.count(index) > 1})
    if clashes:
        times = ", ".join(f"{index / _FLUX3_FPS:g}s" for index in clashes)
        raise ValidationError(
            f"FLUX 3 Max would put two frames on the same frame at {times}; "
            "keep keyframes 1/24 s apart and off the first and last frame",
            provider="fal",
            model="flux-3-max",
        )
    return [{"image_url": url, "frame_index": index} for url, index in frames]


def _flux3_resolution_converter(_request: GenerationRequest, val: object) -> object:
    """Send tarash's "4k" as FLUX's "4K"; other values pass through."""
    return "4K" if val == "4k" else val


FLUX3_MAX_FIELD_MAPPERS: dict[str, FieldMapper] = {
    "prompt": passthrough_field_mapper("prompt", required=True),
    "duration": duration_field_mapper(
        field_type="int",
        allowed_values=list(range(5, 21)),
        provider="fal",
        model="flux-3-max",
    ),
    "resolution": FieldMapper(
        source_field="resolution", converter=_flux3_resolution_converter
    ),
    "aspect_ratio": passthrough_field_mapper("aspect_ratio"),
    "generate_audio": passthrough_field_mapper("generate_audio"),
    "seed": passthrough_field_mapper("seed"),
    "image_url": _FLUX3_START_FRAME,
    "end_image_url": _FLUX3_END_FRAME,
    "keyframes": FieldMapper(
        source_field="image_list", converter=_flux3_keyframes_converter
    ),
    "reasoning_level": extra_params_field_mapper("reasoning_level"),
}

_FLUX3_COMMON = (
    "prompt",
    "duration",
    "resolution",
    "aspect_ratio",
    "generate_audio",
    "seed",
    "reasoning_level",
)
_FLUX3_MAX_ENDPOINTS: dict[str, FalEndpoint] = {
    "text-to-video": FalEndpoint(_fields(FLUX3_MAX_FIELD_MAPPERS, *_FLUX3_COMMON)),
    "image-to-video": FalEndpoint(
        _fields(FLUX3_MAX_FIELD_MAPPERS, *_FLUX3_COMMON, "image_url", "end_image_url"),
        image_types=_FRAMES,
    ),
    "keyframes-to-video": FalEndpoint(
        _fields(FLUX3_MAX_FIELD_MAPPERS, *_FLUX3_COMMON, "keyframes"),
        image_types=_FRAMES | {"keyframe"},
    ),
}

# Kling 4.0 (one tier; no pro/standard)
# Supports: text-to-video, image-to-video, reference-to-video, video-to-video/edit
# Reference: https://fal.ai/models/kling/v4/*
#
# - Keyframes: image_list items of type "keyframe" become middle_image_urls (max 8),
#   in time order; Kling takes no times.
# - image-to-video has no aspect_ratio: the canvas follows the start frame.
# - Refer to inputs in the prompt as @Image1, @Video1, @Element1, @Voice1.
# - No audio on/off field: Kling 4.0 always generates audio.
# - "auto" aspect ratio and 3:4 are not tarash values: pass them in extra_params.


def _keyframe_urls_converter(request: GenerationRequest, _val: object) -> list[str]:
    """Return keyframe image URLs in time order, without their times."""
    return [url for url, _time in keyframe_list(request)]


KLING_V4_FIELD_MAPPERS: dict[str, FieldMapper] = {
    # Either prompt or multi_prompt (mutually exclusive)
    "prompt": FieldMapper(
        source_field="prompt", converter=_kling_multi_prompt_converter
    ),
    "multi_prompt": extra_params_field_mapper("multi_prompt"),
    "duration": duration_field_mapper(
        field_type="int",
        allowed_values=list(range(3, 31)),
        provider="fal",
        model="kling-v4",
    ),
    "resolution": passthrough_field_mapper("resolution"),
    "aspect_ratio": passthrough_field_mapper("aspect_ratio"),
    "start_image_url": single_image_field_mapper(
        image_type="first_frame", accepted_formats=_FAL_ACCEPTED_FORMATS, provider="fal"
    ),
    "middle_image_urls": FieldMapper(
        source_field="image_list", converter=_keyframe_urls_converter
    ),
    "end_image_url": single_image_field_mapper(
        image_type="last_frame", accepted_formats=_FAL_ACCEPTED_FORMATS, provider="fal"
    ),
    "image_urls": image_list_field_mapper(
        image_type="reference", accepted_formats=_FAL_ACCEPTED_FORMATS, provider="fal"
    ),
    "video_url": video_url_field_mapper(),
    "video_urls": video_list_field_mapper("reference"),
    "elements": extra_params_field_mapper("elements"),
    "voice_ids": extra_params_field_mapper("voice_ids"),
    "keep_audio": extra_params_field_mapper("keep_audio"),
    "hdr": extra_params_field_mapper("hdr"),
}

_KLING_V4_COMMON = ("prompt", "multi_prompt", "duration", "resolution", "hdr")
_KLING_V4_FRAMES = ("start_image_url", "middle_image_urls", "end_image_url")
_KLING_V4_REFERENCES = (
    "aspect_ratio",
    "image_urls",
    "video_urls",
    "elements",
    "voice_ids",
    "keep_audio",
)
_KLING_V4_IMAGE_TYPES = _FRAMES | {"keyframe"}
_KLING_V4_ENDPOINTS: dict[str, FalEndpoint] = {
    "text-to-video": FalEndpoint(
        _fields(KLING_V4_FIELD_MAPPERS, *_KLING_V4_COMMON, "aspect_ratio")
    ),
    "image-to-video": FalEndpoint(
        _fields(KLING_V4_FIELD_MAPPERS, *_KLING_V4_COMMON, *_KLING_V4_FRAMES),
        image_types=_KLING_V4_IMAGE_TYPES,
    ),
    "reference-to-video": FalEndpoint(
        _fields(
            KLING_V4_FIELD_MAPPERS,
            *_KLING_V4_COMMON,
            *_KLING_V4_FRAMES,
            *_KLING_V4_REFERENCES,
        ),
        image_types=_KLING_V4_IMAGE_TYPES | {"reference"},
        video_types=_REFERENCE,
    ),
    "video-to-video/edit": FalEndpoint(
        _fields(
            KLING_V4_FIELD_MAPPERS,
            *_KLING_V4_COMMON,
            *_KLING_V4_FRAMES,
            *_KLING_V4_REFERENCES,
            "video_url",
        ),
        image_types=_KLING_V4_IMAGE_TYPES | {"reference"},
        video_types=_REFERENCE,
    ),
}
# fal serves text-to-video only under kling/v4/
_KLING_V4_ALIAS_ENDPOINTS = {
    suffix: endpoint
    for suffix, endpoint in _KLING_V4_ENDPOINTS.items()
    if suffix != "text-to-video"
}

# H3 Max (fal Research, built on MiniMax H3)
# Supports: text-to-video, image-to-video, reference-to-video
# Reference: https://fal.ai/models/minimax/h3-max/*
#
# - Resolutions are upper-case: 480P, 768P, 1080P. tarash's 480p/1080p are converted;
#   pass extra_params={"resolution": "768P"} for 768P.
# - One keyframe image (with time_seconds) becomes middle_image_url + middle_frame_time
#   (reference-to-video only, with both start and end frame, at 480P or 768P).
# - image-to-video has no aspect_ratio.
# - An audio_list "soundtrack" becomes target_audio_url and replaces the generated sound.
# - No audio on/off field: H3 always generates audio unless a soundtrack is given.
_H3_RESOLUTIONS: dict[object, str] = {"480p": "480P", "1080p": "1080P"}


def _h3_resolution_converter(_request: GenerationRequest, val: object) -> str | None:
    """Send 480p/1080p as H3's upper-case values; refuse values H3 lacks."""
    if val is None:
        return None
    if val not in _H3_RESOLUTIONS:
        raise ValidationError(
            f"H3 Max supports resolution '480p' or '1080p', got '{val}'; "
            "pass extra_params={'resolution': '768P'} for 768P",
            provider="fal",
            model="h3-max",
        )
    return _H3_RESOLUTIONS[val]


def _h3_keyframe(request: GenerationRequest) -> ImageType | None:
    """Return H3's single timed middle keyframe, or None; its image is not yet encoded."""
    if not isinstance(request, VideoGenerationRequest):
        return None
    keyframes = [item for item in request.image_list if item["type"] == "keyframe"]
    if not keyframes:
        return None
    if len(keyframes) > 1:
        raise ValidationError(
            f"H3 Max accepts 1 keyframe image, got {len(keyframes)}",
            provider="fal",
            model="h3-max",
        )
    if "time_seconds" not in keyframes[0]:
        raise ValidationError(
            "H3 Max needs 'time_seconds' on its keyframe image",
            provider="fal",
            model="h3-max",
        )
    return keyframes[0]


def _h3_middle_image_converter(request: GenerationRequest, _val: object) -> str | None:
    keyframe = _h3_keyframe(request)
    return media_to_url(keyframe["image"]) if keyframe else None


def _h3_middle_time_converter(request: GenerationRequest, _val: object) -> float | None:
    keyframe = _h3_keyframe(request)
    return keyframe.get("time_seconds") if keyframe else None


def _h3_soundtrack_converter(_request: GenerationRequest, val: object) -> str | None:
    """Return the one soundtrack clip's URL, or None."""
    soundtracks = [
        item
        for item in cast(list[AudioType], val or [])
        if item["type"] == "soundtrack"
    ]
    if len(soundtracks) > 1:
        raise ValidationError(
            f"H3 Max accepts 1 soundtrack audio, got {len(soundtracks)}",
            provider="fal",
            model="h3-max",
        )
    return media_to_url(soundtracks[0]["audio"]) if soundtracks else None


def _h3_prompt_expansion_converter(_request: GenerationRequest, val: object) -> object:
    """Default prompt_expansion_mode to fal's 'balanced'; the schema requires it."""
    return cast(dict[str, object], val).get("prompt_expansion_mode", "balanced")


H3_MAX_FIELD_MAPPERS: dict[str, FieldMapper] = {
    "prompt": passthrough_field_mapper("prompt", required=True),
    "prompt_expansion_mode": FieldMapper(
        source_field="extra_params", converter=_h3_prompt_expansion_converter
    ),
    "duration": duration_field_mapper(
        field_type="int",
        allowed_values=list(range(1, 16)),
        provider="fal",
        model="h3-max",
    ),
    "resolution": FieldMapper(
        source_field="resolution", converter=_h3_resolution_converter
    ),
    "aspect_ratio": passthrough_field_mapper("aspect_ratio"),
    "seed": passthrough_field_mapper("seed"),
    "image_url": single_image_field_mapper(
        image_type="first_frame", accepted_formats=_FAL_ACCEPTED_FORMATS, provider="fal"
    ),
    "end_image_url": single_image_field_mapper(
        image_type="last_frame", accepted_formats=_FAL_ACCEPTED_FORMATS, provider="fal"
    ),
    "middle_image_url": FieldMapper(
        source_field="image_list", converter=_h3_middle_image_converter
    ),
    "middle_frame_time": FieldMapper(
        source_field="image_list", converter=_h3_middle_time_converter
    ),
    # Reference-to-video: at most 12 reference files in all
    "reference_image_urls": image_list_field_mapper(
        image_type="reference", accepted_formats=_FAL_ACCEPTED_FORMATS, provider="fal"
    ),
    "reference_video_urls": video_list_field_mapper("reference"),
    "reference_audio_urls": audio_list_field_mapper("reference"),
    "target_audio_url": FieldMapper(
        source_field="audio_list", converter=_h3_soundtrack_converter
    ),
    "enable_safety_checker": extra_params_field_mapper("enable_safety_checker"),
}

_H3_COMMON = (
    "prompt",
    "prompt_expansion_mode",
    "duration",
    "resolution",
    "seed",
    "target_audio_url",
    "enable_safety_checker",
)
_H3_MAX_ENDPOINTS: dict[str, FalEndpoint] = {
    "text-to-video": FalEndpoint(
        _fields(H3_MAX_FIELD_MAPPERS, *_H3_COMMON, "aspect_ratio"),
        audio_types=_SOUNDTRACK,
    ),
    "image-to-video": FalEndpoint(
        _fields(H3_MAX_FIELD_MAPPERS, *_H3_COMMON, "image_url", "end_image_url"),
        image_types=_FRAMES,
        audio_types=_SOUNDTRACK,
    ),
    "reference-to-video": FalEndpoint(
        _fields(
            H3_MAX_FIELD_MAPPERS,
            *_H3_COMMON,
            "aspect_ratio",
            "image_url",
            "end_image_url",
            "middle_image_url",
            "middle_frame_time",
            "reference_image_urls",
            "reference_video_urls",
            "reference_audio_urls",
        ),
        image_types=_FRAMES | {"keyframe", "reference"},
        video_types=_REFERENCE,
        audio_types=_REFERENCE | _SOUNDTRACK,
    ),
}

# Strictly validated fal endpoints, keyed like FAL_MODEL_REGISTRY (longest prefix wins)
FAL_ENDPOINTS: dict[str, FalEndpoint] = {
    "bytedance/seedance-2.5/": _family_endpoint(
        SEEDANCE_V25_FIELD_MAPPERS, _SEEDANCE_V25_ENDPOINTS
    ),
    **_under("bytedance/seedance-2.5/", _SEEDANCE_V25_ENDPOINTS),
    **_under("bytedance/seedance-2.5/us/", _SEEDANCE_V25_ENDPOINTS),
    **_under("bytedance/seedance-2.5/flash/", _SEEDANCE_V25_FLASH_ENDPOINTS),
    "alibaba/happy-wan/": _family_endpoint(
        HAPPY_WAN_FIELD_MAPPERS, _HAPPY_WAN_ENDPOINTS
    ),
    **_under("alibaba/happy-wan/", _HAPPY_WAN_ENDPOINTS),
    "blackforestlabs/flux-3-max/": _family_endpoint(
        FLUX3_MAX_FIELD_MAPPERS, _FLUX3_MAX_ENDPOINTS
    ),
    **_under("blackforestlabs/flux-3-max/", _FLUX3_MAX_ENDPOINTS),
    "kling/v4/": _family_endpoint(KLING_V4_FIELD_MAPPERS, _KLING_V4_ENDPOINTS),
    **_under("kling/v4/", _KLING_V4_ENDPOINTS),
    "fal-ai/kling-video/v4/": _family_endpoint(
        KLING_V4_FIELD_MAPPERS, _KLING_V4_ENDPOINTS
    ),
    **_under("fal-ai/kling-video/v4/", _KLING_V4_ALIAS_ENDPOINTS),
    "minimax/h3-max/": _family_endpoint(H3_MAX_FIELD_MAPPERS, _H3_MAX_ENDPOINTS),
    **_under("minimax/h3-max/", _H3_MAX_ENDPOINTS),
}

# Pixverse (v5 and v5.5) - Unified mapper for all variants
# Supports text-to-video, image-to-video, transition, effects, and swap
# All variants share common fields with variant-specific optional fields
PIXVERSE_FIELD_MAPPERS: dict[str, FieldMapper] = {
    # Core fields (text-to-video, image-to-video, transition)
    "prompt": passthrough_field_mapper(
        "prompt", required=False
    ),  # Required for most, but not swap/effects
    "aspect_ratio": passthrough_field_mapper("aspect_ratio"),
    "resolution": passthrough_field_mapper("resolution"),
    "duration": duration_field_mapper(
        field_type="str",
        allowed_values=["5", "8", "10"],
        provider="fal",
        model="pixverse-v5.5",
        add_suffix=False,  # Pixverse uses "5", "8", "10" without "s" suffix
    ),
    "style": passthrough_field_mapper("style"),
    "thinking_type": passthrough_field_mapper("thinking_type"),
    "seed": passthrough_field_mapper("seed"),
    "negative_prompt": passthrough_field_mapper("negative_prompt"),
    # Audio generation (text-to-video, image-to-video, transition)
    "generate_audio_switch": passthrough_field_mapper("generate_audio_switch"),
    # Multi-clip generation (text-to-video, image-to-video)
    "generate_multi_clip_switch": passthrough_field_mapper(
        "generate_multi_clip_switch"
    ),
    # Image-to-video / transition / effects / swap support
    "image_url": single_image_field_mapper(
        required=False,
        image_type="reference",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    # Transition support (first and end frames)
    "first_image_url": single_image_field_mapper(
        required=False,
        image_type="first_frame",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    "end_image_url": single_image_field_mapper(
        required=False,
        image_type="last_frame",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    # Effects variant
    "effect": extra_params_field_mapper("effect"),
    # Swap variant
    "video_url": video_url_field_mapper(required=False),
    "mode": extra_params_field_mapper("mode"),
    "keyframe_id": extra_params_field_mapper("keyframe_id"),
    "original_sound_switch": extra_params_field_mapper("original_sound_switch"),
}

# Sync Lipsync - Unified mapper for all variants (v1.x, v2, v2/pro)
# Takes video + audio and generates a lip-synced video
# All variants share the same parameters: video_url, audio_url, sync_mode, model
SYNC_LIPSYNC_FIELD_MAPPERS: dict[str, FieldMapper] = {
    # Video input (required by API, mapped from VideoGenerationRequest.video)
    "video_url": video_url_field_mapper(required=True),
    # Audio input (required by API, passed via extra_params)
    "audio_url": extra_params_field_mapper("audio_url", required=True),
    # Optional: how to handle audio/video duration mismatch
    # Values: "cut_off" (default), "loop", "bounce", "silence", "remap"
    "sync_mode": extra_params_field_mapper("sync_mode"),
    # Optional: sub-model selection (e.g., "lipsync-2", "lipsync-2-pro" on v2 endpoint)
    "model": extra_params_field_mapper("model"),
}

# PixVerse Lipsync - Takes video + audio (or text with TTS) and generates a lip-synced video
# Supports audio-driven lipsync (audio_url) or text-to-speech lipsync (text + voice_id)
PIXVERSE_LIPSYNC_FIELD_MAPPERS: dict[str, FieldMapper] = {
    # Video input (required by API, mapped from VideoGenerationRequest.video)
    "video_url": video_url_field_mapper(required=True),
    # Audio input (optional - if not provided, text+voice_id used for TTS)
    "audio_url": extra_params_field_mapper("audio_url"),
    # Text for TTS when audio_url is not provided
    "text": extra_params_field_mapper("text"),
    # Voice selection for TTS (default: "Auto")
    # Values: Emily, James, Isabella, Liam, Chloe, Adrian, Harper, Ava, Sophia, Julia, Mason, Jack, Oliver, Ethan, Auto
    "voice_id": extra_params_field_mapper("voice_id"),
}

# ByteDance OmniHuman - Unified mapper for all versions (v1, v1.5)
# Takes image of a human figure + audio and generates a video with synchronized lip movements
# Audio must be under 30s for 1080p, 60s for 720p
OMNIHUMAN_FIELD_MAPPERS: dict[str, FieldMapper] = {
    # Image input (required - human figure image)
    "image_url": single_image_field_mapper(
        required=True,
        image_type="reference",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    # Audio input (required - drives lip sync and body movement)
    "audio_url": extra_params_field_mapper("audio_url", required=True),
    # Optional text guidance for video generation
    "prompt": passthrough_field_mapper("prompt"),
    # Resolution: "720p" or "1080p" (default: 1080p)
    "resolution": passthrough_field_mapper("resolution"),
    # Faster generation with slight quality trade-off
    "turbo_mode": extra_params_field_mapper("turbo_mode"),
}

# Generic fallback field mappings
GENERIC_FIELD_MAPPERS: dict[str, FieldMapper] = {
    "prompt": passthrough_field_mapper("prompt", required=True),
    "duration": duration_field_mapper(field_type="int"),
    "resolution": passthrough_field_mapper("resolution"),
    "aspect_ratio": passthrough_field_mapper("aspect_ratio"),
    "image_urls": image_list_field_mapper(),
    "video_url": video_url_field_mapper(),
    "seed": passthrough_field_mapper("seed"),
    "negative_prompt": passthrough_field_mapper("negative_prompt"),
    "generate_audio": passthrough_field_mapper("generate_audio"),
}


# ==================== Model Registry ====================


# Registry maps model names (or prefixes) to their field mappers
FAL_MODEL_REGISTRY: dict[str, dict[str, FieldMapper]] = {
    # Minimax - all variants use same field mappings
    "fal-ai/minimax": MINIMAX_FIELD_MAPPERS,
    # Kling Video O1 - All variants (image-to-video, reference-to-video, video-to-video/edit) use unified mapper
    "fal-ai/kling-video/o1": KLING_O1_FIELD_MAPPERS,
    # Kling Video v2.6 - supports both image-to-video and motion-control
    "fal-ai/kling-video/v2.6": KLING_VIDEO_V26_FIELD_MAPPERS,
    # Kling Video V3 - Pro, Standard and 4K tiers for text-to-video and image-to-video
    # Supports: fal-ai/kling-video/v3/pro/text-to-video, fal-ai/kling-video/v3/pro/image-to-video
    #           fal-ai/kling-video/v3/standard/text-to-video, fal-ai/kling-video/v3/standard/image-to-video
    #           fal-ai/kling-video/v3/4k/text-to-video, fal-ai/kling-video/v3/4k/image-to-video
    "fal-ai/kling-video/v3": KLING_V3_FIELD_MAPPERS,
    # Veo 3.1 - prefix must be registered before veo3 for longest-match precedence
    # Supports all variants: text-to-video, image-to-video, first-last-frame-to-video, extend-video
    "fal-ai/veo3.1": VEO3_FIELD_MAPPERS,
    # Veo 3 - supports text-to-video, image-to-video, first-last-frame-to-video, and extend-video
    "fal-ai/veo3": VEO3_FIELD_MAPPERS,
    # Sora 2 - supports both text-to-video and image-to-video variants
    "fal-ai/sora-2": SORA2_FIELD_MAPPERS,
    # Wan v2.6 - All variants (text-to-video, image-to-video, reference-to-video) use unified mapper
    "wan/v2.6/": WAN_VIDEO_GENERATION_MAPPERS,
    # Wan v2.5 - Uses same unified mapper as v2.6
    "fal-ai/wan-25-preview/": WAN_VIDEO_GENERATION_MAPPERS,
    # Kling Video O3 - Pro and Standard tiers for text-to-video, image-to-video, reference-to-video
    "fal-ai/kling-video/o3/": KLING_O3_FIELD_MAPPERS,
    # Wan v2.2-14b Animate
    "fal-ai/wan/v2.2-14b/animate/": WAN_ANIMATE_MAPPERS,
    # Wan v2.2-a14b - All variants (text-to-video/lora, image-to-video, image-to-video/lora, video-to-video)
    "fal-ai/wan/v2.2-a14b/": WAN_V22_A14B_FIELD_MAPPERS,
    # ByteDance Seedance - Unified mapper for all versions (v1, v1.5) and variants (text-to-video, image-to-video, reference-to-video)
    "fal-ai/bytedance/seedance": BYTEDANCE_SEEDANCE_FIELD_MAPPERS,
    # ByteDance Seedance 2.0 - Unified mapper for all v2.0 variants (text-to-video, image-to-video)
    # Note: Seedance 2.0 uses "bytedance/seedance-2.0" prefix (without fal-ai/)
    "bytedance/seedance-2.0": BYTEDANCE_SEEDANCE_V2_FIELD_MAPPERS,
    # Seedance 2.5, HappyWan, FLUX 3 Max, Kling 4.0 and H3 Max: one mapper per endpoint,
    # plus the family mapper under each family prefix (see FAL_ENDPOINTS)
    **{model: endpoint.mappers for model, endpoint in FAL_ENDPOINTS.items()},
    # Pixverse - All variants (text-to-video, image-to-video, transition, effects, swap) use unified mapper
    # Supports both v5 and v5.5 with same field mappings
    "fal-ai/pixverse/v5.5": PIXVERSE_FIELD_MAPPERS,  # v5.5 variants
    "fal-ai/pixverse/v5": PIXVERSE_FIELD_MAPPERS,  # v5 variants (same API)
    "fal-ai/pixverse/swap": PIXVERSE_FIELD_MAPPERS,  # Swap variant (works for both v5 and v5.5)
    # PixVerse Lipsync - audio-driven or TTS-driven lip sync
    "fal-ai/pixverse/lipsync": PIXVERSE_LIPSYNC_FIELD_MAPPERS,
    # ByteDance OmniHuman - Unified mapper for all versions (v1, v1.5)
    # Image + audio → video with synchronized lip movements and body motion
    "fal-ai/bytedance/omnihuman": OMNIHUMAN_FIELD_MAPPERS,
    # Sync Lipsync - All variants (v1.x, v2, v2/pro) use unified mapper
    "fal-ai/sync-lipsync": SYNC_LIPSYNC_FIELD_MAPPERS,
    # Future models...
    # "fal-ai/hunyuan-video": HUNYUAN_FIELD_MAPPERS,
}

# ==================== Image Generation Field Mappings ====================

# FLUX models field mappings (common for dev, schnell, pro)
FLUX_IMAGE_FIELD_MAPPERS: dict[str, FieldMapper] = {
    "prompt": passthrough_field_mapper("prompt", required=True),
    "seed": passthrough_field_mapper("seed"),
    "image_size": passthrough_field_mapper(
        "size"
    ),  # "square_hd", "landscape_4_3", etc.
    "num_images": passthrough_field_mapper("n"),
}

# Recraft V3 field mappings
RECRAFT_IMAGE_FIELD_MAPPERS: dict[str, FieldMapper] = {
    "prompt": passthrough_field_mapper("prompt", required=True),
    "seed": passthrough_field_mapper("seed"),
    "image_size": passthrough_field_mapper("size"),
    "n": passthrough_field_mapper("n"),
    "style": passthrough_field_mapper(
        "style"
    ),  # "realistic_image", "digital_illustration", etc.
}

# Ideogram V3 field mappings
IDEOGRAM_IMAGE_FIELD_MAPPERS: dict[str, FieldMapper] = {
    "prompt": passthrough_field_mapper("prompt", required=True),
    "seed": passthrough_field_mapper("seed"),
    "image_size": passthrough_field_mapper("size"),
    "num_images": passthrough_field_mapper("n"),
    "style_type": passthrough_field_mapper(
        "style"
    ),  # "AUTO", "GENERAL", "REALISTIC", etc.
    "negative_prompt": passthrough_field_mapper("negative_prompt"),
}

# FLUX.2 Pro/Dev/Flex field mappings
FLUX2_PRO_IMAGE_FIELD_MAPPERS: dict[str, FieldMapper] = {
    "prompt": passthrough_field_mapper("prompt", required=True),
    "seed": passthrough_field_mapper("seed"),
    "size": passthrough_field_mapper("size"),
    "n": passthrough_field_mapper("n"),
    "reference_images": image_list_field_mapper(
        image_type="reference",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),  # Multi-reference support
    "guidance_scale": extra_params_field_mapper("guidance_scale"),  # Range: 1.0-20.0
    "num_inference_steps": extra_params_field_mapper(
        "num_inference_steps"
    ),  # Range: 1-50
}


# Custom converter for aspect_ratio with extra_params fallback
# Z-Image-Turbo field mappings (distilled model optimized for speed)
ZIMAGE_TURBO_FIELD_MAPPERS: dict[str, FieldMapper] = {
    "prompt": passthrough_field_mapper("prompt", required=True),
    "seed": passthrough_field_mapper("seed"),
    "size": passthrough_field_mapper("size"),
    "negative_prompt": passthrough_field_mapper("negative_prompt"),
    "num_inference_steps": extra_params_field_mapper(
        "num_inference_steps"
    ),  # Default: 8 (distilled)
    "enable_safety_checker": extra_params_field_mapper("enable_safety_checker"),
}

# Reve field mappings - unified mapper for all variants:
# - fal-ai/reve/edit, fal-ai/reve/fast/edit: single image editing (image_url required by API)
# - fal-ai/reve/remix, fal-ai/reve/fast/remix: multi-image scene reimagining (image_urls required by API)
# - fal-ai/reve/text-to-image: text-only generation (no image input)
REVE_FIELD_MAPPERS: dict[str, FieldMapper] = {
    "prompt": passthrough_field_mapper("prompt", required=True),
    # Edit variants: single reference image; strict=False yields None for multiple images
    "image_url": single_image_field_mapper(
        required=False,
        image_type="reference",
        strict=False,  # returns None when multiple images provided, letting image_urls handle them
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    # Remix variants: list of 1-6 reference images
    "image_urls": image_list_field_mapper(
        image_type="reference",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    "aspect_ratio": passthrough_field_mapper("aspect_ratio"),  # remix and text-to-image
    "num_images": passthrough_field_mapper("n"),  # n → num_images (1-4 outputs)
    "output_format": extra_params_field_mapper(
        "output_format"
    ),  # "png", "jpeg", "webp"
}

# Grok Imagine Image (xAI) - Unified mapper for all variants:
# - xai/grok-imagine-image: text-to-image generation (prompt, aspect_ratio, num_images)
# - xai/grok-imagine-image/edit: image editing with up to 3 reference images
# Both variants share the same parameter schema; the API enforces which fields are required per variant
GROK_IMAGINE_FIELD_MAPPERS: dict[str, FieldMapper] = {
    "prompt": passthrough_field_mapper("prompt", required=True),
    "num_images": passthrough_field_mapper("n"),  # n → num_images (1-4 outputs)
    "aspect_ratio": passthrough_field_mapper("aspect_ratio"),  # text-to-image only
    # Edit variant: list of up to 3 reference image URLs to edit
    "image_urls": image_list_field_mapper(
        image_type="reference",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    "output_format": extra_params_field_mapper(
        "output_format"
    ),  # "jpeg", "png", "webp"
}

# ByteDance Seedream v5 Lite - Unified mapper for all variants:
# - fal-ai/bytedance/seedream/v5/lite/text-to-image: text-only generation
# - fal-ai/bytedance/seedream/v5/lite/edit: image editing with up to 10 input images (image_urls required by API)
SEEDREAM_V5_LITE_FIELD_MAPPERS: dict[str, FieldMapper] = {
    "prompt": passthrough_field_mapper("prompt", required=True),
    # Edit variant: list of up to 10 reference image URLs
    "image_urls": image_list_field_mapper(
        image_type="reference",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    "image_size": passthrough_field_mapper(
        "size"
    ),  # "auto_2K", "auto_3K", "square_hd", etc.
    "num_images": passthrough_field_mapper("n"),  # 1-6 separate generations
    "max_images": extra_params_field_mapper("max_images"),  # 1-6 images per generation
    "enable_safety_checker": extra_params_field_mapper("enable_safety_checker"),
}

# GPT Image 2 (OpenAI via Fal) - image editing model
# - openai/gpt-image-2/edit: edit images with a text prompt and reference image_urls
# Required by API: prompt + image_urls; mask_url for targeted region edits
GPT_IMAGE_2_FIELD_MAPPERS: dict[str, FieldMapper] = {
    "prompt": passthrough_field_mapper("prompt", required=True),
    # List of reference images to edit (required by API for /edit variant)
    "image_urls": image_list_field_mapper(
        image_type="reference",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    "image_size": passthrough_field_mapper("size"),  # "auto", "square_hd", etc.
    "num_images": passthrough_field_mapper("n"),  # 1–4 images
    "quality": passthrough_field_mapper("quality"),  # "low", "medium", "high"
    "output_format": extra_params_field_mapper(
        "output_format"
    ),  # "jpeg", "png", "webp"
    "mask_url": extra_params_field_mapper("mask_url"),  # Optional targeted-edit mask
}

# Nano Banana 2 (Google Gemini 3.1 Flash Image) - Unified mapper for all variants:
# - fal-ai/nano-banana-2: text-to-image generation
# - fal-ai/nano-banana-2/edit: image editing with up to 14 reference images (image_urls required by API)
NANO_BANANA_2_FIELD_MAPPERS: dict[str, FieldMapper] = {
    "prompt": passthrough_field_mapper("prompt", required=True),
    # Edit variant: list of reference image URLs (up to 14)
    "image_urls": image_list_field_mapper(
        image_type="reference",
        accepted_formats=_FAL_ACCEPTED_FORMATS,
        provider="fal",
    ),
    "num_images": passthrough_field_mapper("n"),  # 1-4 images per request
    "seed": passthrough_field_mapper("seed"),
    "aspect_ratio": passthrough_field_mapper(
        "aspect_ratio"
    ),  # "auto", "21:9", "16:9", etc.
    # Model-specific params via extra_params
    "output_format": extra_params_field_mapper(
        "output_format"
    ),  # "jpeg", "png", "webp"
    "safety_tolerance": extra_params_field_mapper("safety_tolerance"),  # "1"-"6"
    "resolution": extra_params_field_mapper("resolution"),  # "0.5K", "1K", "2K", "4K"
    "enable_web_search": extra_params_field_mapper("enable_web_search"),
    "limit_generations": extra_params_field_mapper("limit_generations"),
}

# Generic image field mappings (fallback)
GENERIC_IMAGE_FIELD_MAPPERS: dict[str, FieldMapper] = {
    "prompt": passthrough_field_mapper("prompt", required=True),
    "seed": passthrough_field_mapper("seed"),
    "image_size": passthrough_field_mapper("size"),
    "num_images": passthrough_field_mapper("n"),
    "negative_prompt": passthrough_field_mapper("negative_prompt"),
}

# Image model registry for Fal
FAL_IMAGE_MODEL_REGISTRY: dict[str, dict[str, FieldMapper]] = {
    # FLUX models
    "fal-ai/flux": FLUX_IMAGE_FIELD_MAPPERS,  # Prefix match for all flux variants
    # FLUX.2 models (newer generation with multi-reference support)
    "fal-ai/flux-2": FLUX2_PRO_IMAGE_FIELD_MAPPERS,
    # Z-Image-Turbo (distilled model optimized for speed)
    "fal-ai/z-image-turbo": ZIMAGE_TURBO_FIELD_MAPPERS,
    # Recraft
    "fal-ai/recraft-v3": RECRAFT_IMAGE_FIELD_MAPPERS,
    "fal-ai/recraft": RECRAFT_IMAGE_FIELD_MAPPERS,
    # Ideogram
    "fal-ai/ideogram": IDEOGRAM_IMAGE_FIELD_MAPPERS,
    # Reve - Unified mapper for all variants (edit, fast/edit, remix, fast/remix, text-to-image)
    "fal-ai/reve": REVE_FIELD_MAPPERS,
    # Grok Imagine Image (xAI) - Unified mapper for text-to-image and image editing variants
    "xai/grok-imagine-image": GROK_IMAGINE_FIELD_MAPPERS,
    # ByteDance Seedream v5 Lite - Unified mapper for text-to-image and edit variants
    "fal-ai/bytedance/seedream/v5/lite": SEEDREAM_V5_LITE_FIELD_MAPPERS,
    # Nano Banana 2 (Google Gemini 3.1 Flash Image) - Unified mapper for text-to-image and edit variants
    "fal-ai/nano-banana-2": NANO_BANANA_2_FIELD_MAPPERS,
    # GPT Image 2 (OpenAI via Fal) - image editing with reference images
    "openai/gpt-image-2": GPT_IMAGE_2_FIELD_MAPPERS,
}


def get_image_field_mappers(model_name: str) -> dict[str, FieldMapper]:
    """Get the field mappers for a given image model.

    Args:
        model_name: Full model name (e.g., "fal-ai/flux/dev")

    Returns:
        Dict mapping API field names to FieldMapper objects
    """
    return get_field_mappers_from_registry(
        model_name, FAL_IMAGE_MODEL_REGISTRY, GENERIC_IMAGE_FIELD_MAPPERS
    )


def parse_fal_image_status(request_id: str, status: Status) -> ImageGenerationUpdate:
    """Convert a Fal polling status event into an ``ImageGenerationUpdate``.

    Args:
        request_id: Tarash request ID for correlation.
        status: Fal status object (``Queued``, ``InProgress``, or ``Completed``).

    Returns:
        Normalised ``ImageGenerationUpdate`` with status, progress, and raw
        event payload.

    Raises:
        ValueError: If ``status`` is an unrecognised type.
    """
    if isinstance(status, Completed):
        return ImageGenerationUpdate(
            request_id=request_id,
            status="completed",
            progress_percent=100,
            update={
                "metrics": status.metrics,
                "logs": status.logs,
            },
        )
    elif isinstance(status, Queued):
        return ImageGenerationUpdate(
            request_id=request_id,
            status="queued",
            progress_percent=None,
            update={"position": status.position},
        )
    elif isinstance(status, InProgress):
        return ImageGenerationUpdate(
            request_id=request_id,
            status="processing",
            progress_percent=None,
            update={"logs": status.logs},
        )
    else:
        raise ValueError(f"Unknown status: {status}")


def get_field_mappers(model_name: str) -> dict[str, FieldMapper]:
    """Get the field mappers for a given model.

    Lookup Strategy:
    1. Try exact match first
    2. If not found, try prefix matching - find registry keys that are prefixes
       of the model_name, and use the longest matching prefix
    3. If no match found, return generic field mappers as fallback

    Examples:
    --------
    >>> get_field_mappers("fal-ai/minimax")
    MINIMAX_FIELD_MAPPERS  # Exact match

    >>> get_field_mappers("fal-ai/minimax-video")
    MINIMAX_FIELD_MAPPERS  # Prefix match

    >>> get_field_mappers("fal-ai/minimax/hailuo-02-fast/image-to-video")
    MINIMAX_FIELD_MAPPERS  # Prefix match

    >>> get_field_mappers("fal-ai/veo3.1/fast")
    VEO31_FIELD_MAPPERS  # Prefix match

    >>> get_field_mappers("fal-ai/unknown-model")
    GENERIC_FIELD_MAPPERS  # Fallback for unknown models

    Args:
        model_name: Full model name (e.g., "fal-ai/minimax/hailuo-02-fast/image-to-video")

    Returns:
        Dict mapping API field names to FieldMapper objects
    """
    return get_field_mappers_from_registry(
        model_name, FAL_MODEL_REGISTRY, GENERIC_FIELD_MAPPERS
    )


def parse_fal_status(request_id: str, status: Status) -> VideoGenerationUpdate:
    """Convert a Fal polling status event into a ``VideoGenerationUpdate``.

    Args:
        request_id: Tarash request ID for correlation.
        status: Fal status object (``Queued``, ``InProgress``, or ``Completed``).

    Returns:
        Normalised ``VideoGenerationUpdate`` with status, progress, and raw
        event payload.

    Raises:
        ValueError: If ``status`` is an unrecognised type.
    """
    if isinstance(status, Completed):
        return VideoGenerationUpdate(
            request_id=request_id,
            status="completed",
            progress_percent=100,
            update={
                "metrics": status.metrics,
                "logs": status.logs,
            },
        )
    elif isinstance(status, Queued):
        return VideoGenerationUpdate(
            request_id=request_id,
            status="queued",
            progress_percent=None,
            update={"position": status.position},
        )
    elif isinstance(status, InProgress):
        return VideoGenerationUpdate(
            request_id=request_id,
            status="processing",
            progress_percent=None,
            update={"logs": status.logs},
        )
    else:
        raise ValueError(f"Unknown status: {status}")


def _output_format_to_fal_audio_setting(
    _request: object, output_format: AudioOutputFormat
) -> dict[str, Any]:
    """Convert AudioOutputFormat to Fal minimax audio_setting dict.

    Also used directly as a FieldMapper converter (request, value) -> dict.

    Examples:
        AudioOutputFormat(format="mp3", sample_rate=44100, bitrate=128) -> {"format": "mp3", "sample_rate": 44100, "bitrate": 128000}
        AudioOutputFormat(format="mp3") -> {"format": "mp3"}
        AudioOutputFormat(format="pcm", sample_rate=16000) -> {"format": "pcm", "sample_rate": 16000}
    """
    result = output_format.model_dump(exclude_none=True)
    if "bitrate" in result:
        result["bitrate"] *= 1000
    return result


# ==================== TTS Field Mappers ====================


def _minimax_voice_converter(request: TTSRequest, value: object) -> dict[str, Any]:
    """Build MiniMax voice_setting from voice_id + voice_settings."""
    voice_setting: dict[str, Any] = {"voice_id": value}
    if request.voice_settings:
        voice_setting.update(request.voice_settings)
    return voice_setting


FAL_TTS_MINIMAX_FIELD_MAPPERS: dict[str, FieldMapper] = {
    # Required field
    "prompt": passthrough_field_mapper("text", required=True),
    # Voice configuration
    "voice_setting": FieldMapper(
        source_field="voice_id",
        converter=_minimax_voice_converter,
    ),
    # Audio configuration
    "audio_setting": FieldMapper(
        source_field="output_format",
        converter=_output_format_to_fal_audio_setting,
    ),
    # Language setting
    "language_boost": passthrough_field_mapper("language_code"),
    # Additional parameters (via extra_params)
    "normalization_setting": extra_params_field_mapper("normalization_setting"),
    "voice_modify": extra_params_field_mapper("voice_modify"),
    "pronunciation_dict": extra_params_field_mapper("pronunciation_dict"),
    "output_format": extra_params_field_mapper("output_format"),
}

FAL_TTS_QWEN_FIELD_MAPPERS: dict[str, FieldMapper] = {
    # Required field
    "text": passthrough_field_mapper("text", required=True),
    # Voice selection
    "voice": passthrough_field_mapper("voice_id"),
    # Voice style guidance (optional)
    "prompt": passthrough_field_mapper("prompt", required=False),
    # Language setting
    "language": passthrough_field_mapper("language_code"),
    # Sampling parameters (via extra_params)
    "top_k": extra_params_field_mapper("top_k"),
    "top_p": extra_params_field_mapper("top_p"),
    "temperature": extra_params_field_mapper("temperature"),
    "repetition_penalty": extra_params_field_mapper("repetition_penalty"),
    # Sub-talker parameters (via extra_params)
    "subtalker_dosample": extra_params_field_mapper("subtalker_dosample"),
    "subtalker_top_k": extra_params_field_mapper("subtalker_top_k"),
    "subtalker_top_p": extra_params_field_mapper("subtalker_top_p"),
    "subtalker_temperature": extra_params_field_mapper("subtalker_temperature"),
    # Token generation (via extra_params)
    "max_new_tokens": extra_params_field_mapper("max_new_tokens"),
}

FAL_TTS_MODEL_REGISTRY: dict[str, dict[str, FieldMapper]] = {
    "fal-ai/minimax": FAL_TTS_MINIMAX_FIELD_MAPPERS,
    "fal-ai/qwen-3-tts": FAL_TTS_QWEN_FIELD_MAPPERS,
}


# ==================== Provider Handler ====================


class FalProviderHandler:
    """Provider handler for the Fal.ai platform.

    Supports text-to-video, image-to-video, and image generation across all
    Fal-hosted models (Veo3, Kling, MiniMax, Sora, Flux, and more).
    Uses model-specific field mappers for parameter translation.

    Install the required extra before use:

    ```bash
    pip install tarash-gateway[fal]
    ```
    """

    def __init__(self):
        """Initialise the Fal provider handler.

        Raises:
            ImportError: If ``fal-client`` is not installed.
        """
        if not has_fal_client:
            raise ImportError(
                "fal-client is required for Fal provider. "
                + "Install with: pip install tarash-gateway[fal]"
            )

    @overload
    def _get_client(
        self, config: VideoGenerationConfig, client_type: Literal["async"]
    ) -> AsyncClient: ...

    @overload
    def _get_client(
        self, config: VideoGenerationConfig, client_type: Literal["sync"]
    ) -> SyncClient: ...

    def _get_client(
        self, config: VideoGenerationConfig, client_type: Literal["sync", "async"]
    ) -> AsyncClient | SyncClient:
        """
        Create Fal client for the given config.

        Args:
            config: Provider configuration
            client_type: Type of client to return ("sync" or "async")

        Returns:
            fal_client.SyncClient or fal_client.AsyncClient instance
        """
        if not has_fal_client:
            raise ImportError(
                "fal-client is required for Fal provider. "
                + "Install with: pip install tarash-gateway[fal]"
            )

        logger = ProviderLogger(config.provider, config.model, _LOGGER_NAME)

        if client_type == "async":
            logger.debug(
                "Creating new async Fal client",
                {"base_url": config.base_url or "default"},
            )
            return fal_client.AsyncClient(
                key=config.api_key,
                default_timeout=config.timeout_seconds,
            )
        else:  # sync
            logger.debug(
                "Creating new sync Fal client",
                {"base_url": config.base_url or "default"},
            )
            return fal_client.SyncClient(
                key=config.api_key,
                default_timeout=config.timeout_seconds,
            )

    def _convert_request(
        self,
        config: VideoGenerationConfig,
        request: VideoGenerationRequest,
    ) -> AnyDict:
        """Convert VideoGenerationRequest to model-specific format.

        Process:
        1. Get model-specific field mappers from registry (with prefix matching)
        2. Apply field mappers to convert request to API format
        3. Merge with extra_params (allows manual overrides)

        Args:
            config: Provider configuration
            request: Generic video generation request

        Returns:
            Model-specific validated request dictionary

        Raises:
            ValueError: If validation fails during field mapping
        """
        endpoint = get_field_mappers_from_registry(config.model, FAL_ENDPOINTS, None)
        unsupported = _unsupported_inputs(endpoint, request) if endpoint else []
        if unsupported:
            raise ValidationError(
                f"{config.model} does not take {', '.join(unsupported)}",
                provider=config.provider,
                model=config.model,
            )

        # Get model-specific field mappers (with prefix matching)
        field_mappers = get_field_mappers(config.model)

        # Apply field mappers to convert request
        api_payload = apply_field_mappers(field_mappers, request)

        # Merge with extra_params (allows manual overrides)
        api_payload.update(request.extra_params)

        logger = ProviderLogger(config.provider, config.model, _LOGGER_NAME)
        logger.info(
            "Mapped request to provider format",
            {"converted_request": api_payload},
            redact=True,
        )

        return api_payload

    def _convert_response(
        self,
        config: VideoGenerationConfig,
        _request: VideoGenerationRequest,
        request_id: str,
        provider_response: AnyDict,
    ) -> VideoGenerationResponse:
        """
        Convert Fal response to VideoGenerationResponse.

        Args:
            config: Provider configuration
            request: Original video generation request
            request_id: Our request ID
            provider_response: Raw Fal response

        Returns:
            Normalized VideoGenerationResponse
        """
        # Extract video URL from Fal response
        # Fal returns: {"video": {"url": "..."}, ...} or {"video_url": "..."}
        video_url = None
        audio_url = None

        # Try different response formats
        if "video" in provider_response and isinstance(
            provider_response["video"], dict
        ):
            video_dict = cast(dict[str, object], provider_response["video"])
            video_url = cast(str, video_dict.get("url"))
        elif "video_url" in provider_response:
            video_url = cast(str, provider_response["video_url"])

        if "audio" in provider_response and isinstance(
            provider_response["audio"], dict
        ):
            audio_dict = cast(dict[str, object], provider_response["audio"])
            audio_url = cast(str, audio_dict.get("url"))
        elif "audio_url" in provider_response:
            audio_url = cast(str, provider_response["audio_url"])

        if not video_url:
            raise GenerationFailedError(
                f"No video URL found in Fal response: {provider_response}",
                provider=config.provider,
                model=config.model,
                raw_response=provider_response,
            )

        return VideoGenerationResponse(
            request_id=request_id,
            video=video_url,
            audio_url=audio_url,
            duration=provider_response.get("duration"),
            resolution=cast(str, provider_response.get("resolution")),
            aspect_ratio=cast(str, provider_response.get("aspect_ratio")),
            status="completed",
            raw_response=provider_response,
        )

    def _handle_error(
        self,
        config: VideoGenerationConfig,
        _request: VideoGenerationRequest,
        request_id: str,
        ex: Exception,
    ) -> TarashException:
        """Handle errors during video generation."""
        if isinstance(ex, TarashException):
            return ex

        # httpx timeout errors
        if isinstance(ex, httpx.TimeoutException):
            return TimeoutError(
                f"Request timed out: {str(ex)}",
                provider=config.provider,
                model=config.model,
                request_id=request_id,
                raw_response={"error": str(ex)},
                timeout_seconds=config.timeout_seconds,
            )

        # httpx connection errors
        if isinstance(ex, (httpx.ConnectError, httpx.NetworkError)):
            return HTTPConnectionError(
                f"Connection error: {str(ex)}",
                provider=config.provider,
                model=config.model,
                request_id=request_id,
                raw_response={"error": str(ex)},
            )

        # Fal HTTP errors
        if isinstance(ex, FalClientHTTPError):
            raw_response: dict[str, object] = {
                "status_code": ex.status_code,
                "response_headers": ex.response_headers,
                "response": ex.response.content,
            }

            # Content policy violation (422 with content_policy_violation type)
            if ex.status_code == 422 and "content_policy_violation" in ex.message:
                return ContentModerationError(
                    ex.message,
                    provider=config.provider,
                    model=config.model,
                    request_id=request_id,
                    raw_response=raw_response,
                )

            # Validation errors (400, 422)
            if ex.status_code in (400, 422):
                return ValidationError(
                    ex.message,
                    provider=config.provider,
                    model=config.model,
                    request_id=request_id,
                    raw_response=raw_response,
                )

            # All other HTTP errors (401, 403, 429, 500, 503, etc.)
            return HTTPError(
                f"HTTP {ex.status_code}: {ex.message}",
                provider=config.provider,
                model=config.model,
                request_id=request_id,
                raw_response=raw_response,
                status_code=ex.status_code,
            )

        # Unknown errors
        log_error(
            f"Fal unknown error: {str(ex)}",
            context={
                "provider": config.provider,
                "model": config.model,
                "request_id": request_id,
                "error_type": type(ex).__name__,
            },
            logger_name=_LOGGER_NAME,
            exc_info=True,
        )
        return GenerationFailedError(
            f"Error while generating video: {str(ex)}",
            provider=config.provider,
            model=config.model,
            request_id=request_id,
            raw_response={
                "error": str(ex),
                "traceback": traceback.format_exc(),
            },
        )

    def _process_event(
        self,
        config: VideoGenerationConfig,
        request_id: str,
        event: Status,
        start_time: float,
    ) -> VideoGenerationUpdate:
        """Process a single event and log it with elapsed time.

        Args:
            config: Provider configuration
            request_id: Request ID
            event: Fal status event
            start_time: Start time for elapsed time calculation

        Returns:
            VideoGenerationUpdate object
        """
        update = parse_fal_status(request_id, event)
        elapsed_time = time.time() - start_time

        logger = ProviderLogger(config.provider, config.model, _LOGGER_NAME, request_id)
        logger.info(
            "Progress status update",
            {
                "status": update.status,
                "progress_percent": update.progress_percent,
                "time_elapsed_seconds": round(elapsed_time, 2),
            },
        )

        return update

    async def _process_events_async(
        self,
        config: VideoGenerationConfig,
        request_id: str,
        handler: AsyncRequestHandle,
        on_progress: ProgressCallback | None = None,
    ) -> AnyDict:
        """Process events asynchronously and return final result.

        Args:
            config: Provider configuration
            request_id: Request ID
            handler: Fal async handler
            on_progress: Optional async progress callback

        Returns:
            Final result from handler.get()
        """
        start_time = time.time()

        async for event in handler.iter_events(
            with_logs=True, interval=config.poll_interval
        ):
            update = self._process_event(config, request_id, event, start_time)

            if on_progress:
                result = on_progress(update)
                if asyncio.iscoroutine(result):
                    await result

        return await handler.get()

    def _process_events_sync(
        self,
        config: VideoGenerationConfig,
        request_id: str,
        handler: SyncRequestHandle,
        on_progress: SyncProgressCallback | None = None,
    ) -> object:
        """Process events synchronously and return final result.

        Args:
            config: Provider configuration
            request_id: Request ID
            handler: Fal sync handler
            on_progress: Optional progress callback

        Returns:
            Final result from handler.get()
        """
        start_time = time.time()

        for event in handler.iter_events(with_logs=True, interval=config.poll_interval):
            update = self._process_event(config, request_id, event, start_time)

            if on_progress:
                on_progress(update)

        return handler.get()

    @handle_video_generation_errors
    async def generate_video_async(
        self,
        config: VideoGenerationConfig,
        request: VideoGenerationRequest,
        on_progress: ProgressCallback | None = None,
    ) -> VideoGenerationResponse:
        """
        Generate video asynchronously via Fal with async progress callback.

        Args:
            config: Provider configuration
            request: Video generation request
            on_progress: Optional async callback for progress updates

        Returns:
            Final VideoGenerationResponse when complete
        """
        client = self._get_client(config, "async")
        # Build Fal input (let validation errors propagate)
        fal_input = self._convert_request(config, request)

        logger = ProviderLogger(config.provider, config.model, _LOGGER_NAME)
        logger.debug("Starting API call")

        # Submit to Fal using async API
        handler = await client.submit(
            config.model,
            arguments=fal_input,
        )

        request_id = handler.request_id
        logger = logger.with_request_id(request_id)
        logger.debug("Request submitted")

        try:
            result = await self._process_events_async(
                config, request_id, handler, on_progress
            )

            logger.debug("Request complete", {"response": result}, redact=True)

            # Parse response
            response = self._convert_response(config, request, request_id, result)

            logger.info("Final generated response", {"response": response}, redact=True)

            return response

        except Exception as ex:
            raise self._handle_error(config, request, request_id, ex)

    @handle_video_generation_errors
    def generate_video(
        self,
        config: VideoGenerationConfig,
        request: VideoGenerationRequest,
        on_progress: SyncProgressCallback | None = None,
    ) -> VideoGenerationResponse:
        """
        Generate video synchronously (blocking).

        Args:
            config: Provider configuration
            request: Video generation request
            on_progress: Optional callback for progress updates

        Returns:
            Final VideoGenerationResponse
        """
        client = self._get_client(config, "sync")

        # Build Fal input (let validation errors propagate)
        fal_input = self._convert_request(config, request)

        logger = ProviderLogger(config.provider, config.model, _LOGGER_NAME)
        logger.debug("Starting API call")

        # Submit to Fal
        handler = client.submit(
            config.model,
            arguments=fal_input,
        )
        request_id = handler.request_id
        logger = logger.with_request_id(request_id)
        logger.debug("Request submitted")

        try:
            result = self._process_events_sync(config, request_id, handler, on_progress)

            logger.debug("Request complete", {"response": result}, redact=True)

            # Parse response
            fal_result = cast(AnyDict, result)
            response = self._convert_response(config, request, request_id, fal_result)

            logger.info("Final generated response", {"response": response}, redact=True)

            return response

        except Exception as ex:
            raise self._handle_error(config, request, request_id, ex)

    # ==================== Image Generation ====================

    def _convert_image_request(
        self,
        config: ImageGenerationConfig,
        request: ImageGenerationRequest,
    ) -> dict[str, object]:
        """Convert ImageGenerationRequest to Fal API format."""
        field_mappers = get_image_field_mappers(config.model)
        return apply_field_mappers(field_mappers, request)

    def _convert_image_response(
        self,
        config: ImageGenerationConfig,
        request: ImageGenerationRequest,
        request_id: str,
        fal_result: AnyDict,
    ) -> ImageGenerationResponse:
        """Convert Fal response to ImageGenerationResponse."""
        # Extract image URLs from Fal response
        # Fal typically returns {"images": [{"url": "..."}, ...]}
        images_data = fal_result.get("images", [])
        image_urls: list[str] = []
        for img in images_data:
            if isinstance(img, dict):
                url = img.get("url")
                if url:
                    image_urls.append(str(url))
            elif isinstance(img, str):
                image_urls.append(img)

        # Check for revised prompt (some models return this)
        revised_prompt = fal_result.get("revised_prompt")

        return ImageGenerationResponse(
            request_id=request_id,
            images=image_urls,
            content_type="image/png",
            status="completed",
            is_mock=False,
            revised_prompt=str(revised_prompt) if revised_prompt else None,
            raw_response=fal_result,
        )

    def _handle_image_error(
        self,
        config: ImageGenerationConfig,
        request: ImageGenerationRequest,
        request_id: str,
        ex: Exception,
    ) -> TarashException:
        """Convert exceptions to TarashException for image generation."""
        # Reuse video error handling logic
        return self._handle_error(
            VideoGenerationConfig(
                model=config.model,
                provider=config.provider,
                api_key=config.api_key,
                base_url=config.base_url,
            ),
            VideoGenerationRequest(prompt=request.prompt),
            request_id,
            ex,
        )

    @handle_video_generation_errors
    async def generate_image_async(
        self,
        config: ImageGenerationConfig,
        request: ImageGenerationRequest,
        on_progress: ImageProgressCallback | None = None,
    ) -> ImageGenerationResponse:
        """Generate image asynchronously with Fal.

        Args:
            config: Image generation configuration
            request: Image generation request
            on_progress: Optional callback for progress updates

        Returns:
            ImageGenerationResponse with generated image URLs
        """
        client = self._get_client(
            VideoGenerationConfig(
                model=config.model,
                provider=config.provider,
                api_key=config.api_key,
                base_url=config.base_url,
                timeout=config.timeout_seconds,
                max_poll_attempts=config.max_poll_attempts,
                poll_interval=config.poll_interval,
            ),
            "async",
        )
        logger = ProviderLogger(config.provider, config.model, _LOGGER_NAME)

        # Convert request to Fal format
        fal_kwargs = self._convert_image_request(config, request)

        logger.info(
            "Mapped request to provider format", {"converted_request": fal_kwargs}
        )

        request_id = "unknown"
        try:
            # Submit request to queue
            handle: AsyncRequestHandle[AnyDict] = await client.submit(
                config.model,
                arguments=fal_kwargs,
            )

            request_id = handle.request_id
            logger = logger.with_request_id(request_id)

            logger.debug("Image request submitted")

            # Poll for completion
            poll_attempts = 0
            while poll_attempts < config.max_poll_attempts:
                status = await handle.status()

                # Report progress if callback provided
                if on_progress:
                    update = parse_fal_image_status(request_id, status)
                    if asyncio.iscoroutinefunction(on_progress):
                        await on_progress(update)
                    else:
                        on_progress(update)

                logger.info(
                    "Progress status update",
                    {"status": type(status).__name__},
                )

                # Check if complete
                if isinstance(status, Completed):
                    break

                # Wait before next poll
                await asyncio.sleep(config.poll_interval)
                poll_attempts += 1

            # Get final result
            result = await handle.get()

            logger.debug("Image request complete", {"response": result}, redact=True)

            # Parse response
            fal_result = cast(AnyDict, result)
            response = self._convert_image_response(
                config, request, request_id, fal_result
            )

            logger.info("Final generated response", {"response": response}, redact=True)

            return response

        except Exception as ex:
            raise self._handle_image_error(config, request, request_id, ex)

    @handle_video_generation_errors
    def generate_image(
        self,
        config: ImageGenerationConfig,
        request: ImageGenerationRequest,
        on_progress: SyncImageProgressCallback | None = None,
    ) -> ImageGenerationResponse:
        """Generate image synchronously with Fal.

        Args:
            config: Image generation configuration
            request: Image generation request
            on_progress: Optional callback for progress updates

        Returns:
            ImageGenerationResponse with generated image URLs
        """
        client = self._get_client(
            VideoGenerationConfig(
                model=config.model,
                provider=config.provider,
                api_key=config.api_key,
                base_url=config.base_url,
                timeout=config.timeout_seconds,
                max_poll_attempts=config.max_poll_attempts,
                poll_interval=config.poll_interval,
            ),
            "sync",
        )
        logger = ProviderLogger(config.provider, config.model, _LOGGER_NAME)

        # Convert request to Fal format
        fal_kwargs = self._convert_image_request(config, request)

        logger.info(
            "Mapped request to provider format", {"converted_request": fal_kwargs}
        )

        request_id = "unknown"
        try:
            # Submit request to queue
            handle: SyncRequestHandle[AnyDict] = client.submit(
                config.model,
                arguments=fal_kwargs,
            )

            request_id = handle.request_id
            logger = logger.with_request_id(request_id)

            logger.debug("Image request submitted")

            # Poll for completion
            poll_attempts = 0
            while poll_attempts < config.max_poll_attempts:
                status = handle.status()

                # Report progress if callback provided
                if on_progress:
                    update = parse_fal_image_status(request_id, status)
                    on_progress(update)

                logger.info(
                    "Progress status update",
                    {"status": type(status).__name__},
                )

                # Check if complete
                if isinstance(status, Completed):
                    break

                # Wait before next poll
                time.sleep(config.poll_interval)
                poll_attempts += 1

            # Get final result
            result = handle.get()

            logger.debug("Image request complete", {"response": result}, redact=True)

            # Parse response
            fal_result = cast(AnyDict, result)
            response = self._convert_image_response(
                config, request, request_id, fal_result
            )

            logger.info("Final generated response", {"response": response}, redact=True)

            return response

        except Exception as ex:
            raise self._handle_image_error(config, request, request_id, ex)

    # ==================== TTS Generation ====================

    def _convert_tts_request(
        self,
        config: AudioGenerationConfig,
        request: TTSRequest,
    ) -> dict[str, Any]:
        """Convert TTSRequest to Fal TTS API format.

        Uses model registry to select the correct field mappers.
        """
        mappers = get_field_mappers_from_registry(
            config.model, FAL_TTS_MODEL_REGISTRY, FAL_TTS_MINIMAX_FIELD_MAPPERS
        )
        kwargs = apply_field_mappers(mappers, request)

        # Spread voice_settings as top-level kwargs only when the mappers
        # don't already consume them (MiniMax nests them inside "voice_setting").
        if request.voice_settings and "voice_setting" not in mappers:
            kwargs.update(request.voice_settings)

        kwargs.update(request.extra_params)

        # Models that return audio via URL (indicated by "audio_setting" mapper)
        # need output_format forced to "url" — our download logic depends on it.
        if "audio_setting" in mappers:
            kwargs["output_format"] = "url"

        return kwargs

    def _convert_tts_response(
        self,
        config: AudioGenerationConfig,
        request: TTSRequest,
        request_id: str,
        fal_result: AnyDict,
        audio_bytes: bytes,
    ) -> TTSResponse:
        """Convert Fal response + downloaded audio to TTSResponse."""
        audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")

        # Determine content type from output_format
        content_type = format_to_content_type(request.output_format.format)

        duration = _extract_tts_duration(fal_result)

        return TTSResponse(
            request_id=request_id,
            audio=audio_b64,
            content_type=content_type,
            duration=duration,
            status="completed",
            raw_response=fal_result,
        )

    def _handle_tts_error(
        self,
        config: AudioGenerationConfig,
        request_id: str,
        ex: Exception,
    ) -> TarashException:
        """Map errors during TTS generation to TarashException hierarchy."""
        if isinstance(ex, TarashException):
            return ex

        # httpx timeout errors
        if isinstance(ex, httpx.TimeoutException):
            return TimeoutError(
                f"Request timed out: {str(ex)}",
                provider=config.provider,
                model=config.model,
                request_id=request_id,
                raw_response={"error": str(ex)},
                timeout_seconds=config.timeout_seconds,
            )

        # httpx connection errors
        if isinstance(ex, (httpx.ConnectError, httpx.NetworkError)):
            return HTTPConnectionError(
                f"Connection error: {str(ex)}",
                provider=config.provider,
                model=config.model,
                request_id=request_id,
                raw_response={"error": str(ex)},
            )

        # Fal HTTP errors
        if isinstance(ex, FalClientHTTPError):
            raw_response: dict[str, object] = {
                "status_code": ex.status_code,
                "response_headers": ex.response_headers,
                "response": ex.response.content,
            }

            if ex.status_code == 422 and "content_policy_violation" in ex.message:
                return ContentModerationError(
                    ex.message,
                    provider=config.provider,
                    model=config.model,
                    request_id=request_id,
                    raw_response=raw_response,
                )

            if ex.status_code in (400, 422):
                return ValidationError(
                    ex.message,
                    provider=config.provider,
                    model=config.model,
                    request_id=request_id,
                    raw_response=raw_response,
                )

            return HTTPError(
                f"HTTP {ex.status_code}: {ex.message}",
                provider=config.provider,
                model=config.model,
                request_id=request_id,
                raw_response=raw_response,
                status_code=ex.status_code,
            )

        # Unknown errors
        log_error(
            f"Fal TTS unknown error: {str(ex)}",
            context={
                "provider": config.provider,
                "model": config.model,
                "request_id": request_id,
                "error_type": type(ex).__name__,
            },
            logger_name=_LOGGER_NAME,
            exc_info=True,
        )
        return GenerationFailedError(
            f"Error while generating TTS audio: {str(ex)}",
            provider=config.provider,
            model=config.model,
            request_id=request_id,
            raw_response={
                "error": str(ex),
                "traceback": traceback.format_exc(),
            },
        )

    @handle_audio_generation_errors
    async def generate_tts_async(
        self,
        config: AudioGenerationConfig,
        request: TTSRequest,
        on_progress: TTSProgressCallback | None = None,
    ) -> TTSResponse:
        """Generate speech from text asynchronously via Fal queue API.

        Submits TTS request to Fal queue, polls for completion with progress
        callbacks, downloads the generated audio, and returns base64-encoded result.
        """
        client = self._get_client(
            VideoGenerationConfig(
                model=config.model,
                provider=config.provider,
                api_key=config.api_key,
                timeout=config.timeout_seconds,
            ),
            "async",
        )
        logger = ProviderLogger(config.provider, config.model, _LOGGER_NAME)

        fal_kwargs = self._convert_tts_request(config, request)

        logger.info(
            "Mapped TTS request to provider format",
            {"converted_request": fal_kwargs},
            redact=True,
        )

        request_id = "unknown"
        try:
            handle: AsyncRequestHandle[AnyDict] = await client.submit(
                config.model,
                arguments=fal_kwargs,
            )

            request_id = handle.request_id
            logger = logger.with_request_id(request_id)
            logger.debug("TTS request submitted")

            # Poll for completion with progress callbacks
            start_time = time.time()
            async for event in handle.iter_events(with_logs=True, interval=2):
                update = parse_fal_tts_status(request_id, event)
                elapsed = round(time.time() - start_time, 2)

                logger.info(
                    "TTS progress update",
                    {"status": update.status, "time_elapsed_seconds": elapsed},
                )

                if on_progress:
                    result = on_progress(update)
                    if asyncio.iscoroutine(result):
                        await result

            # Get final result
            fal_result = await handle.get()
            logger.debug("TTS request complete", {"response": fal_result}, redact=True)

            # Download audio from URL
            audio_url = _extract_tts_audio_url(fal_result)
            audio_bytes, _ = await download_media_from_url_async(
                audio_url, provider="fal"
            )

            response = self._convert_tts_response(
                config, request, request_id, fal_result, audio_bytes
            )

            logger.info(
                "TTS generation completed",
                {"audio_size_bytes": len(audio_bytes), "duration": response.duration},
            )

            return response

        except (TarashException, Exception) as ex:
            if isinstance(ex, TarashException):
                raise
            raise self._handle_tts_error(config, request_id, ex)

    @handle_audio_generation_errors
    def generate_tts(
        self,
        config: AudioGenerationConfig,
        request: TTSRequest,
        on_progress: TTSProgressCallback | None = None,
    ) -> TTSResponse:
        """Generate speech from text synchronously via Fal queue API."""
        client = self._get_client(
            VideoGenerationConfig(
                model=config.model,
                provider=config.provider,
                api_key=config.api_key,
                timeout=config.timeout_seconds,
            ),
            "sync",
        )
        logger = ProviderLogger(config.provider, config.model, _LOGGER_NAME)

        fal_kwargs = self._convert_tts_request(config, request)

        logger.info(
            "Mapped TTS request to provider format",
            {"converted_request": fal_kwargs},
            redact=True,
        )

        request_id = "unknown"
        try:
            handle: SyncRequestHandle[AnyDict] = client.submit(
                config.model,
                arguments=fal_kwargs,
            )

            request_id = handle.request_id
            logger = logger.with_request_id(request_id)
            logger.debug("TTS request submitted")

            # Poll for completion with progress callbacks
            start_time = time.time()
            for event in handle.iter_events(with_logs=True, interval=2):
                update = parse_fal_tts_status(request_id, event)
                elapsed = round(time.time() - start_time, 2)

                logger.info(
                    "TTS progress update",
                    {"status": update.status, "time_elapsed_seconds": elapsed},
                )

                if on_progress:
                    on_progress(update)

            # Get final result
            fal_result = cast(AnyDict, handle.get())
            logger.debug("TTS request complete", {"response": fal_result}, redact=True)

            # Download audio from URL
            audio_url = _extract_tts_audio_url(fal_result)
            audio_bytes, _ = download_media_from_url(audio_url, provider="fal")

            response = self._convert_tts_response(
                config, request, request_id, fal_result, audio_bytes
            )

            logger.info(
                "TTS generation completed",
                {"audio_size_bytes": len(audio_bytes), "duration": response.duration},
            )

            return response

        except (TarashException, Exception) as ex:
            if isinstance(ex, TarashException):
                raise
            raise self._handle_tts_error(config, request_id, ex)


def _extract_tts_duration(fal_result: AnyDict) -> float | None:
    """Extract audio duration in seconds from a Fal TTS response.

    Probes known response locations in priority order:
    1. ``audio.duration`` — seconds (e.g. Qwen)
    2. ``duration_ms`` — milliseconds, converted to seconds (e.g. MiniMax)
    3. ``duration`` — seconds, top-level fallback

    Returns None if no duration field is found.
    """
    # Nested inside audio dict (Qwen returns seconds here)
    audio_info = fal_result.get("audio")
    if isinstance(audio_info, dict):
        dur = audio_info.get("duration")
        if dur is not None:
            return float(dur)

    # Top-level milliseconds (MiniMax)
    duration_ms = fal_result.get("duration_ms")
    if duration_ms is not None:
        return float(cast(int, duration_ms)) / 1000.0

    # Top-level seconds (generic fallback)
    duration = fal_result.get("duration")
    if duration is not None:
        return float(duration)

    return None


def _extract_tts_audio_url(fal_result: AnyDict) -> str:
    """Extract audio URL from Fal TTS response.

    Fal returns: {"audio": {"url": "...", "content_type": "..."}, "duration_ms": 1234}
    """
    audio = fal_result.get("audio")
    if isinstance(audio, dict):
        url = audio.get("url")
        if url:
            return str(url)
    raise GenerationFailedError(
        f"No audio URL found in Fal TTS response: {fal_result}",
        provider="fal",
        raw_response=fal_result,
    )


def parse_fal_tts_status(request_id: str, status: Status) -> TTSUpdate:
    """Convert a Fal polling status event into a TTSUpdate.

    Args:
        request_id: Tarash request ID for correlation.
        status: Fal status object (Queued, InProgress, or Completed).

    Returns:
        Normalised TTSUpdate with status, progress, and raw event payload.
    """
    if isinstance(status, Completed):
        return TTSUpdate(
            request_id=request_id,
            status="completed",
            progress_percent=100,
            update={"metrics": status.metrics, "logs": status.logs},
        )
    elif isinstance(status, Queued):
        return TTSUpdate(
            request_id=request_id,
            status="queued",
            progress_percent=None,
            update={"position": status.position},
        )
    elif isinstance(status, InProgress):
        return TTSUpdate(
            request_id=request_id,
            status="processing",
            progress_percent=None,
            update={"logs": status.logs},
        )
    else:
        raise ValueError(f"Unknown status: {status}")
