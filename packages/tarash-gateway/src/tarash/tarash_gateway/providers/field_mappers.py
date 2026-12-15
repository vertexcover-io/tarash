"""Common field mapping framework for video and image generation providers.

This module provides a declarative way to map VideoGenerationRequest and
ImageGenerationRequest fields to provider-specific API formats using FieldMapper objects.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from collections.abc import Mapping
from typing import Callable, Literal, TypedDict, Union, cast

from tarash.tarash_gateway.image_format import ImageInputFormat, ensure_image_format
from tarash.tarash_gateway.models import (
    AudioType,
    ImageGenerationRequest,
    ImageRole,
    MediaContent,
    STSRequest,
    TTSRequest,
    VideoGenerationRequest,
    VideoType,
)
from tarash.tarash_gateway.utils import convert_to_data_url, validate_duration

# Union type for request types that field mappers can handle
GenerationRequest = Union[
    VideoGenerationRequest, ImageGenerationRequest, TTSRequest, STSRequest
]


# Type alias for image list items
class ImageListItem(TypedDict, total=False):
    """Type for items in the image_list field."""

    type: str
    image: str | MediaContent
    time_seconds: float


# ==================== Field Mapping Framework ====================


@dataclass
class FieldMapper:
    """Maps a generation request field to an API field with conversion.

    Attributes:
        source_field: Field name in VideoGenerationRequest or ImageGenerationRequest
        converter: Function that takes (request, field_value) and returns converted value
        required: Whether this field is required (default: False)
    """

    source_field: str
    converter: Callable[[GenerationRequest, object], object]
    required: bool = False


def apply_field_mappers(
    field_mappers: dict[str, FieldMapper],
    request: GenerationRequest,
) -> dict[str, object]:
    """Apply field mappers to convert generation request to API format.

    Args:
        field_mappers: Dict mapping API field names to FieldMapper objects
        request: The video generation request

    Returns:
        Dict with API field names and converted values (None values excluded)

    Raises:
        ValueError: If a required field is None or missing
    """
    result: dict[str, object] = {}

    for api_field_name, mapper in field_mappers.items():
        # Get the source value from the request
        source_value = getattr(request, mapper.source_field, None)

        # Check if required field is missing
        if mapper.required and source_value is None:
            raise ValueError(
                f"Required field '{mapper.source_field}' is missing or None"
            )

        # Apply converter
        converted_value = mapper.converter(request, source_value)

        # Check if required field converter returned None
        if mapper.required and converted_value is None:
            raise ValueError(
                f"Required field '{api_field_name}' cannot be None after conversion"
            )

        # Only include non-None values and non-empty collections
        if (
            converted_value is not None
            and converted_value != []
            and converted_value != {}
        ):
            result[api_field_name] = converted_value

    return result


# ==================== Utility Functions for FieldMappers ====================


def duration_field_mapper(
    field_type: Literal["str", "int"],
    allowed_values: list[str] | list[int] | None = None,
    provider: str = "unknown",
    model: str | None = None,
    add_suffix: bool = True,
) -> FieldMapper:
    """Create a FieldMapper for duration field.

    Args:
        field_type: Output type - "str" for "5s" format, "int" for integer seconds
        allowed_values: Optional list of allowed values for validation
        provider: Provider name for error messages (default: "unknown")
        model: Optional model name for error messages
        add_suffix: Whether to add "s" suffix for string type (default: True)

    Returns:
        FieldMapper for duration_seconds -> duration

    Examples:
        >>> # String format with validation and suffix
        >>> duration_field_mapper("str", ["6s", "10s"], "fal", "minimax")

        >>> # String format without suffix (ByteDance)
        >>> duration_field_mapper("str", ["4", "5", "6"], "fal", "bytedance", add_suffix=False)

        >>> # Integer format without validation
        >>> duration_field_mapper("int")
    """

    def converter(_request: VideoGenerationRequest, value: object) -> str | int | None:
        if value is None:
            return None

        # Ensure value is an int for duration
        duration_value = int(value) if isinstance(value, (int, float, str)) else 0

        # Validate allowed values
        if allowed_values:
            if field_type == "str":
                # For string type, extract integer values from string format
                allowed_seconds = [
                    int(v.rstrip("s")) for v in allowed_values if isinstance(v, str)
                ]
                # Use shared validation function
                _ = validate_duration(duration_value, allowed_seconds, provider, model)
                return f"{duration_value}s" if add_suffix else str(duration_value)
            else:  # int
                # For int type, allowed_values should be list[int]
                # Cast is safe because caller should provide list[int] when field_type is "int"
                _ = validate_duration(
                    duration_value, cast(Sequence[int], allowed_values), provider, model
                )
                return duration_value

        # No validation, just convert
        if field_type == "str":
            return f"{duration_value}s" if add_suffix else str(duration_value)
        else:
            return duration_value

    return FieldMapper(source_field="duration_seconds", converter=converter)


def single_image_field_mapper(
    required: bool = False,
    image_type: ImageRole = "reference",
    strict: bool = True,
    accepted_formats: list[ImageInputFormat] | None = None,
    provider: str = "unknown",
) -> FieldMapper:
    """Create a FieldMapper for extracting single image from image_list.

    Validates that only 1 image of the specified type is provided and converts it to a URL string.

    Args:
        required: Whether this field is required (default: False)
        image_type: Type of image to extract (default: "reference")
        strict: If True, raises error when multiple images of type are found.
                If False, returns None when multiple images are found (default: True)
        accepted_formats: Optional list of accepted image formats. When set,
            images are validated and converted via ensure_image_format().
            When None, current behavior is preserved (bytes→base64, URL→as-is).
        provider: Provider name for error messages (default: "unknown")

    Returns:
        FieldMapper for image_list -> image_url (single string)
    """

    def converter(_request: VideoGenerationRequest, value: object) -> str | None:
        if not value:
            return None

        # Cast to list of ImageListItem for type safety
        image_list = cast(list[ImageListItem], value)
        if len(image_list) == 0:
            return None

        # Filter images by the specified type
        # For "reference", also accept "first_frame" for backward compatibility
        if image_type == "reference":
            filtered_images: list[ImageListItem] = [
                img
                for img in image_list
                if img.get("type") in ("reference", "first_frame")
            ]
        else:
            filtered_images = [
                img for img in image_list if img.get("type") == image_type
            ]

        if len(filtered_images) == 0:
            return None

        if len(filtered_images) > 1:
            if strict:
                raise ValueError(
                    f"Only 1 {image_type} image allowed, got {len(filtered_images)} images",
                )
            else:
                # Multiple images found, but not in strict mode - return None
                # This allows reference_image_urls to handle them
                return None

        # Extract the image
        target_image = filtered_images[0]
        if "image" in target_image:
            media = target_image["image"]

            # Use format validation if accepted_formats is set
            if accepted_formats is not None:
                converted = ensure_image_format(media, accepted_formats, provider)
                return str(converted)

            # Legacy behavior: bytes → base64, everything else → str
            if (
                isinstance(media, dict)
                and "content" in media
                and "content_type" in media
            ):
                media_content: MediaContent = {
                    "content": media["content"],
                    "content_type": media["content_type"],
                }
                return convert_to_data_url(media_content)
            return str(media)
        return str(target_image)

    return FieldMapper(
        source_field="image_list", converter=converter, required=required
    )


def image_list_field_mapper(
    image_type: ImageRole | None = None,
    accepted_formats: list[ImageInputFormat] | None = None,
    provider: str = "unknown",
) -> FieldMapper:
    """Create a FieldMapper for converting image_list to list of URLs.

    Args:
        image_type: Optional filter to only include images of this type.
                    If None, includes all images except keyframes.
        accepted_formats: Optional list of accepted image formats. When set,
            images are validated and converted via ensure_image_format().
            When None, current behavior is preserved (bytes→base64, URL→as-is).
        provider: Provider name for error messages (default: "unknown")

    Returns:
        FieldMapper for image_list -> image_urls (list of strings)
    """

    def converter(_request: VideoGenerationRequest, value: object) -> list[str]:
        if not value:
            return []

        # Cast to list of ImageListItem for type safety
        image_list = cast(list[ImageListItem], value)

        # Filter by image type if specified
        filtered_items: list[ImageListItem]
        if image_type is not None:
            filtered_items = [
                item for item in image_list if item.get("type") == image_type
            ]
        else:
            filtered_items = [
                item for item in image_list if item.get("type") != "keyframe"
            ]

        urls: list[str] = []
        for item in filtered_items:
            if "image" in item:
                media = item["image"]

                # Use format validation if accepted_formats is set
                if accepted_formats is not None:
                    converted = ensure_image_format(media, accepted_formats, provider)
                    urls.append(str(converted))
                    continue

                # Legacy behavior: bytes → base64, everything else → str
                if (
                    isinstance(media, dict)
                    and "content" in media
                    and "content_type" in media
                ):
                    media_content: MediaContent = {
                        "content": media["content"],
                        "content_type": media["content_type"],
                    }
                    urls.append(convert_to_data_url(media_content))
                else:
                    urls.append(str(media))
            elif isinstance(item, str):
                urls.append(item)

        return urls

    return FieldMapper(source_field="image_list", converter=converter)


def passthrough_field_mapper(source_field: str, required: bool = False) -> FieldMapper:
    """Create a FieldMapper that passes through the value unchanged.

    Args:
        source_field: Field name in VideoGenerationRequest
        required: Whether this field is required (default: False)

    Returns:
        FieldMapper that returns the value as-is
    """
    return FieldMapper(
        source_field=source_field,
        converter=lambda req, val: val,
        required=required,
    )


def extra_params_field_mapper(param_name: str, required: bool = False) -> FieldMapper:
    """Create a FieldMapper for extracting a value from extra_params.

    Args:
        param_name: Key name to extract from extra_params dict
        required: Whether this field is required (default: False)

    Returns:
        FieldMapper for extra_params -> value
    """

    def converter(_request: VideoGenerationRequest, val: object) -> object:
        if isinstance(val, dict):
            extra_params = cast(dict[str, object], val)
            return extra_params.get(param_name)
        return None

    return FieldMapper(
        source_field="extra_params",
        converter=converter,
        required=required,
    )


def video_url_field_mapper(required: bool = False) -> FieldMapper:
    """Create a FieldMapper for converting video field to URL.

    Handles both URL strings and MediaContent dicts with bytes.

    Args:
        required: Whether this field is required (default: False)

    Returns:
        FieldMapper for video -> video_url
    """

    def converter(_request: VideoGenerationRequest, val: object) -> str | None:
        # Check if val is MediaContent (dict with 'content' and 'content_type')
        if isinstance(val, dict) and "content" in val and "content_type" in val:
            # Type narrowing: we know val is a dict with required keys
            media_content: MediaContent = {
                "content": val["content"],
                "content_type": val["content_type"],
            }
            return convert_to_data_url(media_content)
        elif isinstance(val, str):
            # val is a URL string
            return val
        elif val is not None:
            # val is some other type - convert to string
            return f"{val}"
        return None

    return FieldMapper(
        source_field="video",
        converter=converter,
        required=required,
    )


def media_to_url(media: object) -> str:
    """Return media as a URL string: bytes become a data URL, anything else is stringified."""
    if isinstance(media, dict) and "content" in media and "content_type" in media:
        media_content: MediaContent = {
            "content": media["content"],
            "content_type": media["content_type"],
        }
        return convert_to_data_url(media_content)
    return f"{media}"


def video_list_field_mapper(
    video_type: Literal["reference"] = "reference",
) -> FieldMapper:
    """Create a FieldMapper turning video_list items of one type into a list of URLs."""

    def converter(_request: GenerationRequest, value: object) -> list[str]:
        items = cast(list[VideoType], value or [])
        return [
            media_to_url(item["video"]) for item in items if item["type"] == video_type
        ]

    return FieldMapper(source_field="video_list", converter=converter)


def audio_list_field_mapper(
    audio_type: Literal["reference", "soundtrack"] = "reference",
) -> FieldMapper:
    """Create a FieldMapper turning audio_list items of one type into a list of URLs."""

    def converter(_request: GenerationRequest, value: object) -> list[str]:
        items = cast(list[AudioType], value or [])
        return [
            media_to_url(item["audio"]) for item in items if item["type"] == audio_type
        ]

    return FieldMapper(source_field="audio_list", converter=converter)


def keyframe_list(request: GenerationRequest) -> list[tuple[str, float | None]]:
    """Return the request's keyframe images as (url, time_seconds) pairs.

    Ordered by time when every keyframe has ``time_seconds``; otherwise in list order.
    """
    image_list = cast(list[ImageListItem], getattr(request, "image_list", []))
    frames = [
        (media_to_url(item["image"]), item.get("time_seconds"))
        for item in image_list
        if item.get("type") == "keyframe" and "image" in item
    ]
    if all(time is not None for _, time in frames):
        return sorted(frames, key=lambda frame: frame[1] or 0.0)
    return frames


# ==================== Model Registry Utilities ====================


def get_field_mappers_from_registry[T](
    model_name: str,
    registry: Mapping[str, T],
    fallback_mappers: T,
) -> T:
    """Get field mappers for a model using registry lookup with prefix matching.

    Lookup Strategy:
    1. Try exact match first
    2. If not found, try prefix matching - find registry keys that are prefixes
       of the model_name, and use the longest matching prefix
    3. If no match found, return fallback field mappers

    Args:
        model_name: Full model name (e.g., "fal-ai/minimax/hailuo-02-fast/image-to-video")
        registry: Registry mapping model names/prefixes to field mappers
        fallback_mappers: Default field mappers to use if no match found

    Returns:
        Dict mapping API field names to FieldMapper objects

    Examples:
        >>> registry = {
        ...     "fal-ai/minimax": MINIMAX_MAPPERS,
        ...     "fal-ai/veo3.1": VEO31_MAPPERS,
        ...     "fal-ai/veo3": VEO3_MAPPERS,
        ... }
        >>> get_field_mappers_from_registry("fal-ai/minimax", registry, GENERIC)
        MINIMAX_MAPPERS  # Exact match
        >>> get_field_mappers_from_registry("fal-ai/minimax/hailuo-02-fast", registry, GENERIC)
        MINIMAX_MAPPERS  # Prefix match
        >>> get_field_mappers_from_registry("fal-ai/veo3.1/fast", registry, GENERIC)
        VEO31_MAPPERS  # Prefix match (longest)
        >>> get_field_mappers_from_registry("fal-ai/unknown-model", registry, GENERIC)
        GENERIC  # Fallback for unknown models
    """
    # Try exact match first
    if model_name in registry:
        return registry[model_name]

    # Try prefix matching - find all registry keys that are prefixes of model_name
    # Use the longest matching prefix
    matching_prefix = None
    for registry_key in registry:
        if model_name.startswith(registry_key):
            # Found a prefix match - keep if it's longer than current match
            if matching_prefix is None or len(registry_key) > len(matching_prefix):
                matching_prefix = registry_key

    if matching_prefix:
        return registry[matching_prefix]

    # No match found - use fallback
    return fallback_mappers


# ==================== Image Field Mappers ====================


def size_field_mapper(
    allowed_values: list[str] | None = None,
    provider: str = "unknown",
    model: str | None = None,
) -> FieldMapper:
    """Create a FieldMapper for image size field.

    Args:
        allowed_values: Optional list of allowed sizes (e.g., ["1024x1024", "1024x1792"])
        provider: Provider name for error messages
        model: Optional model name for error messages

    Returns:
        FieldMapper for size field
    """

    def converter(_request: GenerationRequest, value: object) -> str | None:
        if value is None:
            return None

        size_str = str(value)
        if allowed_values and size_str not in allowed_values:
            allowed_str = ", ".join(allowed_values)
            model_str = f" for {model}" if model else ""
            raise ValueError(
                f"Invalid size '{size_str}'{model_str}. Allowed: {allowed_str} ({provider})"
            )
        return size_str

    return FieldMapper(source_field="size", converter=converter)


def quality_field_mapper(
    allowed_values: list[str] | None = None,
) -> FieldMapper:
    """Create a FieldMapper for image quality field.

    Args:
        allowed_values: Optional list of allowed quality values

    Returns:
        FieldMapper for quality field
    """

    def converter(_request: GenerationRequest, value: object) -> str | None:
        if value is None:
            return None
        quality_str = str(value)
        if allowed_values and quality_str not in allowed_values:
            raise ValueError(
                f"Invalid quality '{quality_str}'. Allowed: {allowed_values}"
            )
        return quality_str

    return FieldMapper(source_field="quality", converter=converter)


def style_field_mapper(
    allowed_values: list[str] | None = None,
) -> FieldMapper:
    """Create a FieldMapper for image style field.

    Args:
        allowed_values: Optional list of allowed style values

    Returns:
        FieldMapper for style field
    """

    def converter(_request: GenerationRequest, value: object) -> str | None:
        if value is None:
            return None
        style_str = str(value)
        if allowed_values and style_str not in allowed_values:
            raise ValueError(f"Invalid style '{style_str}'. Allowed: {allowed_values}")
        return style_str

    return FieldMapper(source_field="style", converter=converter)


def n_images_field_mapper(
    min_value: int = 1,
    max_value: int = 10,
) -> FieldMapper:
    """Create a FieldMapper for number of images field.

    Args:
        min_value: Minimum allowed value (default: 1)
        max_value: Maximum allowed value (default: 10)

    Returns:
        FieldMapper for n field
    """

    def converter(_request: GenerationRequest, value: object) -> int | None:
        if value is None:
            return None
        n_value = int(value)
        if n_value < min_value or n_value > max_value:
            raise ValueError(
                f"n must be between {min_value} and {max_value}, got {n_value}"
            )
        return n_value

    return FieldMapper(source_field="n", converter=converter)


def image_input_field_mapper(
    required: bool = False,
    accepted_formats: list[ImageInputFormat] | None = None,
    provider: str = "unknown",
) -> FieldMapper:
    """Create a FieldMapper for image input (img2img, inpainting).

    Extracts the first image from image_list if present.

    Args:
        required: Whether this field is required
        accepted_formats: Optional list of accepted image formats. When set,
            images are validated and converted via ensure_image_format().
            When None, current behavior is preserved (bytes→base64, URL→as-is).
        provider: Provider name for error messages (default: "unknown")

    Returns:
        FieldMapper for image input
    """

    def converter(_request: GenerationRequest, value: object) -> str | None:
        if not value:
            return None

        # Cast to list of ImageListItem
        image_list = cast(list[ImageListItem], value)
        if len(image_list) == 0:
            return None

        # Get the first image (typically reference type for img2img)
        first_image = image_list[0]
        if "image" in first_image:
            media = first_image["image"]

            # Use format validation if accepted_formats is set
            if accepted_formats is not None:
                converted = ensure_image_format(media, accepted_formats, provider)
                return str(converted)

            # Legacy behavior
            if (
                isinstance(media, dict)
                and "content" in media
                and "content_type" in media
            ):
                media_content: MediaContent = {
                    "content": media["content"],
                    "content_type": media["content_type"],
                }
                return convert_to_data_url(media_content)
            return str(media)
        return None

    return FieldMapper(
        source_field="image_list", converter=converter, required=required
    )


def mask_image_field_mapper(
    accepted_formats: list[ImageInputFormat] | None = None,
    provider: str = "unknown",
) -> FieldMapper:
    """Create a FieldMapper for mask image (inpainting).

    Args:
        accepted_formats: Optional list of accepted image formats. When set,
            images are validated and converted via ensure_image_format().
            When None, current behavior is preserved (bytes→base64, URL→as-is).
        provider: Provider name for error messages (default: "unknown")

    Returns:
        FieldMapper for mask_image field
    """

    def converter(_request: GenerationRequest, value: object) -> str | None:
        if value is None:
            return None

        # Use format validation if accepted_formats is set
        if accepted_formats is not None:
            converted = ensure_image_format(value, accepted_formats, provider)
            return str(converted)

        # Legacy behavior
        if isinstance(value, dict) and "content" in value and "content_type" in value:
            media_content: MediaContent = {
                "content": value["content"],
                "content_type": value["content_type"],
            }
            return convert_to_data_url(media_content)
        return str(value)

    return FieldMapper(source_field="mask_image", converter=converter)
