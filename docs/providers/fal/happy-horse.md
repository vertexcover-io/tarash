# HappyHorse (via Fal.ai)

Alibaba HappyHorse video models (1.0 and v1.1) hosted on Fal.ai. Model IDs start with `alibaba/happy-horse`, with no `fal-ai/` in front. Only the IDs in the table below are mapped; any other HappyHorse ID falls back to Fal's generic field mappers.

## Quick Example

```python
from tarash.tarash_gateway import generate_video
from tarash.tarash_gateway.models import VideoGenerationConfig, VideoGenerationRequest

config = VideoGenerationConfig(
    provider="fal",
    model="alibaba/happy-horse/text-to-video",
    api_key="YOUR_FAL_KEY",
)

request = VideoGenerationRequest(
    prompt="A chestnut horse gallops along a beach at sunset",
    duration_seconds=5,
    aspect_ratio="16:9",
)

response = generate_video(config, request)
print(response.video)
```

---

## Supported Models

Each variant takes different inputs, so each has its own field mappers. The v1.1 variants take the same inputs as their 1.0 versions and reuse the same mappers.

| Model | Duration | Main input |
|---|---|---|
| `alibaba/happy-horse/text-to-video` | `3`–`15` seconds | `prompt` |
| `alibaba/happy-horse/image-to-video` | `3`–`15` seconds | one reference image (first frame) |
| `alibaba/happy-horse/reference-to-video` | `3`–`15` seconds | `prompt` and 1–9 reference images |
| `alibaba/happy-horse/video-edit` | matches the source video, up to 15s | `prompt` and a source video |
| `alibaba/happy-horse/v1.1/text-to-video` | `3`–`15` seconds | `prompt` |
| `alibaba/happy-horse/v1.1/image-to-video` | `3`–`15` seconds | one reference image (first frame) |
| `alibaba/happy-horse/v1.1/reference-to-video` | `3`–`15` seconds | `prompt` and 1–9 reference images |

---

## Parameters

All variants accept `resolution` (`720p` or `1080p`), `seed` and `extra_params.enable_safety_checker`.

| Parameter | text-to-video | image-to-video | reference-to-video | video-edit |
|---|:---:|:---:|:---:|:---:|
| `prompt` | required | required by tarash (Fal allows none) | required | required |
| `duration_seconds` | ✅ | ✅ | ✅ | — |
| `aspect_ratio` (`16:9`, `9:16`, `1:1`, `4:3`) | ✅ | — | ✅ | — |
| `image_list` (reference) | — | required, exactly 1 | required, sent as `image_urls` | optional, up to 5, sent as `reference_image_urls` |
| `video` | — | — | — | required |
| `extra_params.audio_setting` (`auto`, `origin`) | — | — | — | ✅ |

`aspect_ratio` only accepts the values tarash knows. Fal also takes `3:4`, and v1.1 adds `9:21`, `5:4` and `4:5`; pass those as `extra_params={"aspect_ratio": "3:4"}`. v1.1 also accepts `21:9` through `aspect_ratio`.

In reference-to-video prompts, refer to images as `character1` … `character9` in `image_list` order. In video-edit prompts, use `@Image1` … `@Image5`.
