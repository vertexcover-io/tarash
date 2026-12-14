# HappyHorse (via Fal.ai)

Alibaba HappyHorse-1.0 video models hosted on Fal.ai. Model IDs use the `alibaba/happy-horse` prefix, with no `fal-ai/` in front.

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

Each variant takes different inputs, so each has its own field mappers.

| Model | Duration | Main input |
|---|---|---|
| `alibaba/happy-horse/text-to-video` | `3`–`15` seconds | `prompt` |
| `alibaba/happy-horse/image-to-video` | `3`–`15` seconds | one reference image (first frame) |
| `alibaba/happy-horse/reference-to-video` | `3`–`15` seconds | `prompt` and 1–9 reference images |
| `alibaba/happy-horse/video-edit` | matches the source video, up to 15s | `prompt` and a source video |

---

## Parameters

All variants accept `resolution` (`720p` or `1080p`), `seed` and `extra_params.enable_safety_checker`.

| Parameter | text-to-video | image-to-video | reference-to-video | video-edit |
|---|:---:|:---:|:---:|:---:|
| `prompt` | required | optional | required | required |
| `duration_seconds` | ✅ | ✅ | ✅ | — |
| `aspect_ratio` (`16:9`, `9:16`, `1:1`, `4:3`, `3:4`) | ✅ | — | ✅ | — |
| `image_list` (reference) | — | required, exactly 1 | required, sent as `image_urls` | optional, up to 5, sent as `reference_image_urls` |
| `video` | — | — | — | required |
| `extra_params.audio_setting` (`auto`, `origin`) | — | — | — | ✅ |

In reference-to-video prompts, refer to images as `character1` … `character9` in `image_list` order. In video-edit prompts, use `@Image1` … `@Image5`.
