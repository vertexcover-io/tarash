# Wan (via Fal.ai)

Wan v2.6, v2.5 preview and HappyWan models hosted on Fal.ai.

## Quick Example

```python
from tarash.tarash_gateway import generate_video
from tarash.tarash_gateway.models import VideoGenerationConfig, VideoGenerationRequest

config = VideoGenerationConfig(
    provider="fal",
    model="wan/v2.6/text-to-video",
    api_key="YOUR_FAL_KEY",
)

request = VideoGenerationRequest(
    prompt="A bamboo forest swaying in the wind",
    duration_seconds=5,
)

response = generate_video(config, request)
print(response.video)
```

---

## Supported Models

| Model prefix | Duration | Image-to-Video | Notes |
|---|---|:---:|---|
| `wan/v2.6/` | configurable | ✅ | Text, image, reference-to-video |
| `fal-ai/wan-25-preview/` | configurable | ✅ | Wan v2.5 preview |
| `fal-ai/wan/v2.2-14b/animate/` | — | ✅ | Video+image motion control |
| `alibaba/happy-wan/` | `2`–`45` | ✅ | HappyWan: text, image, reference-to-video, edit-video, extend-video |

---

## Parameters

| Parameter | Required | Supported | Notes |
|---|:---:|:---:|---|
| `prompt` | ✅ | ✅ | |
| `duration_seconds` | — | ✅ | Configurable per sub-variant |
| `image_list` (reference) | — | ✅ | Image-to-video |

### HappyWan (`alibaba/happy-wan/*`)

| Parameter | Required | Notes |
|---|:---:|---|
| `prompt` | ✅ | Refer to references in order: "Image 1", "Video 1" |
| `duration_seconds` | — | `2`–`45`; extend-video: length of the new segment; not on edit-video |
| `resolution` | — | `480p`, `720p`, `1080p` (default `1080p`) |
| `aspect_ratio` | — | Not on edit-video or extend-video; `adaptive` or `3:4` via `extra_params` |
| `generate_audio` | — | Sent as `audio`; default on |
| `image_list` (first_frame / last_frame) | — | Image-to-video start and end frame |
| `image_list` (reference) | — | Up to 50 reference images |
| `video` | ✅ edit/extend | Source clip ("Video 1") |
| `video_list` (reference) | — | Up to 10 reference clips (9 on edit/extend), 45s combined |
| `audio_list` (reference) | — | Up to 10 clips (wav, mp3), 45s combined |
| `extra_params.enable_safety_checker` | — | Default on |

Each endpoint takes only some of these inputs. tarash checks each request against the endpoint in `model`: setting a field, or an `image_list`, `video_list` or `audio_list` type, that the endpoint does not take raises `ValidationError` before fal is called. `extra_params` are sent as given and not checked.

| Endpoint | Takes, besides `prompt`, `resolution`, `generate_audio` |
|---|---|
| `text-to-video` | `duration_seconds`, `aspect_ratio` |
| `image-to-video` | `duration_seconds`, `aspect_ratio`, `image_list` first_frame and last_frame |
| `reference-to-video` | `duration_seconds`, `aspect_ratio`, `image_list` reference, `video_list` reference, `audio_list` reference |
| `edit-video` | `video` (required), `image_list` reference, `video_list` reference, `audio_list` reference |
| `extend-video` | `video` (required), `duration_seconds`, `video_list` reference |

---
