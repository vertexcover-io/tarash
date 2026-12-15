# FLUX 3 Max (via Fal.ai)

Black Forest Labs' FLUX 3 Max video model hosted on Fal.ai. It generates at 720p and upscales to 1080p, 2K and 4K.

## Quick Example

```python
from tarash.tarash_gateway import generate_video
from tarash.tarash_gateway.models import VideoGenerationConfig, VideoGenerationRequest

config = VideoGenerationConfig(
    provider="fal",
    model="blackforestlabs/flux-3-max/keyframes-to-video",
    api_key="YOUR_FAL_KEY",
)

request = VideoGenerationRequest(
    prompt="A ball flies from left to right in a high arc",
    duration_seconds=6,
    image_list=[
        {"image": "https://example.com/left.png", "type": "first_frame"},
        {"image": "https://example.com/top.png", "type": "keyframe", "time_seconds": 3},
        {"image": "https://example.com/right.png", "type": "last_frame"},
    ],
)

response = generate_video(config, request)
print(response.video)
```

---

## Supported Models

| Model prefix | Duration | Image-to-Video | Notes |
|---|---|:---:|---|
| `blackforestlabs/flux-3-max/` | `5`–`20` | ✅ | text-to-video, image-to-video, keyframes-to-video |

---

## Parameters

| Parameter | Required | Notes |
|---|:---:|---|
| `prompt` | ✅ | |
| `duration_seconds` | — | `5`–`20` |
| `resolution` | — | `720p`, `1080p`, `4k`; `2K` via `extra_params` |
| `aspect_ratio` | — | `16:9`, `9:16`, `1:1`, `4:3`, `21:9`; `auto`, `2:1`, `3:4` via `extra_params` |
| `generate_audio` | — | Default on |
| `seed` | — | |
| `image_list` (first_frame / last_frame) | — | Start and end frame |
| `image_list` (keyframe + `time_seconds`) | — | Keyframes-to-video only; up to 10 frames in all, with the start and end frame |
| `extra_params.reasoning_level` | — | `low` or `high` (default): how much the model expands the prompt |

Each endpoint takes only some of these inputs. tarash checks each request against the endpoint in `model`: setting a field, or an `image_list`, `video_list` or `audio_list` type, that the endpoint does not take raises `ValidationError` before fal is called. `extra_params` are sent as given and not checked.

| Endpoint | Takes, besides `prompt`, `duration_seconds`, `resolution`, `aspect_ratio`, `generate_audio`, `seed` |
|---|---|
| `text-to-video` | nothing else |
| `image-to-video` | `image_list` first_frame (required, sent as `image_url`) and last_frame (`end_image_url`) |
| `keyframes-to-video` | `image_list` first_frame, keyframe and last_frame, all sent as `keyframes`: the first frame at index 0, the last at `duration × 24` |
