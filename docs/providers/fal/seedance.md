# Seedance (via Fal.ai)

ByteDance Seedance v1, v1.5, v2.0 and v2.5 models hosted on Fal.ai.

## Quick Example

```python
from tarash.tarash_gateway import generate_video
from tarash.tarash_gateway.models import VideoGenerationConfig, VideoGenerationRequest

config = VideoGenerationConfig(
    provider="fal",
    model="bytedance/seedance-2.0/text-to-video",
    api_key="YOUR_FAL_KEY",
)

request = VideoGenerationRequest(
    prompt="A panda eating bamboo in a lush forest",
    duration_seconds=5,
)

response = generate_video(config, request)
print(response.video)
```

---

## Supported Models

| Model prefix | Duration | Image-to-Video | Notes |
|---|---|:---:|---|
| `fal-ai/bytedance/seedance` | `2s`–`12s` | ✅ | Seedance v1/v1.5; reference-to-video |
| `bytedance/seedance-2.0` | `4s`–`15s` | ✅ | Seedance v2.0; text-to-video and image-to-video |
| `bytedance/seedance-2.5/` | `4s`–`30s` | ✅ | Seedance v2.5; base, `flash/` and `us/` tiers; text, image and reference-to-video |

---

## Parameters

### Seedance v2.5 (`bytedance/seedance-2.5/*`)

| Parameter | Required | Notes |
|---|:---:|---|
| `prompt` | ✅ | Refer to references as `@Image1`, `@Video1`, `@Audio1` |
| `duration_seconds` | — | `4`–`30` seconds; pass `extra_params={"duration": "auto"}` to let the model choose |
| `resolution` | — | `480p`, `720p`, `1080p`, `4k` (`flash/`: `480p`, `720p`) |
| `aspect_ratio` | — | `16:9`, `9:16`, `1:1`, `4:3`, `21:9`; `3:4` or `auto` via `extra_params` |
| `generate_audio` | — | Default on |
| `seed` | — | Reference-to-video only |
| `image_list` (first_frame / last_frame) | — | Image-to-video start and end frame |
| `image_list` (reference) | — | Reference-to-video, up to 30 images |
| `video_list` (reference) | — | Reference-to-video, up to 10 videos, 30s combined |
| `audio_list` (reference) | — | Reference-to-video, up to 10 clips (mp3, wav) |
| `extra_params.task` | — | `reference`, `editing`, `extension` or `auto` |
| `extra_params.draft` | — | Cheap 480p preview that returns a `draft_id` |
| `extra_params.codec`, `bitrate_mode`, `output_format` | — | Output file: `H264`/`H265`, `standard`/`high`, `mp4`/`mov` |
| `extra_params.return_last_frame` | — | Also return the last frame as an image |

Each endpoint takes only some of these inputs. tarash checks each request against the endpoint in `model`: setting a field, or an `image_list`, `video_list` or `audio_list` type, that the endpoint does not take raises `ValidationError` before fal is called. `extra_params` are sent as given and not checked.

| Endpoint (base, `flash/`, `us/`) | Takes, besides `prompt`, `duration_seconds`, `resolution`, `aspect_ratio`, `generate_audio` |
|---|---|
| `text-to-video` | nothing else |
| `image-to-video` | `image_list` first_frame (required) and last_frame |
| `reference-to-video` | `seed`, `image_list` reference, `video_list` reference, `audio_list` reference |

```python
request = VideoGenerationRequest(
    prompt="@Image1 dances to the beat of @Audio1, moving like @Video1",
    image_list=[{"image": "https://example.com/dancer.png", "type": "reference"}],
    video_list=[{"video": "https://example.com/moves.mp4", "type": "reference"}],
    audio_list=[{"audio": "https://example.com/beat.mp3", "type": "reference"}],
)
```

### Seedance v2.0 (`bytedance/seedance-2.0/*`)

| Parameter | Required | Notes |
|---|:---:|---|
| `prompt` | ✅ | |
| `duration_seconds` | — | `4`–`15` seconds |
| `resolution` | — | `480p`, `720p`, `1080p` |
| `aspect_ratio` | — | `16:9`, `9:16`, `1:1`, `21:9`, `4:3`, `3:4` |
| `generate_audio` | — | Synchronized audio generation |
| `seed` | — | |
| `image_list` (reference) | — | Starting frame for image-to-video |
| `image_list` (last_frame) | — | Ending frame for image-to-video |
| `extra_params.end_user_id` | — | User identifier |

### Seedance v1/v1.5 (`fal-ai/bytedance/seedance/*`)

| Parameter | Required | Notes |
|---|:---:|---|
| `prompt` | ✅ | |
| `duration_seconds` | — | `2`–`12` seconds |
| `image_list` (reference) | — | Image-to-video / reference-to-video |

---