# Kling (via Fal.ai)

Kuaishou's Kling v2.6, o1, v3, o3 and 4.0 models hosted on Fal.ai.

## Quick Example

```python
from tarash.tarash_gateway import generate_video
from tarash.tarash_gateway.models import VideoGenerationConfig, VideoGenerationRequest

config = VideoGenerationConfig(
    provider="fal",
    model="fal-ai/kling-video/v2.6",
    api_key="YOUR_FAL_KEY",
)

request = VideoGenerationRequest(
    prompt="A cat playing piano in a jazz club",
    duration_seconds=5,
    aspect_ratio="16:9",
)

response = generate_video(config, request)
print(response.video)
```

---

## Supported Models

| Model prefix | Duration | Image-to-Video | Notes |
|---|---|:---:|---|
| `fal-ai/kling-video/v2.6` | `5s`, `10s` | ✅ | Motion control, `cfg_scale`, last-frame pinning |
| `fal-ai/kling-video/o1` | `5s`, `10s` | ✅ | Reference-to-video, video edit, start/end frame |
| `fal-ai/kling-video/v3` | `3`–`15` | ✅ | Pro/Standard/4K tiers, multi-prompt, audio generation |
| `fal-ai/kling-video/o3/` | `3`–`15` | ✅ | Pro/Standard tiers, reference-to-video, audio generation |
| `kling/v4/` | `3`–`30` | ✅ | Kling 4.0: text, image, reference-to-video and edit; keyframes; always with audio |
| `fal-ai/kling-video/v4/` | `3`–`30` | ✅ | Same Kling 4.0 image, reference and edit endpoints under fal's alias prefix |

---

## Parameters

| Parameter | Required | Notes |
|---|:---:|---|
| `prompt` | ✅ | |
| `duration_seconds` | — | `5` or `10` |
| `image_list` (reference) | — | Image-to-video (kling-o1) |
| `image_list` (first_frame) | — | First frame pinning (kling-o1) |
| `image_list` (last_frame) | — | Last frame pinning (kling-v2.6, kling-o1) |
| `negative_prompt` | — | kling-v2.6 only |
| `generate_audio` | — | kling-v2.6 only |

### Kling 4.0 (`kling/v4/*`)

| Parameter | Required | Notes |
|---|:---:|---|
| `prompt` | ✅ | Refer to inputs as `@Image1`, `@Video1`, `@Element1`, `@Voice1` |
| `duration_seconds` | — | `3`–`30`; edit defaults to the source length |
| `resolution` | — | `720p`, `1080p` (default), `4k` |
| `aspect_ratio` | — | Not on image-to-video; `auto` or `3:4` via `extra_params` |
| `image_list` (first_frame / last_frame) | ✅ image-to-video start frame | Start and end frame |
| `image_list` (keyframe) | — | Up to 8 in-between frames, sent in time order as `middle_image_urls` |
| `image_list` (reference) | — | Up to 10 reference images |
| `video` | ✅ edit | Source clip (`@Video1`) |
| `video_list` (reference) | — | Reference clips, 30s combined |
| `extra_params.multi_prompt` | — | List of `{prompt, duration}` shots; replaces `prompt` |
| `extra_params.elements`, `voice_ids` | — | Characters or objects (max 7) and voices (max 3) |
| `extra_params.keep_audio` | — | Keep the input video's audio |
| `extra_params.hdr` | — | HDR output at 1080p or 4k, billed extra |

Each endpoint takes only some of these inputs. Kling 4.0 always generates audio, so `generate_audio` raises on every endpoint. tarash checks each request against the endpoint in `model`: setting a field, or an `image_list`, `video_list` or `audio_list` type, that the endpoint does not take raises `ValidationError` before fal is called. `extra_params` are sent as given and not checked.

| Endpoint | Takes, besides `prompt`, `duration_seconds`, `resolution` |
|---|---|
| `text-to-video` | `aspect_ratio` |
| `image-to-video` | `image_list` first_frame (required), keyframe and last_frame |
| `reference-to-video` | `aspect_ratio`, `image_list` first_frame, keyframe, last_frame and reference, `video_list` reference |
| `video-to-video/edit` | everything reference-to-video takes, plus `video` (required) |

---

## Motion Control

```python
# Kling v2.6 motion control
request = VideoGenerationRequest(
    prompt="A dancer performing on stage",
    duration_seconds=5,
    extra_params={
        "cfg_scale": 0.5,
        "character_orientation": "front",
        "keep_original_sound": True,
    },
)

# Kling o1 reference-to-video elements
request = VideoGenerationRequest(
    prompt="The character walks through a park",
    extra_params={
        "elements": [{"frontal_image_url": "https://example.com/character.jpg"}]
    },
)
```

---