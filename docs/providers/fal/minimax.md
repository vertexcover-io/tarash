# Minimax (via Fal.ai)

Hailuo series and H3 Max (fal Research, built on MiniMax H3) video models hosted on Fal.ai.

## Quick Example

```python
from tarash.tarash_gateway import generate_video
from tarash.tarash_gateway.models import VideoGenerationConfig, VideoGenerationRequest

config = VideoGenerationConfig(
    provider="fal",
    model="fal-ai/minimax",
    api_key="YOUR_FAL_KEY",
)

request = VideoGenerationRequest(
    prompt="A sunrise over mountain peaks, cinematic",
    duration_seconds=6,
)

response = generate_video(config, request)
print(response.video)
```

---

## Supported Models

| Model prefix | Duration | Image-to-Video | Notes |
|---|---|:---:|---|
| `fal-ai/minimax` | `6s`, `10s` | ✅ | Hailuo series; `prompt_optimizer` support |
| `minimax/h3-max/` | `1`–`15` | ✅ | H3 Max: text, image and reference-to-video; middle keyframe; custom soundtrack |

---

## Parameters

| Parameter | Required | Notes |
|---|:---:|---|
| `prompt` | ✅ | |
| `duration_seconds` | — | `6` or `10` |
| `image_list` (reference) | — | Image-to-video |
| `enhance_prompt` | — | Mapped to `prompt_optimizer` |

### H3 Max (`minimax/h3-max/*`)

| Parameter | Required | Notes |
|---|:---:|---|
| `prompt` | ✅ | |
| `duration_seconds` | — | `1`–`15` |
| `resolution` | — | `480p`, `1080p`; `768P` (the default) via `extra_params` |
| `aspect_ratio` | — | Text and reference-to-video; not on image-to-video, which follows the image |
| `seed` | — | |
| `image_list` (first_frame / last_frame) | — | Start and end frame |
| `image_list` (keyframe + `time_seconds`) | — | One middle frame (reference-to-video, needs start and end frame plus at least one reference image, video or audio, 480P or 768P) |
| `image_list` (reference) | — | Reference-to-video, up to 9 images |
| `video_list` / `audio_list` (reference) | — | Reference-to-video, up to 3 each, 15s combined; 12 reference files in all |
| `audio_list` (soundtrack) | — | One clip, at least 2s, that replaces the generated sound |
| `extra_params.prompt_expansion_mode` | — | `disabled`, `balanced` (default) or `quality` |

Each endpoint takes only some of these inputs. H3 Max always generates audio, so `generate_audio` raises on every endpoint. tarash checks each request against the endpoint in `model`: setting a field, or an `image_list`, `video_list` or `audio_list` type, that the endpoint does not take raises `ValidationError` before fal is called. `extra_params` are sent as given and not checked.

| Endpoint | Takes, besides `prompt`, `duration_seconds`, `resolution`, `seed`, `audio_list` soundtrack |
|---|---|
| `text-to-video` | `aspect_ratio` |
| `image-to-video` | `image_list` first_frame and last_frame |
| `reference-to-video` | `aspect_ratio`, `image_list` first_frame, last_frame, keyframe and reference, `video_list` reference, `audio_list` reference. Needs at least one `image_list`, `video_list` or `audio_list` reference: fal refuses a request with only frames and a keyframe |

---

## Prompt Optimizer

```python
# Enable prompt optimizer
request = VideoGenerationRequest(
    prompt="A serene ocean at dusk",
    duration_seconds=6,
    enhance_prompt=True,        # mapped to prompt_optimizer
)

# Or pass directly via extra_params
request = VideoGenerationRequest(
    prompt="A serene ocean at dusk",
    duration_seconds=6,
    extra_params={"prompt_optimizer": True},
)
```

---