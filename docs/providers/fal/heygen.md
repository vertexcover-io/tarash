# HeyGen Lipsync (via Fal.ai)

HeyGen v3 lipsync replaces the speech in a video with new audio and re-syncs the speaker's lips to it.

## Quick Example

```python
from tarash.tarash_gateway import generate_video
from tarash.tarash_gateway.models import VideoGenerationConfig, VideoGenerationRequest

config = VideoGenerationConfig(
    provider="fal",
    model="fal-ai/heygen/v3/lipsync/precision",
    api_key="YOUR_FAL_KEY",
)

request = VideoGenerationRequest(
    prompt="lipsync",  # Required by interface but unused by model
    video="https://example.com/input-video.mp4",
    extra_params={
        "audio_url": "https://example.com/input-audio.mp3",
        "enable_dynamic_duration": True,
    },
)

response = generate_video(config, request)
print(response.video)
```

---

## Supported Models

| Model ID | Cost | Notes |
|---|---|---|
| `fal-ai/heygen/v3/lipsync/precision` | $0.10/s | Higher quality |
| `fal-ai/heygen/v3/lipsync/speed` | $0.05/s | Faster, cheaper |

---

## Parameters

| Parameter | Field | Required | Notes |
|---|---|:---:|---|
| `video` | `video` | ✅ | Source video URL, 120 fps or lower; must have an audio track |
| `audio_url` | `extra_params` | ✅ | Replacement audio URL |
| `title` | `extra_params` | — | Job title |
| `enable_caption` | `extra_params` | — | Default `false`; the caption file comes back only in `raw_response` |
| `enable_dynamic_duration` | `extra_params` | — | Default `true` |
| `disable_music_track` | `extra_params` | — | Default `false` |
| `enable_speech_enhancement` | `extra_params` | — | Default `false` |
| `start_time` / `end_time` | `extra_params` | — | Partial lipsync window, in seconds |

When the audio is shorter than the video, set `start_time` / `end_time` to a window no longer than the audio, or fal rejects the request.
