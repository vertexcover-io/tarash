# Video Generation

Tarash Gateway provides a unified interface for text-to-video, image-to-video, and video-to-video
generation across Fal.ai, OpenAI, Google, Runway, Replicate, and Azure OpenAI — using a
single `generate_video` call regardless of provider.

Pass a [`VideoGenerationConfig`](../api-reference/models.md#videogenerationconfig) and a
[`VideoGenerationRequest`](../api-reference/models.md#videogenerationrequest) to
[`generate_video()`](../api-reference/gateway.md).

## Text to Video

Pass a prompt and config to generate a video from text.

```python
from tarash.tarash_gateway import generate_video
from tarash.tarash_gateway.models import VideoGenerationConfig, VideoGenerationRequest

config = VideoGenerationConfig(
    provider="fal",
    model="fal-ai/veo3.1",
    api_key="YOUR_FAL_KEY",
)
request = VideoGenerationRequest(
    prompt="A golden retriever running on a beach",
    duration_seconds=5,
    aspect_ratio="16:9",
)
response = generate_video(config, request)
print(response.video)
```

[Fal.ai Veo models →](../providers/fal/veo.md)

---

## Image to Video

Pass one or more images via `image_list` to animate a still into a video.

```python
from tarash.tarash_gateway import generate_video
from tarash.tarash_gateway.models import VideoGenerationConfig, VideoGenerationRequest, ImageType

config = VideoGenerationConfig(
    provider="fal",
    model="fal-ai/kling-video/v2.6/pro/image-to-video",
    api_key="YOUR_FAL_KEY",
)
request = VideoGenerationRequest(
    prompt="The dog shakes water off its fur",
    duration_seconds=5,
    aspect_ratio="16:9",
    image_list=[{"image": "https://example.com/dog.jpg", "type": "first_frame"}],
)
response = generate_video(config, request)
print(response.video)
```

[Fal.ai Kling models →](../providers/fal/kling.md)

---

## Video to Video

Pass the source video via the `video` field to edit or transform an existing clip.

```python
from tarash.tarash_gateway import generate_video
from tarash.tarash_gateway.models import VideoGenerationConfig, VideoGenerationRequest

config = VideoGenerationConfig(
    provider="runway",
    model="aleph",
    api_key="YOUR_RUNWAY_KEY",
)
request = VideoGenerationRequest(
    prompt="Make the scene look like it was filmed at golden hour",
    video="https://example.com/source.mp4",
)
response = generate_video(config, request)
print(response.video)
```

[Runway models →](../providers/runway.md)

---

## Reference Videos and Audio

Some models take reference clips beside reference images. Pass them in `video_list` and `audio_list`; each item has a `type`, like `image_list`. Keep `video` for the one clip you edit or extend.

An audio item of type `soundtrack` replaces the generated audio. Only H3 Max (`minimax/h3-max/*`) takes one; the other new fal models raise `ValidationError` rather than drop it.

```python
config = VideoGenerationConfig(
    provider="fal",
    model="bytedance/seedance-2.5/reference-to-video",
    api_key="YOUR_FAL_KEY",
)
request = VideoGenerationRequest(
    prompt="@Image1 dances to @Audio1, moving like @Video1",
    image_list=[{"image": "https://example.com/dancer.png", "type": "reference"}],
    video_list=[{"video": "https://example.com/moves.mp4", "type": "reference"}],
    audio_list=[{"audio": "https://example.com/beat.mp3", "type": "reference"}],
)
response = generate_video(config, request)
```

[Fal.ai Seedance models →](../providers/fal/seedance.md)

---

## Keyframes

A keyframe is a picture the video must show at a set moment; the model draws the motion between them. Add it to `image_list` with type `keyframe` and `time_seconds`. Write it the same way for every model that takes keyframes: tarash converts it to each model's own shape. Most models that do not take keyframes ignore them; on fal's Seedance 2.5, HappyWan, FLUX 3 Max, Kling 4.0 and H3 Max endpoints, an input the endpoint does not take raises `ValidationError` instead, as each provider page lists.

```python
request = VideoGenerationRequest(
    prompt="A ball flies from left to right in a high arc",
    duration_seconds=6,
    image_list=[
        {"image": "https://example.com/left.png", "type": "first_frame"},
        {"image": "https://example.com/top.png", "type": "keyframe", "time_seconds": 3},
        {"image": "https://example.com/right.png", "type": "last_frame"},
    ],
)
```

H3 Max takes a keyframe only on reference-to-video, and that endpoint also needs at least one `reference` item in `image_list`, `video_list` or `audio_list`.

[FLUX 3 Max →](../providers/fal/flux-3-max.md) · [Kling 4.0 →](../providers/fal/kling.md) · [H3 Max →](../providers/fal/minimax.md)
