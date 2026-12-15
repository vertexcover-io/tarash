# Tarash Gateway

**One API. Every AI video and image provider.**

```python
from tarash.tarash_gateway import generate_video
from tarash.tarash_gateway.models import VideoGenerationConfig, VideoGenerationRequest

config = VideoGenerationConfig(provider="fal", model="fal-ai/veo3.1/fast", api_key="YOUR_FAL_KEY")
request = VideoGenerationRequest(prompt="A cat playing piano, cinematic lighting")
response = generate_video(config, request)
print(response.video)  # → URL to generated video
```

Switch providers by changing two words:

```python
config = VideoGenerationConfig(provider="runway", model="gen4_turbo")
```

```bash
pip install tarash-gateway[fal]     # single provider
pip install tarash-gateway[all]     # every provider
```

[:fontawesome-solid-rocket: Get Started](getting-started/installation.md){ .md-button .md-button--primary }
[:fontawesome-brands-github: GitHub](https://github.com/vertexcover-io/tarash){ .md-button }
[:fontawesome-solid-book-open: Why We Built This](https://blog.vertexcover.io/unified-ai-video-gateway){ .md-button }

---

## Why Tarash Gateway

Sora, Veo3, Runway, Kling, Imagen — every provider ships a different API, different parameters, and different polling logic. Tarash Gateway handles the translation. You write one integration and it runs on all of them.

---

## Features

### Fallback chains

If a provider fails or rate-limits, Tarash Gateway automatically tries the next one in your chain:

```python
config = VideoGenerationConfig(
    provider="fal",
    model="fal-ai/veo3.1/fast",
    api_key="YOUR_FAL_KEY",
    fallback_configs=[
        VideoGenerationConfig(provider="replicate", model="google/veo-3.1", api_key="YOUR_REPLICATE_KEY"),
        VideoGenerationConfig(provider="openai", model="sora-2", api_key="YOUR_OPENAI_KEY"),
    ],
)
response = generate_video(config, request)
# Fal → Replicate → OpenAI — first success wins
```

[Fallback & Routing guide →](guides/fallback-and-routing.md)

### Mock provider

Test your full pipeline locally without hitting any API or spending credits:

```python
from tarash.tarash_gateway.mock import MockConfig

config = VideoGenerationConfig(
    provider="fal",
    model="fal-ai/veo3.1/fast",
    api_key="YOUR_FAL_KEY",
    mock=MockConfig(enabled=True),
)
response = generate_video(config, request)
print(response.is_mock)   # True — no real API call was made
```

[Mock Provider guide →](guides/mock.md)

### Progress callbacks

Track generation in real time with sync or async callbacks:

```python
def on_progress(update):
    print(f"[{update.status}] {update.progress_percent}%")

response = generate_video(config, request, on_progress=on_progress)
```

### Raw response access

Every response keeps the original provider JSON — useful for debugging or reading provider-specific fields not in the standard interface:

```python
response = generate_video(config, request)
print(response.raw_response)       # original provider JSON, unmodified
```

### Sync + async

Every call has both a sync and async variant:

```python
response = generate_video(config, request)            # sync
response = await generate_video_async(config, request)  # async
```


---

## Providers

### Video Generation

<div class="provider-table" markdown="1">

| Model | Variants | Provider(s) |
|---|---|---|
| **Veo 3** | `fal-ai/veo3`<br>`fal-ai/veo3.1/fast`<br>`fal-ai/veo3.1/fast/image-to-video`<br>`fal-ai/veo3.1/fast/first-last-frame-to-video`<br>`fal-ai/veo3.1/fast/extend-video`<br>`veo-3.0-generate-001` (Google)<br>`veo-3.0-generate-preview` (Google)<br>`google/veo-3` (Replicate)<br>`google/veo-3.1` (Replicate) | [Fal.ai](providers/fal/index.md) · [Google](providers/google.md) · [Replicate](providers/replicate.md) |
| **Kling** | `fal-ai/kling-video/v2.6`<br>`fal-ai/kling-video/v2.6/standard/motion-control`<br>`fal-ai/kling-video/v3/pro/text-to-video`<br>`fal-ai/kling-video/v3/pro/image-to-video`<br>`fal-ai/kling-video/v3/standard/text-to-video`<br>`fal-ai/kling-video/v3/standard/image-to-video`<br>`fal-ai/kling-video/v3/4k/text-to-video`<br>`fal-ai/kling-video/v3/4k/image-to-video`<br>`fal-ai/kling-video/o1/image-to-video`<br>`fal-ai/kling-video/o1/standard/reference-to-video`<br>`fal-ai/kling-video/o1/standard/video-to-video/edit`<br>`fal-ai/kling-video/o1/standard/video-to-video/reference`<br>`fal-ai/kling-video/o3/pro/text-to-video`<br>`fal-ai/kling-video/o3/pro/image-to-video`<br>`fal-ai/kling-video/o3/standard/reference-to-video`<br>`kling/v4/text-to-video`<br>`kling/v4/image-to-video`<br>`kling/v4/reference-to-video`<br>`kling/v4/video-to-video/edit`<br>`kwaivgi/kling-v2.1` (Replicate) | [Fal.ai](providers/fal/index.md) · [Replicate](providers/replicate.md) |
| **Sora** | `sora-2`<br>`sora-2-pro`<br>`fal-ai/sora-2/text-to-video`<br>`fal-ai/sora-2/image-to-video` | [OpenAI](providers/openai.md) · [Fal.ai](providers/fal/index.md) |
| **Minimax** | `fal-ai/minimax/video-01`<br>`fal-ai/minimax/hailuo-02-fast/image-to-video`<br>`minimax/h3-max/text-to-video`<br>`minimax/h3-max/image-to-video`<br>`minimax/h3-max/reference-to-video`<br>`minimax/video-01` (Replicate) | [Fal.ai](providers/fal/index.md) · [Replicate](providers/replicate.md) |
| **WAN** | `fal-ai/wan-25-preview/text-to-video`<br>`fal-ai/wan-25-preview/image-to-video`<br>`fal-ai/wan/v2.2-14b/animate/move`<br>`fal-ai/wan/v2.2-a14b/image-to-video`<br>`fal-ai/wan/v2.2-a14b/image-to-video/lora`<br>`fal-ai/wan/v2.2-a14b/text-to-video/lora`<br>`fal-ai/wan/v2.2-a14b/video-to-video`<br>`alibaba/happy-wan/text-to-video`<br>`alibaba/happy-wan/image-to-video`<br>`alibaba/happy-wan/reference-to-video`<br>`alibaba/happy-wan/edit-video`<br>`alibaba/happy-wan/extend-video`<br>| [Fal.ai](providers/fal/index.md) · [Replicate](providers/replicate.md) |
| **Seedance** | `fal-ai/bytedance/seedance/v1.5/pro/text-to-video`<br>`fal-ai/bytedance/seedance/v1/pro/image-to-video`<br>`fal-ai/bytedance/seedance/v1/lite/reference-to-video`<br>`bytedance/seedance-2.0/text-to-video`<br>`bytedance/seedance-2.0/image-to-video`<br>`bytedance/seedance-2.5/text-to-video`<br>`bytedance/seedance-2.5/image-to-video`<br>`bytedance/seedance-2.5/reference-to-video`<br>`bytedance/seedance-2.5/flash/text-to-video`<br>`bytedance/seedance-2.5/flash/image-to-video`<br>`bytedance/seedance-2.5/flash/reference-to-video` | [Fal.ai](providers/fal/index.md) |
| **FLUX 3 Max** | `blackforestlabs/flux-3-max/text-to-video`<br>`blackforestlabs/flux-3-max/image-to-video`<br>`blackforestlabs/flux-3-max/keyframes-to-video` | [Fal.ai](providers/fal/index.md) |
| **Pixverse** | `fal-ai/pixverse/v5.5/text-to-video`<br>`fal-ai/pixverse/v5.5/image-to-video`<br>`fal-ai/pixverse/v5/text-to-video`<br>`fal-ai/pixverse/lipsync` | [Fal.ai](providers/fal/index.md) |
| **OmniHuman** | `fal-ai/bytedance/omnihuman/v1.5`<br>`fal-ai/bytedance/omnihuman` | [Fal.ai](providers/fal/index.md) |
| **Kling Lip Sync** | `kwaivgi/kling-lip-sync` (Replicate) | [Replicate](providers/replicate.md) |
| **Sync Lipsync** | `fal-ai/sync-lipsync/v2/pro`<br>`fal-ai/sync-lipsync/v2`<br>`fal-ai/sync-lipsync` | [Fal.ai](providers/fal/index.md) |
| **Runway** | `gen4_turbo`<br>`gen4_aleph`<br>`veo3.1`<br>`veo3.1_fast` | [Runway](providers/runway.md) |
| **Grok Imagine** | `grok-imagine-video` | [xAI](providers/xai.md) |

</div>

### Image Generation

<div class="provider-table" markdown="1">

| Model | Variants | Provider(s) |
|---|---|---|
| **DALL-E** | `dall-e-3`<br>`dall-e-2` | [OpenAI](providers/openai.md) |
| **GPT Image** | `gpt-image-1.5` | [OpenAI](providers/openai.md) |
| **Imagen 3** | `imagen-3.0-generate-001`<br>`imagen-3.0-generate-002`<br>`imagen-3.0-fast-generate-001` | [Google](providers/google.md) |
| **Gemini Image** | `gemini-2.5-flash-image-preview`<br>`gemini-3-pro-image-preview` | [Google](providers/google.md) |
| **Flux** | `fal-ai/flux/dev`<br>`fal-ai/flux/schnell`<br>`fal-ai/flux-2`<br>`fal-ai/flux-2/pro`<br>`fal-ai/flux-2/dev`<br>`fal-ai/flux-2/flex` | [Fal.ai](providers/fal/index.md) |
| **Stable Diffusion** | `sd3.5-large`<br>`sd3.5-medium`<br>`sd3.5-large-turbo` | [Stability AI](providers/stability.md) |
| **Stable Image** | `stable-image-ultra`<br>`stable-image-core` | [Stability AI](providers/stability.md) |
| **Recraft** | `fal-ai/recraft-v3`<br>`fal-ai/recraft` | [Fal.ai](providers/fal/index.md) |
| **Ideogram** | `fal-ai/ideogram` | [Fal.ai](providers/fal/index.md) |
| **Z-Image Turbo** | `fal-ai/z-image/turbo` | [Fal.ai](providers/fal/index.md) |
| **Reve** | `fal-ai/reve/text-to-image`<br>`fal-ai/reve/edit`<br>`fal-ai/reve/remix` | [Fal.ai](providers/fal/index.md) |
| **Grok Imagine** | `xai/grok-imagine-image`<br>`xai/grok-imagine-image/edit` | [Fal.ai](providers/fal/index.md) |
| **Grok Imagine (native)** | `grok-imagine-image`<br>`grok-2-image` | [xAI](providers/xai.md) |
| **Seedream** | `fal-ai/bytedance/seedream/v5/lite/text-to-image`<br>`fal-ai/bytedance/seedream/v5/lite/edit` | [Fal.ai](providers/fal/index.md) |
| **Nano Banana 2** | `fal-ai/nano-banana-2`<br>`fal-ai/nano-banana-2/edit` | [Fal.ai](providers/fal/index.md) |
| **GPT Image 2** | `openai/gpt-image-2/edit`<br>`gpt-image-2` | [Fal.ai](providers/fal/index.md), [OpenAI](providers/openai.md) |

</div>

### Audio Generation (TTS)

<div class="provider-table" markdown="1">

| Model | Variants | Provider(s) |
|---|---|---|
| **MiniMax Speech** | `fal-ai/minimax/speech-2.8-hd`<br>`fal-ai/minimax/speech-2.8-turbo`<br>`fal-ai/minimax/speech-2.6-hd`<br>`fal-ai/minimax/speech-2.6-turbo` | [Fal.ai](providers/fal/index.md) |
| **ElevenLabs** | `eleven_multilingual_v2`<br>`eleven_flash_v2_5`<br>`eleven_turbo_v2_5` | [ElevenLabs](providers/elevenlabs.md) |
| **Qwen 3 TTS** | `fal-ai/qwen-3-tts` | [Fal.ai](providers/fal/index.md) |
| **Cartesia** | `sonic-3`<br>`sonic-turbo` | [Cartesia](providers/cartesia.md) |
| **Sarvam AI** | `bulbul:v2`<br>`bulbul:v3` | [Sarvam](providers/sarvam.md) |
| **Hume AI** | `octave-2`<br>`octave-1` | [Hume](providers/hume.md) |

</div>