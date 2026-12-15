# HeyGen (via Fal.ai)

HeyGen on fal covers two jobs: [Lipsync](#lipsync) re-syncs a speaker's lips to new audio, and [Translate](#translate) dubs a video into another language.

## Lipsync

HeyGen v3 lipsync replaces the speech in a video with new audio and re-syncs the speaker's lips to it.

### Quick Example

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

### Supported Models

| Model ID | Cost | Notes |
|---|---|---|
| `fal-ai/heygen/v3/lipsync/precision` | $0.10/s | Higher quality |
| `fal-ai/heygen/v3/lipsync/speed` | $0.05/s | Faster, cheaper |

---

### Parameters

| Parameter | Field | Required | Notes |
|---|---|:---:|---|
| `video` | `video` | ✅ | Source video URL, 120 fps or lower; must have an audio track |
| `audio_url` | `extra_params` | ✅ | Replacement audio URL |
| `title` | `extra_params` | — | Job title |
| `enable_caption` | `extra_params` | — | Default `false`; when HeyGen returns a caption file, its URL is in `response.caption_url` |
| `enable_dynamic_duration` | `extra_params` | — | Default `true` |
| `disable_music_track` | `extra_params` | — | Default `false` |
| `enable_speech_enhancement` | `extra_params` | — | Default `false` |
| `start_time` / `end_time` | `extra_params` | — | Partial lipsync window, in seconds |

When the audio is shorter than the video, set `start_time` / `end_time` to a window no longer than the audio, or fal rejects the request.

---

## Translate

HeyGen Translate dubs the speech in a video into another language. It returns the translated video and, when asked, an SRT caption file.

### Quick Example

```python
from tarash.tarash_gateway import generate_video
from tarash.tarash_gateway.models import VideoGenerationConfig, VideoGenerationRequest

config = VideoGenerationConfig(
    provider="fal",
    model="fal-ai/heygen/v2/translate/speed",
    api_key="YOUR_FAL_KEY",
)

request = VideoGenerationRequest(
    prompt="translate",  # Required by interface but unused by model
    video="https://example.com/input-video.mp4",
    extra_params={
        "output_language": "Spanish",
        "enable_caption": True,
    },
)

response = generate_video(config, request)
print(response.video)
print(response.caption_url)  # SRT file URL, or None when enable_caption is false
```

---

### Supported Models

| Model | Cost | Notes |
|---|---|---|
| `fal-ai/heygen/v2/translate/precision` | $0.10 per output second | Higher quality |
| `fal-ai/heygen/v2/translate/speed` | $0.05 per output second | Faster |

Both models take the same parameters.

---

### Parameters

| Parameter | Field | Required | Notes |
|---|---|:---:|---|
| `video` | `video` | ✅ | Input video URL. Up to 8 minutes, 120 fps or lower |
| `output_language` | `extra_params` | ✅ | Target language. One of the values in [Output languages](#output-languages) |
| `translate_audio_only` | `extra_params` | — | Translate the voice track only and leave faces unchanged. Default `false` |
| `speaker_num` | `extra_params` | — | Number of speakers in the video |
| `enable_dynamic_duration` | `extra_params` | — | Let the output length change to fit the target language's speaking rate. Default `true` |
| `brand_glossary_id` | `extra_params` | — | HeyGen brand glossary ID for custom term translations |
| `srt_url` | `extra_params` | — | URL of a custom SRT subtitle file |
| `srt_role` | `extra_params` | — | `input` or `output`: whether `srt_url` describes the source or the translated video |
| `enable_caption` | `extra_params` | — | Return an SRT caption file in `response.caption_url`. Default `false` |

`prompt` is required by `VideoGenerationRequest` but is not sent to HeyGen. Pass any placeholder.

Tarash does not check `output_language`. An unknown value is rejected by fal and raised as `ValidationError`.

---

### Output languages

- `English`
- `Spanish`
- `French`
- `Hindi`
- `Italian`
- `German`
- `Polish`
- `Portuguese`
- `Chinese`
- `Japanese`
- `Dutch`
- `Turkish`
- `Korean`
- `Danish`
- `Arabic`
- `Romanian`
- `Mandarin`
- `Filipino`
- `Swedish`
- `Indonesian`
- `Ukrainian`
- `Greek`
- `Czech`
- `Bulgarian`
- `Malay`
- `Slovak`
- `Croatian`
- `Tamil`
- `Finnish`
- `Russian`
- `Afrikaans (South Africa)`
- `Albanian (Albania)`
- `Amharic (Ethiopia)`
- `Arabic (Algeria)`
- `Arabic (Bahrain)`
- `Arabic (Egypt)`
- `Arabic (Iraq)`
- `Arabic (Jordan)`
- `Arabic (Kuwait)`
- `Arabic (Lebanon)`
- `Arabic (Libya)`
- `Arabic (Morocco)`
- `Arabic (Oman)`
- `Arabic (Qatar)`
- `Arabic (Saudi Arabia)`
- `Arabic (Syria)`
- `Arabic (Tunisia)`
- `Arabic (United Arab Emirates)`
- `Arabic (Yemen)`
- `Armenian (Armenia)`
- `Azerbaijani (Latin, Azerbaijan)`
- `Bangla (Bangladesh)`
- `Basque`
- `Bengali (India)`
- `Bosnian (Bosnia and Herzegovina)`
- `Bulgarian (Bulgaria)`
- `Burmese (Myanmar)`
- `Catalan`
- `Chinese (Cantonese, Traditional)`
- `Chinese (Jilu Mandarin, Simplified)`
- `Chinese (Mandarin, Simplified)`
- `Chinese (Northeastern Mandarin, Simplified)`
- `Chinese (Southwestern Mandarin, Simplified)`
- `Chinese (Taiwanese Mandarin, Traditional)`
- `Chinese (Wu, Simplified)`
- `Chinese (Zhongyuan Mandarin Henan, Simplified)`
- `Chinese (Zhongyuan Mandarin Shaanxi, Simplified)`
- `Croatian (Croatia)`
- `Czech (Czechia)`
- `Danish (Denmark)`
- `Dutch (Belgium)`
- `Dutch (Netherlands)`
- `English (Australia)`
- `English (Canada)`
- `English (Hong Kong SAR)`
- `English (India)`
- `English (Ireland)`
- `English (Kenya)`
- `English (New Zealand)`
- `English (Nigeria)`
- `English (Philippines)`
- `English (Singapore)`
- `English (South Africa)`
- `English (Tanzania)`
- `English (UK)`
- `English (United States)`
- `Estonian (Estonia)`
- `Filipino (Philippines)`
- `Finnish (Finland)`
- `French (Belgium)`
- `French (Canada)`
- `French (France)`
- `French (Switzerland)`
- `Galician`
- `Georgian (Georgia)`
- `German (Austria)`
- `German (Germany)`
- `German (Switzerland)`
- `Greek (Greece)`
- `Gujarati (India)`
- `Hebrew (Israel)`
- `Hindi (India)`
- `Hungarian (Hungary)`
- `Icelandic (Iceland)`
- `Indonesian (Indonesia)`
- `Irish (Ireland)`
- `Italian (Italy)`
- `Japanese (Japan)`
- `Javanese (Latin, Indonesia)`
- `Kannada (India)`
- `Kazakh (Kazakhstan)`
- `Khmer (Cambodia)`
- `Korean (Korea)`
- `Lao (Laos)`
- `Latvian (Latvia)`
- `Lithuanian (Lithuania)`
- `Macedonian (North Macedonia)`
- `Malay (Malaysia)`
- `Malayalam (India)`
- `Maltese (Malta)`
- `Marathi (India)`
- `Mongolian (Mongolia)`
- `Nepali (Nepal)`
- `Norwegian Bokmål (Norway)`
- `Pashto (Afghanistan)`
- `Persian (Iran)`
- `Polish (Poland)`
- `Portuguese (Brazil)`
- `Portuguese (Portugal)`
- `Romanian (Romania)`
- `Russian (Russia)`
- `Serbian (Latin, Serbia)`
- `Sinhala (Sri Lanka)`
- `Slovak (Slovakia)`
- `Slovenian (Slovenia)`
- `Somali (Somalia)`
- `Spanish (Argentina)`
- `Spanish (Bolivia)`
- `Spanish (Chile)`
- `Spanish (Colombia)`
- `Spanish (Costa Rica)`
- `Spanish (Cuba)`
- `Spanish (Dominican Republic)`
- `Spanish (Ecuador)`
- `Spanish (El Salvador)`
- `Spanish (Equatorial Guinea)`
- `Spanish (Guatemala)`
- `Spanish (Honduras)`
- `Spanish (Mexico)`
- `Spanish (Nicaragua)`
- `Spanish (Panama)`
- `Spanish (Paraguay)`
- `Spanish (Peru)`
- `Spanish (Puerto Rico)`
- `Spanish (Spain)`
- `Spanish (United States)`
- `Spanish (Uruguay)`
- `Spanish (Venezuela)`
- `Sundanese (Indonesia)`
- `Swahili (Kenya)`
- `Swahili (Tanzania)`
- `Swedish (Sweden)`
- `Tamil (India)`
- `Tamil (Malaysia)`
- `Tamil (Singapore)`
- `Tamil (Sri Lanka)`
- `Telugu (India)`
- `Thai (Thailand)`
- `Turkish (Türkiye)`
- `Ukrainian (Ukraine)`
- `Urdu (India)`
- `Urdu (Pakistan)`
- `Uzbek (Latin, Uzbekistan)`
- `Vietnamese (Vietnam)`
- `Welsh (United Kingdom)`
- `Zulu (South Africa)`
- `English - Your Accent`
- `English - American Accent`
