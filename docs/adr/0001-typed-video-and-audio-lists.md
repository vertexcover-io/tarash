---
status: active
date: 2026-12-14
source: yok run fal-video-models-batch (design decision D1)
tags: [video-request-model, field-mappers, fal-provider]
---

# Reference videos and audio are typed `video_list` / `audio_list` on the video request, not `extra_params`

## Context and Problem Statement

New fal video models (Seedance 2.5, HappyWan, Kling 4.0, H3 Max) take reference videos, reference audio and custom soundtracks, each under a different fal field name. `VideoGenerationRequest` had only `image_list` and a single `video`, so these inputs had no typed home.

## Considered Options

- Typed `video_list` (items `{video, type}`) and `audio_list` (items `{audio, type}`), shaped like `image_list`'s `{image, type}` and mapped per model by list mappers in `providers/field_mappers.py`
- Raw `extra_params` in each model's own shape, as Wan passes `video_urls` / `audio_url` today

## Decision Outcome

Chosen: typed `video_list` / `audio_list`, because callers then write references the same way for every model and each model's mapper owns its fal field names, exactly as `image_list` already does for images; `extra_params` would make every caller learn each model's field names. `video` stays the one clip to edit or extend; an audio item's `type` is `reference` or `soundtrack` (a soundtrack replaces the generated audio).

## Consequences

New models that take reference videos or audio map them from `video_list` / `audio_list` rather than adding per-model `extra_params` keys. The older Wan and lipsync `extra_params` keys still work and were not migrated.
