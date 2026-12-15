---
status: active
date: 2026-12-14
source: yok run fal-video-models-batch (design decision D2)
tags: [video-request-model, field-mappers, fal-provider]
---

# Keyframes are `image_list` items of type `keyframe` with `time_seconds`, converted per model

## Context and Problem Statement

FLUX 3 Max, Kling 4.0 and H3 Max each pin pictures to moments in the output video, in three different shapes: frame indexes at 24 fps, an ordered URL list with no times, and one middle image plus a time in seconds.

## Considered Options

- `keyframe` as an `image_list` type, with an optional `time_seconds`, converted by each model's mapper
- A separate keyframe list field on `VideoGenerationRequest`

## Decision Outcome

Chosen: `keyframe` as an `image_list` type, because a keyframe sits between the `first_frame` and `last_frame` that already live in `image_list`, so callers describe all pinned frames in one list. Times are in seconds rather than frame numbers because seconds do not depend on a model's frame rate; each mapper converts (FLUX: `round(time × 24)`; Kling: time order only; H3: exactly one keyframe).

## Consequences

Any code that takes "all images" from `image_list` must skip `keyframe` items (Sora and fal's generic fallback do); new keyframe models convert from the `keyframe` items instead of adding `extra_params` keys.
