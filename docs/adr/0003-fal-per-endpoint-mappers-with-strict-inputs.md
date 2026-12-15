---
status: active
date: 2026-12-15
source: yok run fal-video-models-batch (review round 2, user decision on defects-1, defects-4, spec-3)
tags: [fal-provider, field-mappers]
---

# New fal families map per endpoint and reject any input the endpoint does not take

## Context and Problem Statement

Seedance 2.5, HappyWan, FLUX 3 Max, Kling 4.0 and H3 Max each serve several fal endpoints with different input schemas. One mapper per family had to guess the endpoint from the request's images, and sent or silently dropped fields some endpoints lack.

## Considered Options

- Per-endpoint mappers that raise `ValidationError` for an input the endpoint does not take
- Per-endpoint mappers that silently drop an input the endpoint does not take
- One mapper per family that guesses the endpoint from the request and drops what it thinks the endpoint lacks
- One mapper per family that sends every input and leaves fal to accept, ignore or reject it

## Decision Outcome

Chosen: per-endpoint mappers that raise, because the model ID already names the endpoint, so guessing can only be wrong (it dropped `aspect_ratio` on Kling reference-to-video and sent FLUX keyframes-to-video the image-to-video shape), and a silent drop bills the caller for a video that ignored a setting they asked for. Raising before the call also beats fal's late 422. An endpoint fal adds later falls back to its family prefix, which checks against everything any of the family's endpoints takes; `extra_params` stay unchecked.

## Consequences

Each new endpoint of these families needs its own `FAL_ENDPOINTS` entry in `providers/fal.py`.
A request valid on one endpoint can raise on a sibling endpoint; callers drop the field instead.
