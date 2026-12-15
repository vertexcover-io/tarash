# Architecture Decision Records

- [0001 Reference videos and audio are typed video_list / audio_list on the video request](0001-typed-video-and-audio-lists.md) · active · 2026-12-14 · video-request-model, field-mappers, fal-provider · map reference videos/audio from video_list/audio_list, not per-model extra_params
- [0002 Keyframes are image_list items of type keyframe with time_seconds](0002-keyframes-as-image-list-type.md) · active · 2026-12-14 · video-request-model, field-mappers, fal-provider · convert keyframe images per model; catch-all image readers must skip keyframes
- [0003 New fal families map per endpoint and reject any input the endpoint does not take](0003-fal-per-endpoint-mappers-with-strict-inputs.md) · active · 2026-12-15 · fal-provider, field-mappers · register each Seedance 2.5 / HappyWan / FLUX 3 Max / Kling 4.0 / H3 Max endpoint in FAL_ENDPOINTS; inputs the endpoint lacks raise ValidationError before fal is called
