# EmotionTalk stats_scale_v1

Strong-emotion-weighted EmotionTalk subset for Morpheus raw blendshape statistics.

This dataset is for scale/deadzone/neutral analysis before pseudo inverse training. It stores copied wav files and metadata only.

Morpheus generation must stay raw: no random blink, no smoothing, no emotion post-policy, no adapter remap.

Generate raw Morpheus BS for this subset with:

```bash
/opt/miniconda3/envs/mediapipe/bin/python \
  mapping_model/morpheus_adapter_pseudo_inverse/generate_morpheus_bs.py \
  --audio-dir dataset/morpheus_audio_to_raw_blendshape_targets/emotiontalk_selected_640clips_scale_stats_v1/audio \
  --out-dir dataset/morpheus_audio_to_raw_blendshape_targets/emotiontalk_selected_640clips_scale_stats_v1 \
  --no-copy-audio \
  --device cpu
```

Sentiment labels are derived from emotion labels because the available Text.tar metadata has no explicit sentiment field.
