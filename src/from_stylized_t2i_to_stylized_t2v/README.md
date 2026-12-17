# From Stylized T2I to Stylized T2V

Core code of **From stylized T2I to stylized T2V** (paper §3.7). A stylized
T2I editing sample (a still image) is turned into a stylized T2V training
pair: the still image is animated with the light image-to-video warping
generator (the `still` mode by default; pan/zoom motion parameters exist
but are not enabled by default), the motion clip is re-encoded as the
stylized T2V target latent, and the T2V item takes the still-camera caption
of the stylized image.

## Files

[`from_stylized_t2i_to_stylized_t2v.py`](from_stylized_t2i_to_stylized_t2v.py) — From stylized T2I to stylized T2V

- `make_lim_generator` — creates the light warping generator, mirroring the
  trainer's `self.lim = WarpFieldGenerator_lim(random_seed=0)` initialization in
  `configure_models` (`projects/video_diffusion/train.py` L199-200; one
  fixed-seed instance reused for every stylized sample).
- `stylized_t2i_to_t2v_text_embeddings` — seeds each video-batch sample's
  `_shared_random`, encodes the generic `text_emb` (image caption /
  first-two-video-caption concatenation), the video batch's first-frame
  caption into `text_emb_first_frame`, and the image batch's caption (with
  the still-camera suffix `"镜头静止。"` / `"The camera remains still."`
  appended) into `text_emb_still`, with per-sample text dropout.
- `stylized_t2i_to_t2v_replace` — under the `len(video_batch) > 1` guard:
  decodes the still image, animates it into a motion clip via
  `lim_generator.generate_motion_videos` (random clip length from
  `[13, 25, 37, 49, 61]`), re-encodes the clip into the stylized T2V target
  latent, sets `video_batch[1]["latent"]` / `video_batch[1]["text_emb"]`,
  and cuts the image sample to the single first frame while both it and
  `video_batch[0]` take the first-frame caption embedding.

All the trainer-side code is extracted verbatim (modulo `self.*` →
function-parameter conversion) from `projects/wan2_1/train_wan_uive.py`
(the text-embedding block L3273-3317 and the stylized block L2078-2091 of
`prepare_input`) and from `projects/video_diffusion/train.py`
(`configure_models` L199-200).
