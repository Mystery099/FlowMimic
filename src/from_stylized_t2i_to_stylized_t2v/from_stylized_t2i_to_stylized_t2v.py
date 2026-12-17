"""From stylized T2I to stylized T2V (paper §3.7) core code.

The stylized T2I sample (a still image) is animated into a motion video with
the light image-to-video warping generator (``WarpFieldGenerator_lim``,
imported from the data paradigm at
``data_paradigm/generators/lim.py``), the motion clip is re-encoded as the
stylized T2V target latent, and the T2V item takes the still-camera caption
of the stylized image. The same generator can also repeat the image as a
static video (``still`` mode) with a static-camera caption, turning the
stylized T2I editing sample into a stylized T2V training pair.

Extracted from
``projects/wan2_1/train_wan_uive.py`` (the text-embedding block
L3273-3317: the ``_shared_random`` seeding, the generic ``text_emb`` loop
and the first-frame/still loops; and the stylized animation/re-encode
block L2078-2091 of ``prepare_input``) and
``projects/video_diffusion/train.py`` (the ``self.lim`` generator
construction L199-200 in ``configure_models``).
"""

import random

from einops import rearrange

from data_paradigm.generators.lim import WarpFieldGenerator_lim

__all__ = [
    "WarpFieldGenerator_lim",
    "make_lim_generator",
    "stylized_t2i_to_t2v_text_embeddings",
    "stylized_t2i_to_t2v_replace",
]


def make_lim_generator(random_seed=0):
    """Create the light warping generator for the stylized path (paper §3.7).

    Mirrors the trainer's ``self.lim = WarpFieldGenerator_lim(random_seed=0)`` in
    ``configure_models`` (``projects/video_diffusion/train.py``
    L199-200): one instance created with a fixed seed and reused for every
    stylized T2I-to-T2V sample.
    """
    return WarpFieldGenerator_lim(random_seed=random_seed)


def stylized_t2i_to_t2v_text_embeddings(
    video_batch,
    image_batch,
    text_encoder,
    config,
    device,
):
    """Encode the still / first-frame captions for the stylized path (paper §3.7).

    From ``train_wan_uive.py`` L3273-3317: the ``_shared_random`` seeding,
    the generic ``text_emb`` loop (image caption / first-two-video-caption
    concatenation) and the first-frame / still loops. The video batch's
    first-frame caption becomes ``text_emb_first_frame``. The image batch's
    caption gets the still-camera suffix appended ("镜头静止。" /
    "The camera remains still.") and becomes ``text_emb_still``. Text
    dropout follows each sample's shared random value against the
    configured ``text.dropout``.

    ``self.*`` mapping: ``config`` = ``self.config`` (the loops read
    ``config.text.dropout``); ``device`` = ``get_device()``.
    """
    if video_batch:
        for sample in video_batch:
            sample['_shared_random'] = random.random()

    for batch, caption_func in [
        (image_batch, lambda s: s["online_caption"]),
        (video_batch, lambda s: s["online_caption"][0] + s["online_caption"][1]),
    ]:
        if batch:
            texts = []
            for sample in batch:
                rand_val = sample.get('_shared_random', random.random())
                text = caption_func(sample) if rand_val >= config.text.dropout else ""
                texts.append(text)
            context = text_encoder(texts, device)
            for sample, text_emb in zip(batch, context):
                sample["text_emb"] = text_emb

    for batch, caption_func in [
        (video_batch, lambda s: s["online_caption"][0]),
    ]:
        if batch:
            texts = []
            for sample in batch:
                rand_val = sample['_shared_random']
                text = caption_func(sample) if rand_val >= config.text.dropout else ""
                texts.append(text)
            context = text_encoder(texts, device)
            for sample, text_emb in zip(batch, context):
                sample["text_emb_first_frame"] = text_emb

    for batch, caption_func in [
        (image_batch, lambda s: s["online_caption"]),
    ]:
        if batch:
            texts = []
            for sample in batch:
                rand_val = sample.get('_shared_random', random.random())
                text = caption_func(sample) if rand_val >= config.text.dropout else ""
                if len(text) > 0:
                    texts.append(text + " " + random.choice(["镜头静止。", "The camera remains still."]))
                else:
                    texts.append(text + random.choice(["镜头静止。", "The camera remains still."]))
            context = text_encoder(texts, device)
            for sample, text_emb in zip(batch, context):
                sample["text_emb_still"] = text_emb
    return video_batch, image_batch


def stylized_t2i_to_t2v_replace(
    video_batch,
    sample,
    vae_decode_fn,
    vae_encode_fn,
    lim_generator,
    text_emb_still,
    device,
):
    """Animate the stylized T2I sample into the stylized T2V target (paper §3.7).

    From ``train_wan_uive.py`` L2078-2091 (the ``if len(video_batch) > 1``
    block of ``prepare_input``; the trailing ``break`` is loop control and
    is omitted here). The stylized still image is decoded, animated into a
    motion clip with the light warping generator, and re-encoded as the
    stylized T2V target latent; the T2V item then carries the still-camera
    caption of the stylized image. The T2I side is also replaced: the
    image sample is cut to the single first frame and both it and the
    first video item take the first-frame caption embedding.
    """
    if len(video_batch) > 1:
        image_latent = sample["latent"].clone()
        # Animate the stylized still image into a motion video, then re-encode it as the
        # stylized T2V target latent (stylized T2I to stylized T2V).
        image_latent = rearrange(image_latent, "t h w c -> c t h w").to(device)
        image = vae_decode_fn([image_latent])[0].float().cpu()
        image = image.clip(-1, 1)
        motion_video, _ = lim_generator.generate_motion_videos(
            [image], num_frames_lst=[random.choice([13, 25, 37, 49, 61])]
        )
        latent = vae_encode_fn([motion_video[0].to(device)])[0]
        video_batch[1]["latent"] = latent.clone()
        video_batch[1]["text_emb"] = text_emb_still.clone()
        sample["latent"] = video_batch[0]["latent"][:1].clone()
        sample["text_emb"] = video_batch[0]["text_emb_first_frame"].clone()
        video_batch[0]["text_emb"] = video_batch[0]["text_emb_first_frame"].clone()
    return video_batch