# Addressing Excessive Mimicry Parameters

Core code of the paper §C.15 subsection **Addressing Excessive Mimicry
Parameters**. In April 2025 the influence of the modality mimic generation
loss was intensified in various ways to observe phenomena under extreme
hyperparameter settings: the mimic weight was raised by orders of
magnitude, `n_mimic,gen` was set to 1, the Jensen-Shannon divergence and
the Hellinger distance were incorporated as additional distribution
measures, and many modality mimicry sample pairs were constructed per
mimicry step with the loss computed in a batched manner (the pair count
capped at three-quarters of the minimum between the number of T2I samples
and the number of T2V latent frames). The batched pairs share the noise
and the timestep, and each paired T2I sample is derived from the T2V
first frame (its latent and caption are replaced accordingly).

Under these settings the softmax logit inputs of the two estimated z_0
latents occasionally developed a sharp value pair at the same logit entry
position, collapsing both softmax distributions to peaked distributions at
that position — an unnatural shortcut that reduces the mimic loss. The
strategies explored to prevent this (temperature scaling, logit
normalization, max-logit regularization, entropy maximization,
clamp-and-renormalize, flow-matching-loss exclusion, the continuous
distributional measures, and the additive-dimension strategy) are
extracted here together with the batched pipeline.

## Files

[`helper.py`](helper.py) — the loss classes of the exploration, verbatim from `projects/unicorn/helper.py`, organized commit by commit (one section per commit; historical classes carry the commit hash in their name so every stage stays importable)

- Exploration evolution (`08ade22` →
  `deb77e7` → `e08c5b7` → `6a6b6dd` → `a1cd94a` → `8ec7f88` →
  `46dcf96` → `ee2342a` → `e9246a0` → `f848390` → `be892f0`,
  identical at `76c7f8c`): the discrete softmax JS / Hellinger classes,
  the continuous Gaussian KL / JS / Hellinger classes, and the Lavan /
  Violet / Lilac strategy classes in their intermediate forms. Add-dim 
  helper (`29d9d64`): the discrete JS / Hellinger classes with `single_pro` / `add_dim`. 

[`modality_mimicry_with_excessive_mimicry_parameters.py`](modality_mimicry_with_excessive_mimicry_parameters.py) — the batched training pipeline from `projects/unicorn/train.py`, organized commit by commit: every commit of the exploration is one section in commit order (historical forms carry the commit hash in the function name; commits without a pipeline change carry a note). The full commit index is in the file docstring.

Exploration (`dfc76d1` onwards):

- `dfc76d1` "chore: add latent batch yaml" (2025-04-17) — batch-manner
  v1: `mimicry_latent_text_emb_replace_dfc76d1` (every T2I sample takes
  the video first-frame latent / caption on the batched step),
  `diffusion_noise_timestep_noising_dfc76d1` (all T2I timesteps copy the
  video timestep; the paired noised latents / noises take the video
  first-frame ones), `mimicry_batched_mse_dfc76d1` (the batched
  first-frame MSE), `total_loss_assembly_dfc76d1` (the mimic term only
  on the batched step).
- `5a2b9a2` "chore: adapt the former" (2025-04-17) — the KL and MSE
  paths merged under one batched gate.
- `69366e7` "chore: loss and frequency" (2025-04-24) — the 3/4
  pair-count cap, the JS / Hellinger gates, the dual step offsets (0
  for the measures, 1 for the MSE), the four-weight assembly and the
  measure logging. The extreme settings begin here:
  `latent_batch_interval = 1`, the Jensen-Shannon (JS) divergence and
  the Hellinger distance incorporated as additional loss measures, and
  the modality mimic generation loss weight beyond an extreme
  threshold.
- `04fcb92` "chore: corr. frame latents" (2025-04-27) — the 3/4 cap,
  the `use_kl_linear_sam` / `use_kl_consecutive_sam` switches, the
  `use_kl_frame_latents` VAE round-trip and the measure logging.
- `deb77e7` "chore: non dis." (2025-04-28) — the
  `use_discrete_latent_kl_loss` inline / class selection and the
  discrete / continuous class construction.
- `36a209a` "fix: corr. frame latents" (2025-04-28) — the replace bound
  and the frame-latent sampling methods.
- `e627d8c` "chore: not use diffus. loss" (2025-04-29) —
  `exclude_mimicry_pairs_from_flow_matching_loss` (paper §C.15).
- `6a6b6dd` "fix: clamp" (2025-05-02) — the inline discrete KL form
  removed (the KL runs through the class) and the Lavan construction.
- `1a80a61` "fix: false" (2025-05-02) — the three-switch replace gate
  and the KL call moved under its own gate.
- `46dcf96` "fix: ent." (2025-05-05) — the KL `(loss, domination)`
  pair with the training step and the Lavan / Violet construction.
- `e9246a0` "chore: lavan normalization" (2025-05-07) — the
  normalization and Violet schedule arguments in the construction.
- `1e67fb9` → `3ffb8cd` → `f5875bf` → `806e1c7` "chore/fix: cont w add
  weight" (2025-05-07) — the KL weight annealing in its four forms (the
  last form is `anneal_mimic_latent_kl_weight`).
- `f848390` "chore: lavan regular." (2025-05-08) — the max-logit
  regularization arguments in the construction.
- `7692969` "fix: not effect on y" (2025-05-10) — the KL
  `(kl, regular, domination)` triple and the assembly with the
  regularization term.
- `be892f0` "fix: loss/domination" (2025-05-12) — the domination
  default.
- `76c7f8c` "chore: only concat first frame latents" (2025-05-12): the
  `use_same_vae_latents_for_kl_loss` / `use_image_caption_all_images_for_kl_loss`
  prepare-input switches (random frame latents and the merged
  `full_text_emb` caption), the `use_kl_frame_latents` /
  `use_kl_first_frame_repeat` pair selection, the discrete/continuous
  class construction, the class-based KL triple and the assembly with
  the regularization term.
- `cc62ebd` "chore: consequent latent" (2025-05-14) — the random
  replace percentage and the consecutive sampling (the percentage lives
  only in this commit; the fixed 3/4 cap returns afterwards).
- `2a87302` "fix: para." (2025-05-16) — the `single_pro` reshaping.
- `29d9d64` "chore: add dim." (2025-05-16) — the reference state: the
  `add_dim` constant column (paper §C.15) and the plain-name pipeline
  functions (`mimicry_loss_class_construction`,
  `mimicry_latent_text_emb_replace`,
  `diffusion_noise_timestep_noising_29d9d64`, `mimicry_dit_forward`,
  `mimicry_unflatten_pred`, `mimicry_pair_batch_select`,
  `mimicry_batched_kl_inline`, `mimicry_measure_losses`,
  `mimicry_video_image_losses`, `latent_loss_all_assembly`).
## Objective sketch

```text
# shared mechanics (§C.15, "derived from the first frame")
z_t2i   <- z_t2v-f[0]      # image latent  <- video first-frame latent
c_t2i   <- c_t2v-f[0]      # image caption <- video first-frame caption
t_t2i   <- t_t2v-f[0]      # timestep copied for the paired T2I samples
eps_t2i <- eps_t2v-f[0]    # noise copied (paired latents share the noisy state)
z_t_t2i <- z_t_t2v-f[0]    # noised latent copied

n_pair   = 3/4 * min(n_image, F_video)             # pair-count cap

L_kl     = D_KL(softmax(z_t2i) || softmax(z_t2v-f))        # inline, batchmean
L_js-r,c = 1/2 D_KL,c(m || p) + 1/2 D_KL,c(m || q)         # continuous classes
L_hel,c  = H_c(p, q)                                        # continuous class

L_all = w_mimic * L_mse + w_kl * L_kl + w_js * L_js-r,c + w_hel * L_hel,c
# w_kl / w_js default 0.1, w_hel default 0.01
# the three loss switches (use_latent_kl_loss / use_jskl_loss /
# use_hellinger_loss) all default True in the exploration config
```

## Paper correspondence

The subsection is `12_appendix.tex` §C.15 **Addressing Excessive Mimicry
Parameters**:

| Paper location | Content | Code |
|---|---|---|
| §C.15 | extreme settings, batched manner, 3/4 pair-count cap, T2I sample derived from the first frame | `mimicry_latent_text_emb_replace`, `diffusion_noise_timestep_noising_29d9d64`, `mimicry_pair_batch_select` |
| §C.15 | peaked-logit phenomenon | module docstrings |
| §C.15 | temperature scaling | `KLDivergenceViolet` |
| §C.15 | logit normalization | `KLDivergenceLavan`, `KLDivergenceLilac` |
| §C.15 | max-logit regularization | `KLDivergenceLavan` (`x_reg`) |
| §C.15 | entropy maximization | `KLDivergenceViolet` |
| §C.15 | clamp and renormalize (KL's q, JS's m) | initial `6a6b6dd` forms of the Lavan classes; removed by the later commits (see the notes below) |
| §C.15 | flow-matching-loss exclusion | `exclude_mimicry_pairs_from_flow_matching_loss` |
| §C.15 | continuous distributional measures | `KLDivergence`, `JensenShannonDivergence`, `HellingerDistance` |
| §C.15 | additive-dimension strategy | the `add_dim` option of the add-dim line's `JensenShannonDivergence_29d9d64` / `HellingerDistance_29d9d64` and of the inline KL |

## Provenance

The pipeline is extracted verbatim from `projects/unicorn/train.py` (the
class construction from `projects/video_diffusion/train.py`) and the
loss classes from `projects/unicorn/helper.py` of the repository,
organized commit by commit (`08ade22` "fix: add necessary file", 2025-04-24, is where the add-dim starts).
The commit introducing each section is given above
the section in both code files. The commit chains below list only the
commits whose code appears in the two code files; unrelated commits 
(data pipelines, yaml-only tweaks, and so on) are omitted.

Exploration commits:

| Commit | Date | Message | Introduces |
|---|---|---|---|
| `dfc76d1` | 2025-04-17 | chore: add latent batch yaml | batch-manner (the `_dfc76d1` functions): batched first-frame MSE over all T2I latents |
| `5a2b9a2` | 2025-04-17 | chore: adapt the former | the KL and MSE merged under one batched gate |
| `69366e7` | 2025-04-24 | chore: loss and frequency | the 3/4 cap, dual step offsets; the extreme settings begin (`latent_batch_interval = 1`, the JS divergence and the Hellinger distance incorporated as additional loss measures, the mimic generation loss weight beyond an extreme threshold) |
| `08ade22` | 2025-04-24 | fix: add necessary file | first discrete JS / Hellinger classes |
| `04fcb92` | 2025-04-27 | chore: corr. frame latents | the 3/4 cap, linear / consecutive sampling switches, frame-latent VAE branch |
| `deb77e7` | 2025-04-28 | chore: non dis. | discrete inline / class selection; continuous Gaussian KL / JS / Hellinger classes (dim=0) |
| `36a209a` | 2025-04-28 | fix: corr. frame latents | the replace bound, frame-latent sampling methods |
| `e08c5b7` | 2025-04-28 | fix: non dis. | per-frame Gaussian means (dim=-1) |
| `e627d8c` | 2025-04-29 | chore: not use diffus. loss | flow-matching-loss exclusion |
| `6a6b6dd` | 2025-05-02 | fix: clamp | Lavan clamp-and-renormalize classes; inline discrete KL removed |
| `1a80a61` | 2025-05-02 | fix: false | the three-switch replace gate, KL call moved out |
| `a1cd94a` | 2025-05-02 | fix: ent. | Lavan temperature scaling, 1e-8 clamp, inline entropy |
| `8ec7f88` | 2025-05-03 | fix: gentle | Lavan rolled back to the plain forms |
| `46dcf96` | 2025-05-05 | fix: ent. | Violet / Lilac classes; KL `(loss, domination)` pair |
| `ee2342a` | 2025-05-06 | fix: tem. | Violet schedule methods (cosine / linear / constant) |
| `e9246a0` | 2025-05-07 | chore: lavan normalization | Lavan normalization and the domination monitor |
| `1e67fb9` | 2025-05-07 | chore: cont w add weight | KL weight annealing (first linear form) |
| `3ffb8cd` | 2025-05-07 | fix: cont w add weight | anneal rewritten (linear / cosine, clamped) |
| `f5875bf` | 2025-05-07 | fix: cont w add weight | anneal float progress |
| `806e1c7` | 2025-05-07 | fix: cont w add weight | anneal cosine blend (last form) |
| `f848390` | 2025-05-08 | chore: lavan regular. | max-logit regularization |
| `7692969` | 2025-05-10 | fix: not effect on y | the `(kl, regular, domination)` triple |
| `be892f0` | 2025-05-12 | fix: loss/domination | domination default |
| `cc62ebd` | 2025-05-14 | chore: consequent latent | the random replace percentage, consecutive sampling |
| `2a87302` | 2025-05-16 | fix: para. | the `single_pro` reshaping |
| `29d9d64` | 2025-05-16 | chore: add dim. | the `add_dim` / `add_dim_value` options |