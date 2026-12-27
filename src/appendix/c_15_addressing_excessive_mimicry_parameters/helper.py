"""Addressing Excessive Mimicry Parameters (paper §C.15): measures and strategies.

The April-2025 exploration of extreme modality-mimicry hyperparameter
settings: the mimic weight was raised by orders of magnitude, the
Jensen-Shannon divergence and the Hellinger distance were added as extra
measures, and the mimic loss was computed in a batched manner over many
sample pairs. Under these settings the softmax logit inputs occasionally
developed a sharp value pair at the same logit entry position, so both
softmax distributions collapsed to peaked distributions at that position
and the mimic loss dropped without natural learning.

Paper correspondence — §C.15 "Addressing Excessive Mimicry Parameters"
(``12_appendix.tex``): the extreme settings and the batched
construction; the peaked-logit phenomenon; the logit-input strategies
(temperature scaling, normalization, max-logit regularization, entropy
maximization, clamp-and-renormalize); the flow-matching-loss exclusion;
the continuous distributional measures.
``Lavan`` / ``Violet`` / ``Lilac`` are experiment codenames.

Provenance: extracted from ``projects/unicorn/helper.py`` of
the repository. 

Evolution index — the exploration (``dfc76d1`` onwards)
evolves the helper classes through these commits (helper changes only;
the ``train.py`` changes are in
``modality_mimicry_with_excessive_mimicry_parameters.py``):

    08ade22  2025-04-24  fix: add necessary file       first JS / Hellinger classes
    deb77e7  2025-04-28  non dis.                      continuous Gaussian KL / JS /
                                                       Hellinger classes introduced
                                                       (dim=0 means)
    e08c5b7  2025-04-28  fix: non dis.                 continuous means per frame
                                                       (dim=-1)
    6a6b6dd  2025-05-02  fix: clamp                    Lavan clamp-and-renormalize
                                                       classes introduced
    a1cd94a  2025-05-02  fix: ent.                     Lavan temperature scaling,
                                                       1e-8 clamp, inline entropy
    8ec7f88  2025-05-03  fix: gentle                   Lavan rolled back to the
                                                       plain forms
    46dcf96  2025-05-05  fix: ent.                     Violet (temperature /
                                                       entropy) and Lilac (custom
                                                       softmax) introduced
    ee2342a  2025-05-06  fix: tem.                     Violet schedule methods
                                                       (cosine / linear / constant)
    e9246a0  2025-05-07  lavan normalization           Lavan normalization and the
                                                       domination monitor
    f848390  2025-05-08  lavan regular.                Lavan max-logit
                                                       regularization
    be892f0  2025-05-12  fix: loss/domination          x-side normalization /
                                                       regularization only; the
                                                       ``76c7f8c`` helper is
                                                       identical
    29d9d64  2025-05-16  chore: add dim.               discrete JS / Hellinger with
                                                       ``single_pro`` / ``add_dim``

Layout: the historical classes are kept verbatim, one
section per commit, with the commit hash appended to the class name so
every stage stays importable.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ===========================================================================
# Exploration helper evolution (dfc76d1 onwards)
# ===========================================================================

# ---------------------------------------------------------------------------
# 08ade22 "fix: add necessary file" (2025-04-24) — the first helper.py
# state of the exploration: the discrete softmax Jensen-Shannon
# divergence (1e-8 added before the logarithms) and the discrete
# Hellinger distance (1e-10 entry clamp).
# ---------------------------------------------------------------------------

class JensenShannonDivergence_08ade22(nn.Module):
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:

        x_flat = x.flatten(start_dim=1)  # [F, D], D = H * W * C
        y_flat = y.flatten(start_dim=1)  # [F, D]

        p = F.softmax(x_flat, dim=-1)    # [F, D]
        q = F.softmax(y_flat, dim=-1)    # [F, D]
        m = 0.5 * (p + q)               # [F, D]

        log_p = torch.log(p + self.eps)
        log_q = torch.log(q + self.eps)
        log_m = torch.log(m + self.eps)

        # KL(P || M), KL(Q || M)
        kl_pm = F.kl_div(log_p, m, reduction='batchmean', log_target=False)
        kl_qm = F.kl_div(log_q, m, reduction='batchmean', log_target=False)

        jsd = 0.5 * (kl_pm + kl_qm)
        return jsd


class HellingerDistance_08ade22(nn.Module):
    def __init__(self, eps=1e-8, min_prob=1e-10):
        super().__init__()
        self.eps = eps
        self.min_prob = min_prob

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_flat = x.flatten(start_dim=1)  # [F, D]
        y_flat = y.flatten(start_dim=1)   # [F, D]

        log_p = F.log_softmax(x_flat, dim=1)
        log_q = F.log_softmax(y_flat, dim=1)
        p = torch.exp(log_p)             # [F, D]
        q = torch.exp(log_q)             # [F, D]

        p = torch.clamp(p, min=self.min_prob)
        q = torch.clamp(q, min=self.min_prob)
        bc = torch.sum(torch.sqrt(p * q), dim=1)  # [F]

        bc_mean = bc.mean()
        hellinger_squared = 1.0 - bc_mean + self.eps
        hellinger_squared = torch.clamp(hellinger_squared, min=0.0)
        hellinger = torch.sqrt(hellinger_squared)
        return hellinger

# ---------------------------------------------------------------------------
# deb77e7 "chore: non dis." (2025-04-28) — the continuous distributional
# measures are introduced (paper §C.15: each estimated original latent
# is treated as an isotropic Gaussian, and the closed-form Gaussian KL,
# mixture reverse-JS and Hellinger distance are computed). The earlier
# discrete JS / Hellinger forms are renamed ``*Discrete`` (their bodies
# unchanged; repeated here so the deb77e7 construction in the pipeline
# file can import them). In this commit the Gaussian means / variances
# are computed over all frames at once (dim=0), so every frame shares
# one scalar mean / variance per latent entry.
# ---------------------------------------------------------------------------

class JensenShannonDivergenceDiscrete_deb77e7(nn.Module):
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:

        x_flat = x.flatten(start_dim=1)  # [F, D], D = H * W * C
        y_flat = y.flatten(start_dim=1)  # [F, D]

        p = F.softmax(x_flat, dim=-1)    # [F, D]
        q = F.softmax(y_flat, dim=-1)    # [F, D]
        m = 0.5 * (p + q)               # [F, D]

        log_p = torch.log(p + self.eps)
        log_q = torch.log(q + self.eps)
        log_m = torch.log(m + self.eps)

        # KL(P || M), KL(Q || M)
        kl_pm = F.kl_div(log_p, m, reduction='batchmean', log_target=False)
        kl_qm = F.kl_div(log_q, m, reduction='batchmean', log_target=False)

        jsd = 0.5 * (kl_pm + kl_qm)
        return jsd


class HellingerDistanceDiscrete_deb77e7(nn.Module):
    def __init__(self, eps=1e-8, min_prob=1e-10):
        super().__init__()
        self.eps = eps
        self.min_prob = min_prob

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_flat = x.flatten(start_dim=1)  # [F, D]
        y_flat = y.flatten(start_dim=1)   # [F, D]

        log_p = F.log_softmax(x_flat, dim=1)
        log_q = F.log_softmax(y_flat, dim=1)
        p = torch.exp(log_p)             # [F, D]
        q = torch.exp(log_q)             # [F, D]

        p = torch.clamp(p, min=self.min_prob)
        q = torch.clamp(q, min=self.min_prob)
        bc = torch.sum(torch.sqrt(p * q), dim=1)  # [F]

        bc_mean = bc.mean()
        hellinger_squared = 1.0 - bc_mean + self.eps
        hellinger_squared = torch.clamp(hellinger_squared, min=0.0)
        hellinger = torch.sqrt(hellinger_squared)
        return hellinger


class KLDivergence_deb77e7(nn.Module):
    def __init__(self, spatial_reduction='mean', eps=1e-8):
        super().__init__()
        self.eps = eps
        self.spatial_reduction = spatial_reduction  # 'mean' or 'sum'

    def forward(self, image_latents: torch.Tensor, video_latents: torch.Tensor) -> torch.Tensor:
        """
        :param image_latents: (F, H, W, C)
        :param video_latents: (F, H, W, C)
        """
        image_flat = image_latents.view(image_latents.size(0), -1)  # (F, D), D=H*W*C
        video_flat = video_latents.view(video_latents.size(0), -1)

        mu_p = image_flat.mean(dim=0)          # (D,)
        var_p = image_flat.var(dim=0, unbiased=False) + self.eps  # (D,)
        mu_q = video_flat.mean(dim=0)         # (D,)
        var_q = video_flat.var(dim=0, unbiased=False) + self.eps  # (D,)

        kl = 0.5 * (torch.log(var_q) - torch.log(var_p) + (var_p + (mu_p - mu_q)**2) / var_q - 1)  # (D,)

        if self.spatial_reduction == 'mean':
            return kl.mean()
        elif self.spatial_reduction == 'sum':
            return kl.sum()
        else:
            raise ValueError(f'Unknown spatial_reduction: {self.spatial_reduction}')


class JensenShannonDivergence_deb77e7(nn.Module):
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        :param x: (F, H, W, C)
        :param y: (F, H, W, C)
        """
        x_flat = x.flatten(start_dim=1)  # (F, D), D = H*W*C
        y_flat = y.flatten(start_dim=1)  # (F, D)

        mu_p = x_flat.mean(dim=0)         # (D,)
        var_p = x_flat.var(dim=0, unbiased=False) + self.eps  # (D,)
        logvar_p = torch.log(var_p)       # (D,)

        mu_q = y_flat.mean(dim=0)         # (D,)
        var_q = y_flat.var(dim=0, unbiased=False) + self.eps  # (D,)
        logvar_q = torch.log(var_q)       # (D,)

        mu_m = 0.5 * (mu_p + mu_q)        # (D,)
        var_m = 0.25 * (var_p + var_q + (mu_p - mu_q)**2) + self.eps  # (D,)
        logvar_m = torch.log(var_m)       # (D,)

        # KL(P || M)
        kl_pm = 0.5 * (
            logvar_m - logvar_p +
            (var_p + (mu_p - mu_m)**2) / var_m - 1
        )  # (D,)

        # KL(Q || M)
        kl_qm = 0.5 * (
            logvar_m - logvar_q +
            (var_q + (mu_q - mu_m)**2) / var_m - 1
        )  # (D,)

        # JSD = 0.5*(KL(P||M) + KL(Q||M))
        jsd = 0.5 * (kl_pm + kl_qm).mean()

        return jsd


class HellingerDistance_deb77e7(nn.Module):
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        :param x: (F, H, W, C)
        :param y: (F, H, W, C)
        """
        x_flat = x.flatten(start_dim=1)  # (F, D), D = H*W*C
        y_flat = y.flatten(start_dim=1)   # (F, D)

        mu_p = x_flat.mean(dim=0)         # (D,)
        var_p = x_flat.var(dim=0, unbiased=False) + self.eps  # (D,)

        mu_q = y_flat.mean(dim=0)         # (D,)
        var_q = y_flat.var(dim=0, unbiased=False) + self.eps  # (D,)

        var_sum = var_p + var_q  # (D,)
        mu_diff_sq = (mu_p - mu_q).pow(2)  # (D,)
        var_prod = var_p * var_q  # (D,)
        exp_term = torch.exp(-mu_diff_sq / (4 * var_sum + self.eps))  # (D,)
        cov_coeff = torch.sqrt(2 * torch.sqrt(var_prod) / (var_sum + self.eps))  # (D,)

        h_sq = 1.0 - cov_coeff * exp_term  # (D,)
        h_sq = torch.clamp(h_sq, min=0.0, max=1.0)

        hellinger = torch.sqrt(h_sq.mean() + self.eps)

        return hellinger


# ---------------------------------------------------------------------------
# e08c5b7 "fix: non dis." (2025-04-28) — the continuous classes switch
# to per-frame Gaussian parameters (dim=-1): each frame gets its own
# mean / variance over its flattened latent entries. Only the three
# changed classes are repeated; the ``*Discrete`` classes are unchanged.
# ---------------------------------------------------------------------------

class KLDivergence_e08c5b7(nn.Module):
    def __init__(self, spatial_reduction='mean', eps=1e-8):
        super().__init__()
        self.eps = eps
        self.spatial_reduction = spatial_reduction  # 'mean' or 'sum'

    def forward(self, image_latents: torch.Tensor, video_latents: torch.Tensor) -> torch.Tensor:
        """
        :param image_latents: (F, H, W, C)
        :param video_latents: (F, H, W, C)
        """
        image_flat = image_latents.view(image_latents.size(0), -1)  # (F, D), D=H*W*C
        video_flat = video_latents.view(video_latents.size(0), -1)

        mu_p = image_flat.mean(dim=-1)          # (F,)
        var_p = image_flat.var(dim=-1, unbiased=False) + self.eps  # (F,)
        mu_q = video_flat.mean(dim=-1)         # (F,)
        var_q = video_flat.var(dim=-1, unbiased=False) + self.eps  # (F,)

        kl = 0.5 * (torch.log(var_q) - torch.log(var_p) + (var_p + (mu_p - mu_q)**2) / var_q - 1)  # (F,)

        if self.spatial_reduction == 'mean':
            return kl.mean()
        elif self.spatial_reduction == 'sum':
            return kl.sum()
        else:
            raise ValueError(f'Unknown spatial_reduction: {self.spatial_reduction}')


class JensenShannonDivergence_e08c5b7(nn.Module):
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        :param x: (F, H, W, C)
        :param y: (F, H, W, C)
        """
        x_flat = x.flatten(start_dim=1)  # (F, D), D = H*W*C
        y_flat = y.flatten(start_dim=1)  # (F, D)

        mu_p = x_flat.mean(dim=-1)         # (F,)
        var_p = x_flat.var(dim=-1, unbiased=False) + self.eps  # (F,)
        logvar_p = torch.log(var_p)       # (F,)

        mu_q = y_flat.mean(dim=-1)         # (F,)
        var_q = y_flat.var(dim=-1, unbiased=False) + self.eps  # (F,)
        logvar_q = torch.log(var_q)       # (F,)

        mu_m = 0.5 * (mu_p + mu_q)        # (F,)
        var_m = 0.25 * (var_p + var_q + (mu_p - mu_q)**2) + self.eps  # (F,)
        logvar_m = torch.log(var_m)       # (F,)

        # KL(P || M)
        kl_pm = 0.5 * (
            logvar_m - logvar_p +
            (var_p + (mu_p - mu_m)**2) / var_m - 1
        )  # (F,)

        # KL(Q || M)
        kl_qm = 0.5 * (
            logvar_m - logvar_q +
            (var_q + (mu_q - mu_m)**2) / var_m - 1
        )  # (F,)

        # JSD = 0.5*(KL(P||M) + KL(Q||M))
        jsd = 0.5 * (kl_pm + kl_qm).mean()

        return jsd


class HellingerDistance_e08c5b7(nn.Module):
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        :param x: (F, H, W, C)
        :param y: (F, H, W, C)
        """
        x_flat = x.flatten(start_dim=1)  # (F, D), D = H*W*C
        y_flat = y.flatten(start_dim=1)   # (F, D)

        mu_p = x_flat.mean(dim=-1)         # (F,)
        var_p = x_flat.var(dim=-1, unbiased=False) + self.eps  # (F,)

        mu_q = y_flat.mean(dim=-1)         # (F,)
        var_q = y_flat.var(dim=-1, unbiased=False) + self.eps  # (F,)

        var_sum = var_p + var_q  # (F,)
        mu_diff_sq = (mu_p - mu_q).pow(2)  # (F,)
        var_prod = var_p * var_q  # (F,)
        exp_term = torch.exp(-mu_diff_sq / (4 * var_sum + self.eps))  # (F,)
        cov_coeff = torch.sqrt(2 * torch.sqrt(var_prod) / (var_sum + self.eps))  # (F,)

        h_sq = 1.0 - cov_coeff * exp_term  # (F,)
        h_sq = torch.clamp(h_sq, min=0.0, max=1.0)

        hellinger = torch.sqrt(h_sq.mean() + self.eps)

        return hellinger


# ---------------------------------------------------------------------------
# 6a6b6dd "fix: clamp" (2025-05-02) — the Lavan clamp-and-renormalize
# strategies (paper §C.15): the KL target ``q`` is clamped at 1e-10 and
# renormalized, the reverse-JS mixture ``m`` is clamped and renormalized,
# and the Hellinger entries are clamped at 1e-10. The ``*Discrete``
# classes are removed (their bodies carry over into the Lavan JS /
# Hellinger classes). The continuous classes are unchanged.
# ---------------------------------------------------------------------------

class KLDivergenceLavan_6a6b6dd(nn.Module):
    def __init__(self, eps=1e-8, min_prob=1e-10):
        super().__init__()
        self.eps = eps
        self.min_prob = min_prob

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_flat = x.flatten(start_dim=1)  # [F, D], D = H * W * C
        y_flat = y.flatten(start_dim=1)  # [F, D]

        p = F.softmax(x_flat, dim=-1)
        q = F.softmax(y_flat, dim=-1)
        q = torch.clamp(q, min=self.min_prob)
        q = q / q.sum(dim=-1, keepdim=True)

        log_p = torch.log(p + self.eps)

        kl = F.kl_div(log_p, q, reduction='batchmean', log_target=False)
        return kl


class JensenShannonDivergenceLavan_6a6b6dd(nn.Module):
    def __init__(self, eps=1e-8, min_prob=1e-10):
        super().__init__()
        self.eps = eps
        self.min_prob = min_prob

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:

        x_flat = x.flatten(start_dim=1)  # [F, D], D = H * W * C
        y_flat = y.flatten(start_dim=1)  # [F, D]

        p = F.softmax(x_flat, dim=-1)    # [F, D]
        q = F.softmax(y_flat, dim=-1)    # [F, D]
        m = 0.5 * (p + q)               # [F, D]
        m = torch.clamp(m, min=self.min_prob)
        m = m / m.sum(dim=-1, keepdim=True)

        log_p = torch.log(p + self.eps)
        log_q = torch.log(q + self.eps)
        log_m = torch.log(m + self.eps)

        # KL(P || M), KL(Q || M)
        kl_pm = F.kl_div(log_p, m, reduction='batchmean', log_target=False)
        kl_qm = F.kl_div(log_q, m, reduction='batchmean', log_target=False)

        jsd = 0.5 * (kl_pm + kl_qm)
        return jsd


class HellingerDistanceLavan_6a6b6dd(nn.Module):
    def __init__(self, eps=1e-8, min_prob=1e-10):
        super().__init__()
        self.eps = eps
        self.min_prob = min_prob

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_flat = x.flatten(start_dim=1)  # [F, D]
        y_flat = y.flatten(start_dim=1)   # [F, D]

        log_p = F.log_softmax(x_flat, dim=1)
        log_q = F.log_softmax(y_flat, dim=1)
        p = torch.exp(log_p)             # [F, D]
        q = torch.exp(log_q)             # [F, D]

        p = torch.clamp(p, min=self.min_prob)
        q = torch.clamp(q, min=self.min_prob)
        bc = torch.sum(torch.sqrt(p * q), dim=1)  # [F]

        bc_mean = bc.mean()
        hellinger_squared = 1.0 - bc_mean + self.eps
        hellinger_squared = torch.clamp(hellinger_squared, min=0.0)
        hellinger = torch.sqrt(hellinger_squared)
        return hellinger


# ---------------------------------------------------------------------------
# a1cd94a "fix: ent." (2025-05-02) — the Lavan classes gain temperature
# scaling (paper §C.15: both sides divided by ``temperature=0.5`` before
# the softmax), the clamp level moves to 1e-8, and the KL class adds an
# inline entropy-maximization term (``entropy_weight=0.1``). The
# continuous classes are unchanged.
# ---------------------------------------------------------------------------

class KLDivergenceLavan_a1cd94a(nn.Module):
    def __init__(self, eps=1e-8, min_prob=1e-8, temperature=0.5, entropy_weight=0.1):
        super().__init__()
        self.eps = eps
        self.min_prob = min_prob
        self.temperature = temperature
        self.entropy_weight = entropy_weight

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_flat = x.flatten(start_dim=1) / self.temperature # [F, D], D = H * W * C
        y_flat = y.flatten(start_dim=1) / self.temperature

        p = F.softmax(x_flat, dim=-1) # [F, D]
        p = torch.clamp(p, min=self.min_prob)
        p = p / p.sum(dim=-1, keepdim=True)

        q = F.softmax(y_flat, dim=-1)
        q = torch.clamp(q, min=self.min_prob)
        q = q / q.sum(dim=-1, keepdim=True)

        log_p = torch.log(p + self.eps)

        kl = F.kl_div(log_p, q, reduction='batchmean', log_target=False)

        entropy = -(p * log_p).sum(dim=-1).mean()
        return kl + self.entropy_weight * entropy


class JensenShannonDivergenceLavan_a1cd94a(nn.Module):
    def __init__(self, eps=1e-8, min_prob=1e-8, temperature=0.5):
        super().__init__()
        self.eps = eps
        self.min_prob = min_prob
        self.temperature = temperature

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_flat = x.flatten(start_dim=1) / self.temperature
        y_flat = y.flatten(start_dim=1) / self.temperature

        p = F.softmax(x_flat, dim=-1)
        p = torch.clamp(p, min=self.min_prob)
        p = p / p.sum(dim=-1, keepdim=True)

        q = F.softmax(y_flat, dim=-1)
        q = torch.clamp(q, min=self.min_prob)
        q = q / q.sum(dim=-1, keepdim=True)

        m = 0.5 * (p + q)
        m = torch.clamp(m, min=self.min_prob)
        m = m / m.sum(dim=-1, keepdim=True)

        log_p = torch.log(p + self.eps)
        log_q = torch.log(q + self.eps)
        log_m = torch.log(m + self.eps)

        kl_pm = F.kl_div(log_p, m, reduction='batchmean', log_target=False)
        kl_qm = F.kl_div(log_q, m, reduction='batchmean', log_target=False)

        jsd = 0.5 * (kl_pm + kl_qm)
        return jsd


class HellingerDistanceLavan_a1cd94a(nn.Module):
    def __init__(self, eps=1e-8, min_prob=1e-8, temperature=0.5):
        super().__init__()
        self.eps = eps
        self.min_prob = min_prob
        self.temperature = temperature

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_flat = x.flatten(start_dim=1) / self.temperature
        y_flat = y.flatten(start_dim=1) / self.temperature

        p = F.softmax(x_flat, dim=1)
        p = torch.clamp(p, min=self.min_prob)
        p = p / p.sum(dim=1, keepdim=True)

        q = F.softmax(y_flat, dim=1)
        q = torch.clamp(q, min=self.min_prob)
        q = q / q.sum(dim=1, keepdim=True)

        bc = torch.sum(torch.sqrt(p * q), dim=1)
        bc_mean = bc.mean()

        hellinger_squared = 1.0 - bc_mean + self.eps
        hellinger_squared = torch.clamp(hellinger_squared, min=0.0)
        hellinger = torch.sqrt(hellinger_squared)
        return hellinger


# ---------------------------------------------------------------------------
# 8ec7f88 "fix: gentle" (2025-05-03) — the Lavan strategies are rolled
# back to the plain forms: the KL class is the bare softmax-KL with no
# clamp / temperature / entropy, and the reverse-JS drops the mixture
# clamp (the 1e-8 logarithm guard stays). HellingerDistanceLavan is
# unchanged (the 1e-10 entry clamp stays). The continuous classes are
# unchanged.
# ---------------------------------------------------------------------------

class KLDivergenceLavan_8ec7f88(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_flat = x.flatten(start_dim=1)  # [F, D], D = H * W * C
        y_flat = y.flatten(start_dim=1)  # [F, D]

        log_p = F.log_softmax(x_flat, dim=-1)
        q = F.softmax(y_flat, dim=-1)

        kl = F.kl_div(log_p, q, reduction='batchmean', log_target=False)
        return kl


class JensenShannonDivergenceLavan_8ec7f88(nn.Module):
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:

        x_flat = x.flatten(start_dim=1)  # [F, D], D = H * W * C
        y_flat = y.flatten(start_dim=1)  # [F, D]

        p = F.softmax(x_flat, dim=-1)    # [F, D]
        q = F.softmax(y_flat, dim=-1)    # [F, D]
        m = 0.5 * (p + q)               # [F, D]

        log_p = torch.log(p + self.eps)
        log_q = torch.log(q + self.eps)
        log_m = torch.log(m + self.eps)

        # KL(P || M), KL(Q || M)
        kl_pm = F.kl_div(log_p, m, reduction='batchmean', log_target=False)
        kl_qm = F.kl_div(log_q, m, reduction='batchmean', log_target=False)

        jsd = 0.5 * (kl_pm + kl_qm)
        return jsd


class HellingerDistanceLavan_8ec7f88(nn.Module):
    def __init__(self, eps=1e-8, min_prob=1e-10):
        super().__init__()
        self.eps = eps
        self.min_prob = min_prob

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_flat = x.flatten(start_dim=1)  # [F, D]
        y_flat = y.flatten(start_dim=1)   # [F, D]

        log_p = F.log_softmax(x_flat, dim=1)
        log_q = F.log_softmax(y_flat, dim=1)
        p = torch.exp(log_p)             # [F, D]
        q = torch.exp(log_q)             # [F, D]

        p = torch.clamp(p, min=self.min_prob)
        q = torch.clamp(q, min=self.min_prob)
        bc = torch.sum(torch.sqrt(p * q), dim=1)  # [F]

        bc_mean = bc.mean()
        hellinger_squared = 1.0 - bc_mean + self.eps
        hellinger_squared = torch.clamp(hellinger_squared, min=0.0)
        hellinger = torch.sqrt(hellinger_squared)
        return hellinger


# ---------------------------------------------------------------------------
# 46dcf96 "fix: ent." (2025-05-05) — Violet (temperature annealing with
# the effective KL weight ``base_kl_weight * tau^2`` and the adaptive
# entropy-maximization term, paper §C.15) and Lilac (per-token
# normalization with a numerically stable custom softmax) are
# introduced. KLDivergenceLavan gains the ``current_step`` argument and
# returns the ``(kl, 0.0)`` pair (the second slot becomes the
# regularization term at f848390). Violet at this commit holds a single
# cosine schedule over ``total_steps`` and returns ``(loss, domination)``.
# ---------------------------------------------------------------------------

class KLDivergenceLavan_46dcf96(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, current_step: int = 0) -> torch.Tensor:
        x_flat = x.flatten(start_dim=1)  # [F, D], D = H * W * C
        y_flat = y.flatten(start_dim=1)  # [F, D]

        log_p = F.log_softmax(x_flat, dim=-1)
        q = F.softmax(y_flat, dim=-1)

        kl = F.kl_div(log_p, q, reduction='batchmean', log_target=False)
        return kl, 0.0


class KLDivergenceViolet_46dcf96(nn.Module):
    def __init__(self,
                 use_temperature=True,
                 use_entropy=True,
                 init_temp=2.0,
                 final_temp=1.0,
                 total_steps=60000,
                 base_kl_weight=6.0,
                 entropy_weight=0.01,
                 domination=0.8,
                 ):
        super().__init__()
        self.use_temperature = use_temperature
        self.use_entropy = use_entropy
        self.init_temp = init_temp
        self.final_temp = final_temp
        self.current_step = 0
        self.total_steps = total_steps
        self._temperature = init_temp
        self.base_kl_weight = base_kl_weight
        self.entropy_weight = entropy_weight
        self.domination = domination

    @property
    def temperature(self):
        return self._temperature if self.use_temperature else 1.0

    @property
    def effective_kl_weight(self):
        return self.base_kl_weight * (self.temperature ** 2)

    def update_temperature(self):
        if self.use_temperature and self.current_step <= self.total_steps:
            frac = min(self.current_step / self.total_steps, 1.0)
            self._temperature = self.final_temp + 0.5 * (self.init_temp - self.final_temp) * (1 + math.cos(math.pi * frac))
        else:
            self._temperature = self.final_temp

    def get_domination_ratio(self, q: torch.Tensor) -> float:
        domination_mask = (q > self.domination).float() # [F, D], D = H * W * C
        domination_count = domination_mask.sum(dim=-1)        # [F]
        batch_ratio = (domination_count >= 1).float().mean().item()
        return batch_ratio

    def forward(self, x: torch.Tensor, y: torch.Tensor, current_step: int = 0) -> torch.Tensor:
        self.current_step = current_step
        self.update_temperature()
        x_flat = x.flatten(start_dim=1) # [F, D], D = H * W * C
        y_flat = y.flatten(start_dim=1)

        if self.use_temperature:
            x_flat = x_flat / self.temperature
            y_flat = y_flat / self.temperature

        log_p = F.log_softmax(x_flat, dim=-1)  # [F, D]
        q = F.softmax(y_flat, dim=-1)
        domination = self.get_domination_ratio(q)

        kl = F.kl_div(log_p, q, reduction='batchmean', log_target=False)
        weighted_kl = self.effective_kl_weight * kl

        total_loss = weighted_kl
        if self.use_entropy:
            log_q = F.log_softmax(y_flat, dim=-1)
            entropy = -(q * log_q).sum(dim=-1).mean()
            adaptive_weight = self.entropy_weight * (1 / (entropy * self.temperature + 1e-8))
            total_loss = total_loss - adaptive_weight * entropy
        return total_loss / self.base_kl_weight if total_loss > 0.0 else 0.0, domination


class KLDivergenceLilac_46dcf96(nn.Module):
    def __init__(self, eps=1e-8, use_norm=True):
        super().__init__()
        self.eps = eps
        self.use_norm = use_norm

    def cus_softmax(self, x: torch.Tensor, dim: int) -> torch.Tensor:
        x_max = x.max(dim=dim, keepdim=True).values.detach()
        x_exp = torch.exp(x - x_max)
        return x_exp / (x_exp.sum(dim=dim, keepdim=True) + self.eps)

    def cus_log_softmax(self, x: torch.Tensor, dim: int) -> torch.Tensor:
        x_max = x.max(dim=dim, keepdim=True).values.detach()
        x_exp = torch.exp(x - x_max)
        log_sum = torch.log(x_exp.sum(dim=dim, keepdim=True) + self.eps)
        return x - x_max - log_sum  # log(exp(x - x_max) / sum_exp)

    def input_normalize(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)       # [F, 1]
        std = x.std(dim=-1, keepdim=True, unbiased=False)  # [F, 1]
        x = (x - mean) / (std + self.eps)
        return x

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:

        x_flat = x.flatten(start_dim=1)  # [F, D]
        y_flat = y.flatten(start_dim=1)

        if self.use_norm:
            x_flat = self.input_normalize(x_flat)
            y_flat = self.input_normalize(y_flat)

        log_p = self.cus_log_softmax(x_flat, dim=-1)  # log(Q)
        q = self.cus_softmax(y_flat, dim=-1)          # P

        kl = F.kl_div(log_p, q, reduction='batchmean', log_target=False)
        return kl


# ---------------------------------------------------------------------------
# ee2342a "fix: tem." (2025-05-06) — Violet's temperature schedule is
# generalized: ``temp_schedule_steps`` / ``temp_schedule_method``
# replace ``total_steps`` and support cosine / linear / constant. Only
# Violet is repeated; the other classes are unchanged.
# ---------------------------------------------------------------------------

class KLDivergenceViolet_ee2342a(nn.Module):
    def __init__(self,
                 use_temperature=True,
                 use_entropy=True,
                 init_temp=2.0,
                 final_temp=1.0,
                 temp_schedule_steps=60000,
                 temp_schedule_method="cosine",
                 base_kl_weight=6.0,
                 entropy_weight=0.01,
                 domination=0.8,
                 ):
        super().__init__()
        self.use_temperature = use_temperature
        self.use_entropy = use_entropy
        self.init_temp = init_temp
        self.final_temp = final_temp
        self.current_step = 0
        self.temp_schedule_steps = temp_schedule_steps
        self.temp_schedule_method = temp_schedule_method
        self._temperature = init_temp
        self.base_kl_weight = base_kl_weight
        self.entropy_weight = entropy_weight
        self.domination = domination

    @property
    def temperature(self):
        return self._temperature if self.use_temperature else 1.0

    @property
    def effective_kl_weight(self):
        return self.base_kl_weight * (self.temperature ** 2)

    def update_temperature(self):
        if self.use_temperature and self.current_step <= self.temp_schedule_steps:
            if self.temp_schedule_method == "cosine":
                frac = min(self.current_step / self.temp_schedule_steps, 1.0)
                self._temperature = self.final_temp + 0.5 * (self.init_temp - self.final_temp) * (1 + math.cos(math.pi * frac))
            elif self.temp_schedule_method == "linear":
                self._temperature = self.final_temp + (self.init_temp - self.final_temp) * (1 - self.current_step / self.temp_schedule_steps)
            elif self.temp_schedule_method == "constant":
                self._temperature = self.init_temp
        else:
            self._temperature = self.final_temp

    def get_domination_ratio(self, q: torch.Tensor) -> float:
        domination_mask = (q > self.domination).float() # [F, D], D = H * W * C
        domination_count = domination_mask.sum(dim=-1)        # [F]
        batch_ratio = (domination_count >= 1).float().mean().item()
        return batch_ratio

    def forward(self, x: torch.Tensor, y: torch.Tensor, current_step: int = 0) -> torch.Tensor:
        self.current_step = current_step
        self.update_temperature()
        x_flat = x.flatten(start_dim=1) # [F, D], D = H * W * C
        y_flat = y.flatten(start_dim=1)

        if self.use_temperature:
            x_flat = x_flat / self.temperature
            y_flat = y_flat / self.temperature

        log_p = F.log_softmax(x_flat, dim=-1)  # [F, D]
        q = F.softmax(y_flat, dim=-1)
        domination = self.get_domination_ratio(q)

        kl = F.kl_div(log_p, q, reduction='batchmean', log_target=False)
        weighted_kl = self.effective_kl_weight * kl

        total_loss = weighted_kl
        if self.use_entropy:
            log_q = F.log_softmax(y_flat, dim=-1)
            entropy = -(q * log_q).sum(dim=-1).mean()
            adaptive_weight = self.entropy_weight * (1 / (entropy * self.temperature + 1e-8))
            total_loss = total_loss - adaptive_weight * entropy
        return total_loss / self.base_kl_weight if total_loss > 0.0 else 0.0, domination


# ---------------------------------------------------------------------------
# e9246a0 "chore: lavan normalization" (2025-05-07) — the Lavan classes
# gain the batch-wise logit normalization strategy (paper §C.15:
# ``use_normalize`` subtracts the per-entry mean and divides by the
# per-entry std over the frame axis, both sides), and KLDivergenceLavan
# gains the ``domination`` monitor (the batch ratio of frames with a
# softmax entry above 0.8) returned as the second value.
# ---------------------------------------------------------------------------

class KLDivergenceLavan_e9246a0(nn.Module):
    def __init__(
            self,
            use_normalize=True,
            domination=0.8,
            eps=1e-8
            ):
        super().__init__()
        self.use_normalize = use_normalize
        self.domination = domination
        self.eps = eps

    def get_domination_ratio(self, q: torch.Tensor) -> float:
        domination_mask = (q > self.domination).float() # [F, D], D = H * W * C
        domination_count = domination_mask.sum(dim=-1)        # [F]
        batch_ratio = (domination_count >= 1).float().mean().item()
        return batch_ratio

    def forward(self, x: torch.Tensor, y: torch.Tensor, current_step: int = 0) -> torch.Tensor:
        x_flat = x.flatten(start_dim=1)  # [F, D], D = H * W * C
        y_flat = y.flatten(start_dim=1)  # [F, D]

        if self.use_normalize:
            x_mean = x_flat.mean(dim=0, keepdim=True)
            x_std = x_flat.std(dim=0, keepdim=True)
            x_flat = (x_flat - x_mean) / (x_std + self.eps)

            y_mean = y_flat.mean(dim=0, keepdim=True)
            y_std = y_flat.std(dim=0, keepdim=True)
            y_flat = (y_flat - y_mean) / (y_std + self.eps)

        log_p = F.log_softmax(x_flat, dim=-1)
        q = F.softmax(y_flat, dim=-1)
        domination = self.get_domination_ratio(q)

        kl = F.kl_div(log_p, q, reduction='batchmean', log_target=False)
        return kl, domination


class JensenShannonDivergenceLavan_e9246a0(nn.Module):
    def __init__(
            self,
            use_normalize=False,
            eps=1e-8
                 ):
        super().__init__()
        self.use_normalize = use_normalize
        self.eps = eps

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:

        x_flat = x.flatten(start_dim=1)  # [F, D], D = H * W * C
        y_flat = y.flatten(start_dim=1)  # [F, D]

        if self.use_normalize:
            x_mean = x_flat.mean(dim=0, keepdim=True)
            x_std = x_flat.std(dim=0, keepdim=True)
            x_flat = (x_flat - x_mean) / (x_std + self.eps)

            y_mean = y_flat.mean(dim=0, keepdim=True)
            y_std = y_flat.std(dim=0, keepdim=True)
            y_flat = (y_flat - y_mean) / (y_std + self.eps)

        p = F.softmax(x_flat, dim=-1)    # [F, D]
        q = F.softmax(y_flat, dim=-1)    # [F, D]
        m = 0.5 * (p + q)               # [F, D]

        log_p = torch.log(p + self.eps)
        log_q = torch.log(q + self.eps)
        log_m = torch.log(m + self.eps)

        # KL(P || M), KL(Q || M)
        kl_pm = F.kl_div(log_p, m, reduction='batchmean', log_target=False)
        kl_qm = F.kl_div(log_q, m, reduction='batchmean', log_target=False)

        jsd = 0.5 * (kl_pm + kl_qm)
        return jsd


class HellingerDistanceLavan_e9246a0(nn.Module):
    def __init__(
            self,
            use_normalize=False,
            eps=1e-8,
            min_prob=1e-10
            ):
        super().__init__()
        self.use_normalize = use_normalize
        self.eps = eps
        self.min_prob = min_prob

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_flat = x.flatten(start_dim=1)  # [F, D]
        y_flat = y.flatten(start_dim=1)   # [F, D]

        if self.use_normalize:
            x_mean = x_flat.mean(dim=0, keepdim=True)
            x_std = x_flat.std(dim=0, keepdim=True)
            x_flat = (x_flat - x_mean) / (x_std + self.eps)

            y_mean = y_flat.mean(dim=0, keepdim=True)
            y_std = y_flat.std(dim=0, keepdim=True)
            y_flat = (y_flat - y_mean) / (y_std + self.eps)

        log_p = F.log_softmax(x_flat, dim=1)
        log_q = F.log_softmax(y_flat, dim=1)
        p = torch.exp(log_p)             # [F, D]
        q = torch.exp(log_q)             # [F, D]

        p = torch.clamp(p, min=self.min_prob)
        q = torch.clamp(q, min=self.min_prob)
        bc = torch.sum(torch.sqrt(p * q), dim=1)  # [F]

        bc_mean = bc.mean()
        hellinger_squared = 1.0 - bc_mean + self.eps
        hellinger_squared = torch.clamp(hellinger_squared, min=0.0)
        hellinger = torch.sqrt(hellinger_squared)
        return hellinger


# ---------------------------------------------------------------------------
# f848390 "chore: lavan regular." (2025-05-08) — the max-logit
# regularization strategy (paper §C.15): KLDivergenceLavan gains
# ``use_regularization`` / ``reg_lambda`` and adds
# ``reg_lambda * mean(max_j |x_j|^2)`` (plus the same for the y side at
# this commit) into the KL. Only KLDivergenceLavan is repeated; the
# other classes are unchanged.
# ---------------------------------------------------------------------------

class KLDivergenceLavan_f848390(nn.Module):
    def __init__(
            self,
            use_normalize=False,
            domination=0.8,
            use_regularization=True,
            reg_lambda=0.001,
            eps=1e-8
            ):
        super().__init__()
        self.use_normalize = use_normalize
        self.domination = domination
        self.use_regularization = use_regularization
        self.reg_lambda = reg_lambda
        self.eps = eps

    def get_domination_ratio(self, q: torch.Tensor) -> float:
        domination_mask = (q > self.domination).float() # [F, D], D = H * W * C
        domination_count = domination_mask.sum(dim=-1)        # [F]
        batch_ratio = (domination_count >= 1).float().mean().item()
        return batch_ratio

    def forward(self, x: torch.Tensor, y: torch.Tensor, current_step: int = 0) -> torch.Tensor:
        x_flat = x.flatten(start_dim=1)  # [F, D], D = H * W * C
        y_flat = y.flatten(start_dim=1)  # [F, D]

        if self.use_normalize:
            x_mean = x_flat.mean(dim=0, keepdim=True)
            x_std = x_flat.std(dim=0, keepdim=True)
            x_flat = (x_flat - x_mean) / (x_std + self.eps)

            y_mean = y_flat.mean(dim=0, keepdim=True)
            y_std = y_flat.std(dim=0, keepdim=True)
            y_flat = (y_flat - y_mean) / (y_std + self.eps)

        log_p = F.log_softmax(x_flat, dim=-1)
        q = F.softmax(y_flat, dim=-1)
        domination = self.get_domination_ratio(q)

        kl = F.kl_div(log_p, q, reduction='batchmean', log_target=False)

        x_reg = 0.0
        y_reg = 0.0
        if self.use_regularization:
            x_abs_max, _ = x_flat.abs().max(dim=1) # [F]
            y_abs_max, _ = y_flat.abs().max(dim=1) # [F]
            x_reg = self.reg_lambda * torch.mean(torch.square(x_abs_max))
            y_reg = self.reg_lambda * torch.mean(torch.square(y_abs_max))

        kl = kl + x_reg + y_reg

        return kl, domination


# ---------------------------------------------------------------------------
# be892f0 "fix: loss/domination" (2025-05-12) — the helper changes at
# this commit (the ``76c7f8c`` "chore: only concat first frame latents"
# helper is identical; its train.py changes are in the pipeline file):
# KLDivergenceLavan normalizes only the x side, keeps only the x-side
# max-logit regularization and returns the ``(kl, x_reg, domination)``
# triple; Violet divides only the x side by the temperature, computes
# the entropy on the x side and returns the ``(loss, 0.0, domination)``
# triple; the JS / Hellinger Lavan classes normalize only the x side.
# ---------------------------------------------------------------------------

class KLDivergenceLavan_be892f0(nn.Module):
    def __init__(
            self,
            use_normalize=False,
            domination=0.8,
            use_regularization=True,
            reg_lambda=0.001,
            eps=1e-8
            ):
        super().__init__()
        self.use_normalize = use_normalize
        self.domination = domination
        self.use_regularization = use_regularization
        self.reg_lambda = reg_lambda
        self.eps = eps

    def get_domination_ratio(self, q: torch.Tensor) -> float:
        domination_mask = (q > self.domination).float() # [F, D], D = H * W * C
        domination_count = domination_mask.sum(dim=-1)        # [F]
        batch_ratio = (domination_count >= 1).float().mean().item()
        return batch_ratio

    def forward(self, x: torch.Tensor, y: torch.Tensor, current_step: int = 0) -> torch.Tensor:
        x_flat = x.flatten(start_dim=1)  # [F, D], D = H * W * C
        y_flat = y.flatten(start_dim=1)  # [F, D]

        if self.use_normalize:
            x_mean = x_flat.mean(dim=0, keepdim=True)
            x_std = x_flat.std(dim=0, keepdim=True)
            x_flat = (x_flat - x_mean) / (x_std + self.eps)

        log_p = F.log_softmax(x_flat, dim=-1)
        q = F.softmax(y_flat, dim=-1)
        domination = self.get_domination_ratio(q)

        kl = F.kl_div(log_p, q, reduction='batchmean', log_target=False)

        x_reg = 0.0
        if self.use_regularization:
            x_abs_max, _ = x_flat.abs().max(dim=1) # [F]
            x_reg = self.reg_lambda * torch.mean(torch.square(x_abs_max))

        return kl, x_reg, domination


class KLDivergenceViolet_be892f0(nn.Module):
    def __init__(self,
                 use_temperature=True,
                 use_entropy=True,
                 init_temp=2.0,
                 final_temp=1.0,
                 temp_schedule_steps=60000,
                 temp_schedule_method="cosine",
                 base_kl_weight=6.0,
                 entropy_weight=0.01,
                 domination=0.8,
                 ):
        super().__init__()
        self.use_temperature = use_temperature
        self.use_entropy = use_entropy
        self.init_temp = init_temp
        self.final_temp = final_temp
        self.current_step = 0
        self.temp_schedule_steps = temp_schedule_steps
        self.temp_schedule_method = temp_schedule_method
        self._temperature = init_temp
        self.base_kl_weight = base_kl_weight
        self.entropy_weight = entropy_weight
        self.domination = domination

    @property
    def temperature(self):
        return self._temperature if self.use_temperature else 1.0

    @property
    def effective_kl_weight(self):
        return self.base_kl_weight * (self.temperature ** 2)

    def update_temperature(self):
        if self.use_temperature and self.current_step <= self.temp_schedule_steps:
            if self.temp_schedule_method == "cosine":
                frac = min(self.current_step / self.temp_schedule_steps, 1.0)
                self._temperature = self.final_temp + 0.5 * (self.init_temp - self.final_temp) * (1 + math.cos(math.pi * frac))
            elif self.temp_schedule_method == "linear":
                self._temperature = self.final_temp + (self.init_temp - self.final_temp) * (1 - self.current_step / self.temp_schedule_steps)
            elif self.temp_schedule_method == "constant":
                self._temperature = self.init_temp
        else:
            self._temperature = self.final_temp

    def get_domination_ratio(self, q: torch.Tensor) -> float:
        domination_mask = (q > self.domination).float() # [F, D], D = H * W * C
        domination_count = domination_mask.sum(dim=-1)        # [F]
        batch_ratio = (domination_count >= 1).float().mean().item()
        return batch_ratio

    def forward(self, x: torch.Tensor, y: torch.Tensor, current_step: int = 0) -> torch.Tensor:
        self.current_step = current_step
        self.update_temperature()
        x_flat = x.flatten(start_dim=1) # [F, D], D = H * W * C
        y_flat = y.flatten(start_dim=1)

        if self.use_temperature:
            x_flat = x_flat / self.temperature

        log_p = F.log_softmax(x_flat, dim=-1)  # [F, D]
        q = F.softmax(y_flat, dim=-1)
        domination = self.get_domination_ratio(q)

        kl = F.kl_div(log_p, q, reduction='batchmean', log_target=False)
        weighted_kl = self.effective_kl_weight * kl

        total_loss = weighted_kl
        if self.use_entropy:
            log_p = F.log_softmax(x_flat, dim=-1)
            p = F.softmax(x_flat, dim=-1)
            entropy = -(p * log_p).sum(dim=-1).mean()
            adaptive_weight = self.entropy_weight * (1 / (entropy * self.temperature + 1e-8))
            total_loss = total_loss - adaptive_weight * entropy
        return total_loss / self.base_kl_weight if total_loss > 0.0 else 0.0, 0.0, domination


class JensenShannonDivergenceLavan_be892f0(nn.Module):
    def __init__(
            self,
            use_normalize=False,
            eps=1e-8
                 ):
        super().__init__()
        self.use_normalize = use_normalize
        self.eps = eps

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:

        x_flat = x.flatten(start_dim=1)  # [F, D], D = H * W * C
        y_flat = y.flatten(start_dim=1)  # [F, D]

        if self.use_normalize:
            x_mean = x_flat.mean(dim=0, keepdim=True)
            x_std = x_flat.std(dim=0, keepdim=True)
            x_flat = (x_flat - x_mean) / (x_std + self.eps)

        p = F.softmax(x_flat, dim=-1)    # [F, D]
        q = F.softmax(y_flat, dim=-1)    # [F, D]
        m = 0.5 * (p + q)               # [F, D]

        log_p = torch.log(p + self.eps)
        log_q = torch.log(q + self.eps)
        log_m = torch.log(m + self.eps)

        # KL(P || M), KL(Q || M)
        kl_pm = F.kl_div(log_p, m, reduction='batchmean', log_target=False)
        kl_qm = F.kl_div(log_q, m, reduction='batchmean', log_target=False)

        jsd = 0.5 * (kl_pm + kl_qm)
        return jsd


class HellingerDistanceLavan_be892f0(nn.Module):
    def __init__(
            self,
            use_normalize=False,
            eps=1e-8,
            min_prob=1e-10
            ):
        super().__init__()
        self.use_normalize = use_normalize
        self.eps = eps
        self.min_prob = min_prob

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_flat = x.flatten(start_dim=1)  # [F, D]
        y_flat = y.flatten(start_dim=1)   # [F, D]

        if self.use_normalize:
            x_mean = x_flat.mean(dim=0, keepdim=True)
            x_std = x_flat.std(dim=0, keepdim=True)
            x_flat = (x_flat - x_mean) / (x_std + self.eps)

        log_p = F.log_softmax(x_flat, dim=1)
        log_q = F.log_softmax(y_flat, dim=1)
        p = torch.exp(log_p)             # [F, D]
        q = torch.exp(log_q)             # [F, D]

        p = torch.clamp(p, min=self.min_prob)
        q = torch.clamp(q, min=self.min_prob)
        bc = torch.sum(torch.sqrt(p * q), dim=1)  # [F]

        bc_mean = bc.mean()
        hellinger_squared = 1.0 - bc_mean + self.eps
        hellinger_squared = torch.clamp(hellinger_squared, min=0.0)
        hellinger = torch.sqrt(hellinger_squared)
        return hellinger


class KLDivergenceLilac_be892f0(nn.Module):
    def __init__(self, eps=1e-8, use_norm=True):
        super().__init__()
        self.eps = eps
        self.use_norm = use_norm

    def cus_softmax(self, x: torch.Tensor, dim: int) -> torch.Tensor:
        x_max = x.max(dim=dim, keepdim=True).values.detach()
        x_exp = torch.exp(x - x_max)
        return x_exp / (x_exp.sum(dim=dim, keepdim=True) + self.eps)

    def cus_log_softmax(self, x: torch.Tensor, dim: int) -> torch.Tensor:
        x_max = x.max(dim=dim, keepdim=True).values.detach()
        x_exp = torch.exp(x - x_max)
        log_sum = torch.log(x_exp.sum(dim=dim, keepdim=True) + self.eps)
        return x - x_max - log_sum  # log(exp(x - x_max) / sum_exp)

    def input_normalize(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)       # [F, 1]
        std = x.std(dim=-1, keepdim=True, unbiased=False)  # [F, 1]
        x = (x - mean) / (std + self.eps)
        return x

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:

        x_flat = x.flatten(start_dim=1)  # [F, D]
        y_flat = y.flatten(start_dim=1)

        if self.use_norm:
            x_flat = self.input_normalize(x_flat)
            y_flat = self.input_normalize(y_flat)

        log_p = self.cus_log_softmax(x_flat, dim=-1)  # log(Q)
        q = self.cus_softmax(y_flat, dim=-1)          # P

        kl = F.kl_div(log_p, q, reduction='batchmean', log_target=False)
        return kl


class KLDivergence_be892f0(nn.Module):
    def __init__(self, spatial_reduction='mean', eps=1e-8):
        super().__init__()
        self.eps = eps
        self.spatial_reduction = spatial_reduction  # 'mean' or 'sum'

    def forward(self, image_latents: torch.Tensor, video_latents: torch.Tensor) -> torch.Tensor:
        """
        :param image_latents: (F, H, W, C)
        :param video_latents: (F, H, W, C)
        """
        image_flat = image_latents.view(image_latents.size(0), -1)  # (F, D), D=H*W*C
        video_flat = video_latents.view(video_latents.size(0), -1)

        mu_p = image_flat.mean(dim=-1)          # (F,)
        var_p = image_flat.var(dim=-1, unbiased=False) + self.eps  # (F,)
        mu_q = video_flat.mean(dim=-1)         # (F,)
        var_q = video_flat.var(dim=-1, unbiased=False) + self.eps  # (F,)

        kl = 0.5 * (torch.log(var_q) - torch.log(var_p) + (var_p + (mu_p - mu_q)**2) / var_q - 1)  # (F,)

        if self.spatial_reduction == 'mean':
            return kl.mean()
        elif self.spatial_reduction == 'sum':
            return kl.sum()
        else:
            raise ValueError(f'Unknown spatial_reduction: {self.spatial_reduction}')


class JensenShannonDivergence_be892f0(nn.Module):
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        :param x: (F, H, W, C)
        :param y: (F, H, W, C)
        """
        x_flat = x.flatten(start_dim=1)  # (F, D), D = H*W*C
        y_flat = y.flatten(start_dim=1)  # (F, D)

        mu_p = x_flat.mean(dim=-1)         # (F,)
        var_p = x_flat.var(dim=-1, unbiased=False) + self.eps  # (F,)
        logvar_p = torch.log(var_p)       # (F,)

        mu_q = y_flat.mean(dim=-1)         # (F,)
        var_q = y_flat.var(dim=-1, unbiased=False) + self.eps  # (F,)
        logvar_q = torch.log(var_q)       # (F,)

        mu_m = 0.5 * (mu_p + mu_q)        # (F,)
        var_m = 0.25 * (var_p + var_q + (mu_p - mu_q)**2) + self.eps  # (F,)
        logvar_m = torch.log(var_m)       # (F,)

        # KL(P || M)
        kl_pm = 0.5 * (
            logvar_m - logvar_p +
            (var_p + (mu_p - mu_m)**2) / var_m - 1
        )  # (F,)

        # KL(Q || M)
        kl_qm = 0.5 * (
            logvar_m - logvar_q +
            (var_q + (mu_q - mu_m)**2) / var_m - 1
        )  # (F,)

        # JSD = 0.5*(KL(P||M) + KL(Q||M))
        jsd = 0.5 * (kl_pm + kl_qm).mean()

        return jsd


class HellingerDistance_be892f0(nn.Module):
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        :param x: (F, H, W, C)
        :param y: (F, H, W, C)
        """
        x_flat = x.flatten(start_dim=1)  # (F, D), D = H*W*C
        y_flat = y.flatten(start_dim=1)   # (F, D)

        mu_p = x_flat.mean(dim=-1)         # (F,)
        var_p = x_flat.var(dim=-1, unbiased=False) + self.eps  # (F,)

        mu_q = y_flat.mean(dim=-1)         # (F,)
        var_q = y_flat.var(dim=-1, unbiased=False) + self.eps  # (F,)

        var_sum = var_p + var_q  # (F,)
        mu_diff_sq = (mu_p - mu_q).pow(2)  # (F,)
        var_prod = var_p * var_q  # (F,)
        exp_term = torch.exp(-mu_diff_sq / (4 * var_sum + self.eps))  # (F,)
        cov_coeff = torch.sqrt(2 * torch.sqrt(var_prod) / (var_sum + self.eps))  # (F,)

        h_sq = 1.0 - cov_coeff * exp_term  # (F,)
        h_sq = torch.clamp(h_sq, min=0.0, max=1.0)

        hellinger = torch.sqrt(h_sq.mean() + self.eps)

        return hellinger

# ---------------------------------------------------------------------------
# 29d9d64 "chore: add dim." (2025-05-16) — the helper of the add-dim
# line holds only the two discrete softmax classes, with the
# ``single_pro`` option (use the input directly instead of flattening)
# and the additive-dimension strategy (paper §C.15: an extra constant
# logit column of value ``add_dim_value`` is concatenated before the
# softmax).
# ---------------------------------------------------------------------------

class JensenShannonDivergence_29d9d64(nn.Module):
    def __init__(self, eps=1e-8, single_pro=False, add_dim=False, add_dim_value=18.0):
        super().__init__()
        self.eps = eps
        self.single_pro = single_pro
        self.add_dim = add_dim
        self.add_dim_value = add_dim_value

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if not self.single_pro: # single_pro is False
            x_flat = x.flatten(start_dim=1)  # [F, D], D = H * W * C
            y_flat = y.flatten(start_dim=1)  # [F, D]
        else:
            x_flat = x
            y_flat = y

        if self.add_dim: # True
            x_flat = torch.cat([x_flat, self.add_dim_value * torch.ones(x_flat.shape[0], 1, device=x_flat.device)], dim=1)
            y_flat = torch.cat([y_flat, self.add_dim_value * torch.ones(y_flat.shape[0], 1, device=y_flat.device)], dim=1)

        p = F.softmax(x_flat, dim=-1)    # [F, D]
        q = F.softmax(y_flat, dim=-1)    # [F, D]
        m = 0.5 * (p + q)               # [F, D]

        log_p = torch.log(p + self.eps)
        log_q = torch.log(q + self.eps)
        log_m = torch.log(m + self.eps)

        # KL(P || M), KL(Q || M)
        kl_pm = F.kl_div(log_p, m, reduction='batchmean', log_target=False)
        kl_qm = F.kl_div(log_q, m, reduction='batchmean', log_target=False)

        jsd = 0.5 * (kl_pm + kl_qm)
        return jsd


class HellingerDistance_29d9d64(nn.Module):
    def __init__(self, eps=1e-8, min_prob=1e-10, single_pro=False, add_dim=False, add_dim_value=18.0):
        super().__init__()
        self.eps = eps
        self.min_prob = min_prob
        self.single_pro = single_pro
        self.add_dim = add_dim
        self.add_dim_value = add_dim_value

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if not self.single_pro: # single_pro is False
            x_flat = x.flatten(start_dim=1)  # [F, D], D = H * W * C
            y_flat = y.flatten(start_dim=1)  # [F, D]
        else:
            x_flat = x
            y_flat = y

        if self.add_dim: # True
            x_flat = torch.cat([x_flat, self.add_dim_value * torch.ones(x_flat.shape[0], 1, device=x_flat.device)], dim=1)
            y_flat = torch.cat([y_flat, self.add_dim_value * torch.ones(y_flat.shape[0], 1, device=y_flat.device)], dim=1)

        log_p = F.log_softmax(x_flat, dim=1)
        log_q = F.log_softmax(y_flat, dim=1)
        p = torch.exp(log_p)             # [F, D]
        q = torch.exp(log_q)             # [F, D]

        p = torch.clamp(p, min=self.min_prob)
        q = torch.clamp(q, min=self.min_prob)
        bc = torch.sum(torch.sqrt(p * q), dim=1)  # [F]

        bc_mean = bc.mean()
        hellinger_squared = 1.0 - bc_mean + self.eps
        hellinger_squared = torch.clamp(hellinger_squared, min=0.0)
        hellinger = torch.sqrt(hellinger_squared)
        return hellinger
    