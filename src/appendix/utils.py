"""Re-export of the packed-sequence ``flatten`` / ``unflatten`` helpers.

Canonical definitions live in
``modality_mimicry/modality_mimic_generation_loss.py``; this module re-exports
them so the appendix files keep a single import site.
"""

from modality_mimicry.modality_mimic_generation_loss import flatten, unflatten

__all__ = ["flatten", "unflatten"]