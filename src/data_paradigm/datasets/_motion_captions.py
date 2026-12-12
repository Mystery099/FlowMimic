"""Shared "motion_type -> bilingual caption" mapping used by the FlowMimic dataset classes.

Extracted from the repeated ``if/elif`` caption chains that used to live inside each
dataset class's ``prepare_training_sample``. The semantics match the original chain
exactly: exact matches are resolved first, then the combined (``... in motion_type and
"stretch" in motion_type``) substring rules in the same order.
"""

from typing import Dict, List, Optional, Tuple


# Exact matches, ordered the same way the original elif chain resolved them.
# ``stretch_local_variant`` aliases ``stretch_local``; ``diff_stretch_local`` is the
# extra type produced only by the id_insert motion generator.
MOTION_CAPTIONS: Dict[str, List[str]] = {
    "pan_left": ["镜头向左移动。", "The camera pans left."],
    "pan_right": ["镜头向右移动。", "The camera pans right."],
    "pan_up": ["镜头向上移动。", "The camera pans up."],
    "pan_down": ["镜头向下移动。", "The camera pans down."],
    "pan_random": ["镜头随机平移。", "The camera pans randomly."],
    "pan_left_reveal": ["镜头向右移动。", "The camera pans right."],
    "pan_right_reveal": ["镜头向左移动。", "The camera pans left."],
    "pan_up_reveal": ["镜头向下移动。", "The camera pans down."],
    "pan_down_reveal": ["镜头向上移动。", "The camera pans up."],
    "pan_random_reveal": ["镜头随机平移。", "The camera pans randomly."],
    "zoom_in": ["镜头前移。", "The camera zooms in."],
    "zoom_out": ["镜头后移。", "The camera zooms out."],
    "zoom_random": ["镜头随机前后移动。", "The camera zooms randomly."],
    "anticlockwise_rotation": ["镜头逆时钟旋转。", "The camera rotates anticlockwise."],
    "clockwise_rotation": ["镜头顺时针旋转。", "The camera rotates clockwise."],
    "random_rotation": ["镜头随机旋转。", "The camera rotates randomly."],
    "stretch_global": ["镜头全局拉伸。", "The camera stretches globally."],
    "stretch_local": ["镜头局部拉伸。", "The camera stretches locally."],
    "stretch_local_variant": ["镜头局部拉伸。", "The camera stretches locally."],
    "elastic_motion": ["镜头弹性运动。", "The camera moves elastic."],
    "orbital": ["镜头晃动。", "The camera shakes."],
    "spiral": ["镜头晃动。", "The camera shakes."],
    "wave": ["镜头晃动。", "The camera shakes."],
    "camera_shake": ["镜头晃动。", "The camera shakes."],
    "breathing": ["镜头晃动。", "The camera shakes."],
    "dutch_angle": ["镜头晃动。", "The camera shakes."],
    "macro_motion": ["镜头晃动。", "The camera shakes."],
    "composite": ["镜头复合运动。", "The camera moves composite."],
    "diff_stretch_local": ["镜头局部拉伸。", "The camera stretches locally."],
}

# Combined / compound motion-type rules, resolved in order; each requires both the
# given keyword and ``"stretch"`` to be substrings of the motion type.
_COMBO_RULES: List[Tuple[str, List[str]]] = [
    ("pan", ["镜头平移和拉伸。", "The camera pans and stretches."]),
    ("zoom_in", ["镜头前移和拉伸。", "The camera zooms in and stretches."]),
    ("zoom_out", ["镜头后移和拉伸。", "The camera zooms out and stretches."]),
    ("zoom_random", ["镜头随机前后移动和拉伸。", "The camera zooms randomly and stretches."]),
    ("rotation", ["镜头旋转和拉伸。", "The camera rotates and stretches."]),
]


# Motion types only present when the exploration-stage generators are used; the
# shorter caption chains in the dedistortion / color-correction datasets never
# knew about them, so the non-extended lookup must not either.
_EXTENDED_ONLY = {
    "stretch_local_variant",
    "orbital",
    "spiral",
    "wave",
    "camera_shake",
    "breathing",
    "dutch_angle",
    "macro_motion",
    "composite",
    "diff_stretch_local",
}


def motion_caption_for(motion_type: str, extended: bool = True) -> Optional[List[str]]:
    """Return the ``[zh, en]`` caption for ``motion_type``, or ``None`` if unmatched.

    ``extended=False`` reproduces the shorter caption chains of the
    dedistortion / color-correction datasets (exploration-stage motion types
    are not annotated there).
    """
    if not extended and motion_type in _EXTENDED_ONLY:
        return None
    caption = MOTION_CAPTIONS.get(motion_type)
    if caption is not None:
        return caption
    for keyword, caption in _COMBO_RULES:
        if keyword in motion_type and "stretch" in motion_type:
            return caption
    return None


# The recamera dataset chain is camera-centric for zoom: ``zoom_in`` zooms the
# camera in, so the scene appears to zoom out ("镜头后移" / "zooms out"), the
# opposite of the shared mapping above. It additionally annotates the
# recamera-only light-* aliases and the pan/zoom/rotation composites that the
# recamera motion generator can emit.
RECAMERA_MOTION_CAPTIONS: Dict[str, List[str]] = {
    "pan_left": ["镜头向左移动。", "The camera pans left."],
    "pan_right": ["镜头向右移动。", "The camera pans right."],
    "pan_up": ["镜头向上移动。", "The camera pans up."],
    "pan_down": ["镜头向下移动。", "The camera pans down."],
    "light_pan_random": ["镜头随机平移。", "The camera pans randomly."],
    "pan_random": ["镜头随机平移。", "The camera pans randomly."],
    "pan_left_reveal": ["镜头向右移动。", "The camera pans right."],
    "pan_right_reveal": ["镜头向左移动。", "The camera pans left."],
    "pan_up_reveal": ["镜头向下移动。", "The camera pans down."],
    "pan_down_reveal": ["镜头向上移动。", "The camera pans up."],
    "pan_random_reveal": ["镜头随机平移。", "The camera pans randomly."],
    "zoom_in": ["镜头后移。", "The camera zooms out."],
    "zoom_out": ["镜头前移。", "The camera zooms in."],
    "light_zoom_random": ["镜头随机前后移动。", "The camera zooms randomly."],
    "zoom_random": ["镜头随机前后移动。", "The camera zooms randomly."],
    "anticlockwise_rotation": ["镜头逆时钟旋转。", "The camera rotates anticlockwise."],
    "clockwise_rotation": ["镜头顺时针旋转。", "The camera rotates clockwise."],
    "light_rotation_random": ["镜头随机旋转。", "The camera rotates randomly."],
    "random_rotation": ["镜头随机旋转。", "The camera rotates randomly."],
    "stretch_global": ["镜头全局拉伸。", "The camera stretches globally."],
    "stretch_local": ["镜头局部拉伸。", "The camera stretches locally."],
    "elastic_motion": ["镜头弹性运动。", "The camera moves elastic."],
    "composite_pan_zoom": ["镜头随机平移和前后移动。", "The camera pans and zooms randomly."],
    "light_rotation_pan": ["镜头随机旋转和平移。", "The camera rotates and pans randomly."],
    "light_rotation_zoom": ["镜头随机旋转和前后移动。", "The camera rotates and zooms randomly."],
    "light_pan_zoom": ["镜头随机平移和前后移动。", "The camera pans and zooms randomly."],
}


def recamera_motion_caption_for(motion_type: str) -> Optional[List[str]]:
    """Recamera-specific caption lookup (camera-centric zoom semantics, no combo rules)."""
    return RECAMERA_MOTION_CAPTIONS.get(motion_type)
