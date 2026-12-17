"""Standard motion parameters and lightweight CLI choices.

The generator and export command read this same catalog. The training sampler's
weighted/repeated motion list remains in ref_sin.py; available export choices
include every motion with default parameters, without changing that distribution.
"""

import random
from copy import deepcopy
from textwrap import fill

# Paper: 3.2.motion-strength (see ref_sin.py for the primary marker)
"""Influence of the motion strength parameters.

The strength hyperparameters of each motion family control how pronounced the
inter-frame motion variation is. Increasing them makes the synthesized training
videos impose stronger frame-to-frame correspondence constraints on the model,
which we find yields three effects: the learned editing tends to be more rigid,
the model converges faster, and on tasks such as object removal the resulting
edit intensity becomes larger. The defaults below are the moderate strength
setting used in the paper.
"""

STANDARD_MOTION_PARAMS = {'pan_left': {'distance': 1.0},
 'pan_right': {'distance': 1.0},
 'pan_up': {'distance': 1.0},
 'pan_down': {'distance': 1.0},
 'pan_random': {'max_distance': 1.0, 'min_segments': 2, 'max_segments': 5},
 'pan_left_reveal': {'distance': 0.5, 'edge_smoothness': 0.1},
 'pan_right_reveal': {'distance': 0.5, 'edge_smoothness': 0.1},
 'pan_up_reveal': {'distance': 0.5, 'edge_smoothness': 0.1},
 'pan_down_reveal': {'distance': 0.5, 'edge_smoothness': 0.1},
 'pan_random_reveal': {'max_distance': 0.5, 'min_segments': 2, 'max_segments': 5, 'edge_smoothness': 0.1},
 'zoom_in': {'min_scale': 1.0, 'max_scale': 5.0},
 'zoom_out': {'min_scale': 1.0, 'max_scale': 5.0},
 'zoom_random': {'min_scale': 1.0, 'max_scale': 5.0, 'min_segments': 2, 'max_segments': 4},
 'anticlockwise_rotation': {'max_angle': 45},
 'clockwise_rotation': {'max_angle': 45},
 'random_rotation': {'min_angle': -45, 'max_angle': 45, 'min_segments': 2, 'max_segments': 4},
 'elastic_motion': {'alpha': 100, 'sigma': 10},
 'stretch_global': {'min_stretch_x': 1.0,
                    'max_stretch_x': 1.5,
                    'min_stretch_y': 1.0,
                    'max_stretch_y': 1.5,
                    'min_segments': 2,
                    'max_segments': 4},
 'stretch_local': {'min_strength': 0.3,
                   'max_strength': 0.5,
                   'min_radius': 0.3,
                   'max_radius': 0.5,
                   'min_points': 1,
                   'max_points': 3},
 'pan_down_stretch_global': {'pan_distance': 1.0,
                             'min_stretch_x': 1.0,
                             'max_stretch_x': 1.5,
                             'min_stretch_y': 1.0,
                             'max_stretch_y': 1.5},
 'pan_up_stretch_global': {'pan_distance': 1.0,
                           'min_stretch_x': 1.0,
                           'max_stretch_x': 1.5,
                           'min_stretch_y': 1.0,
                           'max_stretch_y': 1.5},
 'pan_left_stretch_global': {'pan_distance': 1.0,
                             'min_stretch_x': 1.0,
                             'max_stretch_x': 1.5,
                             'min_stretch_y': 1.0,
                             'max_stretch_y': 1.5},
 'pan_right_stretch_global': {'pan_distance': 1.0,
                              'min_stretch_x': 1.0,
                              'max_stretch_x': 1.5,
                              'min_stretch_y': 1.0,
                              'max_stretch_y': 1.5},
 'zoom_in_stretch_global': {'min_scale': 1.0,
                            'max_scale': 5.0,
                            'min_stretch_x': 1.0,
                            'max_stretch_x': 1.5,
                            'min_stretch_y': 1.0,
                            'max_stretch_y': 1.5},
 'zoom_out_stretch_global': {'min_scale': 1.0,
                             'max_scale': 5.0,
                             'min_stretch_x': 1.0,
                             'max_stretch_x': 1.5,
                             'min_stretch_y': 1.0,
                             'max_stretch_y': 1.5},
 'zoom_random_stretch_global': {'min_scale': 1.0,
                                'max_scale': 5.0,
                                'min_stretch_x': 1.0,
                                'max_stretch_x': 1.5,
                                'min_stretch_y': 1.0,
                                'max_stretch_y': 1.5},
 'clockwise_rotation_stretch_global': {'max_angle': 45,
                                       'min_stretch_x': 1.0,
                                       'max_stretch_x': 1.5,
                                       'min_stretch_y': 1.0,
                                       'max_stretch_y': 1.5},
 'anticlockwise_rotation_stretch_global': {'max_angle': 45,
                                           'min_stretch_x': 1.0,
                                           'max_stretch_x': 1.5,
                                           'min_stretch_y': 1.0,
                                           'max_stretch_y': 1.5},
 'random_rotation_stretch_global': {'min_angle': -45,
                                    'max_angle': 45,
                                    'min_stretch_x': 1.0,
                                    'max_stretch_x': 1.5,
                                    'min_stretch_y': 1.0,
                                    'max_stretch_y': 1.5},
 'pan_down_stretch_local': {'pan_distance': 1.0,
                            'min_strength': 0.3,
                            'max_strength': 0.5,
                            'min_radius': 0.3,
                            'max_radius': 0.5},
 'pan_up_stretch_local': {'pan_distance': 1.0,
                          'min_strength': 0.3,
                          'max_strength': 0.5,
                          'min_radius': 0.3,
                          'max_radius': 0.5},
 'pan_left_stretch_local': {'pan_distance': 1.0,
                            'min_strength': 0.3,
                            'max_strength': 0.5,
                            'min_radius': 0.3,
                            'max_radius': 0.5},
 'pan_right_stretch_local': {'pan_distance': 1.0,
                             'min_strength': 0.3,
                             'max_strength': 0.5,
                             'min_radius': 0.3,
                             'max_radius': 0.5},
 'zoom_in_stretch_local': {'min_scale': 1.0,
                           'max_scale': 5.0,
                           'min_strength': 0.3,
                           'max_strength': 0.5,
                           'min_radius': 0.3,
                           'max_radius': 0.5},
 'zoom_out_stretch_local': {'min_scale': 1.0,
                            'max_scale': 5.0,
                            'min_strength': 0.3,
                            'max_strength': 0.5,
                            'min_radius': 0.3,
                            'max_radius': 0.5},
 'zoom_random_stretch_local': {'min_scale': 1.0,
                               'max_scale': 5.0,
                               'min_strength': 0.3,
                               'max_strength': 0.5,
                               'min_radius': 0.3,
                               'max_radius': 0.5},
 'clockwise_rotation_stretch_local': {'max_angle': 45,
                                      'min_strength': 0.3,
                                      'max_strength': 0.5,
                                      'min_radius': 0.3,
                                      'max_radius': 0.5},
 'anticlockwise_rotation_stretch_local': {'max_angle': 45,
                                          'min_strength': 0.3,
                                          'max_strength': 0.5,
                                          'min_radius': 0.3,
                                          'max_radius': 0.5},
 'random_rotation_stretch_local': {'min_angle': -45,
                                   'max_angle': 45,
                                   'min_strength': 0.3,
                                   'max_strength': 0.5,
                                   'min_radius': 0.3,
                                   'max_radius': 0.5}}

MOTION_TYPES = tuple(STANDARD_MOTION_PARAMS)


def motion_groups():
    """Group all supported names for README tables and command-line help."""
    groups = {}
    for name in MOTION_TYPES:
        if "_stretch_" in name:
            family = "Pan" if name.startswith("pan_") else "Zoom" if name.startswith("zoom_") else "Rotation"
            group = family + (" + global stretch" if name.endswith("_global") else " + local stretch")
        elif name.startswith("pan_"):
            group = "Reveal pan" if name.endswith("_reveal") else "Pan"
        elif name.startswith("zoom_"):
            group = "Zoom"
        elif "rotation" in name:
            group = "Rotation"
        elif name.startswith("stretch_"):
            group = "Stretch"
        else:
            group = "Elastic"
        groups.setdefault(group, []).append(name)
    return groups


def motion_help():
    """Readable complete choice list, available without importing torch."""
    lines = [f"Available motion types ({len(MOTION_TYPES)}):"]
    for group, names in motion_groups().items():
        lines.append(group + ":")
        lines.append(fill(", ".join(names), width=88, initial_indent="  ", subsequent_indent="  "))
    return "\n".join(lines)


# Paper: C.12.motion-scale-param (appendix subsec "Exploration of Motion Strength Parameters")
def scale_param(a, b, s):
    """Affine interpolation between two strength bounds (paper §C.12).

    Equation: motion.scale-param

    Implemented formula:
        scale_param(a, b, s) = a + (b - a) * s

    Paper / implementation: ``s`` is the frame-length scale factor in [0,1]; this
    is the paper's affine map, matching the repository implementation
    ``scale_param(min_val, max_val, factor) = min_val + (max_val - min_val)*factor``.
    """
    return a + (b - a) * s


# Paper: C.12.motion-frame-scale (appendix subsec "Exploration of Motion Strength Parameters")
def frame_scale_factor(num_frames, fmin=13, fmax=61):
    """Clamped linear progress of the frame count between Fmin and Fmax.

    Equation: motion.frame-scale

    Implemented formula:
        s = max(0, min(1, (F - Fmin) / (Fmax - Fmin)))

    where F = num_frames, Fmin = fmin = 13, Fmax = fmax = 61.
    """
    if fmax <= fmin:
        raise ValueError("fmax must be greater than fmin")
    progress = (num_frames - fmin) / (fmax - fmin)
    return max(0.0, min(1.0, progress))


# Paper: C.12.motion-strength-schedule (appendix subsec "Exploration of Motion Strength Parameters")
# The appendix explored the rotation maximum angle as U(45, scale_param(300, 1000, s)),
# scale_param(45, 100, s), and U(45, scale_param(45, 1000, s)); the bound pair below
# implements the third configuration, and the first two amount to swapping the
# ``(45.0, 1000.0)`` bounds for ``(300.0, 1000.0)`` or ``(45.0, 100.0)``.
_FRAME_SCALED_STRENGTH_FIELDS = {
    "max_angle": (45.0, 1000.0),
}
_FRAME_SCALED_SEGMENT_FIELDS = {
    # multi-segment families: floor(scale_param(6, 10, s))
    "max_segments": (6, 10),
}


def frame_scaled_motion_params(num_frames, base_params=None, rng=None, fmin=13, fmax=61):
    """Build a frame-length-conditioned copy of the motion strength parameters.

    Equation: motion.frame-scaled

    Implemented formula:
        s = frame_scale_factor(num_frames, fmin, fmax)
        for each strength bound b in base_params: b_scaled = scale_param(lo, hi, s)
        for each multi-segment count n: n_scaled = floor(scale_param(6, 10, s))

    Paper / implementation: This is the frame-length-conditioned motion strength
    schedule described in the appendix; it is opt-in. The default
    ``STANDARD_MOTION_PARAMS`` (moderate, fixed) remain unchanged unless a caller
    explicitly passes the returned dict as ``motion_params``.
    """
    rng = random if rng is None else rng
    params = deepcopy(base_params if base_params is not None else STANDARD_MOTION_PARAMS)
    s = frame_scale_factor(num_frames, fmin=fmin, fmax=fmax)
    for motion_name, fields in params.items():
        if not isinstance(fields, dict):
            continue
        for field, (lo, hi) in _FRAME_SCALED_STRENGTH_FIELDS.items():
            if field not in fields:
                continue
            value = scale_param(lo, hi, s)
            fields[field] = rng.uniform(min(lo, value), max(lo, value))
        for field, (lo, hi) in _FRAME_SCALED_SEGMENT_FIELDS.items():
            if field not in fields:
                continue
            fields[field] = int(scale_param(lo, hi, s))
    return params
