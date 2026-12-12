"""FlowMimic data paradigms with independently usable motion generators.

Dataset classes and VERSION_TO_DATASET retain their public names. They are loaded
on demand so exporting paired videos does not import the training data pipeline.
"""

from importlib import import_module

_GENERATOR_NAMES = (
    'WarpFieldGenerator',
    'WarpFieldGenerator_dedistore',
    'WarpFieldGenerator_first_frame_propagation',
    'WarpFieldGenerator_global',
    'WarpFieldGenerator_id_insert',
    'WarpFieldGenerator_id_insert_small',
    'WarpFieldGenerator_id_replace',
    'WarpFieldGenerator_id_replace_background',
    'WarpFieldGenerator_id_replace_cloth',
    'WarpFieldGenerator_lim',
    'WarpFieldGenerator_recamera',
    'WarpFieldGenerator_ref_sin',
)
_DATASET_NAMES = (
    'EditImageShotsDataset',
    'EditImageShotsDatasetMask',
    'EditImageShotsDatasetNf',
    'EditImageShotsDatasetNf_color_correction',
    'EditImageShotsDatasetNf_colorize',
    'EditImageShotsDatasetNf_dedistore',
    'EditImageShotsDatasetNf_first_frame_propagation',
    'EditImageShotsDatasetNf_first_frame_propagation_background',
    'EditImageShotsDatasetNf_first_frame_propagation_deletion',
    'EditImageShotsDatasetNf_first_frame_propagation_deletion_small',
    'EditImageShotsDatasetNf_first_frame_propagation_element_replace',
    'EditImageShotsDatasetNf_first_frame_propagation_id_insert',
    'EditImageShotsDatasetNf_first_frame_propagation_id_replace',
    'EditImageShotsDatasetNf_first_frame_propagation_insert',
    'EditImageShotsDatasetNf_first_frame_propagation_ref_mul',
    'EditImageShotsDatasetNf_id_add',
    'EditImageShotsDatasetNf_id_deletion',
    'EditImageShotsDatasetNf_id_deletion_background',
    'EditImageShotsDatasetNf_id_insert',
    'EditImageShotsDatasetNf_id_insert_accessory',
    'EditImageShotsDatasetNf_id_insert_local',
    'EditImageShotsDatasetNf_id_insert_mul',
    'EditImageShotsDatasetNf_id_insert_small',
    'EditImageShotsDatasetNf_id_insert_small_subject',
    'EditImageShotsDatasetNf_id_replace',
    'EditImageShotsDatasetNf_id_replace_background',
    'EditImageShotsDatasetNf_id_replace_cloth',
    'EditImageShotsDatasetNf_id_replace_color',
    'EditImageShotsDatasetNf_id_replace_color_tone',
    'EditImageShotsDatasetNf_id_replace_color_tone_brightness',
    'EditImageShotsDatasetNf_id_replace_face',
    'EditImageShotsDatasetNf_id_replace_head',
    'EditImageShotsDatasetNf_id_replace_lighting',
    'EditImageShotsDatasetNf_id_replace_stylization',
    'EditImageShotsDatasetNf_id_replace_texture',
    'EditImageShotsDatasetNf_image',
    'EditImageShotsDatasetNf_lighting',
    'EditImageShotsDatasetNf_movement',
    'EditImageShotsDatasetNf_recamera',
    'EditImageShotsDatasetNf_ref_mul',
    'EditImageShotsDatasetNf_ref_sin',
    'EditImageShotsDatasetNf_sense_contour',
    'EditImageShotsDatasetNf_restore',
    'EditImageShotsDatasetNf_sin_ref',
    'EditImageShotsDatasetNf_sin_ref_replace',
    'EditImageShotsDatasetNf_sin_ref_style_and_reverse',
    'EditImageShotsDatasetNf_stylization',
    'EditImageShotsDatasetNf_tone',
    'EditImageShotsDatasetNf_word',
    'EditImageShotsDatasetT',
    'EditImageShotsDatasetTi',
    'EditImageShotsDataset_color_correction',
    'EditImageShotsDataset_colorize',
    'EditImageShotsDataset_dedistore',
    'EditImageShotsDataset_expand_image',
    'EditImageShotsDataset_first_frame_propagation',
    'EditImageShotsDataset_first_frame_propagation_ref_mul',
    'EditImageShotsDataset_id_add',
    'EditImageShotsDataset_id_deletion',
    'EditImageShotsDataset_id_deletion_background',
    'EditImageShotsDataset_id_insert',
    'EditImageShotsDataset_id_insert_accessory',
    'EditImageShotsDataset_id_insert_small',
    'EditImageShotsDataset_id_insert_small_subject',
    'EditImageShotsDataset_id_replace',
    'EditImageShotsDataset_id_replace_background',
    'EditImageShotsDataset_id_replace_cloth',
    'EditImageShotsDataset_id_replace_color_tone',
    'EditImageShotsDataset_id_replace_color_tone_brightness',
    'EditImageShotsDataset_id_replace_face',
    'EditImageShotsDataset_id_replace_head',
    'EditImageShotsDataset_id_replace_lighting',
    'EditImageShotsDataset_id_replace_stylization',
    'EditImageShotsDataset_id_replace_texture',
    'EditImageShotsDataset_image',
    'EditImageShotsDataset_lighting',
    'EditImageShotsDataset_movement',
    'EditImageShotsDataset_ref_mul',
    'EditImageShotsDataset_ref_sin',
    'EditImageShotsDataset_restore',
    'EditImageShotsDataset_sense_contour',
    'EditImageShotsDataset_sin_ref',
    'EditImageShotsDataset_sin_ref_replace',
    'EditImageShotsDataset_sin_ref_style_and_reverse',
    'EditImageShotsDataset_stylization',
    'EditImageShotsDataset_tone',
    'EditImageShotsDataset_word',
)
__all__ = [*_GENERATOR_NAMES, *_DATASET_NAMES, "VERSION_TO_DATASET"]


def __getattr__(name):
    if name in _GENERATOR_NAMES:
        value = getattr(import_module(".generators", __name__), name)
    elif name in _DATASET_NAMES or name == "VERSION_TO_DATASET":
        value = getattr(import_module("._registry", __name__), name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
