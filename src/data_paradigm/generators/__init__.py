"""Motion generators, imported individually without training dependencies."""

from importlib import import_module

_GENERATORS = {
    'WarpFieldGenerator': 'base',
    'WarpFieldGenerator_ref_sin': 'ref_sin',
    'WarpFieldGenerator_id_insert': 'id_insert',
    'WarpFieldGenerator_id_insert_small': 'id_insert_small',
    'WarpFieldGenerator_id_replace': 'id_replace',
    'WarpFieldGenerator_id_replace_background': 'id_replace_background',
    'WarpFieldGenerator_id_replace_cloth': 'id_replace_cloth',
    'WarpFieldGenerator_global': 'global_motion',
    'WarpFieldGenerator_recamera': 'recamera',
    'WarpFieldGenerator_dedistore': 'dedistortion',
    'WarpFieldGenerator_first_frame_propagation': 'ffp',
    'WarpFieldGenerator_lim': 'lim',
}

__all__ = list(_GENERATORS)


def __getattr__(name):
    if name not in _GENERATORS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module("." + _GENERATORS[name], __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
