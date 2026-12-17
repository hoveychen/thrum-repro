"""Choice of additional height inferred from diffuse luminance on the face."""
from portrait_capture import is_photo

MODES = ('hybrid', 'fields')


def use_luminance(cfg):
    """Keep the original two contributions for existing builds unless opted out."""
    mode = cfg.get('skinRelief', 'fields' if is_photo(cfg) else 'hybrid')
    if mode not in MODES:
        raise ValueError(f'Unknown skinRelief {mode!r}, expected one of {MODES}')
    return mode == 'hybrid'
