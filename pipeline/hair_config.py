"""Artist parameters shared by planning and offline builds."""
import re

STYLES = ('swept', 'curls', 'knot', 'crop')
OPTIONS = ('reference', *STYLES)
DEFAULTS = dict(style='swept', volume=False, maps=False, growth=False, seed=3187, guides=2600, children=27, cut=1., sides=1.,
                nape=1., lift=1., curl=1., part=.22, tuck=0., clump=.64, frizz=1., flyaways=.075,
                diameterUm=79., hairlineMm=-3., wind=.42, color='auto', silver='auto', roughness=.32)
# Distances in mm, percentages as fractions. Ratios above 1 increase the effect.
LIMITS = dict(seed=(0, 2**31-1), guides=(500, 4500), children=(4, 36), cut=(.12, 1),
              sides=(.12, 1), nape=(.12, 1), lift=(.4, 1.8), curl=(0, 1.6), part=(-.55, .55),
              tuck=(-1,1), clump=(0, 1), frizz=(0, 2), flyaways=(0, .22), diameterUm=(40, 125),
              hairlineMm=(-17, 12), wind=(0, 1), silver=(0, 1), roughness=(.18, .6))
# Absent unless a recipe asks for it, so saved recipes keep their exact form.
# temples: how far to trust the portrait's own hair edge down to the sideburns.
# Only for hair combed off the face, where the visible edge is the root line.
OPTIONAL = dict(temples=(0, 1))


def settings(values):
    if not isinstance(values, dict) or set(values) - DEFAULTS.keys() - OPTIONAL.keys():
        raise ValueError('Expected hair settings. Known fields are '+', '.join((*DEFAULTS, *OPTIONAL)))
    cfg = {**DEFAULTS, **values}
    if cfg['style'] not in OPTIONS:
        raise ValueError('Unknown hair style')
    if cfg['style']=='reference' and not cfg['volume']:
        raise ValueError('Reference hair requires an observed volume. Plan with --hair recipe --hair-study.')
    if any(type(cfg[key]) is not bool for key in ('volume','maps','growth')):
        raise ValueError('Set volume, maps and growth to true or false')
    if cfg['maps'] and not cfg['volume']:
        raise ValueError('Hair map registration requires the Studio hair volume')
    if not isinstance(cfg['color'], str) or not re.fullmatch('auto|#[A-Fa-f0-9]{6}', cfg['color']):
        raise ValueError('Use auto or #RRGGBB for hair color')
    # A hand-picked colour keeps the original single-pigment behaviour.
    if cfg['color']!='auto' and 'silver' not in values:cfg['silver']=0.
    for key, (lo, hi) in {**LIMITS, **{k:OPTIONAL[k] for k in OPTIONAL if k in values}}.items():
        value = cfg[key]
        if key=='silver' and value=='auto':continue
        if type(value) not in (int, float) or not lo <= value <= hi:
            raise ValueError(f'Hair {key} must be between {lo} and {hi}')
        if key in ('seed', 'guides', 'children') and type(value) is not int:
            raise ValueError(f'Hair {key} must be an integer')
    return cfg
