"""Shared inspection protocol for key light shadows behind each ear."""

# Yaw is relative to the Studio light's built-in rightward rotation.
ANGLES={'left88':(0,25,-24),'right88':(-85,-106,-56)}


def shots():
    for view,angles in ANGLES.items():
        for angle in angles:
            yield f'{view}-key{angle}'


def flags(samples):
    """Report a missing or disabled key shadow and obvious second contours.

    The thresholds are inspection triggers in displayed luma units. Require
    a strong shadow for the relative check. At grazing incidence real skin
    detail can be a large fraction of a nearly absent shadow.
    """
    if set(samples)!=set(shots()):return ['Incomplete lit ear views']
    issues=[]
    for view in ANGLES:
        rows=[(k,v) for k,v in samples.items() if k.startswith(view+'-')]
        if max(v['p95'] for k,v in rows)<2.:
            issues.append('Missing cast shadow in '+view)
        for key,row in rows:
            high=row['band99']
            if high>2. or (row['p95']>15. and high>max(.9,row['p95']*.055)):
                issues.append('Check for a second shadow edge in '+key)
    return issues
