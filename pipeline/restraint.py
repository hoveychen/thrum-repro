"""Everyday-range expression briefs, opted into with "expressionRange": "restrained" in recipe.json.

The default studies ask for theatrical extremes, and the rig replays the captured range at
full weight. These briefs keep the same action and control for each study but bound its size.
Limits are inner-lip gaps in millimetres, on the scale of a 62.5 mm pupil distance.
"""
import json

LIMITS = {'closedSmile':0,'gentle':5,'full':8,'laugh':18,'parted':3,'jaw':28,'pucker':0,'anger':0,
          'surprise':15,'A':16,'E':8,'O':12,'U':6,'F':4,'M':0,'stretch':22,'compress':0}
SMILE_WIDTH = 62          # mm between the mouth corners, for every smile
SMILES = ('closedSmile','gentle','full','laugh','stretch')

RANGE = """The size of the expression is the understated everyday range of a calm, reserved East Asian adult in ordinary conversation, photographed candidly. Never theatrical, never a stock-photo grin, no strained neck, no bulging eyes. The mouth stays close to its resting width. """

STUDIES = {
    'closedSmile': 'A small warm CLOSED mouth smile of recognition. Corners lift slightly. Both lips in full contact. No visible teeth.',
    'gentle': 'A soft polite social smile with lips parted just enough to see the lower edge of the upper incisors. Corners lift a little, jaw almost closed, soft cheeks, attentive eyes.',
    'full': 'A natural friendly smile in the middle of a conversation, the largest this person makes without laughing. Only the upper front teeth show, no gums. Jaw barely open, lower teeth covered by the lower lip. Cheeks lift softly, eyes narrow just a bit. Lips keep their thickness.',
    'laugh': 'A quiet, genuine chuckle at a friend\'s joke. Corners up, jaw relaxed open a little, eyes crinkle and slightly close, cheeks lift. Upper teeth show with only a hint of the lower teeth, no gums. Keep the head still and level.',
    'parted': 'Completely at rest with the lips relaxed and very slightly parted, as if just about to speak. A thin opening with a hint of incisor edge. No smile.',
    'jaw': 'Let the jaw hang open straight down, moderately, as when a doctor asks to look at the tongue. Lips slack, softer corners, relaxed cheeks and eyes. No smile, no strain.',
    'surprise': 'Mild real surprise at a piece of news. Brows and upper lids lift a little, lips fall loosely open in a small soft O.',
    'anger': 'Quiet displeasure. Brows draw down and inward, a small crease at the bridge of the nose, lids tense, lips pressed together and corners slightly lowered.',
    'pucker': 'Gather the lips forward together to the centre, as for a small kiss on the cheek. Lips closed. No smile.',
    'A': 'The speaking vowel AH in normal quiet speech, as in father, a relaxed oval opening. No smile.',
    'E': 'The speaking vowel EEE as in cheese in normal quiet speech, lips slightly wider than at rest, front teeth visible and just apart, a small dark gap of 2 to 3 mm between upper and lower incisor edges. Not a smile.',
    'O': 'The speaking vowel OH as in boat in normal quiet speech, a small round open lip shape.',
    'U': 'The speaking vowel OO as in blue in normal quiet speech, a small narrow hole, lips gently forward.',
    'F': 'Mid consonant F as in fire, upper front teeth just touching the soft inner edge of the lower lip.',
    'M': 'Mid consonant MMM, both lips fully pressed together with a slight roll inward.',
}
POSE = """Same single bald head capture, identical identity, same resolution, framing, position, focal length, color and flat diffuse illumination. Preserve the distribution of any facial hair as the jaw and lips move. Keep the lip corners legible. Change ONLY the expression, to a clear but believable facial action. Show real skin folding at pore level, no added age. """
ACTIONS = {
    'compress': 'Wrinkle the nose, draw the brows together, close the eyes firmly and press the lips together, lifting the cheeks, as at a sour taste.',
    'stretch': 'Delighted surprise: brows raised, eyes open a little wider with no white visible above the iris, and an open-mouthed happy smile. The upper teeth show, no gums, and the lower teeth form a single row partly hidden behind the lower lip.',
}


def limit(key):
    mm=LIMITS[key]
    if not mm:text='The lips stay in full contact along their whole length. '
    else:
        text=(f'HARD LIMIT: the open gap between the inner edges of the upper and lower lip at the centre is at most {mm} mm on this adult, '
              f'which is {mm/62.5:.0%} of the distance between the two pupils. If in doubt make it smaller. ')
    if key in SMILES:
        text+=f'HARD LIMIT: the mouth is at most {SMILE_WIDTH} mm wide corner to corner, no wider than the distance between the two pupils. '
    return text


def enabled(d):
    file=d/'recipe.json'
    return file.is_file() and json.loads(file.read_text()).get('expressionRange')=='restrained'


def study(d,key,default):
    """Brief for one fitted study. Subjects without the option keep the default text."""
    return RANGE+STUDIES[key]+' '+limit(key) if enabled(d) else default


def action(d,key,default):
    return POSE+RANGE+ACTIONS[key]+' '+limit(key) if enabled(d) else default
