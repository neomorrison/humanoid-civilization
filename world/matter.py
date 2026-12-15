"""Loose matter and what hands can do to it.

There are no items here: no names, no recipes, no list of things that can be made. A piece of matter is a row of
numbers (what it is made of, its size, its edge, how wet and hot it is, what it is joined to). Hands can pull, strike,
cut, bend, twist, press, tie and heat. Whether a result is any use is worked out from the same numbers afterwards."""
import numpy as np
from numba import njit
# what matter is like
DENS, STIFF, STRONG, TOUGHN, STRAIN, HARD, GLASS, FIRE, CLAYEY, WARM, LEAK, SOFT = range(12)
PROPS = ['kg per m3', 'stiffness GPa', 'pull strength MPa', 'tearing energy kJ/m2', 'stretch before breaking', 'hardness', 'sharp when broken',
         'heat when burnt MJ/kg', 'sets hard when fired', 'holds warmth', 'lets water through', 'can be shaped wet']
STUFF = ['wood', 'bark', 'stalk', 'hide', 'bone', 'stone', 'glass stone', 'clay', 'dirt', 'sand', 'ore', 'crystal', 'black rock', 'sap', 'flesh', 'leaf']
#                   dens   stiff strong tough strain hard glass fire clay warm leak soft
BASE = np.array([ [ 650.,  10.,  80.,  12.,  .016, 2.5, .10, 16., .0, .35, .30, .0],     # wood
                  [ 420.,  .40,  60.,   9.,  .120, 1.0, .00, 15., .0, .60, .45, .0],     # bark
                  [ 300.,  .80,  45.,   4.,  .060, 0.8, .00, 15., .0, .70, .90, .0],     # stalk
                  [ 950.,  .05,  22.,  20.,  .350, 0.7, .00, 12., .0, .90, .06, .0],     # hide
                  [1850.,  17., 120.,   3.,  .012, 4.0, .45,  5., .0, .20, .05, .0],     # bone
                  [2600.,  50.,  12.,  .12,  .001, 6.5, .35,  0., .0, .05, .02, .0],     # stone
                  [2500.,  70.,  40.,  .02,  .001, 7.2, .98,  0., .0, .05, .00, .0],     # glass stone
                  [1800.,  .05,  .25,  .05,  .040, 0.5, .00,  0., 1., .12, .08, 1.],     # clay
                  [1400.,  .02,  .04,  .02,  .010, 0.4, .00,  0., .1, .15, .80, .5],     # dirt
                  [1600.,  .02,  .00,  .00,  .001, 0.4, .00,  0., .0, .10, 1.0, .0],     # sand
                  [4200.,  90.,  20.,  .10,  .001, 5.5, .20,  0., .0, .02, .02, .0],     # ore
                  [2900.,  60.,  15.,  .05,  .002, 7.5, .70,  0., .0, .05, .00, .0],     # crystal
                  [1300.,   4.,   4.,  .05,  .001, 2.0, .20, 30., .0, .10, .05, .0],     # black rock
                  [1050.,  .30,   3.,  .30,  .150, 0.6, .00, 35., .0, .20, .00, 1.],     # sap
                  [1050.,  .01,  .40,   1.,  .300, 0.3, .00,  4., .0, .30, .30, .0],     # flesh
                  [ 250.,  .20,   5.,  .60,  .080, 0.3, .00, 14., .0, .55, .50, .0]])    # leaf
# one piece of matter
KIND, MASS, LEN, WID, THK, HOLLOW, EDGE, WET, TEMP, SET, GROUP, JOINT, CHARGE, HOLDER, PX, PY, COOKED, CURVE = range(18); NT = 18
WATERK = 1000.
ARM = 60.          # joules in one swing of an average arm
PULL = 280.        # newtons an average arm can pull

def world_stuff(seed):
    """Every world's matter differs a little, so nothing learned about Earth is exactly right here."""
    r = np.random.default_rng(seed + 404); M = BASE * np.exp(r.normal(0, .10, BASE.shape)); M[:, [GLASS, CLAYEY, WARM, LEAK, SOFT]] = np.clip(M[:, [GLASS, CLAYEY, WARM, LEAK, SOFT]], 0, 1); return M

@njit(cache=True)
def piece(k, mass, ln, wd, dens):
    q = np.zeros(NT); q[KIND] = k; q[MASS] = mass; q[LEN] = ln; q[WID] = wd; q[THK] = mass / dens / (ln * wd); q[EDGE] = 8.; q[TEMP] = 15.; q[GROUP] = -1; q[HOLDER] = -1; return q

@njit(cache=True)
def edge_of(M, k): return .02 + 9. * (1 - M[k, GLASS]) ** 3                     # edge radius in mm after a break

@njit(cache=True)
def pieces_mass(T): return T[:, MASS].sum()

@njit(cache=True)
def swing(m, arm): return np.sqrt(2 * arm * ARM / (m + .6))                      # m/s: light things are still held back by the arm itself

@njit(cache=True)
def strike(M, a, b, arm, where):
    """Hit b with a. Returns (what happened, new piece). 0 nothing, 1 b broke, 2 a broke."""
    v = swing(a[MASS], arm); E = .5 * a[MASS] * v * v; ka = int(a[KIND]); kb = int(b[KIND])
    ha = M[ka, HARD] + 3 * a[SET] * M[ka, CLAYEY]; hb = M[kb, HARD] + 3 * b[SET] * M[kb, CLAYEY]
    t = b if ha >= hb * .8 else a; k = int(t[KIND]); hit = a if t is b else b
    part = min(1., hb / max(.1, ha)) if t is b else min(1., ha / max(.1, hb))      # soft things swallow the blow
    area = min(t[WID], t[LEN]) * t[THK]; tough = M[k, TOUGHN] * (1 - .6 * t[SET] * M[k, CLAYEY]) * 1000
    need = tough * area * (.25 + min(8., hit[EDGE]) / 8) + .4
    if M[k, STRAIN] > .1 and hit[EDGE] > 1.5: return 0, t                           # limp things just give way
    if E * part < need: return 0, t
    f = min(.9, max(.1, where)); new = t.copy()
    if t[LEN] >= t[WID]: new[LEN] = t[LEN] * (1 - f); t[LEN] *= f
    else: new[WID] = t[WID] * (1 - f); t[WID] *= f
    new[MASS] = t[MASS] * (1 - f); t[MASS] *= f; new[HOLLOW] = 0.; t[HOLLOW] = 0.
    e = edge_of(M, k); new[EDGE] = e * np.exp(np.random.normal() * .5); t[EDGE] = e * np.exp(np.random.normal() * .5); t[GROUP] = -1; new[GROUP] = -1
    return (1 if t is b else 2), new

@njit(cache=True)
def cut(M, a, b, arm, where, way):
    """Draw a's edge across b. way 0: across the length, 1: along it, 2: peel a layer off, 3: scrape out the middle."""
    ka = int(a[KIND]); kb = int(b[KIND])
    if M[ka, HARD] <= M[kb, HARD] or a[EDGE] > 3: return 0, b.copy()
    L, W, H = b[LEN], b[WID], b[THK]; area = W * H if way == 0 else (L * H if way == 1 else L * W); f = min(.9, max(.1, where))
    if way == 3: area = 6 * L * W
    work = M[kb, TOUGHN] * 1000 * area * (.3 + a[EDGE]); strokes = work / (arm * ARM)
    if strokes > 60: return 0, b.copy()
    new = b.copy(); new[HOLLOW] = 0.
    if way == 0: new[LEN] = L * (1 - f); b[LEN] = L * f
    elif way == 1: new[WID] = W * (1 - f); b[WID] = W * f
    elif way == 2: new[THK] = H * (1 - f); b[THK] = H * f
    else:
        if H < .04: return 0, b.copy()
        f = 1 - min(.7, f); b[HOLLOW] += L * W * H * (1 - f); new[THK] = H * (1 - f)     # the walls stay, the middle comes out
    new[MASS] = b[MASS] * (1 - f); b[MASS] *= f; a[EDGE] += .02 * strokes * (1.2 - min(1., M[ka, HARD] / 8)); new[GROUP] = -1
    return 1 + int(strokes), new

@njit(cache=True)
def bend(M, b, arm, how):
    """Bend b by a share of its length. Returns joules stored, or -1 if it snapped. Wet shapeable matter stays bent."""
    k = int(b[KIND]); strain = b[THK] * 4 * how / max(.05, b[LEN])
    if M[k, SOFT] > 0 and b[WET] > .25 and b[SET] == 0: b[CURVE] = how; return 0.
    lim = M[k, STRAIN] * (1 + .6 * b[WET]) * (1 - .9 * b[SET])
    I = b[WID] * b[THK] ** 3 / 12; x = how * b[LEN]; F = 48 * M[k, STIFF] * 1e9 * I * x / b[LEN] ** 3
    top = PULL * arm
    if F > top: x *= top / F; strain *= top / F; F = top
    if strain > lim: return -1.
    return .5 * F * x * (.92 - min(.6, 2 * M[k, STRAIN]))                            # rubbery things give little back

@njit(cache=True)
def twist(M, a, b):
    """Twist two limp, thin things together end over end: longer, and they grip each other."""
    ka = int(a[KIND]); kb = int(b[KIND])
    for q in (a, b):
        if M[int(q[KIND]), STRAIN] < .05 or q[THK] * 30 > q[LEN] or q[SET] > 0: return False
    ln = .75 * (a[LEN] + b[LEN]); m = a[MASS] + b[MASS]; k = ka if M[ka, STRONG] < M[kb, STRONG] else kb
    side = np.sqrt(m / M[k, DENS] / ln); a[KIND] = k; a[LEN] = ln; a[WID] = side; a[THK] = side; a[MASS] = m; a[WET] = .5 * (a[WET] + b[WET]); a[HOLLOW] = 0.; return True

@njit(cache=True)
def pull_strength(M, c):
    """Newtons a limp piece can hold before it parts."""
    return M[int(c[KIND]), STRONG] * 1e6 * c[WID] * c[THK] * .5

@njit(cache=True)
def tie(M, c, a, b):
    """Wrap c round a and b. Returns the strength of the joint in newtons (0 if it will not hold)."""
    k = int(c[KIND])
    if M[k, STRAIN] < .05 or c[THK] > .03: return 0.
    grip = 2 * (min(a[WID], a[LEN]) + a[THK] + min(b[WID], b[LEN]) + b[THK]); turns = c[LEN] / max(.02, grip)
    return pull_strength(M, c) * min(1., turns / 3) if turns > 1 else 0.

@njit(cache=True)
def stick(M, c, a, b):
    """Put c between a and b as glue: works when c is wet or warm, and holds once it has set or dried."""
    k = int(c[KIND]); return M[k, SOFT] * M[k, STRONG] * 1e6 * min(a[LEN] * a[WID], b[LEN] * b[WID], c[MASS] / M[k, DENS] / .002) * .3 if M[k, SOFT] > 0 else 0.

@njit(cache=True)
def press(M, b, ln, wd, hollow):
    """Push wet, shapeable matter into another form. hollow: 0 solid .. 1 thin walls round an empty middle."""
    k = int(b[KIND])
    if M[k, SOFT] <= 0 or b[SET] > 0 or b[WET] < .2: return False
    V = b[MASS] / M[k, DENS]; s = V ** (1 / 3.); ln = min(8 * s, max(.4 * s, ln)); wd = min(8 * s, max(.4 * s, wd)); b[LEN] = ln; b[WID] = wd; b[THK] = V / (ln * wd)
    if hollow > .05:                                                              # walls thinner than the stuff can bear fall in
        room = V * 5 * hollow; wall = V / (4.8 * (room + V) ** (2 / 3.)); weak = .004 + .02 * (1 - M[k, CLAYEY]) + .03 * max(0., b[WET] - .6)
        if wall < weak: b[HOLLOW] = 0.; return False
        b[HOLLOW] = room; side = (room + V) ** (1 / 3.); b[LEN] = side; b[WID] = side; b[THK] = wall
    else: b[HOLLOW] = 0.
    return True

@njit(cache=True)
def heat(M, b, temp, days):
    """Hold b at a temperature. Returns megajoules it gives off by burning; what burns turns to ash and smoke."""
    k = int(b[KIND]); b[TEMP] = temp; out = 0.
    if temp > 60: b[WET] = max(0., b[WET] - days * (temp - 40) / 8)
    else: b[WET] = max(0., b[WET] - days * .25)
    if b[WET] > .15: b[TEMP] = min(temp, 100.)
    if b[TEMP] > 280 and M[k, FIRE] > 8:
        f = min(1., days * 12 * min(1., .02 / max(.002, b[THK]))); out = b[MASS] * f * M[k, FIRE]; b[MASS] *= 1 - f
    if b[TEMP] > 550 and M[k, CLAYEY] > .3 and b[WET] < .1: b[SET] = min(1., b[SET] + days * 4)
    if k >= 14 and 60 < b[TEMP] <= 280: b[COOKED] = min(1., b[COOKED] + days * 6 * (b[TEMP] - 40) / 100)
    return out

# two things that are true here and not on Earth
@njit(cache=True)
def weight(M, b):
    """Newtons. Ore pulls downward less the hotter it is; very hot ore pulls up. Its mass does not change."""
    g = 9.8
    if int(b[KIND]) == 10: g *= 1 - max(0., b[TEMP] - 300) / 500
    return b[MASS] * g

@njit(cache=True)
def jolt(b, joules):
    """Crystal swallows blows and keeps them, then lets go of everything at once when it is over-full."""
    if int(b[KIND]) != 11: return 0.
    b[CHARGE] += joules; full = 400 * b[MASS]
    if b[CHARGE] > full: e = b[CHARGE]; b[CHARGE] = 0.; return e
    return 0.

# what any piece happens to do, whatever it was meant for
@njit(cache=True)
def holds_water(M, b):
    """(litres it can hold, share that seeps away each day)"""
    k = int(b[KIND]); leak = M[k, LEAK] * (1 - .9 * b[SET] * M[k, CLAYEY]); melts = M[k, SOFT] > .3 and b[SET] < .5 and k != 13
    return b[HOLLOW] * 1000, min(1., leak * .05 / max(.004, b[THK])) + (.5 if melts else 0.)

@njit(cache=True)
def covers(M, b, skin):
    """(share of a body it can lie against, warmth it keeps in, blow it takes the sting out of, weight)"""
    k = int(b[KIND]); limp = M[k, STRAIN] * .035 / max(.0005, b[THK]) * min(1., 3 / max(.01, M[k, STIFF] * 8))
    if limp < .35: return 0., 0., 0., b[MASS]
    a = min(1., b[LEN] * b[WID] / skin); return a, a * M[k, WARM] * min(1., b[THK] / .012) * (1 - .7 * b[WET]), a * M[k, TOUGHN] * b[THK] * 20, b[MASS]

@njit(cache=True)
def pierces(M, b, joules):
    """How deep (cm) a blow with this drives into flesh."""
    return min(40., joules / (1.2 * (.25 + b[EDGE]) * max(.3, 100 * min(b[THK], b[WID])) ** .7)) if M[int(b[KIND]), HARD] > 1.5 else 0.

@njit(cache=True)
def reach_under(M, b):
    """Metres b can lie across a gap carrying its own weight and a load like it (a beam)."""
    k = int(b[KIND]); s = M[k, STRONG] * 1e6 * (1 + 2 * b[SET] * M[k, CLAYEY]) * .4; w = M[k, DENS] * 9.8 * 2
    return min(b[LEN], np.sqrt(s * b[THK] * 4 / (3 * w)))

@njit(cache=True)
def flung(M, spring, cordN, stored, shot, arm):
    """Speed a light thing leaves at when a bent thing with a cord across it is let go, against the bare arm."""
    bare = swing(shot[MASS], arm) * (1. if shot[MASS] > .15 else .85)
    if stored <= 0 or cordN < 2 * PULL * arm: return 0., bare
    return np.sqrt(2 * stored * .75 / (shot[MASS] + .12 * spring[MASS])), bare
