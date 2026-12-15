"""Every animal, beings included, is the same kind of body with different inherited settings.
Minds are not here: all creatures run on one shared set of fixed instincts until minds are built."""
import numpy as np
from numba import njit
from .nature import DAY, YEAR, TOUGH, FOOD, LAPSE, CAP as FULLGROWN
from .land import S
CAP = 14000
# inherited settings
AM, LEG, STR, GUT, BR, FAT, FUR, SIGHT, MEAT, LIT, FEAR, HERD, AGG, CARE, PLAY, CALM = range(16); NG = 16
GENES = ['adult kg', 'legs', 'strength', 'gut', 'brain share', 'fat store', 'fur', 'sight', 'meat eating', 'litter', 'fear', 'herding', 'aggression', 'care', 'play', 'calm']
LO = np.array([1.5, .5, .4, 0., .0015, .06, 0., 3., 0., 1., 0., 0., 0., 0., .05, 0.])     # play never reaches zero
HI = np.array([4000., 2., 2.5, 1., .045, .6, 1., 16., 1., 8., 1., 1., 1., 1., 1., 1.])
THIN = FULLGROWN * .12                                                        # sparse growth is slow to gather; roots and crowns survive
LOGG = np.array([1, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0], np.bool_)
# body state
X, Y, HD, MASS, STORE, WATER, TIRED, AGE, SEX, PREG, HEALTH, SICK, IMMUNE, MODE, TX, TY, MOM, ID, MATURE, SPAN, LINE, TGT, WOMB, EASE, STAMP, GEN, MOMID, WET = range(28); NF = 28
REST, EAT, DRINK, FLEE, HUNT, MATE, SLEEP, FOLLOW, PLAYING = range(9)
# causes of death
CAUSES = ['hunger', 'thirst', 'killed', 'age', 'sickness', 'drowned', 'cold']
KINDS = {  # starting points:  kg  legs str gut brain  fat  fur sight meat litter fear herd agg care play calm
 'hare':    (0, 1100, [5.0, 1.25, .8, .75, .006, .25, .6, 7, 0., 3.5, .95, .2, .0, .2, .1, .3]),
 'grazer':  (1, 700, [55., 1.62, .9, .85, .0040, .25, .6, 9, 0., 1.1, .8, .9, .1, .5, .1, .5]),
 'giant':   (2, 60,  [950., 1.1, 1.5, .95, .0038, .30, .5, 8, 0., 1., .15, .9, .6, .9, .1, .6]),
 'hunter':  (3, 44,  [48., 1.65, 1.5, .1, .0060, .45, .6, 15, 1., 2.6, .2, .8, .8, .6, .2, .4]),
 'being':   (4, 200, [55., 1.0, .8, .35, .0210, .35, .06, 10, .5, 1., .5, .9, .4, .9, .5, .5]),
 'other':   (5, 90,  [66., .95, 1.1, .40, .0185, .40, .25, 9, .55, 1., .4, .7, .6, .8, .4, .5])}
NAMES = list(KINDS)

@njit(cache=True, nogil=True)
def grown(P):  # years to adulthood: bigger bodies and bigger brains take longer
    return .35 * P[AM] ** .25 * (1 + (P[BR] / .0066) ** 2)

@njit(cache=True, nogil=True)
def can_get(k, M, gut, meat):
    """How well a body gets at a food. Roots are buried: croppers with grazing mouths do not dig, nor do the tiny.
    Fruit hangs: the small only get what falls. Shellfish take an eater of flesh."""
    if k == 5: return min(1., .2 + 1.6 * meat)
    v = 1 - meat ** 2
    if k == 6: v *= min(1., max(0., (.68 - gut) * 4)) * min(1., M / 12)
    if k == 1: v *= min(1., .2 + M / 25)
    return v

@njit(cache=True, nogil=True)
def express(G, i, P, womb, noise):
    """What a being becomes = genes, shifted by the womb, blurred by chance."""
    for k in range(NG):
        v = G[i, k]; e = np.random.normal() * noise
        v = v * np.exp(e) if LOGG[k] else v + e * .7
        if k == AM or k == BR: v *= 1 - .16 * womb
        if k == FEAR or k == AGG: v += .15 * womb
        if k == CALM: v -= .15 * womb
        P[i, k] = min(HI[k], max(LO[k], v))

@njit(cache=True, nogil=True)
def put(C, G, P, i, x, y, g1, g2, womb, mass, store, uid, line, mut, gen):
    for k in range(NG):
        v = g1[k] if np.random.random() < .5 else g2[k]
        if np.random.random() < .15:
            e = np.random.normal() * mut; v = v * np.exp(e) if LOGG[k] else v + e * .6
        G[i, k] = min(HI[k], max(LO[k], v))
    express(G, i, P, womb, .05); C[i] = 0.
    C[i, X] = x; C[i, Y] = y; C[i, HD] = np.random.random() * 6.28; C[i, MASS] = mass; C[i, STORE] = store; C[i, WATER] = 1.
    C[i, SEX] = np.random.randint(2); C[i, HEALTH] = 1.; C[i, MOM] = -1; C[i, ID] = uid; C[i, LINE] = line; C[i, TGT] = -1
    C[i, MATURE] = grown(P[i]) * np.exp(np.random.normal() * .06); C[i, SPAN] = (4.1 * C[i, MATURE] + 2.2) * np.exp(np.random.normal() * .12)
    C[i, WOMB] = womb; C[i, GEN] = gen

@njit(cache=True, fastmath=True, nogil=True)
def live(C, G, P, alive, t, h, sea, B, soil, meat, fire, fresh, wy, wx, light, warm, seed, uid, deaths, bones, nb, harm, nh, births, stats, green, water, still, ly, lx, storm, wrap, load):
    np.random.seed(seed); BK = 8; NB = S // BK
    head = np.full((NB, NB), -1); nxt = np.full(CAP, -1); scent = np.zeros((6, 2, NB, NB), np.int16); smell = np.zeros((6, NB, NB)); heads = np.zeros((6, NB, NB))
    for i in range(CAP):
        if alive[i]:
            a = int(C[i, Y]) // BK; b = int(C[i, X]) // BK; nxt[i] = head[a, b]; head[a, b] = i; smell[int(C[i, LINE]), a, b] += C[i, MASS]; heads[int(C[i, LINE]), a, b] += 1
            if C[i, AGE] >= C[i, MATURE]: scent[int(C[i, LINE]), int(C[i, SEX]), a, b] += 1
    free = 0
    for i in range(CAP):
        if not alive[i]: continue
        c = C[i]; p = P[i]; cx = int(c[X]); cy = int(c[Y]); adult = c[AGE] >= c[MATURE]
        M = c[MASS]; line = int(c[LINE]); infant = c[AGE] < .25 * c[MATURE]
        cap = p[FAT] * M; full = c[STORE] / cap
        c[AGE] += 1. / YEAR
        gut = p[GUT] * (.5 + .5 * min(1., np.log10(M + 1) / 2))                  # small guts cannot wait for tough food
        # the price of being alive: body, brain, gut, pregnancy, cold
        base = .046 * M ** .75 / DAY
        here = warm - LAPSE * max(0., h[cy, cx]) + 3.5 * (cy / S - .5) * 2 + (25. if fire[cy, cx] < -130 else 0.)
        stand = 1.25 * (M / 55) ** .333; deep = water[cy, cx] / stand                # 1 = out of its depth
        soak = min(1., 1.3 * deep) if deep > .15 else (.4 * (1 - .7 * min(1., B[3, cy, cx] / 30)) if storm else 0.)
        if soak > c[WET]: c[WET] = min(soak, c[WET] + .2)
        else: c[WET] = max(soak, c[WET] - 1. / (.12 * DAY) * min(1.5, max(.15, (here + 5) / 20)))
        need = 19 - 32 * p[FUR] * (1 - .55 * c[WET]) + 5 * c[WET] - 16 * wrap[i] - 8 * min(1., full) - 3 * np.log10(M); chill = max(0., need - here)
        cost = base * (1 + 12.5 * p[BR] * (1.6 if not adult else 1.) + .25 * p[GUT] + .12 * p[STR] + (.3 if c[PREG] > 0 else 0.) + .045 * chill + .5 * c[SICK])
        if c[MODE] == SLEEP: cost *= .7
        # growing up
        if not adult and full > .35:
            want = p[AM] - M
            g = min(want, (p[AM] * 1.1 / (c[MATURE] * YEAR)), c[STORE] * .02)
            if g > 0: c[STORE] -= g; c[MASS] += g
        c[WATER] -= 1. / (3.2 * DAY) * (1 + max(0., here - 24) * .06)
        if c[MODE] == SLEEP: c[TIRED] -= 1. / (.32 * DAY)
        else: c[TIRED] += 1. / (.75 * DAY)
        c[TIRED] = min(1.4, max(0., c[TIRED]))
        if c[HEALTH] < 1 and full > .2 and c[SICK] <= 0: c[HEALTH] = min(1., c[HEALTH] + .12 / DAY)
        # sickness
        if c[SICK] > 0:
            c[SICK] -= 1. / (9 * DAY); c[HEALTH] -= .06 / DAY * (2.2 - min(1.2, full))
            if c[SICK] <= 0: c[SICK] = 0.; c[IMMUNE] = 1.
        elif c[IMMUNE] > 0: c[IMMUNE] -= 1. / (6 * YEAR)
        elif np.random.random() < 1.2e-7: c[SICK] = 1.
        speed = .42 * p[LEG] * (min(1., M / p[AM]) ** .25) * min(1., .55 + .11 * np.log(1 + M)) / (1 + 2.6 * max(0., full * p[FAT] - .25)) * (.4 + .6 * c[HEALTH]) * (1. if c[TIRED] < 1 else .6) / (1 + 1.3 * load[i] / M)
        edible_cap = .45 * M ** .75 / DAY
        # decide, every few ticks
        if (t + i) % 4 == 0:
            see = p[SIGHT] * (.3 + .7 * light) * (1 - .45 * B[3, cy, cx] / 45.)
            hungry = 1 - full; mode = REST; tx = c[X]; ty = c[Y]; tgt = -1
            bd = 1e9; danger = -1; bp = 0.; prey = -1; bm = 1e9; mate = -1; hx = 0.; hy = 0.; hn = 0; pack = 0; momd = 1e9; foster = -1; fd = 1e9
            seekmate = adult and full > (.6 if c[SEX] == 0 else .5) and ((c[SEX] == 0 and c[PREG] <= 0 and c[EASE] <= 0) or c[SEX] == 1)
            r = int(see) // BK + 1; a0 = cy // BK; b0 = cx // BK
            for a in range(max(0, a0 - r), min(NB, a0 + r + 1)):
                for b in range(max(0, b0 - r), min(NB, b0 + r + 1)):
                    j = head[a, b]
                    while j >= 0:
                        if j != i and alive[j]:
                            o = C[j]; dx = o[X] - c[X]; dy = o[Y] - c[Y]; d2 = dx * dx + dy * dy
                            if d2 < see * see:
                                if int(o[LINE]) == line:
                                    hx += o[X]; hy += o[Y]; hn += 1
                                    if d2 < 36: pack += 1
                                    if c[MOM] < 0 and d2 < fd and o[SEX] == 0 and o[AGE] >= o[MATURE] and P[j, CARE] > .5: fd = d2; foster = j
                                    if c[SICK] <= 0 and o[SICK] > 0 and c[IMMUNE] <= 0 and d2 < 4 and np.random.random() < .012: c[SICK] = 1.
                                    if seekmate and o[SEX] != c[SEX] and o[AGE] >= o[MATURE] and d2 < bm and (c[SEX] == 1 or o[MODE] != SLEEP):
                                        if c[SEX] == 0 or (o[PREG] <= 0 and o[EASE] <= 0): bm = d2; mate = j
                                else:
                                    threat = P[j, MEAT] > .4 and o[MASS] * P[j, STR] * (1 + P[j, AGG]) > .3 * M * p[STR] and not infant_safe(M, o[MASS])
                                    if threat and d2 < bd and (o[MODE] == HUNT or d2 < (see * .5) ** 2): bd = d2; danger = j
                                    if p[MEAT] > .3 and c[TIRED] < .85 and hungry > (.3 + .25 * p[MEAT]) and c[AGE] > .4 * c[MATURE]:
                                        mates = min(8., heads[int(o[LINE]), int(o[Y]) // BK, int(o[X]) // BK] - 1); ok = o[MASS] * P[j, STR] * (.6 + P[j, AGG]) * (1 + .3 * mates * (.2 + P[j, AGG])) < M * p[STR] * (.6 + p[AGG]) * (1.3 + .8 * min(6, pack))
                                        if ok:
                                            v = min(o[MASS], 3 * cap) * p[MEAT] / (2 + np.sqrt(d2)) * (1.6 if o[AGE] < o[MATURE] or o[HEALTH] < .7 else 1.)
                                            if v > bp: bp = v; prey = j
                        j = nxt[j]
            if c[MOM] >= 0:
                m = int(c[MOM])
                if alive[m] and C[m, ID] == c[MOMID]: momd = (C[m, X] - c[X]) ** 2 + (C[m, Y] - c[Y]) ** 2
                else: c[MOM] = -1
            elif c[AGE] < .5 * c[MATURE] and foster >= 0: c[MOM] = foster; c[MOMID] = C[foster, ID]   # orphans may be taken in
            if c[EASE] > 0: c[EASE] -= 4
            if danger >= 0 and np.random.random() < .25 + p[FEAR]:
                mode = FLEE; tx = c[X] - (C[danger, X] - c[X]) * 4; ty = c[Y] - (C[danger, Y] - c[Y]) * 4
            elif (c[WATER] < .35 or (c[WATER] < .65 and (wx[cy, cx] - cx) ** 2 + (wy[cy, cx] - cy) ** 2 < 25)) and not (infant and c[MOM] >= 0 and momd < 9):
                mode = DRINK; tx = wx[cy, cx] + .5; ty = wy[cy, cx] + .5
            elif c[MOM] >= 0 and momd > (2 if infant else 30) and c[AGE] < .85 * p2care(P, c, alive, C) * c[MATURE]: mode = FOLLOW; tx = C[int(c[MOM]), X]; ty = C[int(c[MOM]), Y]
            elif c[TIRED] > .95 or (c[TIRED] > .35 and light < .3) or (c[MODE] == SLEEP and c[TIRED] > .05): mode = SLEEP
            elif seekmate and mate >= 0 and not (c[SEX] == 0 and p[MEAT] > .8 and pack > 7): mode = MATE; tgt = mate; tx = C[mate, X]; ty = C[mate, Y]
            elif hungry > .25 and not (infant and full > .5):
                # look around for the best food; bigger brains weigh more options
                best = 0.; n = 5 + int(700 * p[BR]); ma = -1; mb = -1
                if p[MEAT] > .1:                                              # carrion can be smelled close by
                    sm = .2
                    for a in range(max(0, cy - 5), min(S, cy + 6)):
                        for b in range(max(0, cx - 5), min(S, cx + 6)):
                            z = meat[a, b] / (3 + abs(a - cy) + abs(b - cx))
                            if z > sm: sm = z; ma = a; mb = b
                for q in range(n + 3):
                    if q == 0: a = cy; b = cx
                    elif q == 1:
                        if int(c[MODE]) != EAT: continue
                        a = int(c[TY]); b = int(c[TX])
                        if a < 0 or b < 0 or a >= S or b >= S: continue
                    elif q == 2:
                        if ma < 0: continue
                        a = ma; b = mb
                    else:
                        ang = np.random.random() * 6.283; rr = np.random.random() * see
                        a = int(c[Y] + rr * np.sin(ang)); b = int(c[X] + rr * np.cos(ang))
                        if a < 0 or b < 0 or a >= S or b >= S: continue
                        if water[a, b] > .9 * stand: continue
                    v = 0.
                    for k in range(7):
                        ease = 1 - max(0., TOUGH[k] - gut) * 2.2
                        if ease > 0: v += B[k, a, b] ** 2 / (B[k, a, b] + THIN[k]) * FOOD[k] * ease * can_get(k, M, p[GUT], p[MEAT])
                    v += meat[a, b] * .8 * min(1., 1.7 * p[MEAT]) * 3
                    if v * .4 < .0028 * M ** .75: continue
                    v = min(v, 3.) / (3 + np.sqrt((a + .5 - c[Y]) ** 2 + (b + .5 - c[X]) ** 2))
                    if v > best: best = v; tx = b + .5; ty = a + .5
                mode = EAT
                if best <= .03 * min(1., M / 20) + .003:
                    # nothing worth eating close by: green country can be seen, and prey smelled, from far off
                    fb = 0.; fa = -1; fc = -1
                    for a in range(max(0, a0 - 9), min(NB, a0 + 10)):
                        for b in range(max(0, b0 - 9), min(NB, b0 + 10)):
                            if a == a0 and b == b0: continue
                            v = 0.
                            for k in range(7):
                                ease = 1 - max(0., TOUGH[k] - gut) * 2.2
                                if ease > 0: v += green[k, a, b] * FOOD[k] * ease * can_get(k, M, p[GUT], p[MEAT])
                            if v * .4 < .0020 * M ** .75: v = 0.
                            if p[MEAT] > .3:
                                for k in range(6):
                                    if k != line and heads[k, a, b] > 0 and smell[k, a, b] / heads[k, a, b] < 1.6 * M: v += p[MEAT] * min(3., smell[k, a, b] / 40)
                            if v <= 0: continue
                            e2 = np.sqrt((a * BK + 4 - c[Y]) ** 2 + (b * BK + 4 - c[X]) ** 2); v /= 14 + e2
                            if v > fb:
                                dry = True
                                for q in range(1, 5):
                                    if still[int(c[Y] + (a * BK + 4 - c[Y]) * q / 4.), int(c[X] + (b * BK + 4 - c[X]) * q / 4.)]: dry = False
                                if dry: fb = v; fa = a; fc = b
                    mode = EAT; ang = c[HD] + (np.random.random() - .5) * .5
                    if fa >= 0: tx = fc * BK + 4.; ty = fa * BK + 4.
                    else:
                     for q in range(9):                                       # nothing here: walk on, turning away from sea and cliffs
                         tx = c[X] + 7 * np.cos(ang); ty = c[Y] + 7 * np.sin(ang); a = int(ty); b = int(tx); e = int(c[Y] + 3 * np.sin(ang)); f = int(c[X] + 3 * np.cos(ang))
                         if 1 < tx < S - 2 and 1 < ty < S - 2 and h[a, b] >= sea and h[e, f] >= sea and h[e, f] - h[cy, cx] < 40: break
                         ang = c[HD] + (np.random.random() - .5) * (1.5 + .7 * q)
                if prey >= 0 and bp / 3. > best * (1.2 - p[MEAT]): mode = HUNT; tgt = prey; tx = C[prey, X]; ty = C[prey, Y]
            elif hn > 0 and p[HERD] > np.random.random() and (hx / hn - c[X]) ** 2 + (hy / hn - c[Y]) ** 2 > 16: mode = FOLLOW; tx = hx / hn; ty = hy / hn
            elif (seekmate and mate < 0 and c[SEX] == 1) or (hn == 0 and p[HERD] > .4 and np.random.random() < .7):
                # nobody in sight: follow scent toward a mate, or toward one's own kind
                bd2 = 1e9; sx = int(1 - c[SEX])
                for a in range(max(0, a0 - 9), min(NB, a0 + 10)):
                    for b in range(max(0, b0 - 9), min(NB, b0 + 10)):
                        q2 = scent[line, sx, a, b]
                        if not seekmate: q2 += scent[line, 1 - sx, a, b] - (1 if a == a0 and b == b0 and adult else 0)
                        if q2 > 0:
                            e2 = (a * BK + 4 - c[Y]) ** 2 + (b * BK + 4 - c[X]) ** 2
                            if e2 < bd2: bd2 = e2; tx = b * BK + 4.; ty = a * BK + 4.
                if bd2 < 1e9: mode = FOLLOW
            elif np.random.random() < p[PLAY] * .5: mode = PLAYING; tx = c[X] + np.random.normal() * 4; ty = c[Y] + np.random.normal() * 4
            if deep > .6 and (mode == SLEEP or mode == REST or mode == PLAYING or c[TIRED] > .8): mode = REST; tx = lx[cy, cx] + .5; ty = ly[cy, cx] + .5   # make for dry land
            c[MODE] = mode; c[TX] = tx; c[TY] = ty; c[TGT] = tgt
        mode = int(c[MODE]); stats[line, mode] += 1
        # do
        if mode == HUNT or mode == MATE:
            j = int(c[TGT])
            if j >= 0 and alive[j]: c[TX] = C[j, X]; c[TY] = C[j, Y]
            else: c[MODE] = REST; mode = REST
        dx = c[TX] - c[X]; dy = c[TY] - c[Y]; d = np.sqrt(dx * dx + dy * dy); sp = 0.
        if mode != SLEEP and d > (1.4 if mode == DRINK else .5):
            sp = speed * (1.7 if (mode == FLEE or mode == HUNT) and c[TIRED] < 1 else .75)
            if deep > 1: sp *= .35                                              # swimming
            elif deep > .15: sp /= 1 + 1.8 * deep                               # wading
            c[HD] = np.arctan2(dy, dx); st = min(sp, d); nx = c[X] + st * dx / d; ny = c[Y] + st * dy / d
            a = int(ny); b = int(nx)
            if 0 < nx < S - 1 and 0 < ny < S - 1:
                steep = max(0., h[a, b] - h[cy, cx]); over = water[a, b] > stand and deep <= 1 and (still[a, b] or c[TIRED] > .5)     # rested animals will swim a river, not a sea
                if fire[a, b] > 0 or over or steep > 22:
                    side = 1. if (int(c[ID]) + t // 240) % 2 else -1.; free2 = False
                    for q in range(1, 10):
                        ang = c[HD] + side * .62 * ((q + 1) // 2) * (1 if q % 2 else -1) if q < 8 else np.random.random() * 6.283
                        if q < 5: ang = c[HD] + side * .6 * q
                        nx = c[X] + max(st, .7) * np.cos(ang); ny = c[Y] + max(st, .7) * np.sin(ang)
                        if not (0 < nx < S - 1 and 0 < ny < S - 1): continue
                        a = int(ny); b = int(nx)
                        if fire[a, b] <= 0 and (water[a, b] <= stand or deep > 1) and h[a, b] - h[cy, cx] <= 22: free2 = True; break
                    if not free2: nx = c[X]; ny = c[Y]
                elif steep > 1.5:                                             # climbing is slow and hard work, more so for the heavy
                    z = 1 / (1 + steep / 7); nx = c[X] + (nx - c[X]) * z; ny = c[Y] + (ny - c[Y]) * z; cost += base * min(6., .22 * steep * (M / 50) ** .12)
                c[X] = nx; c[Y] = ny
            cost += base * (1.1 if sp < speed else 3.2)
            if sp > speed: c[TIRED] += .018 if mode == HUNT else .009
        if infant and c[MOM] >= 0 and mode != FLEE:
            m = int(c[MOM])
            if alive[m] and C[m, ID] == c[MOMID] and (C[m, X] - c[X]) ** 2 + (C[m, Y] - c[Y]) ** 2 < 6:
                c[X] = C[m, X]; c[Y] = C[m, Y]; q = min(.3 * base * 1.1, max(0., C[m, STORE])); C[m, STORE] -= q; soil[int(c[Y]), int(c[X])] += q
        cx = int(c[X]); cy = int(c[Y])
        if deep > 1:
            cost += base * 2.2; c[TIRED] += .010
            if c[TIRED] > 1.15: c[HEALTH] -= .03; c[STAMP] = 5.                  # too tired to stay up
        elif c[STAMP] == 5.: c[STAMP] = 0.
        if mode == EAT and d < 1.2 and full < 1:
            left = edible_cap * 2.2; ey = min(S - 1, max(0, int(c[TY]))); ex = min(S - 1, max(0, int(c[TX])))     # it eats what it reached for
            if meat[ey, ex] > 0 and p[MEAT] > .1:
                q = min(left * 2, meat[ey, ex]); u = q * .8 * min(1., 1.7 * p[MEAT]); meat[ey, ex] -= q; c[STORE] += u; soil[ey, ex] += q - u; left -= q
            for k in range(7):
                if left <= 0: break
                ease = 1 - max(0., TOUGH[k] - gut) * 2.2
                if ease > 0 and can_get(k, M, p[GUT], p[MEAT]) > .05:
                    q = min(left, B[k, ey, ex] ** 2 / (B[k, ey, ex] + THIN[k]) * .4); u = q * FOOD[k] * ease * can_get(k, M, p[GUT], p[MEAT])
                    B[k, ey, ex] -= q; c[STORE] += u; soil[ey, ex] += q - u; left -= q
        elif mode == DRINK and d < 1.6: c[WATER] = min(1., c[WATER] + .12)
        elif mode == HUNT and d < 1.3:
            j = int(c[TGT]); o = C[j]
            if np.random.random() < .5:
                o[HEALTH] -= .30 * p[STR] * (.5 + p[AGG]) * (M / o[MASS]) ** .8
                if nh[0] < harm.shape[0]: harm[nh[0], 0] = t; harm[nh[0], 1] = c[ID]; harm[nh[0], 2] = o[ID]; harm[nh[0], 3] = line; harm[nh[0], 4] = o[LINE]; nh[0] += 1
                if np.random.random() < .25 + .6 * P[j, AGG]: c[HEALTH] -= .10 * P[j, STR] * (.3 + P[j, AGG]) * (o[MASS] / M) ** .8
                if o[HEALTH] <= 0: o[STAMP] = 3.; c[MODE] = EAT; c[TX] = int(o[X]) + .5; c[TY] = int(o[Y]) + .5
        elif mode == MATE and d < 1.5:
            j = int(c[TGT]); f = i if c[SEX] == 0 else j; m = j if f == i else i
            # either may refuse: thin, hurt or overweight partners are turned down more often
            fm = C[m, STORE] / (P[m, FAT] * C[m, MASS]); fit = C[m, HEALTH] * min(1., C[m, MASS] / P[m, AM]) * (1 - abs(min(1.4, fm) - .75))
            gd = 0.
            for k in range(NG): gd += abs((np.log(G[f, k] / G[m, k]) * .5) if LOGG[k] else (G[f, k] - G[m, k]))
            if C[f, PREG] <= 0 and C[f, EASE] <= 0 and C[f, AGE] >= C[f, MATURE] and C[m, AGE] >= C[m, MATURE] and np.random.random() < fit and gd < 3.2:
                C[f, PREG] = 1.; C[f, STAMP] = 0.; births[f] = G[m]
            c[MODE] = REST; c[EASE] = max(c[EASE], 20.)
        c[STORE] -= cost; soil[cy, cx] += cost
        # milk and shared food for the young
        if c[MOM] >= 0 and (infant or c[AGE] < .85 * p2care(P, c, alive, C) * c[MATURE]):
            m = int(c[MOM])
            if alive[m] and C[m, ID] == c[MOMID]:
                if c[STORE] < (.8 if infant else .4) * cap and C[m, STORE] > (.55 - .2 * P[m, CARE]) * P[m, FAT] * C[m, MASS] and (C[m, X] - c[X]) ** 2 + (C[m, Y] - c[Y]) ** 2 < 9:
                    q = min(.12 * cap, C[m, STORE] * .05, max(0., cap - c[STORE])); C[m, STORE] -= q; c[STORE] += q
                if c[WATER] < .8 and C[m, WATER] > .05 and (C[m, X] - c[X]) ** 2 + (C[m, Y] - c[Y]) ** 2 < 9:
                    q = min(.1, 1 - c[WATER]); c[WATER] += q; C[m, WATER] -= q * M / C[m, MASS]
        # pregnancy: the mother's hard times mark the child
        if c[PREG] > 0:
            c[PREG] -= 1. / (YEAR * .16 * p[AM] ** .22 * .9)
            c[WOMB] += ((1 - min(1., full)) * .6 + (1 - c[HEALTH]) + .5 * c[SICK] + (.6 if mode == FLEE else 0.)) / (YEAR * .16 * p[AM] ** .22)
            if c[PREG] <= 0:
                n = int(p[LIT] + np.random.random()); w = min(1., c[WOMB]); c[WOMB] = 0.; done = 0
                for _ in range(n):
                    mass = .055 * p[AM] * (1 - .25 * w); st = mass * p[FAT] * .9
                    if c[STORE] < (mass + st) * 1.05: break
                    while free < CAP and alive[free]: free += 1
                    if free >= CAP: break
                    put(C, G, P, free, c[X], c[Y], G[i], births[i], w, mass, st, uid[0], line, .09, c[GEN] + 1)
                    C[free, MOM] = i; C[free, MOMID] = c[ID]; c[STORE] -= mass + st; alive[free] = True; uid[0] += 1; done += 1; deaths[line, 7] += 1
                c[PREG] = 0.; c[EASE] = YEAR * (.09 * p[AM] ** .22 + .2 * p[CARE] * c[MATURE] * (1 if done else 0))   # nursing holds off the next one
        # endings
        why = -1
        if c[STORE] <= 0: why = 6 if chill > 14 else 0
        elif c[WATER] <= 0: why = 1
        elif c[HEALTH] <= 0: why = 5 if c[STAMP] == 5. else 2 if c[STAMP] == 3. else (4 if c[SICK] > 0 else 2)
        elif c[AGE] > c[SPAN]: why = 3
        if why >= 0:
            alive[i] = False; meat[cy, cx] += c[MASS] + max(0., c[STORE]); soil[cy, cx] += min(0., c[STORE]); deaths[line, why] += 1
            if line >= 4:
                q = nb[0] % bones.shape[0]; bones[q, 0] = c[X]; bones[q, 1] = c[Y]; bones[q, 2] = t; bones[q, 3] = c[ID]; bones[q, 4] = why; bones[q, 5] = c[AGE]; nb[0] += 1

@njit(nogil=True)
def p2care(P, c, alive, C):
    m = int(c[MOM]); return P[m, CARE] if alive[m] else 0.

@njit(nogil=True)
def infant_safe(m, om): return om < .12 * m

class Creatures:
    def __init__(s, w):
        s.C = np.zeros((CAP, NF)); s.G = np.zeros((CAP, NG)); s.P = np.zeros((CAP, NG)); s.alive = np.zeros(CAP, np.bool_)
        s.father = np.zeros((CAP, NG)); s.wrap = np.zeros(CAP); s.load = np.zeros(CAP); s.uid = np.array([1]); s.deaths = np.zeros((8, 8)); s.stats = np.zeros((8, 9))
        s.bones = np.zeros((4000, 6)); s.nb = np.array([0]); s.harm = np.zeros((200000, 5)); s.nh = np.array([0])
        r = np.random.default_rng(w.seed + 31); i = 0; yy, xx = np.mgrid[0:S, 0:S]
        for nm, (line, n, g) in KINDS.items():
            g = np.array(g, float); ok = (w.h > 3) & (w.h < 340) & (w.xx_ok if hasattr(w, 'xx_ok') else True)
            west = xx / S < w.ridge - .05; food = w.B[0] > 1 if line < 4 else w.B[1] > .25
            if line == 4: ok &= west & food & (w.dwater < 5) & (xx / S > .29)
            elif line == 5: ok &= (w.dwater < 5) & (xx / S > w.ridge + .02)
            else: ok &= food | (w.dwater < 8); ok &= xx / S > .27
            sp = np.argwhere(ok)
            if len(sp) == 0: continue
            groups = max(1, n // (9 if line in (1, 2, 3) else 24)); cen = sp[r.integers(len(sp), size=groups)]
            for k in range(n):
                cy, cx = cen[k % groups]; d = np.hypot(sp[:, 0] - cy, sp[:, 1] - cx); near = sp[d < 6]; a, b = near[r.integers(len(near))]
                gg = np.where([bool(q) for q in LOGG], g * np.exp(r.normal(0, .07, NG)), g + r.normal(0, .05, NG)); gg = np.clip(gg, LO, HI)
                put(s.C, s.G, s.P, i, b + .5, a + .5, gg, gg, 0., 1., 1., s.uid[0], line, 0., 0); s.uid[0] += 1
                c = s.C[i]; c[AGE] = r.random() ** 1.3 * c[SPAN] * .8; f = min(1., c[AGE] / c[MATURE]); c[MASS] = s.P[i, AM] * (.055 + .945 * f); c[STORE] = .7 * s.P[i, FAT] * c[MASS]
                w.soil[a, b] -= 0.; s.alive[i] = True; i += 1
    def matter(s): return float(s.C[s.alive][:, [MASS, STORE]].sum())
    def count(s): return np.bincount(s.C[s.alive, LINE].astype(int), minlength=6)
    def step(s, w):
        if w.t % 60 == 0 or not hasattr(s, 'green'):
            v = w.B ** 2 / (w.B + THIN[:, None, None]); s.green = v.reshape(7, S // 8, 8, S // 8, 8).mean((2, 4))
        live(s.C, s.G, s.P, s.alive, w.t, w.h, w.climate.sea, w.B, w.soil, w.meat, w.fire, w.fresh, w.wy, w.wx, w.climate.light(w.t), w.climate.warmth(w.t),
             int(w.rng.integers(1 << 30)), s.uid, s.deaths, s.bones, s.nb, s.harm, s.nh, s.father, s.stats, s.green, w.depth, w.still, w.ly, w.lx, w.climate.storm, s.wrap, s.load)
