"""Climate, plants and fire. Living matter is one closed stock measured in kg: what leaves the soil enters a plant,
what a plant loses returns to the soil. Only light comes from outside."""
import numpy as np
from numba import njit
DAY, YEARDAYS = 120, 40
YEAR = DAY * YEARDAYS
LAPSE = .0135                                                                  # degrees lost per metre climbed
PLANTS = ['grass', 'fruit', 'grain', 'tree', 'dull leaf', 'shore life', 'roots']
#               grass fruit grain tree  leaf  shore
CAP   = np.array([6.0, 7.0, 5.0, 45., 6.0, 9.0, 10.])
RATE  = np.array([.16, .16, .18, .010, .06, .09, .07])     # growth per day at best
LOSS  = np.array([.012, .02, .006, .0012, .010, .015, .005])  # shed per day
TOUGH = np.array([.70, .05, .40, .97, .90, .05, .50])     # gut needed
FOOD  = np.array([.50, .90, .85, .20, .35, .80, .75])     # share of each kg the eater can use
WET   = np.array([.30, .48, .30, .55, .50, 0., .33])      # wetness liked
WETW  = np.array([.28, .22, .16, .24, .20, 9., .17])
WARM  = np.array([4., 8., 7., 4., 6., 2., 5.])           # needs at least this warmth to grow

class Climate:
    """Seasons and days are regular. Underneath, long calm ages are broken by ages of wild swings."""
    def __init__(s, seed):
        s.rng = np.random.default_rng(seed + 999); s.wild = False; s.left = s.rng.exponential(40) + 20
        s.temp = 0.; s.rain = 1.; s.tt = 0.; s.tr = 1.; s.sea = 0.; s.storm = False; s.today = 0.
    def day(s):
        r = s.rng; s.left -= 1 / YEARDAYS
        if s.left <= 0: s.wild = not s.wild; s.left = r.exponential(25 if s.wild else 60) + 10
        if r.random() < 1 / (YEARDAYS * (7 if s.wild else 30)):
            k = 1. if s.wild else .3
            s.tt = r.normal(-.8, 3.6) * k; s.tr = float(np.exp(r.normal(0, .5) * k))
        s.temp += (s.tt - s.temp) / (YEARDAYS * 2); s.rain += (s.tr - s.rain) / (YEARDAYS * 1.5)
        s.sea += (min(3., 4.2 * s.temp) - s.sea) / (YEARDAYS * 6)             # cold ages lock water up as ice
        s.today = .7 * s.today + r.normal(0, 1.3); s.storm = r.random() < .18 * s.rain
    def season(s, t): return np.sin(2 * np.pi * (t / YEAR - .25))             # -1 midwinter, +1 midsummer
    def light(s, t):
        a = np.sin(2 * np.pi * (t / DAY - .25)) + .22 * s.season(t); return float(np.clip(.5 + 1.6 * a, 0, 1))
    def warmth(s, t): return float(18 + s.temp + s.today + 10 * s.season(t) + 5 * np.sin(2 * np.pi * (t / DAY - .33)))

@njit(cache=True, fastmath=True, nogil=True)
def grow(B, soil, h, wetbase, sea, warm, rainf, season, dt, seed, shore):
    """One step of plant life. warm: day-average temperature at sea level."""
    np.random.seed(seed); S = h.shape[0]; K = B.shape[0]
    for a in range(S):
        for b in range(S):
            land = h[a, b] >= sea
            t = warm - LAPSE * max(0., h[a, b]) - 3.5 * (.5 - a / S) * 2 * -1
            w = min(1., wetbase[a, b] * rainf)
            shade = B[3, a, b] / CAP[3]
            for k in range(K):
                if k == 5: ok = 1. if shore[a, b] and not land else 0.
                elif not land: ok = 0.
                else:
                    z = (w - WET[k]) / WETW[k]
                    ok = np.exp(-z * z) if (z < 0 or k != 3 and k != 4) else 1.
                g = 0.
                if ok > .05 and t > WARM[k]:
                    heat = min(1., (t - WARM[k]) / 8)
                    se = 1.
                    if k == 1: se = max(0., season + .35)                     # fruit in the warm half
                    if k == 2: se = max(0., .9 - abs(season - .1))            # grain ripens into autumn
                    sun = 1 - .75 * shade if k < 3 else (1 - .4 * shade if k == 6 else 1.)
                    cap = CAP[k] * ok
                    g = RATE[k] * dt * heat * se * sun * (B[k, a, b] + (.06 if k != 3 else .02) * cap) * max(0., 1 - B[k, a, b] / cap) * soil[a, b] / (soil[a, b] + 2.)
                    g = min(g, soil[a, b] * .3)
                bad = 1. + (6. if ok <= .05 else 0.)
                if t < 0 and k < 2: bad += 4
                l = min(B[k, a, b], LOSS[k] * dt * bad * B[k, a, b])
                B[k, a, b] += g - l; soil[a, b] += l - g

@njit(cache=True, fastmath=True, nogil=True)
def spread_soil(soil, dt):
    """Wind, worms and water move nutrients slowly between neighbours."""
    S = soil.shape[0]; r = .01 * dt
    for a in range(S):
        for b in range(S - 1):
            d = (soil[a, b] - soil[a, b + 1]) * r; soil[a, b] -= d; soil[a, b + 1] += d
    for a in range(S - 1):
        for b in range(S):
            d = (soil[a, b] - soil[a + 1, b]) * r; soil[a, b] -= d; soil[a + 1, b] += d

@njit(cache=True, nogil=True)
def burn(fire, B, soil, h, wetbase, rainf, sea, fresh, storm, season, strikes, wx, wy, seed):
    """Lightning lights dry growth; fire runs with the wind and leaves its ash in the soil."""
    np.random.seed(seed); S = h.shape[0]; lit = 0
    BURN = (.9, .6, .9, .35, .5, 0., .05)
    for _ in range(strikes):
        a = np.random.randint(S); b = np.random.randint(S)
        if h[a, b] > sea and not fresh[a, b]:
            dry = 1 - min(1., wetbase[a, b] * rainf * 1.5); fuel = B[0, a, b] + B[2, a, b] + .12 * B[3, a, b]
            if np.random.random() < dry * min(1., fuel / 4) * (.35 + .65 * max(0., season)): fire[a, b] = 12; lit += 1
    new = np.zeros((S, S), np.bool_)
    for a in range(S):
        for b in range(S):
            if fire[a, b] <= 0: continue
            if fire[a, b] == 10:
                for k in range(7):
                    l = B[k, a, b] * BURN[k]; B[k, a, b] -= l; soil[a, b] += l
            if fire[a, b] > 6:
                for da in range(-1, 2):
                    for db in range(-1, 2):
                        c = a + da; d = b + db
                        if (da or db) and 0 <= c < S and 0 <= d < S and fire[c, d] == 0 and h[c, d] > sea and not fresh[c, d]:
                            dry = max(0., 1 - min(1., wetbase[c, d] * rainf * 1.6)); fuel = B[0, c, d] + B[2, c, d] + .12 * B[3, c, d]
                            p = .16 * dry * min(1., fuel / 3) * (1 + .7 * (da * wy + db * wx))
                            if storm: p *= .3
                            if np.random.random() < p: new[c, d] = True
            fire[a, b] -= 1
            if fire[a, b] == 0: fire[a, b] = -150                              # bare ground will not reburn at once
    for a in range(S):
        for b in range(S):
            if new[a, b]: fire[a, b] = 12
            elif fire[a, b] < 0: fire[a, b] += 1
    return lit
