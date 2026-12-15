"""Hands in the living world. A playing being handles whatever is really there, at random and for no reason.
It is never told what anything is for, and nothing it does is scored."""
import numpy as np
from . import matter as m, ground as g
from .matter import *
from .nature import DAY
from .creatures import BR, STR, MODE, PLAYING, ID, LINE, X, Y, MASS as BODY, AGE, MATURE, NAMES
MAX = 4000
LIVING = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1], bool)          # these came from the closed stock of life and must go back to it
ACTS = ['pick up', 'put down', 'strike', 'cut', 'bend', 'twist', 'press', 'wet', 'drape', 'dig', 'pile', 'tread']

class Hands:
    def __init__(s, w):
        s.M = m.world_stuff(w.seed); s.T = np.zeros((MAX, NT)); s.on = np.zeros(MAX, bool); s.sites = {}; s.effort = {}; s.did = np.zeros(len(ACTS), int); s.r = np.random.default_rng(w.seed + 77); s.kg = 0.; s.worn = {}
    def matter(s): return float(s.T[s.on & LIVING[s.T[:, KIND].astype(int)], MASS].sum())
    def add(s, w, q):
        free = np.flatnonzero(~s.on)
        if not len(free):                                                         # forgotten things rot away first
            loose = np.flatnonzero(s.T[:, HOLDER] < 0); k = int(loose[0]) if len(loose) else 0; s.drop(w, k); free = [k]
        s.T[free[0]] = q; s.on[free[0]] = True; return int(free[0])
    def drop(s, w, k):
        """A thing ends: what lived goes back to the soil."""
        q = s.T[k]
        if s.on[k] and LIVING[int(q[KIND])]: w.soil[int(q[PY]), int(q[PX])] += q[MASS]
        s.on[k] = False
    def raw(s, w, x, y):
        """Something loose or breakable from this very spot, taken out of what is there."""
        r = s.r; b, a = int(x), int(y); B = w.B[:, a, b]; n = w.minerals[:, a, b]; z = np.zeros(16)
        z[0] = B[3] > 4; z[1] = .5 * (B[3] > 4); z[2] = B[0] > .5; z[15] = B[3] > 4; z[13] = .1 * (B[3] > 15); z[3] = z[4] = z[14] = 2. * (w.meat[a, b] > 3)
        z[5] = .15 + n[0]; z[6] = n[1]; z[7] = n[2]; z[8] = .3; z[9] = .5 * (0 < w.h[a, b] < 3); z[10] = n[3]; z[11] = n[4]; z[12] = n[5]
        k = int(r.choice(16, p=z / z.sum())); size = {0: 1.8, 1: .05, 2: .03, 3: 2.5, 4: .6, 13: .08, 14: .8, 15: .01}.get(k, .9) * np.exp(r.normal(0, .5))
        ln = {0: 1.5, 1: .6, 2: .7, 3: 1.2, 4: .35, 15: .15}.get(k, .12) * np.exp(r.normal(0, .3)); wd = {0: .05, 1: .1, 2: .01, 3: .9, 4: .05, 15: .08}.get(k, .1) * np.exp(r.normal(0, .3))
        if LIVING[k]:
            if k in (3, 4, 14): size = min(size, w.meat[a, b] * .3); w.meat[a, b] -= size
            else: p = 0 if k == 2 else 3; size = min(size, w.B[p, a, b] * .3); w.B[p, a, b] -= size
        if size < 1e-4:
            if LIVING[k]: w.soil[a, b] += size
            return -1
        q = m.piece(k, size, ln, wd, s.M[k, DENS]); q[PX] = x; q[PY] = y; q[WET] = .5 if k in (3, 7, 14) else float(np.clip(w.wetbase[a, b] - .2, 0, 1)) * .6; return s.add(w, q)
    def site(s, w, x, y):
        k = (int(y), int(x))
        if k not in s.sites:
            if len(s.sites) >= 300: return None
            s.sites[k] = g.Site(clay=float(w.minerals[2][k]), stone_at=2 if w.slope[k] > 10 else 8, sand=0 < w.h[k] < 2)
        return s.sites[k]
    def step(s, w):
        c = w.c; T = s.T; r = s.r; now = np.flatnonzero(s.on)
        if w.t % DAY == 0:
            for k in now:
                kind = int(T[k, KIND]); T[k, WET] *= .75
                if LIVING[kind]:                                                  # rot
                    f = {14: .4, 15: .1, 2: .04, 3: .02, 1: .01}.get(kind, .004) * (.3 + T[k, WET]); w.soil[int(T[k, PY]), int(T[k, PX])] += T[k, MASS] * f; T[k, MASS] *= 1 - f; T[k, THK] *= 1 - f
                    if T[k, MASS] < .002: s.drop(w, k)
            s.rainfall = getattr(s, 'rainfall', 0.) + (14. if w.climate.storm else 0.); turn = w.t // DAY % 4
            for n, q in enumerate(s.sites.values()):
                if n % 4 == turn: q.weather(s.M, s.rainfall if n % 4 == 0 else (14. if w.climate.storm else 3.), 4.)
            if turn == 0: s.rainfall = 0.
        who = np.flatnonzero(c.alive & (c.C[:, LINE] >= 4)); c.wrap[:] = 0.; c.load[:] = 0.; row = {int(c.C[i, ID]): i for i in who}
        for k in np.flatnonzero(s.on & (T[:, HOLDER] >= 0)):                       # carried things go along, weigh, and may keep the cold off
            i = row.get(int(T[k, HOLDER]), -1)
            if i < 0: T[k, HOLDER] = -1; T[k, GROUP] = -1; continue
            T[k, PX] = c.C[i, X]; T[k, PY] = c.C[i, Y]; c.load[i] += T[k, MASS]
            if T[k, GROUP] == 1: c.wrap[i] = min(1., c.wrap[i] + m.covers(s.M, T[k], .09 * c.C[i, BODY] ** .67)[1])
        for i in who:
            q = c.C[i]
            if q[MODE] != PLAYING or q[AGE] < .25 * q[MATURE] or r.random() > 25 * c.P[i, BR]: continue
            s.act(w, i, q[X], q[Y], .5 + .5 * c.P[i, STR])
    def act(s, w, i, x, y, arm):
        T = s.T; r = s.r; M = s.M; me = w.c.C[i, ID]; mine = np.flatnonzero(s.on & (T[:, HOLDER] == me)); near = np.flatnonzero(s.on & (T[:, HOLDER] < 0) & (np.abs(T[:, PX] - x) < .6) & (np.abs(T[:, PY] - y) < .6)); f = r.random()
        a = int(r.integers(len(ACTS))); hand = mine[T[mine, GROUP] != 1]
        if a == 0 and len(hand) < 2:
            k = int(r.choice(near)) if len(near) and r.random() < .6 else s.raw(w, x, y)
            if k >= 0: T[k, HOLDER] = me; T[k, GROUP] = -1
        elif a == 1 and len(mine): k = int(r.choice(mine)); T[k, HOLDER] = -1; T[k, GROUP] = -1; T[k, PX] = x + r.normal() * .03; T[k, PY] = y + r.normal() * .03
        elif a in (2, 3, 5) and len(hand) and len(hand) + len(near) > 1:
            k = int(r.choice(hand)); j = int(r.choice([q for q in np.r_[hand, near] if q != k]))
            if a == 5:
                living = LIVING[int(T[k, KIND])] == LIVING[int(T[j, KIND])]
                if not living or not m.twist(M, T[k], T[j]): return
                s.on[j] = False
            else:
                got, n = m.strike(M, T[k], T[j], arm, f) if a == 2 else m.cut(M, T[k], T[j], arm, f, int(r.integers(4)))
                if not got: return
                n[HOLDER] = -1; n[PX] = x; n[PY] = y; s.add(w, n)
        elif a == 4 and len(hand):
            k = int(r.choice(hand))
            if m.bend(M, T[k], arm, f * .4) < 0: n = T[k].copy(); n[LEN] *= .5; n[MASS] *= .5; n[HOLDER] = -1; T[k, LEN] *= .5; T[k, MASS] *= .5; s.add(w, n)
        elif a == 6 and len(hand): m.press(M, T[int(r.choice(hand))], f * .4, r.random() * .4, r.random())
        elif a == 7 and len(hand) and w.dwater[int(y), int(x)] < 2: T[int(r.choice(hand)), WET] = 1.
        elif a == 8 and len(hand):
            k = int(r.choice(hand))
            if m.covers(M, T[k], 1.5)[0] <= .1: return
            T[k, GROUP] = 1
        elif a in (9, 10, 11) and w.h[int(y), int(x)] > 0 and w.depth[int(y), int(x)] <= 0:
            cell = (int(y), int(x))
            if cell not in s.sites:                                                # unbroken ground: keep scratching until it gives
                if a != 9: return
                best = max([M[int(T[k, KIND]), HARD] for k in hand], default=0.); s.effort[cell] = s.effort.get(cell, 0.) + 30 * arm * (1 + best); s.did[a] += 1
                if s.effort[cell] < 130: return
                del s.effort[cell]
            q = s.site(w, x, y)
            if q is None: return
            u = int(np.clip((x % 1) * g.N + r.integers(-1, 2), 1, g.N - 2)); v = int(np.clip((y % 1) * g.N + r.integers(-1, 2), 1, g.N - 2)); z = q.top(u, v) - 1; q.changed = True
            if a == 11: q.pack(u, v, z, .3); s.did[a] += 1; return
            if a == 10:
                if q.runs >= 0 and getattr(q, 'loose', 0) > 0: q.loose -= 1; q.put(u, v, q.kind); q.settle()
                else: return
            else:
                best = max([(M[int(T[k, KIND]), HARD], T[k, WID]) for k in hand], default=(0., .09)); key = (int(y), int(x), u, v, z); need = q.work_to_dig(M, u, v, z, best[0], min(.25, best[1])); s.effort[key] = s.effort.get(key, 0.) + 30 * arm
                if z < 2 or getattr(q, 'loose', 0) > 3 or s.effort[key] < need: return
                del s.effort[key]; q.kind, _ = q.dig(u, v, z); q.loose = getattr(q, 'loose', 0) + 1
        else: return
        s.did[a] += 1
