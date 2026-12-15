"""Minimal survival world for testing environment designs. No reward or fitness function:
agents eat, spend energy, starve, age, and split into mutated children.

Policies: 0 = evolved recurrent net, 1 = scripted deaf+mute, 2 = scripted caller+listener,
3 = scripted listener that never calls (freeloader), 4 = calls only when it needs more hands.
"""
import numpy as np
from numba import njit

NI, NH, NO = 17, 8, 4          # senses, memory cells, actions (turn, speed, voice0, voice1)
NW = NH * (NI + NH) + NO * (NH + 1)
CAP = 700
MAXP = 400
# stats columns
S = dict(pop=0, eaten=1, supply=2, births=3, starved=4, call_food=5, n_food=6, call_away=7,
         n_away=8, frac2=9, frac3=10, age_dead=11, deaths=12, call1_food=13, call1_away=14, inj=15)

@njit(cache=True, fastmath=True)
def _wrap(d, L):
    if d > L * .5: return d - L
    if d < -L * .5: return d + L
    return d

@njit(cache=True, fastmath=True)
def run(steps, seed, L, vis, hear, p_size, p_life, p_rate, need, local_birth, cue, voice_cost,
        mode, mut, floor, risk, solo, graded, V, mig, every, W, pol, n0, init_energy, keep):
    """mode: 0 normal, 1 deaf, 2 scrambled (each call is swapped with a random other agent's call)"""
    np.random.seed(seed)
    n = n0
    x = np.random.random(CAP) * L; y = np.random.random(CAP) * L
    h = np.random.random(CAP) * 2 * np.pi
    e = np.full(CAP, init_energy); age = np.zeros(CAP)
    for i in range(n): age[i] = np.random.random() * 800
    H = np.zeros((CAP, NH)); v = np.zeros((CAP, 2)); snd = np.zeros((CAP, 2))
    g_ = np.random.randint(0, V, CAP); pg = np.zeros(MAXP, np.int64)   # valley of each being / food patch
    eating = np.zeros(CAP, np.bool_); onp = np.full(CAP, -1)
    px = np.zeros(MAXP); py = np.zeros(MAXP); pa = np.zeros(MAXP); pt = np.zeros(MAXP); np_ = 0; pn = np.zeros(MAXP)
    cnt = np.zeros(MAXP, np.int64)
    out = np.zeros((steps // every, 16)); acc = np.zeros(16)
    inp = np.zeros(NI); nh = np.zeros(NH)
    BITE, BASE, MOVE, PR = .25, .012, .012, 2.0
    for t in range(steps):
        # food arrives as large short-lived patches
        if np.random.random() < p_rate and np_ < MAXP:
            px[np_] = np.random.random() * L; py[np_] = np.random.random() * L
            pa[np_] = p_size; pg[np_] = np.random.randint(V); pt[np_] = p_life; pn[np_] = 1 if np.random.random() < solo else need; np_ += 1; acc[2] += p_size
        k = 0
        for j in range(np_):
            pt[j] -= 1
            if pt[j] > 0 and pa[j] > 0:
                px[k] = px[j]; py[k] = py[j]; pa[k] = pa[j]; pt[k] = pt[j]; pn[k] = pn[j]; pg[k] = pg[j]; k += 1
        np_ = k
        for j in range(np_): cnt[j] = 0
        for i in range(n):
            onp[i] = -1
            for j in range(np_):
                if pg[j] != g_[i]: continue
                dx = _wrap(px[j] - x[i], L); dy = _wrap(py[j] - y[i], L)
                if dx * dx + dy * dy < PR * PR:
                    onp[i] = j; cnt[j] += 1; break
        # sound everyone makes this step = own voice + involuntary eating noise
        for i in range(n):
            src = i
            if mode == 2: src = np.random.randint(n)
            snd[i, 0] = v[src, 0]; snd[i, 1] = v[src, 1]
            if eating[i]: snd[i, 0] = max(snd[i, 0], cue)
        for i in range(n):
            # sight: nearest food, nearest neighbour; hearing: strongest source per tone
            bf = vis * vis; fx = 0.; fy = 0.; seef = False; big = 0.
            for j in range(np_):
                if pg[j] != g_[i]: continue
                dx = _wrap(px[j] - x[i], L); dy = _wrap(py[j] - y[i], L); d = dx * dx + dy * dy
                if d < bf: bf = d; fx = dx; fy = dy; seef = True; big = 1. if pn[j] > 1 else 0.
            bn = vis * vis; mx = 0.; my = 0.; seen = False
            s0 = 0.; s1 = 0.; ax = 0.; ay = 0.; bx = 0.; by = 0.
            for j in range(n):
                if j == i or g_[j] != g_[i]: continue
                dx = _wrap(x[j] - x[i], L)
                if dx > hear or dx < -hear: continue
                dy = _wrap(y[j] - y[i], L); d = dx * dx + dy * dy
                if d < bn: bn = d; mx = dx; my = dy; seen = True
                if mode != 1 and d < hear * hear and (snd[j, 0] > .02 or snd[j, 1] > .02):
                    g = 1 - np.sqrt(d) / hear
                    if snd[j, 0] * g > s0: s0 = snd[j, 0] * g; ax = dx; ay = dy
                    if snd[j, 1] * g > s1: s1 = snd[j, 1] * g; bx = dx; by = dy
            on = onp[i] >= 0
            if pol[i] == 0:
                inp[:] = 0.; inp[0] = 1.; inp[1] = 1. if on else 0.; inp[2] = e[i] / 10 - 1
                c = np.cos(h[i]); s = np.sin(h[i])
                if seef:
                    d = np.sqrt(bf) + 1e-6
                    inp[3] = (fx * c + fy * s) / d; inp[4] = (-fx * s + fy * c) / d; inp[5] = 1 - d / vis
                if seen:
                    d = np.sqrt(bn) + 1e-6
                    inp[6] = (mx * c + my * s) / d; inp[7] = (-mx * s + my * c) / d; inp[8] = 1 - d / vis
                if s0 > 0:
                    d = np.sqrt(ax * ax + ay * ay) + 1e-6
                    inp[9] = (ax * c + ay * s) / d; inp[10] = (-ax * s + ay * c) / d; inp[11] = s0
                if s1 > 0:
                    d = np.sqrt(bx * bx + by * by) + 1e-6
                    inp[12] = (bx * c + by * s) / d; inp[13] = (-bx * s + by * c) / d; inp[14] = s1
                inp[15] = np.random.random() * 2 - 1; inp[16] = big
                q = 0
                for a in range(NH):
                    z = 0.
                    for b in range(NI): z += W[i, q] * inp[b]; q += 1
                    for b in range(NH): z += W[i, q] * H[i, b]; q += 1
                    nh[a] = np.tanh(z)
                for a in range(NH): H[i, a] = nh[a]
                o0 = 0.; o1 = 0.; o2 = 0.; o3 = 0.
                for a in range(NH):
                    o0 += W[i, q + a] * nh[a]; o1 += W[i, q + NH + 1 + a] * nh[a]
                    o2 += W[i, q + 2 * (NH + 1) + a] * nh[a]; o3 += W[i, q + 3 * (NH + 1) + a] * nh[a]
                o0 += W[i, q + NH]; o1 += W[i, q + 2 * NH + 1]; o2 += W[i, q + 3 * NH + 2]; o3 += W[i, q + 4 * NH + 3]
                turn = np.tanh(o0) * .8; sp = 1 / (1 + np.exp(-2 * o1))
                v0 = min(1., max(0., o2)); v1 = min(1., max(0., o3))
            else:
                turn = 0.; sp = 1.; v0 = 0.; v1 = 0.
                if on:
                    sp = 0.
                    if pol[i] == 2: v0 = 1.
                    if pol[i] == 4 and cnt[onp[i]] < pn[onp[i]]: v0 = 1.   # calls only when it needs help
                elif seef: turn = np.arctan2(fy, fx) - h[i]
                elif pol[i] >= 2 and s0 > 0: turn = np.arctan2(ay, ax) - h[i]
                else: turn = (np.random.random() - .5) * .5
            if t % every >= 0:
                if on: acc[5] += v0; acc[13] += v1; acc[6] += 1
                else: acc[7] += v0; acc[14] += v1; acc[8] += 1
            v[i, 0] = v0; v[i, 1] = v1
            h[i] = (h[i] + turn) % (2 * np.pi)
            x[i] = (x[i] + sp * np.cos(h[i])) % L; y[i] = (y[i] + sp * np.sin(h[i])) % L
            e[i] -= BASE + MOVE * sp + voice_cost * (v0 + v1); age[i] += 1
            eating[i] = False
            if on and pa[onp[i]] > 0 and e[i] < 20:
                j = onp[i]; r = cnt[j] / pn[j]
                g = min(1., r * r) if graded else (1. if r >= 1 else 0.)   # graded: more hands, more food each
                if g > 0:
                    b = min(BITE * g, pa[j]); e[i] += b; pa[j] -= b; acc[1] += b; eating[i] = True
        # death, birth
        i = 0
        while i < n:
            if e[i] <= 0 or age[i] > 2000 or (risk > 0 and np.random.random() < risk):
                if e[i] <= 0: acc[4] += 1
                acc[11] += age[i]; acc[12] += 1
                n -= 1
                x[i] = x[n]; y[i] = y[n]; h[i] = h[n]; e[i] = e[n]; age[i] = age[n]
                H[i] = H[n]; v[i] = v[n]; eating[i] = eating[n]; W[i] = W[n]; pol[i] = pol[n]; g_[i] = g_[n]
            else: i += 1
        m = n
        for i in range(m):
            force = n < floor and np.random.random() < .02
            if (e[i] > 10 or force) and n < CAP:
                c = n; n += 1
                if force and e[i] <= 10: e[c] = 5.; acc[15] += 1
                else: e[i] -= 5.5; e[c] = 5.; acc[3] += 1
                age[c] = 0; h[c] = np.random.random() * 2 * np.pi; v[c] = 0.; H[c] = 0.; eating[c] = False
                g_[c] = g_[i] if local_birth else np.random.randint(V)
                if local_birth: x[c] = (x[i] + np.random.normal() * 2) % L; y[c] = (y[i] + np.random.normal() * 2) % L
                else: x[c] = np.random.random() * L; y[c] = np.random.random() * L
                pol[c] = pol[i]; W[c] = W[i]
                if mut > 0:
                    for q in range(NW):
                        if np.random.random() < .03: W[c, q] += np.random.normal() * mut
        if mig > 0:
            for i in range(n):
                if np.random.random() < mig: g_[i] = np.random.randint(V)
        acc[0] += n
        if n == 0: break
        for i in range(n):
            if pol[i] == 2: acc[9] += 1
            elif pol[i] == 3: acc[10] += 1
        if (t + 1) % every == 0:
            out[t // every] = acc; acc[:] = 0
    return out, n

BASE = dict(L=110., vis=5., hear=30., p_size=60., p_life=120., p_rate=.07, need=1, local_birth=True,
            cue=0., voice_cost=.002, mode=0, mut=.25, floor=0, risk=0., solo=0., graded=False, V=1, mig=0.)

def go(steps, seed, W=None, pol=None, n0=120, every=1000, energy=6., **kw):
    p = {**BASE, **kw}
    WW = np.zeros((CAP, NW)); PP = np.zeros(CAP, np.int64)
    if W is not None: WW[:n0] = W[:n0]
    if pol is not None: PP[:n0] = pol[:n0]
    o, n = run(steps, seed, p['L'], p['vis'], p['hear'], p['p_size'], p['p_life'], p['p_rate'], p['need'],
               p['local_birth'], p['cue'], p['voice_cost'], p['mode'], p['mut'], p['floor'], p['risk'], p['solo'], p['graded'], p['V'], p['mig'], every,
               WW, PP, n0, energy, True)
    return o, n, WW[:n].copy(), PP[:n].copy()
