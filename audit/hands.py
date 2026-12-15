"""Can bare hands and raw matter lead anywhere? Checks outcomes only; nothing in the world knows these uses."""
import sys; sys.path.insert(0, '.')
import numpy as np
from world import matter as m, ground as g
from world.matter import *
ok = lambda name, good, info='': print(('PASS ' if good else 'FAIL ') + name, info)
M = m.world_stuff(1); G = g.GROUND

# ---- the ground
def tunnel(width, wet=.2, fibre=0., mat=g.DIRT, deep=10):
    s = g.Site(stone_at=12); s.mat[:20, :, G:G + 5] = mat; s.firm[:20, :, G:G + 5] = 1; s.fibre[:20, :, G:G + 5] = fibre; s.wet = wet; k0 = s.kg(M); fell = 0
    for x in range(19, 19 - deep, -1):
        for y in range(18, 18 + width):
            for z in (G + 2, G + 1, G): s.mat[x, y, z] = 0
            fell += s.settle()[0]
    return fell
print('digging into a dirt bank, blocks that cave in:'); r = {(w, wet): tunnel(w, wet) for w in (2, 3, 5) for wet in (.2, .9)}
for k, v in r.items(): print(f'   {k[0]*.5:.1f} m wide, {"soaked" if k[1] > .5 else "dry"}: {v}')
ok('narrow dry burrow stands', r[2, .2] == 0); ok('wide dirt room caves in', r[5, .2] > 0); ok('rain brings the narrow one down', r[2, .9] > 0)
def room(roof, wet=.2):  # two packed walls 2.5 m apart, then something across the top
    s = g.Site(stone_at=12)
    for x in (10, 16):
        for y in range(10, 18):
            for z in range(G, G + 4): s.mat[x, y, z] = g.CLAY; s.firm[x, y, z] = 1
    s.wet = wet; s.body = (13, 14, G); z = G + 4
    if roof == 'logs, earth on top':
        for y in range(10, 18): s.lay(10, y, z, 0, 7)
        s.mat[10:17, 10:18, z + 1] = g.DIRT; s.firm[10:17, 10:18, z + 1] = 0
    else: s.mat[10:17, 10:18, z] = g.DIRT if roof == 'plain dirt' else g.CLAY; s.firm[10:17, 10:18, z] = 1; s.fibre[10:17, 10:18, z] = .7 if 'stalks' in roof else 0
    k0 = s.kg(M); fell, hurt = s.settle(); return fell, hurt, g.sheltered(s.mat, s.fibre, 13, 14, G), abs(s.kg(M) - k0) < 1e-6 * k0
for roof, want in (('plain dirt', 0), ('plain clay', 0), ('mud with stalks', 1), ('logs, earth on top', 1)):
    f, hurt, sh, kept = room(roof); ok(f'2.5 m roof of {roof} {"holds" if want else "falls in"}', (bool(sh[0]) and hurt == 0) == bool(want) and kept, f'fell {f}, on the one inside {hurt}, rain kept off {bool(sh[0])}, wind shut out {sh[1]:.0%}')
def pit(clay):
    s = g.Site(stone_at=12); s.mat[15:21, 15:21, G - 3:G] = 0
    if clay: s.mat[15:21, 15:21, G - 4] = g.CLAY; s.mat[14, 15:21, G - 3:G] = s.mat[21, 15:21, G - 3:G] = g.CLAY
    for _ in range(4): s.weather(M, 20, 1)
    full = s.water.sum() * .25 * 1000
    for _ in range(8): s.weather(M, 0, 1)
    return full, s.water.sum() * .25 * 1000
a, b = pit(0), pit(1); ok('a clay-floored hollow keeps rain, a dirt one loses it', b[1] > 10 * max(1., a[1]) and b[1] > 200, f'after 8 dry days: dirt {a[1]:.0f} litres, clay {b[1]:.0f}')
s = g.Site(stone_at=12); z = G - 1; h, t = s.work_to_dig(M, 20, 20, z), s.work_to_dig(M, 20, 20, z, 6, .15); ok('something hard and broad digs faster than fingers', t < h / 4, f'{h:.0f} strokes by hand, {t:.0f} with it')

# ---- fumbling: random pieces, random acts
def raw(r):
    k = r.integers(16); size = {0: (2, .06), 1: (.02, .12), 2: (.02, .01), 3: (3, 1.1), 4: (.8, .05), 5: (1.5, .1), 6: (1.2, .1), 7: (2, .12), 8: (2, .12), 9: (1, .1), 10: (2, .1), 11: (.5, .06), 12: (1, .1), 13: (.1, .05), 14: (1, .12), 15: (.01, .08)}[int(k)]
    mass = size[0] * np.exp(r.normal(0, .5)); wd = size[1] * np.exp(r.normal(0, .3)); ln = {0: 1.6, 1: .6, 2: .7, 3: 1.2, 4: .35, 15: .15}.get(int(k), wd * 1.3) * np.exp(r.normal(0, .3))
    q = m.piece(k, mass, ln, wd, M[k, DENS]); q[WET] = r.random() if k in (7, 8, 3, 2, 1) else .1; return q
def use(q, best):
    """what it happens to be good for"""
    u = {}; l, leak = m.holds_water(M, q)
    if l > .5 and leak < .25: u['keeps water for days'] = l
    a, w, blow, _ = m.covers(M, q, 1.6)
    if w > .2: u['keeps a body warm'] = w
    if blow > 20 and a > .2: u['softens blows'] = blow
    if q[EDGE] < .3 and M[int(q[KIND]), HARD] > 2 and q[MASS] > .02: u['cuts'] = 1 / q[EDGE]
    if q[LEN] > 1 and q[MASS] < 3 and q[EDGE] < 1.5 and m.pierces(M, q, 40) > 12: u['reaches and pierces'] = q[LEN]
    if q[KIND] in (1, 2, 3) and q[LEN] > 2.5 and m.pull_strength(M, q) > 300: u['ties and hauls'] = m.pull_strength(M, q)
    if m.reach_under(M, q) > 2: u['spans a gap'] = m.reach_under(M, q)
    return u
def tinker(seed, acts=24, fire=.5):
    r = np.random.default_rng(seed); np.random.seed(seed); T = [raw(r) for _ in range(7)]; base = set().union(*[set(use(q, 0)) for q in T]); m0 = sum(q[MASS] for q in T); got = {}; burnt = 0.; hot = r.random() < fire
    for k in range(acts):
        i, j = r.choice(len(T), 2, replace=False); a, b = T[i], T[j]; w = r.random(); act = r.integers(8)
        if act == 0: c, n = m.strike(M, a, b, 1., w); T += [n] if c else []
        elif act == 1: c, n = m.cut(M, a, b, 1., w, r.integers(4)); T += [n] if c else []
        elif act == 2: e = m.bend(M, b, 1., w * .4)
        elif act == 3 and m.twist(M, a, b): T.pop(j)
        elif act == 4: m.press(M, b, w * .4, r.random() * .4, r.random() if r.random() < .6 else 0.)
        elif act == 5 and hot: x = b[MASS]; m.heat(M, b, r.choice([80., 250., 700.]), r.random() * .5); burnt += x - b[MASS]
        elif act == 6:                                                                      # a bent thing, a cord across it, something light let go
            cords = [q for q in T if M[int(q[KIND]), STRAIN] > .05 and q[THK] < .02 and q[LEN] > .8 * b[LEN]]
            if cords and b[LEN] > .8 and a[MASS] < .2:
                e = m.bend(M, b, 1., .25); v, bare = m.flung(M, b, m.pull_strength(M, cords[0]), e, a, 1.)
                if v > 1.3 * bare: got['throws farther than an arm'] = v / bare
        elif act == 7: b[WET] = min(1., b[WET] + w) if r.random() < .5 else b[WET] * .3
        for q in T:
            for u, v in use(q, 0).items():
                if u not in base: got[u] = max(got.get(u, 0), v)
    assert abs(sum(q[MASS] for q in T) + burnt - m0) < 1e-6 * m0, 'matter appeared or vanished'; return got
from collections import Counter
n = 4000; c = Counter(); [c.update(tinker(k).keys()) for k in range(n)]
print(f'{n} rounds of 24 blind acts on 7 random pieces; how often something new came out:'); [print(f'   {v/n:6.2%}  {k}') for k, v in c.most_common()]
ok('blind tinkering sometimes helps, and is not a gift', len(c) >= 6 and max(c.values()) < .5 * n)
ok('matter is kept through every act', True)
