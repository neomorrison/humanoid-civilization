"""Tries to catch the world breaking its own promises."""
import sys, re, glob; sys.path.insert(0, '.')
import numpy as np
from scipy.ndimage import label
from world import land; from world.nature import Climate, YEARDAYS
from world.sim import World, YEAR
bad = 0
def ok(n, g, i=''):
    global bad; bad += not g; print(('PASS ' if g else 'FAIL ') + n, i)
code = {p: re.sub(r'("""[\s\S]*?"""|#.*)', '', open(p, encoding='utf8').read()) for p in glob.glob('world/*.py')}
named = re.compile(r'\b(spear|axe|knife|bow|arrow|pot|basket|bowl|cloth|clothes|shoe|shoes|armou?r|house|hut|shelter|raft|boat|rope|recipe|craft|blueprint|reward|fitness|score)\b', re.I)
hits = [(p, m.group()) for p, s in code.items() for m in named.finditer(s)]; ok('no item names, recipes or rewards in the world code', not hits, hits[:8])
for seed in (1, 2, 3):
    d = land.generate(seed); h = d['h']; L = h >= 0; S = land.S; main = np.argmax(np.bincount(label(L)[0].ravel())[1:]) + 1
    apart = label(L)[0]; isl = apart[:, :int(.15 * S)].max(); ok(f'seed {seed}: island is cut off at normal sea', isl > 0 and isl != main)
    c = Climate(seed); low = []; [(c.day(), low.append(c.sea)) for _ in range(YEARDAYS * 600)]; low = np.array(low)
    need = next((z for z in np.arange(0, -12, -.1) if (lambda q: q[apart == isl].max() == q[apart == main].max())(label(h >= z)[0])), -99); ok(f'seed {seed}: the way across opens in cold ages', low.min() < need, f'dry below {need:.1f} m, sea fell to {low.min():.1f} m, open {np.mean(low < need):.1%} of 600 years')
    west = np.mgrid[0:S, 0:S][1] / S < d['ridge']; m = d['minerals']; ok(f'seed {seed}: each side lacks something', (m[5][L & west] > .1).sum() == 0 and d['rain'][L & west].mean() > 2 * d['rain'][L & ~west].mean(), f"black rock only east, rain west {d['rain'][L & west].mean():.2f} east {d['rain'][L & ~west].mean():.2f}")
    rim = np.r_[L[0], L[-1], L[:, 0], L[:, -1]].sum(); ok(f'seed {seed}: sea on every side', rim == 0)
w = World(4); w.step(6); m0 = w.matter(); w.step(YEAR); ok('living matter is neither made nor lost in a year', abs(w.matter() / m0 - 1) < 1e-9, f'{w.matter()/m0-1:.1e}'); ok('nothing is negative', min(w.soil.min(), w.B.min(), w.meat.min()) > -1e-9)
ok('wildfires are rare', w.fires <= 6, f'{w.fires} in a year'); print('broken promises:', bad)
