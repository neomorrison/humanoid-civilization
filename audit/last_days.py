"""What were they doing in the days before they died?  python audit/last_days.py kind cause years keep..."""
import sys; sys.path.insert(0, '.')
import numpy as np
from collections import Counter, deque
from world import creatures as cr
from world.creatures import *; from world.sim import World, YEAR, DAY
MN = ['rest', 'eat', 'drink', 'flee', 'hunt', 'mate', 'sleep', 'follow', 'play']
kind, cause, years, keep = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4:]
for k, v in list(cr.KINDS.items()):
    if k not in keep: cr.KINDS[k] = (v[0], 0, v[2])
w = World(1); c = w.c; L = cr.KINDS[kind][0]; past = {}; shown = 0; ages = []; tot = Counter(); waterd = []
for t in range(int(years * YEAR / 12)):
    pre = {int(c.C[i, ID]): i for i in np.flatnonzero(c.alive & (c.C[:, LINE] == L))}; d0 = c.deaths[L].copy(); w.step(12)
    live_now = np.flatnonzero(c.alive & (c.C[:, LINE] == L)); ids = {int(c.C[i, ID]) for i in live_now}; prey = np.flatnonzero(c.alive & (c.C[:, LINE] == 0))
    for i in live_now:
        q = c.C[i]; y, x = int(q[Y]), int(q[X])
        past.setdefault(int(q[ID]), deque(maxlen=45)).append((round(q[X], 1), round(q[Y], 1), int(w.h[y, x]), MN[int(q[MODE])], round(float(np.hypot(q[TX] - q[X], q[TY] - q[Y])), 1), f'fed {q[STORE]/(c.P[i,FAT]*q[MASS]):.2f}', f'water {q[WATER]:.2f}', f'tired {q[TIRED]:.2f}', f'to water {w.dwater[y, x]:.0f}', 'kid' if q[MOM] >= 0 else '', round(float(q[AGE] / q[MATURE]), 2), int(np.sum(np.hypot(c.C[prey, X] - x, c.C[prey, Y] - y) < 12)) if kind == 'hunter' else ''))
    for u in set(pre) - ids:
        p = past.get(u)
        if not p: continue
        dry = float(p[-1][6].split()[1]) < .12
        if (cause == 'thirst') != dry: continue
        ages.append(p[-1][10]); tot.update(z[3] for z in p)
        if shown < 5 and len(p) > 20 and (p[-1][10] > 1 or len(ages) % 3 == 0): shown += 1; print('--'); [print('  ', *z) for z in list(p)[::3]]
print(kind, cause, len(ages), 'age/maturity 0 .1 .25 .5 .85 1 2 5', np.histogram(ages, [0, .1, .25, .5, .85, 1, 2, 5])[0].tolist(), dict(tot.most_common()))
