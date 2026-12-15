"""Do all the kinds last, living together, in several different worlds?  python audit/worlds.py years seed..."""
import sys, time; sys.path.insert(0, '.')
import numpy as np
from concurrent.futures import ProcessPoolExecutor
def run(a):
    seed, years = a; from world.sim import World, YEAR; from world import creatures as cr
    w = World(seed); m0 = w.matter(); rows = [w.c.count()]; t = time.time()
    for y in range(years): w.step(YEAR); rows.append(w.c.count())
    r = np.array(rows); d = w.c.deaths; out = [f'seed {seed}  {time.time()-t:.0f}s  matter drift {(w.matter()-m0)/m0:.1e}']
    for k, n in enumerate(cr.NAMES): out.append(f'  {n:7}' + ' '.join(f'{v:5}' for v in r[::max(1, years // 12), k]) + f'   births {int(d[k,7])} ' + ' '.join(f'{cr.CAUSES[q]} {int(d[k,q])}' for q in range(7) if d[k, q]))
    print('\n'.join(out), flush=True); return (r[-1] > 0).sum()
if __name__ == '__main__':
    years = int(sys.argv[1]); seeds = [int(v) for v in sys.argv[2:]] or [1, 2, 3]
    with ProcessPoolExecutor(min(6, len(seeds))) as ex: ok = list(ex.map(run, [(s, years) for s in seeds]))
    print('kinds still alive at the end:', dict(zip(seeds, map(int, ok))))
