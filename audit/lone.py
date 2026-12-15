"""Can each kind live on this land at all, without rivals?  python audit/lone.py [seed] [years]"""
import sys, time; sys.path.insert(0, '.')
import numpy as np
from concurrent.futures import ProcessPoolExecutor
def only(a):
    names, seed, years = a
    from world import creatures as cr; from world.sim import World, YEAR
    for k, v in cr.KINDS.items():
        if k not in names: cr.KINDS[k] = (v[0], 0, v[2])
    w = World(seed); row = [w.c.count()]
    for _ in range(years): w.step(YEAR); row.append(w.c.count())
    out = f'{names} ' + ' | '.join(f'{n}: ' + ' '.join(str(r[k]) for r in row) + f"  births {int(w.c.deaths[k,7])} {({cr.CAUSES[q]: int(w.c.deaths[k,q]) for q in range(7) if w.c.deaths[k,q]})} time {np.round(100*w.c.stats[k]/max(1,w.c.stats[k].sum())).astype(int).tolist()}" for k, n in enumerate(cr.NAMES) if n in names)
    print(out, flush=True)
if __name__ == '__main__':
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1; yrs = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    with ProcessPoolExecutor(5) as ex: list(ex.map(only, [(n, seed, yrs) for n in (['being'], ['other'], ['giant'], ['grazer'], ['hunter', 'hare'])]))
