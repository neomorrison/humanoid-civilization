"""Land empties out only while the population stays healthy, and refills when it struggles.
Question: do hearing populations settle emptier land than populations that never could hear?"""
import json, numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from world import go, NW
CH = 20000
def job(a):
    name, kw, seed, ev = a
    rng = np.random.default_rng(seed); W = rng.normal(0, .6, (300, NW)); Z = 62.; tr = []
    o, n, W, _ = go(120000, seed, W=W, n0=300, mode=1, floor=80, **{**kw, 'L': Z, 'need': 1, 'solo': 0., 'cue': 0.}); W = W[rng.permutation(n)]
    for c in range(70):
        o, n, W, _ = go(CH, seed * 1000 + c, W=W, n0=min(n, 350), mode=ev, floor=40, **{**kw, 'L': Z}); W = W[rng.permutation(n)]
        tr.append((Z, o[5:, 0].mean() / 1000, o[:, 15].sum(), o[:,5].sum()/max(o[:,6].sum(),1), o[:,13].sum()/max(o[:,6].sum(),1), o[:,7].sum()/max(o[:,8].sum(),1), o[:,14].sum()/max(o[:,8].sum(),1)))
        Z *= 1.02 if tr[-1][1] > 200 and tr[-1][2] == 0 else .96
    t = np.array(tr); r = dict(land=t[-20:, 0].mean(), pop=t[-20:, 1].mean(), trace=tr); Zt = r['land'] * .97
    for m, nm in ((ev, 'normal'), (1, 'deaf'), (2, 'scrambled')):
        q = [go(15000, seed + 200 + k, W=W, n0=min(n, 350), floor=0, **{**kw, 'L': Zt, 'mut': 0., 'mode': m})[0] for k in range(5)]
        r[nm] = float(np.mean([z[5:, 0].mean() / 1000 for z in q]))
    return name, seed, r
if __name__ == '__main__':
    V = dict(V=9, mig=2e-4, p_rate=.21, need=6, solo=.7, hear=40.)
    C = {'never could hear': (dict(V, cue=.4), 1), 'family | body noise': (dict(V, cue=.4), 0), 'family | quiet bodies': (dict(V), 0), 'strangers | body noise': (dict(V, cue=.4, local_birth=False), 0)}
    go(10, 0); R = {k: [] for k in C}
    with ProcessPoolExecutor(10) as ex:
        for f in as_completed([ex.submit(job, (k, v[0], s, v[1])) for s in range(5) for k, v in C.items()]):
            n, s, r = f.result(); R[n].append(r)
    json.dump(R, open('../results/h_frontier.json', 'w'))
    for k, v in R.items():
        l = [q['land'] for q in v]
        print(f"{k:24} land reached {np.mean(l):5.1f} (runs {' '.join(f'{x:.0f}' for x in sorted(l))}) pop {np.mean([q['pop'] for q in v]):.0f} | replay normal/deafened/scrambled: " + '  '.join(f"{q['normal']:.0f}/{q['deaf']:.0f}/{q['scrambled']:.0f}" for q in v))
        print(' ' * 24, 'last chunk voice at food / away, tone A, tone B:', '  '.join(f"{q['trace'][-1][3]:.2f}/{q['trace'][-1][5]:.2f} {q['trace'][-1][4]:.2f}/{q['trace'][-1][6]:.2f}" for q in v))
