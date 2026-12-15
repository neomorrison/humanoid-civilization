"""Evolution in worlds where silence is survivable and food for six exists. Includes a never-could-hear baseline."""
import json, numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from world import go, NW
def job(a):
    name, kw, seed = a
    rng = np.random.default_rng(seed); W = rng.normal(0, .6, (120, NW)); ev = kw.pop('ev', 0)
    # raise silent foragers while the land slowly empties out and group food becomes normal
    Z = kw['L']; K = 300 if kw.get('V', 1) > 1 else 150
    for L, need, solo, st in ((Z * .65, 1, 0., 100000), (Z * .8, 6, .8, 60000), (Z, 6, kw['solo'], 80000)):
        o, n, W, _ = go(st, seed, W=W, n0=min(len(W), K), mode=1, floor=K // 4, **{**kw, 'L': L, 'need': need, 'solo': solo, 'cue': 0.})
        W = W[rng.permutation(n)]
    start = o[-20:, 0].mean() / 1000
    o, n, W, _ = go(600000, seed + 100, W=W, n0=min(n, K), mode=ev, floor=K // 8, **kw)
    W = W[rng.permutation(n)]; l = o[-60:].sum(0); n0 = min(n, K)
    r = dict(start=start, pop=l[0] / 60000, inj=l[15] / 60, c0f=l[5]/max(l[6],1), c1f=l[13]/max(l[6],1), c0a=l[7]/max(l[8],1), c1a=l[14]/max(l[8],1))
    for m, nm in ((0, 'normal'), (1, 'deaf'), (2, 'scrambled')):
        q = [go(15000, seed + 200 + k, W=W, n0=n0, floor=0, **{**kw, 'mut': 0., 'mode': m})[0] for k in range(4)]
        r[nm] = float(np.mean([z[5:, 0].mean() / 1000 for z in q]))
    return name, seed, r
if __name__ == '__main__':
    A = dict(L=180., need=6, solo=.7, hear=40.); V = dict(L=100., V=9, mig=2e-4, p_rate=.21, need=6, solo=.7, hear=40.)
    C = {'valleys | NEVER COULD HEAR': dict(V, cue=.4, ev=1), 'valleys | family | noise': dict(V, cue=.4), 'valleys | family | quiet': dict(V),
         'valleys | strangers | noise': dict(V, cue=.4, local_birth=False), 'one land | family | noise': dict(A, cue=.4), 'one land | family | quiet': dict(A)}
    go(10, 0); R = {k: [] for k in C}
    with ProcessPoolExecutor(10) as ex:
        for f in as_completed([ex.submit(job, (k, dict(v), s)) for s in range(6) for k, v in C.items()]):
            n, s, r = f.result(); R[n].append(r)
    json.dump(R, open('../results/g_evolve.json', 'w'), indent=1)
    print('population sizes; frozen replays of the evolved beings')
    for k, v in R.items():
        g = lambda z: np.mean([q[z] for q in v])
        d = np.array([q['normal'] - q['deaf'] for q in v]); s = np.array([q['normal'] - q['scrambled'] for q in v])
        print(f"{k:27} silent start {g('start'):4.0f} -> evolved {g('pop'):4.0f} | replay normal {g('normal'):4.0f}, deafened {g('deaf'):4.0f}, scrambled {g('scrambled'):4.0f} | voice at food {g('c0f'):.2f}/{g('c1f'):.2f} away {g('c0a'):.2f}/{g('c1a'):.2f} | rescued {g('inj'):.1f}/1k | hearing helps in {(d>5).sum()}/6, message matters in {(s>5).sum()}/6 (mean {s.mean():+.0f} sd {s.std(ddof=1):.0f})")
