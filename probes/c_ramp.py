"""Evolve from silent, deaf-raised foragers. Switch conditions on/off; see where used signals appear.
Phase 1: no hearing, learn to forage. Phase 2: hearing on, 400k steps. Then replay the evolved population
frozen: normal / deafened / voices scrambled between individuals (same places, wrong message)."""
import sys, json, numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from world import go, NW, S
def job(a):
    name, kw, seed = a
    rng = np.random.default_rng(seed); W = rng.normal(0, .6, (120, NW))
    o, n, W, _ = go(150000, seed, W=W, mode=1, floor=60, **{**kw, 'need': 1, 'solo': 0., 'cue': 0.})
    if n == 0: return name, seed, None
    n0 = min(n, 150)
    o, n, W, _ = go(400000, seed + 100, W=W, n0=n0, floor=40, **kw)
    last = o[-50:].sum(0); n0 = min(n, 150); W = W[rng.permutation(n)]
    r = dict(call_food=max(last[5], last[13]) / max(last[6], 1), call0_food=last[5]/max(last[6],1), call1_food=last[13]/max(last[6],1),
             call0_away=last[7]/max(last[8],1), call1_away=last[14]/max(last[8],1), inj=last[15]/50, pop=last[0]/50000)
    for m, nm in ((0,'normal'), (1,'deaf'), (2,'scrambled')):
        q = [go(12000, seed + 200 + k, W=W, n0=n0, floor=0, **{**kw, 'mut': 0., 'mode': m})[0] for k in range(3)]
        r[nm] = float(np.mean([z[2:,1].sum()/max(z[2:,2].sum(),1) for z in q]))
    return name, seed, r
if __name__ == '__main__':
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    cliff = dict(need=6, solo=.3); ramp = dict(need=6, solo=.3, graded=True); N = dict(local_birth=True, cue=.4)
    C = {'cliff + easy food | near kin | body noise': {**cliff, **N}, 'ramp, no easy food | near kin | body noise': {**ramp, **N, 'solo': 0.}}
    for k in (True, False):
        for c in (0., .4): C[f"ramp + easy food | {'near kin' if k else 'strangers'} | {'body noise' if c else 'no noise'}"] = dict(ramp, local_birth=k, cue=c)
    go(10, 0); R = {k: [] for k in C}
    with ProcessPoolExecutor(10) as ex:
        for f in as_completed([ex.submit(job, (k, v, s)) for s in range(seeds) for k, v in C.items()]):
            n, s, r = f.result(); R[n].append(r); print('.', end='', flush=True)
    print(f"\n{'condition':44}{'call@food':>10}{'call away':>10}{'eats':>7}{'deafened':>9}{'scrambled':>10}  rescued/1k")
    for k, v in R.items():
        v = [q for q in v if q]
        if not v: print(k, 'all died'); continue
        g = lambda z: np.mean([q[z] for q in v]); ch = [0 if q['call0_food'] >= q['call1_food'] else 1 for q in v]
        print(f"{k:44}{g('call_food'):10.2f}{np.mean([q[f'call{c}_away'] for q,c in zip(v,ch)]):10.2f}{g('normal'):7.2f}{g('deaf'):9.2f}{g('scrambled'):10.2f}{g('inj'):8.1f}  eats by seed " + ' '.join(f"{q['normal']:.2f}" for q in v))
    json.dump(R, open('../results/c_ramp.json', 'w'), indent=1)
