"""Scripted beings only: how much food does perfect talking win, and who takes over when
callers compete with freeloaders (listen, never call) and with the deaf?"""
import sys, json, itertools, numpy as np
from concurrent.futures import ProcessPoolExecutor
from world import go
def n0(kw): return 40 * kw.get('V', 1) if kw.get('V', 1) > 1 else (360 if kw.get('p_rate', 0) > .15 else 120)
def harvest(a):
    kw, seed, pol = a
    o, n, _, P = go(15000, seed, pol=np.full(n0(kw), pol), n0=n0(kw), mut=0., **kw)
    o = o[7:]; return o[:,1].sum()/max(o[:,2].sum(),1), o[:,0].mean()/1000
def compete(a):
    kw, seed, rival = a
    rng = np.random.default_rng(seed); pol = np.where(rng.random(n0(kw)) < .5, 2, rival)
    o, n, _, P = go(40000, seed, pol=pol, n0=n0(kw), mut=0., **kw)
    return (P == 2).mean() if n else np.nan
worlds = {'scattered food': {}, 'food + danger': dict(risk=.002), 'food + more danger': dict(risk=.004),
          'needs 3 to eat': dict(need=3), 'needs 3 + danger': dict(need=3, risk=.001),
          'needs 3, sees far': dict(need=3, vis=20.), 'needs 3, hear 10': dict(need=3, hear=10.),
          'needs 6 to eat': dict(need=6)}
if __name__ == '__main__':
    go(10, 0)
    with ProcessPoolExecutor(10) as ex:
        print(f"{'world':22}{'deaf eats':>10}{'talk eats':>10}{'deaf pop':>9}{'talk pop':>9} | callers' share vs freeloaders: kin-near / mixed | vs deaf: near / mixed")
        for name, kw in worlds.items():
            d = np.array(list(ex.map(harvest, [(kw, s, 1) for s in range(4)]))).mean(0)
            c = np.array(list(ex.map(harvest, [(kw, s, 2) for s in range(4)]))).mean(0)
            r = {(rv, lb): np.nanmean(list(ex.map(compete, [({**kw, 'local_birth': lb}, s, rv) for s in range(10)]))) for rv in (3, 1) for lb in (True, False)}
            print(f"{name:22}{d[0]:10.2f}{c[0]:10.2f}{d[1]:9.0f}{c[1]:9.0f} | {r[3,True]:.2f} / {r[3,False]:.2f} | {r[1,True]:.2f} / {r[1,False]:.2f}", flush=True)
