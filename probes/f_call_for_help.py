"""Does calling survive freeloaders when the call helps the caller itself?"""
from a_does_talking_pay import harvest, n0, go
import numpy as np
from concurrent.futures import ProcessPoolExecutor
def compete(a):
    kw, seed, me, start = a
    rng = np.random.default_rng(seed); pol = np.where(rng.random(n0(kw)) < start, me, 3)
    o, n, _, P = go(40000, seed, pol=pol, n0=n0(kw), mut=0., **kw)
    return (P == me).mean() if n else np.nan
if __name__ == '__main__':
    go(10, 0)
    W = {'one land, size 170': dict(L=170.), 'one land, size 190': dict(L=190.), '9 valleys of 100': dict(L=100., V=9, mig=2e-4, p_rate=.21), '9 valleys of 100, strangers': dict(L=100., V=9, mig=2e-4, p_rate=.21, local_birth=False)}
    with ProcessPoolExecutor(10) as ex:
        for nm, w in W.items():
            k = dict(w, need=6, solo=.7, hear=40.)
            h = {p: np.mean(list(ex.map(harvest, [(k, s, p) for s in range(4)])), 0)[1] for p in (1, 2, 4)}
            c = {(m, st): list(ex.map(compete, [(k, s, m, st) for s in range(12)])) for m, st in ((2, .5), (4, .5), (4, .1))}
            t = lambda q: f"{np.nanmean(q):.2f}" if not np.all(np.isnan(q)) else "dead"
            print(f"{nm:28} pop: silent {h[1]:.0f}, calls always {h[2]:.0f}, calls for help {h[4]:.0f} | final share vs freeloaders: always {t(c[2,.5])}, for help {t(c[4,.5])}, for help starting at 10% {t(c[4,.1])}", flush=True)
