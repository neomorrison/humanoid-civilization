"""Same food supply, bigger and bigger land. Looking for worlds where the silent survive, talkers thrive,
and callers are not wiped out by freeloaders."""
from a_does_talking_pay import harvest, compete, go
import numpy as np
from concurrent.futures import ProcessPoolExecutor
if __name__ == '__main__':
    go(10, 0)
    V = {'alone is fine': dict(need=1), 'needs 3 + easy food': dict(need=3, solo=.3), 'needs 6 + easy food': dict(need=6, solo=.3), 'ramp to 6 + easy food': dict(need=6, solo=.3, graded=True)}
    with ProcessPoolExecutor(10) as ex:
        jobs = {}
        for L in (110., 180., 260.):
            for nm, kw in V.items():
                k = dict(kw, L=L, hear=40.)
                jobs[L, nm] = ([ex.submit(harvest, (k, s, 1)) for s in range(3)], [ex.submit(harvest, (k, s, 2)) for s in range(3)], [ex.submit(compete, (k, s, 3)) for s in range(8)])
        for (L, nm), (a, b, c) in jobs.items():
            d, t = [np.mean([f.result() for f in q], 0) for q in (a, b)]; f = [q.result() for q in c]
            print(f'land {L:.0f}  {nm:22} silent eat {d[0]:.2f} pop {d[1]:4.0f} | talkers eat {t[0]:.2f} pop {t[1]:4.0f} | callers hold vs freeloaders {np.nanmean(f) if not np.all(np.isnan(f)) else -1:.2f}', flush=True)
