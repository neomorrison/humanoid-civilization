"""Valleys. Same food supply, bigger and bigger land. Looking for worlds where the silent survive, talkers thrive,
and callers are not wiped out by freeloaders."""
from a_does_talking_pay import harvest, compete, go
import numpy as np
from concurrent.futures import ProcessPoolExecutor
if __name__ == '__main__':
    go(10, 0)
    with ProcessPoolExecutor(10) as ex:
        jobs = {}
        for n, q in ((6, .5), (6, .7), (3, .5)):
            for V, mig in ((1, 0.), (4, 1e-4), (9, 1e-4), (9, 1e-3), (16, 1e-4)):
                for near in ((True, False) if (V, mig) == (9, 1e-4) else (True,)):
                    k = dict(need=n, solo=q, L=190. / V ** .5, V=V, mig=mig, hear=40., local_birth=near)
                    jobs[n, q, V, mig, near] = ([ex.submit(harvest, (k, s, 1)) for s in range(3)], [ex.submit(harvest, (k, s, 2)) for s in range(3)], [ex.submit(compete, (k, s, 3)) for s in range(10)])
        for (n, q, V, mig, near), (a, b, c) in jobs.items():
            d, t = [np.mean([f.result() for f in z], 0) for z in (a, b)]; f = [z.result() for z in c]
            print(f'need {n} easy {q:.0%} | {V:2} valleys, move {mig:g}, {"family stays" if near else "kids scattered"} | silent pop {d[1]:4.0f} talkers pop {t[1]:4.0f} | callers hold {np.nanmean(f) if not np.all(np.isnan(f)) else -1:.2f}, died out {int(np.isnan(f).sum())}/10', flush=True)
