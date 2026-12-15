"""Valleys. Same food supply, bigger and bigger land. Looking for worlds where the silent survive, talkers thrive,
and callers are not wiped out by freeloaders."""
from a_does_talking_pay import harvest, compete, go
import numpy as np
from concurrent.futures import ProcessPoolExecutor
if __name__ == '__main__':
    go(10, 0)
    with ProcessPoolExecutor(10) as ex:
        jobs = {}
        for A in (80., 100., 120.):
            for q in (.5, .7):
                for V, mig, near in ((1, 0., True), (9, 2e-4, True), (9, 1e-3, True), (9, 2e-4, False)):
                    k = dict(need=6, solo=q, L=A * (3 if V == 1 else 1), V=V, mig=mig, hear=40., local_birth=near, p_rate=.21)
                    jobs[A, q, V, mig, near] = ([ex.submit(harvest, (k, s, 1)) for s in range(3)], [ex.submit(harvest, (k, s, 2)) for s in range(3)], [ex.submit(compete, (k, s, 3)) for s in range(10)])
        for (A, q, V, mig, near), (a, b, c) in jobs.items():
            d, t = [np.mean([f.result() for f in z], 0) for z in (a, b)]; f = [z.result() for z in c]
            print(f'size {A:.0f} easy {q:.0%} | {V:2} valleys, move {mig:g}, {"family stays" if near else "kids scattered"} | silent pop {d[1]:4.0f} talkers pop {t[1]:4.0f} | callers hold {np.nanmean(f) if not np.all(np.isnan(f)) else -1:.2f}, died out {int(np.isnan(f).sum())}/10', flush=True)
