from a_does_talking_pay import harvest, compete, go
import numpy as np
from concurrent.futures import ProcessPoolExecutor
if __name__ == '__main__':
    go(10, 0)
    with ProcessPoolExecutor(8) as ex:
        for nm, kw in (('cliff + easy', dict(need=6, solo=.3)), ('ramp, no easy', dict(need=6, graded=True)), ('ramp + easy', dict(need=6, solo=.3, graded=True))):
            d, c = [np.mean(list(ex.map(harvest, [(kw, s, p) for s in range(4)])), 0) for p in (1, 2)]
            f = [np.nanmean(list(ex.map(compete, [({**kw, 'local_birth': l}, s, 3) for s in range(10)]))) for l in (True, False)]
            print(f'{nm:15} deaf eats {d[0]:.2f} pop {d[1]:.0f} | talkers eat {c[0]:.2f} pop {c[1]:.0f} | callers vs freeloaders near {f[0]:.2f} mixed {f[1]:.2f}', flush=True)
