"""Draws the bare land for a seed: shape, rain, rivers and slopes."""
import sys; sys.path.insert(0, '.')
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from world import land
f, ax = plt.subplots(2, 3, figsize=(15, 10))
for k, seed in enumerate((1, 2, 3)):
    d = land.generate(seed); h = d['h']; s = np.hypot(*np.gradient(h)) / land.CELL; L = h > 0; gy, gx = np.gradient(h); sh = np.clip(.65 + (gx + gy) * .02, .2, 1)
    im = plt.cm.terrain(np.clip(h / 800 * .75 + .25, .25, 1))[..., :3] * sh[..., None]; im[~L] = [.2, .35, .5]; im[(d['flow'] > 36) & L | d['lake']] = [.1, .3, .8]; ax[0, k].imshow(im); ax[0, k].set_title(f'seed {seed}')
    ax[1, k].imshow(np.where(L, d['rain'], np.nan)); deg = np.degrees(np.arctan(s[L]))
    print(seed, 'top', h.max().round(), 'land', L.mean().round(2), 'slope deg 50/90/99/max', np.percentile(deg, [50, 90, 99, 100]).round(), 'fresh', ((d['flow'] > 36) & L | d['lake'])[L].mean().round(3), 'edge land', L[[0, -1]].sum() + L[:, [0, -1]].sum(), 'strait', h[:, int(.145*land.S):int(.22*land.S)].max(0).min().round(1))
plt.tight_layout(); plt.savefig('results/landmap.png', dpi=60)
