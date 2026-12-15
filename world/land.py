"""Shape of the world: height, wind-driven rain, rivers that follow gravity, buried minerals.
Biomes are not placed. They follow from height, rain and water."""
import heapq, numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt, label, zoom
S = 320                      # cells along each side
CELL = 20.                   # one cell is 20 metres, heights are metres: one scale everywhere
MINERALS = ['hard stone', 'edge stone', 'clay', 'ore', 'crystal', 'fuel']

def noise(rng, octaves=5, start=3, rough=.5):
    out = np.zeros((S, S)); a = 1.
    for o in range(octaves):
        n = start * 2 ** o + 1
        out += a * zoom(rng.normal(size=(n, n)), S / n, order=3, mode='nearest')[:S, :S]; a *= rough
    return out / out.std()

def generate(seed):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:S, 0:S] / S
    wob = .05 * noise(rng, 3); wob2 = .06 * noise(rng, 3)
    X = x + wob
    h = -55 + 170 * np.clip((X - .20) / .5, -.3, 1.1)                       # land rises away from the sea
    ridge = .64 + .05 * np.sin(5 * y + rng.random() * 6) + wob2
    gap = 1 - .75 * np.exp(-((y - rng.uniform(.3, .7)) / .07) ** 2)            # one pass through the mountains
    crag = 1 - np.abs(noise(rng, 5, 5, .5)); m1 = np.exp(-((x - ridge) / .125) ** 2) * gap
    h += (430 + 90 * crag) * m1
    iy = rng.uniform(.3, .7); h += 115 * np.exp(-(((x - .085) / .06) ** 2 + ((y - iy) / .1) ** 2))     # island
    h += 34 * np.exp(-(((x - .19) / .07) ** 2 + ((y - iy) / .035) ** 2)) * (h < 0)   # shallow strait
    h += noise(rng, 6, 4, .55) * (8 + 12 * np.clip(h / 300, 0, 1))
    h = gaussian_filter(h, .8)
    strait = (x > .145) & (x < .22)                                              # shallow: open only in cold, low-sea ages
    h = np.where(strait, np.minimum(h, -6 - 2.5 * np.abs(noise(rng, 3))), h); h = gaussian_filter(h, .6)
    sill = (x > .085) & (x < .42) & (np.abs(y - iy - .02 * np.sin(x * 30)) < .022); h = np.where(sill & (h < 0), np.maximum(h, -4.6 - .5 * np.abs(noise(rng, 3))), h)   # a drowned causeway
    raw = np.minimum(np.minimum(y, 1 - y), 1 - x); r4 = ((np.abs(y - .5) / .5) ** 3 + (np.clip(x - .45, 0, 1) / .55) ** 3) ** (1 / 3)
    edge = np.minimum(np.minimum(.5 * (1 - r4) - .012, .3) + .062 * noise(rng, 6, 3, .48), raw * 1.4)       # the land ends in coast on every side
    k = np.clip((edge - .035) / .13, 0, 1); k = k * k * (3 - 2 * k); h = np.where(h > 0, h * k, h) - 60 * np.clip((.06 - edge) / .06, 0, 1); h = gaussian_filter(h, .7)
    # wind from the sea drops rain where land rises; the far side stays dry
    rain = np.zeros((S, S)); air = np.full(S, 1.); hs = gaussian_filter(h, 2.5)
    for i in range(S):
        up = np.clip(hs[:, i] - hs[:, max(i - 1, 0)], 0, None)
        drop = air * np.clip((.0050 + .0030 * up) * 192 / S, 0, .2); sea = h[:, i] < 0
        air = np.where(sea, np.minimum(1.15, air + .04), air - drop); air = gaussian_filter(air, 1.5, mode='nearest')
        rain[:, i] = np.where(sea, .5, drop * 62 * S / 192 * (.25 + .75 * air))
    rain += .20 * np.exp(-distance_transform_edt(h >= 0) / 14.)                    # damp air off any sea
    rain = np.clip(gaussian_filter(rain, 2.5) * (1 + .12 * noise(rng, 3)), .04, 1.2)
    # rivers: fill hollows, then let water run downhill
    h = np.where(h > 0, np.maximum(h + (1.8 + .6 * np.hypot(*np.gradient(gaussian_filter(h, 3)))) * noise(rng, 3, 30, .7) * np.clip(h / 12, 0, 1), .05), h)                   # small bumps make rivers wander
    fill = np.full((S, S), np.inf); down = np.full((S, S, 2), -1); q = []; order = []
    for a in range(S):
        for b in range(S):
            if h[a, b] < 0 or a in (0, S - 1) or b in (0, S - 1):
                fill[a, b] = h[a, b]; heapq.heappush(q, (h[a, b], a, b))
    seen = np.isfinite(fill); jit = rng.random((S, S))
    while q:
        z, a, b = heapq.heappop(q); order.append((a, b))
        for da in (-1, 0, 1):
            for db in (-1, 0, 1):
                c, d = a + da, b + db
                if 0 <= c < S and 0 <= d < S and not seen[c, d]:
                    seen[c, d] = True; fill[c, d] = max(h[c, d], z + 1e-3 + 2e-3 * jit[c, d]); down[c, d] = (a, b)
                    heapq.heappush(q, (fill[c, d], c, d))
    flow = np.where(h >= 0, rain, 0.)
    for a, b in reversed(order):
        c, d = down[a, b]
        if c >= 0: flow[c, d] += flow[a, b]
    # a hollow only holds as much lake as its rivers can feed against the sun
    level = np.zeros((S, S), np.float32); lake = np.zeros((S, S), bool); lab, k = label((fill - h > 3.5) & (h >= 0))
    for c in range(1, k + 1):
        w = np.argwhere(lab == c); area = int(flow[lab == c].max() * .9)
        for a, b in w[np.argsort(h[lab == c])][:area]: lake[a, b] = True
        if area: level[(lab == c) & lake] = h[(lab == c) & lake].max() + .4
    h = np.where((h >= 0) & (lab == 0), fill, h)                                 # streams silt up the small hollows they cross
    slope = np.hypot(*np.gradient(h))
    m = np.zeros((6, S, S), np.float32)                                         # buried and loose minerals, 0..1
    blob = lambda t: np.clip(noise(rng, 4, 8) - t, 0, 1)
    wet = np.exp(-distance_transform_edt(~((flow > 34) & (h >= 0))) / 2.)
    m[0] = np.clip(slope / 14, 0, 1); m[1] = blob(1.0) * (h > 120); m[2] = wet * (h > 0) * (h < 150)
    m[3] = blob(1.3) * (h > 190); m[4] = blob(1.9) * (h > 60); m[5] = blob(.9) * (x > ridge + .06) * (h < 300)
    return dict(h=h.astype(np.float32), rain=rain.astype(np.float32), flow=flow.astype(np.float32), lake=lake, level=level,
                slope=slope.astype(np.float32), minerals=m, ridge=ridge)
