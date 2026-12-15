"""The running world. step(n) advances n ticks (120 ticks = 1 day, 40 days = 1 year)."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from . import land, nature as N
from .land import S
DAY, YEAR = N.DAY, N.YEAR

class World:
    def __init__(s, seed=1, life=True):
        s.seed = seed; s.t = 0; s.rng = np.random.default_rng(seed + 7); s.__dict__.update(land.generate(seed)); s.climate = N.Climate(seed)
        s.B = np.zeros((7, S, S)); s.soil = np.where(s.h >= 0, 24., 9.); s.fire = np.zeros((S, S), np.int32)
        s.meat = np.zeros((S, S)); s.events = []; s.fires = 0; s.log = []
        s.waters(); warm = 18.
        for d in range(0, 2400, 4):                                            # plants settle before anyone arrives
            se = s.climate.season(d * DAY)
            N.grow(s.B, s.soil, s.h, s.wetbase, 0., warm + 10 * se, 1., se, 4., s.rng.integers(1 << 30), s.shore)
        s.start_matter = None; s.c = None
        if life:
            from .creatures import Creatures
            s.c = Creatures(s)
            from .hands import Hands
            s.hands = Hands(s)
        s.start_matter = s.matter()
    def waters(s):
        sea = s.climate.sea; need = 36 / max(.3, s.climate.rain)                # droughts dry small rivers
        s.fresh = ((s.flow > need) & (s.h >= sea)) | (s.lake & (s.h >= sea))
        d, idx = distance_transform_edt(~s.fresh, return_indices=True); s.dwater = d; s.wy, s.wx = idx.astype(np.int32)
        run = np.maximum(0., s.flow * max(.3, s.climate.rain) - 36)               # how deep the water stands, in metres
        s.depth = np.where(s.h < sea, sea - s.h, np.where(s.lake, np.maximum(.4, s.level - s.h), np.where(s.fresh, np.minimum(3.2, .25 + .06 * np.sqrt(run)), 0.))).astype(np.float64)
        s.ly, s.lx = distance_transform_edt(s.depth > .2, return_distances=False, return_indices=True).astype(np.int32)
        s.still = (s.h < sea) | s.lake; s.wetbase = np.clip(s.rain * .85 + .5 * np.exp(-d / 2.5), 0, 1)
        sd = distance_transform_edt(s.h < sea); s.shore = (sd > 0) & (sd < 5)
    def matter(s):
        return float(s.soil.sum() + s.B.sum() + s.meat.sum() + (s.c.matter() + s.hands.matter() if s.c else 0.))
    def step(s, n):
        for _ in range(n):
            t = s.t
            if t % DAY == 0:
                s.climate.day()
                if t % (DAY * 5) == 0: s.waters()
                N.spread_soil(s.soil, 1.); rot = s.meat * .12; s.meat -= rot; s.soil += rot
            if t % 60 == 0:
                c = s.climate; se = c.season(t)
                N.grow(s.B, s.soil, s.h, s.wetbase, c.sea, 18 + c.temp + 10 * se, c.rain, se, .5, s.rng.integers(1 << 30), s.shore)
            if t % 4 == 0:
                strikes = 1 if s.rng.random() < (.10 if s.climate.storm else .004) else 0   # most storms set nothing alight
                if strikes or (s.fire > 0).any() or t % 40 == 0:
                    w = 2 * np.pi * np.sin(t / 900.); s.fires += N.burn(s.fire, s.B, s.soil, s.h, s.wetbase, s.climate.rain, s.climate.sea, s.fresh, s.climate.storm, s.climate.season(t), strikes, np.cos(w), np.sin(w), s.rng.integers(1 << 30))
            if s.c:
                s.c.step(s)
                if t % 6 == 0: s.hands.step(s)
            s.t += 1
