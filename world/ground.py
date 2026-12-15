"""The ground as matter that can be dug, moved, piled and roofed.

Most of the land is only a height. Where someone works it, that 20 m cell becomes half-metre blocks of real material.
One law decides what stays up: a block stands if something holds it from below, or if it can reach back to such a block
without exceeding what its material can bear. Loose dirt reaches nowhere. Nothing here knows what a house or a tunnel is."""
import numpy as np
from numba import njit
from .matter import DENS, WARM, LEAK, CLAYEY
N, Z, VOX = 40, 28, .5                                  # 20 m x 20 m x 14 m; ground level starts at GROUND
GROUND = 14
AIR, DIRT, CLAY, SAND, STONE, WOOD, STALK = 0, 1, 2, 3, 4, 5, 6
AS = np.array([-1, 8, 7, 9, 5, 0, 2])                   # which kind of loose matter each block is

@njit(cache=True)
def reach(mat, firm, fibre, wet):
    """How many blocks out from a support this can hang. firm 0 loose .. 1 packed or dried; fibre 0..1 mixed in."""
    if mat == STONE: return 5. if firm > .5 else 0.     # living rock, against loose rubble
    if mat == WOOD: return 9.                           # only along a laid length, see lay()
    if mat == STALK: return 1.5
    if mat == SAND: return 0.
    base = (1.5 if mat == DIRT else 1.9) * firm + fibre * 3.6 * firm    # fibres carry the pull that earth cannot
    return base * (1 - .85 * max(0., wet - .35) / .65)                  # soaked earth loses its grip

@njit(cache=True)
def settle(mat, firm, fibre, run, wet, bx, by, bz):
    """Let everything unsupported fall until nothing moves. Returns (blocks fallen, blocks that landed on a body at bx,by,bz)."""
    fell = 0; hurt = 0; hold = np.zeros((N, N, Z), np.float32)
    for rnd in range(40):
        hold[:] = -1.; moved = False
        for z in range(Z):
            for x in range(N):
                for y in range(N):                       # resting on something that stands
                    if mat[x, y, z] and (z == 0 or (mat[x, y, z - 1] and hold[x, y, z - 1] >= 0)):
                        hold[x, y, z] = reach(mat[x, y, z], firm[x, y, z], fibre[x, y, z], wet)
            for _ in range(10):                          # or hanging from a neighbour that does
                ch = False
                for x in range(N):
                    for y in range(N):
                        m = mat[x, y, z]
                        if not m: continue
                        own = reach(m, firm[x, y, z], fibre[x, y, z], wet); load = 0
                        for q in range(z + 1, min(Z, z + 7)):
                            if mat[x, y, q]: load += 1
                            else: break
                        own /= 1 + .12 * load
                        for d in range(4):
                            a = x + (1, -1, 0, 0)[d]; b = y + (0, 0, 1, -1)[d]
                            if not (0 <= a < N and 0 <= b < N) or not mat[a, b, z]: continue
                            if m == WOOD and mat[a, b, z] == WOOD and run[a, b, z] != run[x, y, z]: continue   # separate logs do not carry each other
                            if m == WOOD and mat[a, b, z] != WOOD: continue                                  # a log hangs from its own far end, not from earth beside it
                            h = min(own, hold[a, b, z]) - 1
                            if h >= 0 and h > hold[x, y, z]: hold[x, y, z] = h; ch = True
                if not ch: break
        for z in range(1, Z):
            for x in range(N):
                for y in range(N):
                    if mat[x, y, z] and hold[x, y, z] < 0:
                        q = z
                        while q > 0 and not mat[x, y, q - 1]: q -= 1
                        if q == z: continue
                        mat[x, y, q] = mat[x, y, z]; firm[x, y, q] = 0.; fibre[x, y, q] = fibre[x, y, z]; run[x, y, q] = run[x, y, z]; mat[x, y, z] = AIR; fell += 1; moved = True
                        if x == bx and y == by and q <= bz + 3 and z > bz: hurt += 1
        for z in range(1, Z):                            # loose heaps slump to a slope
            for x in range(N):
                for y in range(N):
                    if not mat[x, y, z] or firm[x, y, z] > .3 or mat[x, y, z] in (WOOD, STALK) or (z + 1 < Z and mat[x, y, z + 1]): continue
                    d0 = np.random.randint(4)
                    for e in range(4):
                        d = (d0 + e) % 4; a = x + (1, -1, 0, 0)[d]; b = y + (0, 0, 1, -1)[d]
                        if 0 <= a < N and 0 <= b < N and not mat[a, b, z] and not mat[a, b, z - 1] and (z < 2 or not mat[a, b, z - 2]):
                            q = z - 1
                            while q > 0 and not mat[a, b, q - 1]: q -= 1
                            mat[a, b, q] = mat[x, y, z]; firm[a, b, q] = 0.; fibre[a, b, q] = fibre[x, y, z]; run[a, b, q] = run[x, y, z]; mat[x, y, z] = AIR; fell += 1; moved = True
                            if a == bx and b == by and q <= bz + 3: hurt += 1
                            break
        if not moved: break
    return fell, hurt

@njit(cache=True)
def sheltered(mat, fibre, x, y, z):
    """(is rain kept off, share of directions the wind cannot come from, thickness overhead) for someone standing here."""
    roof = 0
    for q in range(z + 1, Z):
        if mat[x, y, q]: roof += 1
    shut = 0; n = 0
    for k in range(16):
        ang = k * 6.2832 / 16; n += 1
        for s in range(1, 12):
            a = int(x + .5 + s * .7 * np.cos(ang)); b = int(y + .5 + s * .7 * np.sin(ang))
            if not (0 <= a < N and 0 <= b < N): break
            if mat[a, b, z + 1 if z + 1 < Z else z]: shut += 1; break
    return roof > 0, shut / n, roof

class Site:
    """One worked cell."""
    def __init__(s, clay=.0, stone_at=6, sand=False):
        s.mat = np.zeros((N, N, Z), np.uint8); s.firm = np.ones((N, N, Z), np.float32); s.fibre = np.zeros((N, N, Z), np.float32); s.run = np.zeros((N, N, Z), np.int32)
        s.mat[:, :, :GROUND] = SAND if sand else (CLAY if clay > .4 else DIRT); s.mat[:, :, :max(1, GROUND - stone_at)] = STONE
        s.wet = .2; s.water = np.zeros((N, N)); s.runs = 0; s.body = (-1, -1, -1)
    def kg(s, M):
        k, n = np.unique(s.mat, return_counts=True); return float(sum(M[AS[a], DENS] * VOX ** 3 * b for a, b in zip(k, n) if a))
    def top(s, x, y):
        z = np.flatnonzero(s.mat[x, y]); return int(z[-1]) + 1 if len(z) else 0
    def work_to_dig(s, M, x, y, z, hardness=0., width=.09):
        """Arm-strokes to loosen one block. Bare hands are soft and narrow; anything hard, stiff and broad does better."""
        m = s.mat[x, y, z]
        if not m: return 0.
        grip = {DIRT: 1., CLAY: 2.2, SAND: .5, STONE: 60., WOOD: 30., STALK: .5}[int(m)] * (.35 + 1.4 * s.firm[x, y, z]) * (1 - .4 * s.wet)
        if m == STONE and s.firm[x, y, z] > .5 and hardness < 5: return np.inf
        return 90 * grip / (1 + 1.1 * min(hardness, 6)) / (width / .09) ** .7
    def dig(s, x, y, z):
        """Take one block out. Returns what comes loose: (material, kg factor); the ground then settles."""
        m = int(s.mat[x, y, z]); s.mat[x, y, z] = AIR; return m, s.settle()
    def put(s, x, y, m, fibre=0.):
        """Let a block of loose stuff down at x,y. It lands on whatever is there."""
        z = s.top(x, y)
        if z >= Z: return -1
        s.mat[x, y, z] = m; s.firm[x, y, z] = 0.; s.fibre[x, y, z] = fibre; return z
    def pack(s, x, y, z, how=1.):
        """Tread, beat or let dry: loose damp earth becomes firm."""
        if s.mat[x, y, z] in (DIRT, CLAY): s.firm[x, y, z] = min(1., s.firm[x, y, z] + how)
    def lay(s, x, y, z, along, length, m=WOOD):
        """Lay a long stiff thing flat across the given blocks. It is one piece, so either end can carry it."""
        s.runs += 1; cells = [(x + (k if along == 0 else 0), y + (k if along == 1 else 0)) for k in range(length)]
        if any(not (0 <= a < N and 0 <= b < N) or s.mat[a, b, z] for a, b in cells): return False
        for a, b in cells: s.mat[a, b, z] = m; s.run[a, b, z] = s.runs; s.firm[a, b, z] = 1.; s.fibre[a, b, z] = 0.
        return True
    def settle(s): return settle(s.mat, s.firm, s.fibre, s.run, s.wet, *s.body)
    def weather(s, M, rain_mm, days):
        """Rain soaks the ground and gathers in hollows; it seeps out as fast as the hollow's floor lets it."""
        s.wet = min(1., max(.05, s.wet + rain_mm / 120 - .10 * days)); top = Z - np.argmax(s.mat[:, :, ::-1] > 0, axis=2)
        rim = top.copy()                                                                  # how high water can stand before it runs off
        import heapq
        fill = np.full((N, N), 999); q = []
        for x in range(N):
            for y in range(N):
                if x in (0, N - 1) or y in (0, N - 1): fill[x, y] = top[x, y]; heapq.heappush(q, (int(top[x, y]), x, y))
        while q:
            z, x, y = heapq.heappop(q)
            for a, b in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if 0 <= a < N and 0 <= b < N and fill[a, b] == 999: fill[a, b] = max(z, top[a, b]); heapq.heappush(q, (int(fill[a, b]), a, b))
        room = (fill - top) * VOX; basin = room > 0; I, J = np.arange(N)[:, None], np.arange(N)[None]; D = np.maximum(0, top - 1); floor = s.mat[I, J, D]
        leak = np.where(basin, M[AS[np.maximum(1, floor)], LEAK] * (1 - .85 * s.firm[I, J, D] * M[AS[np.maximum(1, floor)], CLAYEY]), 1.)   # trodden clay hardly leaks
        if basin.any(): s.water[basin] += rain_mm / 1000 * (1 + 2. * (~basin).sum() / N ** 2)   # ground around drains in
        s.water = np.clip(s.water * np.exp(-3.5 * leak * days) - .004 * days, 0, np.maximum(0, room)); return s.settle()
