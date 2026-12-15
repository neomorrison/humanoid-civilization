"""The physics below knows points, bendable rods, cords and an arm. It has no concept of a weapon or tool.
Question: does tying a cord to a bent rod and pulling it throw a stick faster than the bare arm can?"""
import numpy as np
from numba import njit
N = 13
@njit(cache=True)
def shoot(EI, lin_mass, half_thick, fail, cordEA, rod_len, slack, stick_mass, arm_force, arm_reach):
    ds = rod_len / (N - 1); p = np.zeros((N, 2)); v = np.zeros((N, 2)); f = np.zeros((N, 2))
    for i in range(N): p[i, 1] = (i - (N - 1) / 2) * ds; p[i, 0] = 0.02 * (1 - (2 * i / (N - 1) - 1) ** 2)
    m = np.full(N, lin_mass * ds); m[0] *= .5; m[-1] *= .5
    c = N // 2; half = rod_len * slack / 2; k_c = cordEA / half; k_a = 2e5
    q = np.array([p[0, 0], 0.]); qv = np.zeros(2)
    dt = min(4e-6, .15 * ds * np.sqrt(m[1] / max(EI / ds, 1e-9)), .2 * np.sqrt(m[1] / k_a))
    phase = 0; pull = 0.; t = 0.; x0 = 0.; force = 0.; maxstrain = 0.; stored = 0.; T = 0.
    qm = stick_mass
    while t < 6.:
        f[:] = 0.
        for i in range(N - 1):
            dx = p[i+1, 0] - p[i, 0]; dy = p[i+1, 1] - p[i, 1]; l = np.sqrt(dx*dx + dy*dy); g = k_a * (l - ds) / l
            f[i, 0] += g*dx; f[i, 1] += g*dy; f[i+1, 0] -= g*dx; f[i+1, 1] -= g*dy
        for i in range(1, N - 1):
            ax = p[i,0]-p[i-1,0]; ay = p[i,1]-p[i-1,1]; bx = p[i+1,0]-p[i,0]; by = p[i+1,1]-p[i,1]
            th = np.arctan2(ax*by - ay*bx, ax*bx + ay*by); M = EI * th / ds
            s = abs(th / ds) * half_thick
            if s > maxstrain: maxstrain = s
            la = ax*ax+ay*ay; lb = bx*bx+by*by
            f0x = -M * -ay/la; f0y = -M * ax/la; f2x = -M * -by/lb; f2y = -M * bx/lb
            f[i-1,0]+=f0x; f[i-1,1]+=f0y; f[i+1,0]+=f2x; f[i+1,1]+=f2y; f[i,0]-=f0x+f2x; f[i,1]-=f0y+f2y
        fqx = 0.; fqy = 0.
        ramp = min(1., t / .5)                       # cord is tied on gradually (stringing the rod)
        rest = half * ramp + (1 - ramp) * rod_len / 2 * 1.02
        for e in (0, N - 1):
            dx = p[e,0]-q[0]; dy = p[e,1]-q[1]; l = np.sqrt(dx*dx+dy*dy)
            if l > rest:                             # a cord pulls, never pushes
                g = k_c * (l - rest) / l; fqx += g*dx; fqy += g*dy; f[e,0] -= g*dx; f[e,1] -= g*dy
        if maxstrain > fail: return 0., 2, pull, force
        damp = 30. if phase < 2 else .3
        for i in range(N):
            if i == c: v[i] = 0.; continue
            for a in range(2): v[i,a] += dt * (f[i,a]/m[i] - damp*v[i,a]); p[i,a] += dt*v[i,a]
        if phase == 0:
            for a, F in ((0, fqx), (1, fqy)): qv[a] += dt*(F/qm - 60*qv[a]); q[a] += dt*qv[a]
            if t > 1.: phase = 1; x0 = q[0]; q[1] = 0.
        elif phase == 1:                             # arm pulls slowly away from the rod's belly
            sgn = -1. if p[0,0] < p[c,0] else 1.
            q[0] += sgn * dt * .5; pull = abs(q[0]-x0); force = abs(fqx)
            if force >= arm_force or pull >= arm_reach: phase = 2; qv[:] = 0.
        else:
            qv[0] += dt*fqx/qm; q[0] += dt*qv[0]
            if fqx*qv[0] < 0: return abs(qv[0]), 1, pull, force
        t += dt
    return abs(qv[0]), 0, pull, force
# name: stiffness (Pa), density, breaking strain, cord strength (N)
mats = {'springy wood': (1e10, 650, .016), 'dry brittle wood': (9e9, 500, .005), 'green sapling': (4e9, 900, .03),
        'bone': (1.8e10, 1900, .012), 'stone': (5e10, 2600, .001), 'soft vine': (3e8, 900, .05), 'lead': (1.6e10, 11300, .002)}
def build(mat, cord, width=.03, thick=.015, length=1.5, slack=.96, stick=.025):
    E, rho, fail = mats[mat]
    return shoot(E*width*thick**3/12, rho*width*thick, thick/2, fail, cord, length, slack, stick, 300., .6)
if __name__ == '__main__':
    ARM = 20.                                        # fastest the bare arm can move anything, m/s
    print(f'bare arm: {ARM} m/s at most')
    for mat in mats:
        for cn, cea in (('fibre cord', 2e4), ('stretchy gut', 6e2)):
            s, st, pull, fo = build(mat, cea)
            print(f"{mat:17} + {cn:13} {'SNAPS' if st==2 else f'{s:5.1f} m/s'}  (pulled {pull:.2f} m, {fo:.0f} N)")
    print('crude to good, springy wood:')
    for L, th, sl in ((.6,.006,.98), (.8,.008,.98), (1.0,.010,.97), (1.5,.015,.96), (1.7,.016,.95)):
        s, st, pull, fo = build('springy wood', 2e4, thick=th, length=L, slack=sl); print(f"  rod {L} m, {th*1000:.0f} mm thick: {'SNAPS' if st==2 else f'{s:.1f} m/s'} (pulled {pull:.2f} m, {fo:.0f} N)")
    rng = np.random.default_rng(0); r = []
    for _ in range(400):
        m = list(mats)[rng.integers(len(mats))]
        s, st, *_ = build(m, 10**rng.uniform(2.3, 4.5), width=rng.uniform(.01,.05), thick=rng.uniform(.004,.03), length=rng.uniform(.4,2), slack=rng.uniform(.9,.995))
        r.append((s, st))
    r = np.array(r); print(f'400 random rod+cord builds: {np.mean(r[:,1]==2):.0%} snap, {np.mean(r[:,0]>ARM):.0%} beat the bare arm, best {r[:,0].max():.0f} m/s')
