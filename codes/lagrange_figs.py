# Lagrange points: static figures for the slides (plain matplotlib)
import math
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq

mu = 3.003e-6                 # M_earth / (M_sun + M_earth)
AU = 1.496e8                  # km
year = 2*np.pi                # one year in our time units

def f(x):                     # dOmega/dx on the line y = 0
    return x - (1-mu)*(x+mu)/abs(x+mu)**3 - mu*(x-1+mu)/abs(x-1+mu)**3
e = 1e-9
L1 = brentq(f, 0.5, 1-mu-e); L2 = brentq(f, 1-mu+e, 1.5); L3 = brentq(f, -1.5, -mu-e)
L4 = (0.5-mu,  np.sqrt(3)/2); L5 = (0.5-mu, -np.sqrt(3)/2)

def simulate(x, y, vx, vy, m, dt, T, every):
    n = int(T/dt); out = []
    for i in range(n):
        r1 = math.sqrt((x+m)**2 + y**2); r2 = math.sqrt((x-1+m)**2 + y**2)
        ax = x + 2*vy - (1-m)*(x+m)/r1**3 - m*(x-1+m)/r2**3
        ay = y - 2*vx - (1-m)*y/r1**3 - m*y/r2**3
        vx += ax*dt; vy += ay*dt; x += vx*dt; y += vy*dt
        if i % every == 0: out.append((i*dt, x, y))
    return np.array(out)

t = np.linspace(0, 2*np.pi, 400)
def sun_earth(ax):
    ax.plot(np.cos(t), np.sin(t), 'k--', lw=0.8, label="Earth's orbit")
    ax.plot(-mu, 0, 'o', color='orange', ms=16, label='Sun')
    ax.plot(1-mu, 0, 'bo', ms=7, label='Earth')
    ax.set_xlim(-1.4, 1.4); ax.set_ylim(-1.3, 1.3); ax.set_aspect('equal')
    ax.set_xlabel('x (AU)'); ax.set_ylabel('y (AU)'); ax.grid(alpha=0.3)

# 1) James Webb at L2 (distances from Earth, million km)
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(0, 0, 'bo', ms=12, label='Earth')
ax.plot(0.384*np.cos(t), 0.384*np.sin(t), 'k--', lw=0.8, label="Moon's orbit")
d2 = (L2 - (1-mu))*AU/1e6
ax.plot(d2, 0, 'rx', ms=12, mew=2.5, label=f'L2 (James Webb), {d2:.2f} million km')
ax.annotate('to Sun', xy=(-0.9, 0), xytext=(-0.55, 0), arrowprops=dict(arrowstyle='->'), va='center')
ax.set_xlim(-1, 1.8); ax.set_ylim(-0.6, 0.6); ax.set_aspect('equal')
ax.set_xlabel('distance from Earth (million km)'); ax.grid(alpha=0.3); ax.legend(loc='upper right')
fig.savefig('fig_webb.png', dpi=150, bbox_inches='tight')

# 2) Sun and Earth
fig, ax = plt.subplots(figsize=(6, 6)); sun_earth(ax); ax.legend(loc='upper right', fontsize=9)
ax.set_title('Sun and Earth')
fig.savefig('fig_sun_earth.png', dpi=150, bbox_inches='tight')

# 3) analytic solution: L4 and L5
fig, ax = plt.subplots(figsize=(6, 6)); sun_earth(ax)
for (px, py), lab in [(L4, 'L4'), (L5, 'L5')]:
    ax.plot([-mu, px, 1-mu], [0, py, 0], 'g-', lw=1)
    ax.plot(px, py, 'rx', ms=10, mew=2); ax.text(px+0.05, py+0.05*np.sign(py), lab, fontsize=12)
ax.set_title('y ≠ 0: equilateral triangles (sides 1 AU)'); ax.legend(loc='lower left', fontsize=9)
fig.savefig('fig_L4_L5.png', dpi=150, bbox_inches='tight')

# 4) all five points + zoom near Earth
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.5), gridspec_kw={'width_ratios': [1, 1.2]})
sun_earth(a1)
for px, py, lab in [(L1, 0, ''), (L2, 0, ''), (L3, 0, 'L3'), (*L4, 'L4'), (*L5, 'L5')]:
    a1.plot(px, py, 'rx', ms=9, mew=2)
    if lab: a1.text(px+0.05, py+0.06, lab, fontsize=12)
a1.text(1.0, 0.08, 'L1, L2', fontsize=10); a1.set_title('All five points'); a1.legend(loc='upper right', fontsize=8)
a2.plot(0, 0, 'bo', ms=10, label='Earth')
for px, lab in [(L1, 'L1'), (L2, 'L2')]:
    d = (px-(1-mu))*AU/1e6
    a2.plot(d, 0, 'rx', ms=10, mew=2); a2.text(d, 0.15, f'{lab}\n{abs(d):.2f}', ha='center')
a2.axhline(0, color='k', lw=0.5); a2.set_xlim(-2.2, 2.2); a2.set_ylim(-1, 1)
a2.set_xlabel('distance from Earth (million km)'); a2.set_yticks([]); a2.grid(alpha=0.3)
a2.set_title('Zoom near Earth'); a2.legend(loc='lower right', fontsize=9)
fig.tight_layout(); fig.savefig('fig_all_points.png', dpi=150, bbox_inches='tight')

# 5) same 150 km push at L1, L2, L3
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8))
for P, lab in [(L1, 'L1'), (L2, 'L2')]:
    r = simulate(P + 1e-6, 0, 0, 0, mu, 1e-4, 0.7*year, 20)
    d = np.hypot(r[:, 1]-P, r[:, 2])*AU
    keep = np.cumsum(d > 1.5e6) == 0          # stop when it is 1.5 million km away
    a1.semilogy(r[keep, 0]/year*365.25, d[keep], label=lab)
a1.set_xlabel('time (days)'); a1.set_ylabel('distance from the point (km)'); a1.set_title('L1 and L2')
r = simulate(L3 + 1e-6, 0, 0, 0, mu, 0.005, 100*year, 200)
a2.semilogy(r[:, 0]/year, np.hypot(r[:, 1]-L3, r[:, 2])*AU, 'g', label='L3')
a2.set_xlabel('time (years)'); a2.set_title('L3')
for a in (a1, a2): a.grid(alpha=0.3, which='both'); a.legend()
fig.tight_layout(); fig.savefig('fig_push.png', dpi=150, bbox_inches='tight')

# 6) L4 with two made-up heavy planets
fig, ax = plt.subplots(figsize=(9, 4.8))
for m, c in [(0.03, 'g'), (0.045, 'r')]:
    x4, y4 = 0.5 - m, np.sqrt(3)/2
    r = simulate(x4 + 0.001, y4, 0, 0, m, 0.001, 150, 10)
    ax.semilogy(r[:, 0]/year, np.hypot(r[:, 1]-x4, r[:, 2]-y4), c, label=f'mu = {m}')
ax.set_xlabel('time (orbits of the planet)'); ax.set_ylabel('distance from L4')
ax.set_title('Same push at L4 (limit mu = 0.0385)'); ax.grid(alpha=0.3, which='both'); ax.legend()
fig.savefig('fig_L4_cases.png', dpi=150, bbox_inches='tight')