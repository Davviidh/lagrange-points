# Lagrange points: animations of a small object in the Sun-Earth rotating frame
# Units: G = 1, Sun-Earth distance = 1 AU, M_sun + M_earth = 1, 1 year = 2*pi
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter

def simulate(x, y, vx, vy, mu, dt, T, every):
    """Euler-Cromer in the rotating frame. Returns x, y every 'every' steps."""
    n = int(T / dt)
    X, Y = [], []
    for i in range(n):
        r1 = math.sqrt((x + mu)**2 + y**2)          # distance to Sun
        r2 = math.sqrt((x - 1 + mu)**2 + y**2)      # distance to Earth
        ax = x + 2*vy - (1-mu)*(x+mu)/r1**3 - mu*(x-1+mu)/r2**3
        ay = y - 2*vx - (1-mu)*y/r1**3 - mu*y/r2**3
        vx += ax*dt; vy += ay*dt                    # velocity first
        x += vx*dt;  y += vy*dt                     # then position
        if i % every == 0:
            X.append(x); Y.append(y)
    return np.array(X), np.array(Y)

def start_on_circle(angle_deg, dr, mu):
    """Start at angle 'angle_deg' from Earth, radius 1+dr, moving on a circle."""
    a = math.radians(angle_deg); r = 1 + dr
    x, y = r*math.cos(a) - mu, r*math.sin(a)
    w = r**-1.5 - 1                                 # angular speed seen in rotating frame
    return x, y, -w*r*math.sin(a), w*r*math.cos(a)

def exaggerate(x, y, mu, E):
    """Stretch the distance from Earth's orbit (r = 1) by a factor E."""
    r = np.hypot(x + mu, y); th = np.arctan2(y, x + mu)
    R = 1 + (r - 1)*E
    return R*np.cos(th) - mu, R*np.sin(th)

def animate(x, y, years, mu, title, filename, frames=600):
    fig, ax = plt.subplots(figsize=(8, 8))
    t = np.linspace(0, 2*np.pi, 400)
    ax.plot(np.cos(t), np.sin(t), 'k--', lw=0.8, label="Earth's orbit")
    ax.plot(-mu, 0, 'o', color='orange', ms=18, label='Sun')
    ax.plot(1-mu, 0, 'bo', ms=8, label='Earth')
    ax.plot([0.5-mu, 0.5-mu, -1], [np.sqrt(3)/2, -np.sqrt(3)/2, 0], 'kx', ms=10)
    for lab, px, py in [('L4', 0.5, 0.95), ('L5', 0.5, -1.02), ('L3', -1.12, 0.05)]:
        ax.text(px, py, lab, fontsize=13)
    path, = ax.plot([], [], 'g-', lw=1.2)
    dot, = ax.plot([], [], 'ro', ms=6, label='object')
    ax.set_xlim(-1.4, 1.4); ax.set_ylim(-1.4, 1.4); ax.set_aspect('equal')
    ax.set_xlabel('x (AU)'); ax.set_ylabel('y (AU)'); ax.grid(alpha=0.3)
    ax.legend(loc='upper right', fontsize=9)
    idx = np.linspace(0, len(x)-1, frames).astype(int)
    def update(f):
        k = idx[f]
        path.set_data(x[:k+1], y[:k+1]); dot.set_data([x[k]], [y[k]])
        ax.set_title(f'{title}   t = {years[k]:.0f} years')
        return path, dot
    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(filename, writer=FFMpegWriter(fps=30))
    plt.close(fig)

mu = 3.003e-6          # Sun-Earth
E = 60                 # exaggeration so the motion is visible

# 1) object near L4 (60 degrees ahead of Earth)
x0, y0, vx0, vy0 = start_on_circle(60, 0.0005, mu)
dt, every = 0.002, 10
x, y = simulate(x0, y0, vx0, vy0, mu, dt, T=1500, every=every)
years = np.arange(len(x))*dt*every/(2*np.pi)
xe, ye = exaggerate(x, y, mu, E)
animate(xe, ye, years, mu, 'Object near L4 (distance from orbit x60)', 'L4_object.mp4')

# 2) object near L3 (180 degrees, behind the Sun): horseshoe
x0, y0, vx0, vy0 = start_on_circle(180, 0.002, mu)
dt, every = 0.0005, 40
x, y = simulate(x0, y0, vx0, vy0, mu, dt, T=2800, every=every)
years = np.arange(len(x))*dt*every/(2*np.pi)
xe, ye = exaggerate(x, y, mu, E)
animate(xe, ye, years, mu, 'Object near L3 (distance from orbit x60)', 'L3_horseshoe.mp4')

# 3) is L4 always stable? same small push for two made-up heavy planets
def animate_two(runs, filename, frames=600):
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    paths, dots = [], []
    for ax, (m, x, y, years) in zip(axes, runs):
        t = np.linspace(0, 2*np.pi, 400)
        ax.plot(np.cos(t), np.sin(t), 'k--', lw=0.8)
        ax.plot(-m, 0, 'o', color='orange', ms=18, label='star')
        ax.plot(1-m, 0, 'bo', ms=10, label='planet')
        ax.plot(0.5-m, np.sqrt(3)/2, 'kx', ms=10); ax.text(0.5, 0.95, 'L4', fontsize=13)
        p, = ax.plot([], [], 'g-' if m < 0.0385 else 'r-', lw=1.2); paths.append(p)
        d, = ax.plot([], [], 'ro', ms=6, label='object'); dots.append(d)
        ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.6, 1.6); ax.set_aspect('equal')
        ax.set_xlabel('x'); ax.set_ylabel('y'); ax.grid(alpha=0.3); ax.legend(loc='lower left', fontsize=9)
    n = min(len(r[1]) for r in runs)
    idx = np.linspace(0, n-1, frames).astype(int)
    def update(f):
        k = idx[f]
        for ax, p, d, (m, x, y, years) in zip(axes, paths, dots, runs):
            p.set_data(x[:k+1], y[:k+1]); d.set_data([x[k]], [y[k]])
            word = 'stable' if m < 0.0385 else 'unstable'
            ax.set_title(f'mu = {m} ({word})   t = {years[k]:.0f} orbits')
        return paths + dots
    FuncAnimation(fig, update, frames=frames).save(filename, writer=FFMpegWriter(fps=30))
    plt.close(fig)

runs = []
for m in (0.03, 0.045):
    dt, every = 0.001, 20
    x, y = simulate(0.5 - m + 0.001, np.sqrt(3)/2, 0, 0, m, dt, T=150, every=every)
    runs.append((m, x, y, np.arange(len(x))*dt*every/(2*np.pi)))
animate_two(runs, 'L4_two_cases.mp4')