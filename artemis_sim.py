import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Physics-based Artemis II approximate simulation (Earth + Moon)
# Assumptions (see README output below):
# - Newtonian gravity, point masses for Earth and Moon.
# - Earth fixed at origin; Moon moves on a circular orbit around Earth.
# - No atmospheric drag, no thrust after initial delta-v.
# - Start in a 200 km circular LEO and apply a single impulsive dV
#   (trans-lunar injection) computed from vis-viva to reach lunar distance.

G = 6.67430e-11            # m^3 kg^-1 s^-2
M_e = 5.97219e24           # Earth mass, kg
R_e = 6371000.0            # Earth radius, m
M_m = 7.342e22             # Moon mass, kg
dist_moon = 384400e3       # average Earth-Moon distance, m

def moon_position(t):
    # Circular Moon orbit around Earth (simple constant angular speed)
    n = np.sqrt(G * M_e / dist_moon ** 3)
    theta = n * t
    return dist_moon * np.array([np.cos(theta), np.sin(theta), 0.0])

def acceleration(r, t, include_moon=True):
    # r : spacecraft position vector (3,)
    # gravitational acceleration from Earth and optionally Moon
    r = np.asarray(r)
    r_e = r
    ae = -G * M_e * r_e / np.linalg.norm(r_e) ** 3
    a_total = ae
    if include_moon:
        r_m = moon_position(t)
        r_sm = r - r_m
        am = -G * M_m * r_sm / np.linalg.norm(r_sm) ** 3
        a_total += am
    return a_total

def rk4_step(y, t, dt, include_moon=True):
    # y = [r(3), v(3)] as 6-vector
    r = y[:3]
    v = y[3:]

    def f(yy, tt):
        rr = yy[:3]
        vv = yy[3:]
        ar = acceleration(rr, tt, include_moon)
        return np.concatenate([vv, ar])

    k1 = f(y, t)
    k2 = f(y + 0.5 * dt * k1, t + 0.5 * dt)
    k3 = f(y + 0.5 * dt * k2, t + 0.5 * dt)
    k4 = f(y + dt * k3, t + dt)
    return y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

def simulate(include_moon=True, dt=60.0, t_max=10 * 24 * 3600.0):
    # Start in 200 km circular LEO
    r0_mag = R_e + 200e3
    r0 = np.array([r0_mag, 0.0, 0.0])
    v_circ = np.sqrt(G * M_e / r0_mag)
    v0 = np.array([0.0, v_circ, 0.0])

    # Compute impulsive dV to get apoapsis near Moon distance using vis-viva
    r_a = dist_moon
    a_ell = 0.5 * (r0_mag + r_a)
    v_perigee_needed = np.sqrt(G * M_e * (2.0 / r0_mag - 1.0 / a_ell))
    dv = v_perigee_needed - v_circ
    # Apply dV instantaneously at t=0 in velocity direction
    v0 += np.array([0.0, dv, 0.0])

    # Integrate
    n_steps = int(np.ceil(t_max / dt))
    y = np.zeros(6)
    y[:3] = r0
    y[3:] = v0

    traj = np.zeros((n_steps + 1, 3))
    times = np.zeros(n_steps + 1)
    traj[0] = r0

    for i in range(n_steps):
        t = i * dt
        y = rk4_step(y, t, dt, include_moon=include_moon)
        traj[i + 1] = y[:3]
        times[i + 1] = (i + 1) * dt

    return times, traj

def compute_orbital_characteristics(traj):
    # radial distance from Earth over simulation
    r = np.linalg.norm(traj, axis=1)
    r_min = r.min()
    r_max = r.max()
    idx_min = int(r.argmin())
    idx_max = int(r.argmax())
    # approximate semi-major axis for bound orbit
    # if r_max is very large (escape), we'll note that
    # crude estimate: a = (r_per + r_apo)/2 if bound
    perigee = r_min
    apoapsis = r_max
    a = 0.5 * (perigee + apoapsis)
    period = None
    if a > 0 and a < 1e13:
        period = 2.0 * np.pi * np.sqrt(a ** 3 / (G * M_e))
    return perigee, apoapsis, a, period, idx_min, idx_max

def plot_trajectory(traj, times, include_moon=True, fname='artemis_orbit.png', perigee_idx=None, apoapsis_idx=None):
    fig, ax = plt.subplots(figsize=(10, 10), facecolor='black')
    ax.set_facecolor('black')

    # Physical Earth radius circle (true scale), plus a symbolic marker for visibility.
    earth = plt.Circle((0, 0), R_e, color='#2b65ec', alpha=0.9, ec='white', lw=0.6)
    ax.add_artist(earth)
    ax.scatter([0], [0], s=140, color='#2b65ec', edgecolor='white', linewidth=1.0, zorder=7)

    moon_orbit_line = None
    r_m = None

    if include_moon:
        # plot Moon orbit
        theta = np.linspace(0, 2 * np.pi, 400)
        moon_orbit_line, = ax.plot(dist_moon * np.cos(theta), dist_moon * np.sin(theta),
                       color='#666666', linestyle='--', linewidth=1.0, alpha=0.9)
        # plot Moon current position at final time
        r_m = moon_position(times[-1])
        ax.scatter([r_m[0]], [r_m[1]], color='#cccccc', s=220, edgecolor='black', linewidth=1.1, zorder=8)

    # Trajectory (white) and start marker (bright green)
    traj_line, = ax.plot(traj[:, 0], traj[:, 1], color='white', linewidth=1.3, alpha=0.95)
    ax.scatter([traj[0, 0]], [traj[0, 1]], color='#00ff66', s=140, marker='*', edgecolor='black', linewidth=0.9, zorder=9)

    # Mark perigee and apoapsis if indices provided
    perigee_same_as_start = (perigee_idx == 0)

    if perigee_idx is not None:
        rp = traj[perigee_idx]
        if perigee_same_as_start:
            # Offset marker slightly in x so both start and perigee are visible.
            rp_draw = np.array([rp[0] + 0.012 * dist_moon, rp[1]])
        else:
            rp_draw = rp

        ax.scatter([rp_draw[0]], [rp_draw[1]], color='#ffcc00', s=140, marker='D', edgecolor='black', linewidth=0.9, zorder=9)
        ax.plot([0, rp[0]], [0, rp[1]], color='#ffcc00', linestyle=':', linewidth=0.8, alpha=0.8)
        perigee_label = 'Perigee (offset shown)' if perigee_same_as_start else 'Perigee'
        ax.text(rp_draw[0] * 1.03, rp_draw[1] * 1.03, f'{perigee_label}\n{np.linalg.norm(rp)/1e3:.0f} km', color='white', fontsize=9)
    if apoapsis_idx is not None:
        ra = traj[apoapsis_idx]
        ax.scatter([ra[0]], [ra[1]], color='#ff66cc', s=140, marker='s', edgecolor='black', linewidth=0.9, zorder=9)
        ax.plot([0, ra[0]], [0, ra[1]], color='#ff66cc', linestyle=':', linewidth=0.8, alpha=0.8)
        ax.text(ra[0] * 1.02, ra[1] * 1.02, f'Apoapsis\n{np.linalg.norm(ra)/1e3:.0f} km', color='white', fontsize=9)

    ax.set_aspect('equal')
    lim = dist_moon * 1.05
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.axis('off')
    ax.set_title('Approximate Artemis II Trajectory (Earth + Moon)', color='white')

    # Zoomed inset near Earth so inner points are visible.
    inset = ax.inset_axes([0.04, 0.58, 0.35, 0.35])
    inset.set_facecolor('#101010')
    inset.plot(traj[:, 0], traj[:, 1], color='white', linewidth=1.2, alpha=0.95)
    inset.scatter([0], [0], s=140, color='#2b65ec', edgecolor='white', linewidth=1.0, zorder=7)
    inset.scatter([traj[0, 0]], [traj[0, 1]], color='#00ff66', s=120, marker='*', edgecolor='black', linewidth=0.8, zorder=8)
    if perigee_idx is not None:
        rp = traj[perigee_idx]
        if perigee_same_as_start:
            rp = np.array([rp[0] + 0.012 * dist_moon, rp[1]])
        inset.scatter([rp[0]], [rp[1]], color='#ffcc00', s=110, marker='D', edgecolor='black', linewidth=0.8, zorder=8)
    if apoapsis_idx is not None:
        ra = traj[apoapsis_idx]
        inset.scatter([ra[0]], [ra[1]], color='#ff66cc', s=110, marker='s', edgecolor='black', linewidth=0.8, zorder=8)
    zoom_lim = 12 * R_e
    inset.set_xlim(-zoom_lim, zoom_lim)
    inset.set_ylim(-zoom_lim, zoom_lim)
    inset.set_aspect('equal')
    inset.tick_params(colors='white', labelsize=8)
    for spine in inset.spines.values():
        spine.set_edgecolor('white')
    inset.set_title('Earth Region (Zoom)', color='white', fontsize=9)

    # Explicit legend handles ensure every symbol is visible and labeled.
    legend_handles = [
        Line2D([], [], marker='o', linestyle='None', markerfacecolor='#2b65ec', markeredgecolor='white', markersize=9, label='Earth (symbolic marker)'),
        Line2D([], [], color='#666666', linestyle='--', linewidth=1.2, label='Moon Orbit'),
        Line2D([], [], marker='o', linestyle='None', markerfacecolor='#cccccc', markeredgecolor='black', markersize=9, label='Moon'),
        Line2D([], [], color='white', linewidth=1.4, label='Trajectory'),
        Line2D([], [], marker='*', linestyle='None', markerfacecolor='#00ff66', markeredgecolor='black', markersize=11, label='Start'),
        Line2D([], [], marker='D', linestyle='None', markerfacecolor='#ffcc00', markeredgecolor='black', markersize=8, label='Perigee'),
        Line2D([], [], marker='s', linestyle='None', markerfacecolor='#ff66cc', markeredgecolor='black', markersize=8, label='Apoapsis'),
    ]
    leg = ax.legend(handles=legend_handles, loc='upper right', facecolor='black', framealpha=0.8, edgecolor='white')
    for text in leg.get_texts():
        text.set_color('white')

    # Add scale note
    ax.text(0.02, 0.02, 'Main view true distance scale. Planet markers are enlarged for visibility.', transform=ax.transAxes, color='white', fontsize=9)
    plt.tight_layout()
    plt.savefig(fname, dpi=200, facecolor=fig.get_facecolor(), bbox_inches='tight')
    print(f'Saved plot to {fname} (dark background, higher contrast, annotated)')

if __name__ == '__main__':
    print('Running Artemis II approximate simulation')
    print('Assumptions:\n- Newtonian gravity, Earth fixed at origin.\n- Moon in circular orbit.\n- Single impulsive dV at t=0 to reach lunar-distance apoapsis.\n- No thrust, no atmosphere after injection.')
    dt = 60.0  # 60 s timestep
    t_max = 8 * 24 * 3600.0  # simulate 8 days
    times, traj = simulate(include_moon=True, dt=dt, t_max=t_max)

    perigee, apoapsis, a, period, perigee_idx, apo_idx = compute_orbital_characteristics(traj)
    print(f'Perigee: {perigee/1e3:.1f} km')
    print(f'Apoapsis: {apoapsis/1e3:.1f} km')
    if period is not None:
        print(f'Estimated orbital period: {period/3600/24:.3f} days ({period/3600:.2f} hours)')
    else:
        print('Orbit likely not bound or period too large to estimate from simulation')

    plot_trajectory(traj, times, include_moon=True, perigee_idx=perigee_idx, apoapsis_idx=apo_idx)
