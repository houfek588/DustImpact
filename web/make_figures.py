# -*- coding: utf-8 -*-
"""
Figures of the validation documentation (web/img/*.png) from the server results in
outputs/server/validation/. Slow intermediate results (closed-box equilibria, shell profiles) are
cached in web/data/*.npz, so re-running only redraws the figures.

Usage (from the repository root):
    python web/make_figures.py [--refresh]
"""

import argparse
import os
import sys

import numpy as np
import h5py
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'validation'))

WEB = os.path.join(ROOT, 'web')
IMG = os.path.join(WEB, 'img')
DATA = os.path.join(WEB, 'data')
RES = os.path.join(ROOT, 'outputs', 'server', 'validation')

# Reference categorical palette (fixed order) and recessive ink for references and axes
C1, C2, C3 = '#2a78d6', '#eb6834', '#1baf7a'
INK, MUTED = '#0b0b0b', '#8a8984'
AMPLIFIER_GAIN = 50.0

plt.rcParams.update({
    'font.size': 10, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': '#52514e',
    'ytick.color': '#52514e', 'axes.grid': True, 'grid.color': '#e4e3df', 'grid.linewidth': 0.8,
    'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 2.0, 'legend.frameon': False,
    'savefig.dpi': 150, 'figure.dpi': 100,
})


def _save(fig, name):
    os.makedirs(IMG, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG, name), bbox_inches='tight')
    plt.close(fig)
    print('saved img/' + name)


def debye_profile(config, results, cache, ions='frozen', refresh=False):
    """Shell- and time-averaged profile, closed-box equilibrium and DH profile (cached)."""
    path = os.path.join(DATA, cache)
    if os.path.exists(path) and not refresh:
        return dict(np.load(path))
    from _common import load_sphere_run, shell_bins, shell_average
    from debye_profile import closed_box_equilibrium
    from dust_impact.physics.constants import e, eps_0
    run = load_sphere_run(os.path.join(ROOT, config), os.path.join(RES, results))
    p = run.params
    late = run.t > 5.0 * run.t_pe
    V_avg = run.V[late].mean(axis=0)
    idx, r, cnt = shell_bins(run, 4.6)
    sim = shell_average(V_avg, idx, cnt)
    noise = np.array([shell_average(V, idx, cnt) for V in run.V[late]]).std(axis=0)
    ref = shell_average(closed_box_equilibrium(run, float(p.V_sc_bias), ions == 'boltzmann'), idx, cnt)
    lam = p.debye_length
    if ions == 'boltzmann':
        lam_i = np.sqrt(eps_0 * p.solar_wind_ion_temp_eV / (p.solar_wind_density_m3 * e))
        lam = 1.0 / np.sqrt(1.0 / lam**2 + 1.0 / lam_i**2)
    V0, R = float(p.V_sc_bias), run.radius
    out = dict(r=r, sim=sim, ref=ref, noise=noise, lam=lam, V0=V0, R=R,
               dh=V0 * R / r * np.exp(-(r - R) / lam), vac=V0 * R / r)
    os.makedirs(DATA, exist_ok=True)
    np.savez(path, **out)
    return out


def fig_debye(refresh):
    cases = [
        ('a) Nehybné ionty (debye2, 101³)', 'inputs/config_analytical_debye2.json',
         'debye2_new/out_analytical_debye2.h5', 'debye2_unified.npz', 'frozen'),
        ('b) Pohyblivé ionty (debye_ions, 71³)', 'inputs/config_validation_debye_ions.json',
         'debye_ion/validation_debye_ions.h5', 'debye_ions.npz', 'boltzmann'),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (title, cfg, res, cache, ions) in zip(axes, cases):
        d = debye_profile(cfg, res, cache, ions, refresh)
        ax.plot(d['r'], d['vac'], color=MUTED, lw=1.2, ls=':', label='vakuum $V_0R/r$')
        ax.plot(d['r'], d['dh'], color=C2, ls='--', label=f"Debye-Hückel ($\\lambda$ = {float(d['lam']):.2f} m)")
        ax.plot(d['r'], d['ref'], color=C1, label='rovnováha v uzavřeném boxu')
        ax.plot(d['r'], d['sim'], 'o', color=C3, ms=4, label='PIC (průměr přes slupky a čas)')
        ax.set_title(title, loc='left', fontsize=10)
        ax.set_xlabel('r [m]')
    axes[0].set_ylabel('V [V]')
    axes[0].legend(fontsize=8)
    _save(fig, 'debye_profily.png')

    fig, ax = plt.subplots(figsize=(7, 3.6))
    for label, res, cache, color in (
        ('síla z uzlů (4. 11.)', '../debye3/out_analytical_debye2.h5', 'debye2_nodal.npz', MUTED),
        ('vnější pole jako gradient všude (7. 11.)', 'debye2/out_analytical_debye2.h5', 'debye2_extall.npz', C2),
        ('finální: gradient u vodičů (11. 11.)', 'debye2_new/out_analytical_debye2.h5', 'debye2_unified.npz', C1),
    ):
        d = debye_profile('inputs/config_analytical_debye2.json', res, cache, 'frozen', refresh)
        ax.plot(d['r'], 1e3 * (d['sim'] - d['ref']), color=color, label=label)
    ax.axhline(0.0, color=INK, lw=0.8)
    ax.set_xlabel('r [m]')
    ax.set_ylabel('PIC − rovnováha [mV]')
    ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=3)
    _save(fig, 'debye2_odchylky_schemata.png')


def fig_staircase():
    """Deviation of the voxelized-sphere screened potential from open DH vs resolution (no particles)."""
    path = os.path.join(DATA, 'staircase.npz')
    if not os.path.exists(path):
        import scipy.sparse as sp
        import pyamg
        from types import SimpleNamespace
        from dust_impact.numerics.poisson import assemble_negative_laplacian_3d
        from dust_impact.geometry.analytical import voxelize_analytical_spacecraft_part
        R, L, lam, V0 = 1.0, 7.0, 1.051, 0.5
        sphere = SimpleNamespace(type='sphere', center=[0, 0, 0], radius=R)
        Ns, devs = [61, 71, 81, 91, 101, 121, 141], []
        for N in Ns:
            x = np.linspace(-L, L, N)
            h = x[1] - x[0]
            X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
            r = np.sqrt(X**2 + Y**2 + Z**2)
            sc = voxelize_analytical_spacecraft_part(X.ravel(), Y.ravel(), Z.ravel(), sphere).reshape(N, N, N)
            fixed = sc.copy()
            fixed[[0, -1]] = fixed[:, [0, -1]] = fixed[:, :, [0, -1]] = True
            A = (assemble_negative_laplacian_3d(N, N, N, h, h, h) + sp.identity(N**3) / lam**2).tocsr()
            fr, fx = np.flatnonzero(~fixed.ravel()), np.flatnonzero(fixed.ravel())
            V = np.where(sc, V0, 0.0).ravel()
            V[fr] = pyamg.ruge_stuben_solver(A[fr][:, fr].tocsr()).solve(-(A[fr][:, fx] @ V[fx]), tol=1e-10, accel='cg')
            V = V.reshape(N, N, N)
            m = (r >= 1.7) & (r < 2.5)
            dh = V0 * R / r[m] * np.exp(-(r[m] - R) / lam)
            devs.append(100.0 * np.mean(V[m] - dh) / np.mean(dh))
            print(f'staircase N={N}: {devs[-1]:+.1f} %')
        np.savez(path, R_dx=np.array([R / (2 * L / (N - 1)) for N in Ns]), dev=np.array(devs))
    d = np.load(path)
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.plot(d['R_dx'], d['dev'], 'o-', color=C1)
    ax.axhline(0.0, color=INK, lw=0.8)
    ax.set_xlabel('poloměr koule / krok mřížky  R/dx')
    ax.set_ylabel('odchylka od DH [%]')
    _save(fig, 'schodovita_koule.png')


def _signals(path):
    H = h5py.File(path, 'r')
    m = json.loads(H['metadata'].attrs['config_json'])
    Va = H['signals/voltage_ant'][:]
    Vs = H['signals/voltage_sc'][:]
    t = (np.arange(Va.shape[1]) + 1) * m['dt'] * 1e6
    return t, Va, Vs


def fig_shen():
    t, Va, Vs = _signals(os.path.join(RES, 'shen', 'shen2023_fig6.h5'))
    g = AMPLIFIER_GAIN * 1e3
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, tmax in zip(axes, (160.0, 30.0)):
        k = t <= tmax
        ax.plot(t[k], g * (Va[0, k] - Vs[k]), color=C1, label='$V_{ANT1}-V_{SC}$ (= ANT2)')
        ax.plot(t[k], g * (Va[2, k] - Vs[k]), color=C2, label='$V_{ANT3}-V_{SC}$ (= ANT4)')
        ax.plot(t[k], g * Vs[k], color=MUTED, lw=1.4, ls='--', label='$V_{SC}$')
        ax.axhline(0.0, color=INK, lw=0.8)
        ax.set_xlabel('t [µs]')
    axes[0].set_ylabel('napětí × 50 [mV]')
    axes[0].set_title('a) celý záznam', loc='left', fontsize=10)
    axes[1].set_title('b) detail 0–30 µs', loc='left', fontsize=10)
    axes[0].legend(fontsize=8)
    _save(fig, 'shen_obr6_simulace.png')

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ang, color in ((10, C1), (30, C2), (45, C3)):
        t, Va, Vs = _signals(os.path.join(RES, 'angles_0V', f'shen2023_fig2_0V_{ang}deg.h5'))
        axes[0].plot(t, g * (Va[2] - Va[3]), color=color, label=f'{ang}°')
        axes[1].plot(t, g * (Va[0] - Vs), color=color, label=f'{ang}°')
    for ax in axes:
        ax.axhline(0.0, color=INK, lw=0.8)
        ax.axvline(30.0, color=MUTED, lw=1.0, ls=':')
        ax.set_xlabel('t [µs]')
    axes[0].set_ylabel('napětí × 50 [mV]')
    axes[0].set_title('a) dipól $V_{ANT3}-V_{ANT4}$', loc='left', fontsize=10)
    axes[1].set_title('b) monopól $V_{ANT1}-V_{SC}$', loc='left', fontsize=10)
    axes[0].legend(title='dopad od ANT3', fontsize=8, title_fontsize=8)
    _save(fig, 'shen_obr2_0V.png')

    # Bias dependence: monopole at 45 deg and dipole at 10 deg for 0, +5 and -5 V
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for vtag, folder, label, color in (('0V', 'angles_0V', '0 V', C1), ('p5V', 'angles_p5V', '+5 V', C2),
                                       ('m5V', 'angles_m5V', '−5 V', C3)):
        t, Va, Vs = _signals(os.path.join(RES, folder, f'shen2023_fig2_{vtag}_45deg.h5'))
        axes[0].plot(t, g * (Va[0] - Vs), color=color, label=label)
        k = t <= 5.0
        axes[1].plot(t[k], g * (Va[0, k] - Vs[k]), color=color, label=label)
        t, Va, Vs = _signals(os.path.join(RES, folder, f'shen2023_fig2_{vtag}_10deg.h5'))
        axes[2].plot(t, g * (Va[2] - Va[3]), color=color, label=label)
    for ax in axes:
        ax.axhline(0.0, color=INK, lw=0.8)
        ax.set_xlabel('t [µs]')
    axes[0].set_ylabel('napětí × 50 [mV]')
    axes[0].set_title('a) monopól ANT1, dopad 45°', loc='left', fontsize=10)
    axes[1].set_title('b) detail 0–5 µs', loc='left', fontsize=10)
    axes[2].set_title('c) dipól ANT3−ANT4, dopad 10°', loc='left', fontsize=10)
    axes[0].legend(title='předpětí', fontsize=8, title_fontsize=8)
    _save(fig, 'shen_obr2_predpeti.png')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--refresh', action='store_true', help='Recompute cached profiles')
    args = ap.parse_args()
    os.makedirs(IMG, exist_ok=True)
    os.makedirs(DATA, exist_ok=True)
    fig_staircase()
    fig_shen()
    fig_debye(args.refresh)


if __name__ == '__main__':
    main()
