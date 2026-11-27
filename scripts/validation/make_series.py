# -*- coding: utf-8 -*-
"""
Generates the configuration series of the convergence, statistics and sensitivity studies
(milestones 1 and 2) into inputs/series/<group>/ from the validated base configurations.
Every run gets an explicit random seed; outputs go to outputs/series/<group>/<name>.*.

Usage (from the repository root):
    python scripts/validation/make_series.py
"""

import copy
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT_CFG = os.path.join(ROOT, 'inputs', 'series')

PLOT_KEYS = {
    'output_h5_filepath': '{p}.h5', 'output_npz_filepath': '{p}.npz', 'output_csv_filepath': '{p}.csv',
    'file_currents': '{p}_proudy_napeti.png', 'file_monopole_dipole': '{p}_monopol_dipol.png',
    'file_fields_anim': '{p}_pole.gif', 'file_particles_anim': '{p}_castice.gif',
    'file_potential_line_x': '{p}_potencial_osa_x.png', 'file_velocity_anim': '{p}_rychlosti.gif',
}


def load(name: str) -> dict:
    with open(os.path.join(ROOT, 'inputs', name), encoding='utf-8') as f:
        return json.load(f)


def write(group: str, name: str, cfg: dict, seed: int = 1) -> str:
    """Stores a configuration with its seed and outputs redirected to outputs/series/<group>/."""
    cfg = copy.deepcopy(cfg)
    cfg['numeric']['random_seed'] = seed
    prefix = f'outputs/series/{group}/{name}'
    plot = cfg.setdefault('plotting', {})
    for key, pattern in PLOT_KEYS.items():
        plot[key] = pattern.format(p=prefix)
    plot['show_interactive_gui_windows'] = False
    os.makedirs(os.path.join(OUT_CFG, group), exist_ok=True)
    path = os.path.join(OUT_CFG, group, f'{name}.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, indent=4)
    return os.path.relpath(path, ROOT).replace('\\', '/')


def numeric(cfg: dict, **kw) -> dict:
    cfg = copy.deepcopy(cfg)
    cfg['numeric'].update(kw)
    return cfg


def impact(cfg: dict, **kw) -> dict:
    cfg = copy.deepcopy(cfg)
    cfg['physics']['impact'].update(kw)
    return cfg


def main() -> None:
    made = []

    # A. Convergence of the laboratory signals (Fig. 6 and Fig. 2, 0 V, 10 deg)
    for base_name, tag in (('config_shen2023_fig6.json', 'fig6'), ('config_shen2023_fig2_0V_10deg.json', 'fig2_0V_10deg')):
        base = load(base_name)
        n = base['numeric']
        made.append(write('A_lab_convergence', f'{tag}_base', base))
        made.append(write('A_lab_convergence', f'{tag}_grid61', numeric(base, grid_nodes=[61, 61, 61])))
        # dx = 1.2 cm would violate the electron CFL condition at dt = 10 ns, so the step is reduced to 8 ns
        made.append(write('A_lab_convergence', f'{tag}_grid101', numeric(
            base, grid_nodes=[101, 101, 101], time_step_s=0.8 * n['time_step_s'],
            num_time_steps=int(round(n['num_time_steps'] / 0.8)))))
        made.append(write('A_lab_convergence', f'{tag}_np2x', numeric(base, num_macroparticles=2 * n['num_macroparticles'])))
        made.append(write('A_lab_convergence', f'{tag}_dt_half', numeric(
            base, time_step_s=0.5 * n['time_step_s'], num_time_steps=2 * n['num_time_steps'])))

    # B. Convergence of the Debye sphere with mobile ions (same particles per cell on every grid)
    deb = load('config_validation_debye_ions.json')
    n = deb['numeric']
    cells0 = (n['grid_nodes'][0] - 1) ** 3
    made.append(write('B_debye_convergence', 'debye_ions_base', deb))
    for N in (51, 101):
        npart = int(round(n['num_macroparticles'] * (N - 1) ** 3 / cells0, -3))
        made.append(write('B_debye_convergence', f'debye_ions_grid{N}',
                          numeric(deb, grid_nodes=[N, N, N], num_macroparticles=npart)))
    made.append(write('B_debye_convergence', 'debye_ions_np_half',
                      numeric(deb, num_macroparticles=n['num_macroparticles'] // 2)))
    made.append(write('B_debye_convergence', 'debye_ions_dt_half',
                      numeric(deb, time_step_s=0.5 * n['time_step_s'], num_time_steps=2 * n['num_time_steps'])))

    # C. Statistics: independent realisations (seed 1 is the base run of groups A and B)
    for seed in (2, 3):
        made.append(write('C_statistics', f'fig6_seed{seed}', load('config_shen2023_fig6.json'), seed))
        made.append(write('C_statistics', f'debye_ions_seed{seed}', deb, seed))

    # D. Sensitivity to the ion energy distribution (explains ion recollection at -5 V?)
    variants = {
        'Ti5': dict(ion_temperature_eV=5.0),
        'Ti10': dict(ion_temperature_eV=10.0),
        'vi6': dict(ion_drift_speed_m_s=6.0e3),
    }
    for base_name, tag in (('config_shen2023_fig2_m5V_10deg.json', 'm5V_10deg'),
                           ('config_shen2023_fig2_m5V_45deg.json', 'm5V_45deg'),
                           ('config_shen2023_fig6.json', 'fig6_0V')):
        base = load(base_name)
        for vname, kw in variants.items():
            made.append(write('D_ion_sensitivity', f'{tag}_{vname}', impact(base, **kw)))
        fe = copy.deepcopy(base)
        fe['physics']['ion_mass_amu'] = 56.0
        made.append(write('D_ion_sensitivity', f'{tag}_Fe56', fe))

    print(f'{len(made)} configurations:')
    for p in made:
        print('  ' + p)


if __name__ == '__main__':
    main()
