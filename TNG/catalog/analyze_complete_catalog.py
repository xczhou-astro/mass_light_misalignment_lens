#!/usr/bin/env python3
"""
Merge complete TNG50 (738) + TNG100 (1,084 + 2,747 = 3,831) Full-Extent catalogs.
Classify Central vs Satellite, compute exact 500 kpc SubhaloFlag==1 tidal tensor
for all valid galaxies, output master CSV and 4-panel statistical plots.
"""
import glob
import h5py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path('/Users/xczhou/Desktop/modelling/data_TNG')
CAT_DIR = BASE_DIR / 'catalog'


def fold_pa_diff(pa1, pa2):
    return np.abs((pa1 - pa2 + 90.0) % 180.0 - 90.0)


def enrich_simulation_data(df, group_dir):
    """Load group catalog once per simulation: Central/Satellite + 500 kpc tidal tensor."""
    files = sorted(
        glob.glob(str(group_dir / 'fof_subhalo_tab_039.*.hdf5')),
        key=lambda p: int(p.split('.')[-2])
    )
    pos_list, mass_list, flag_list, grnr_list, firstsub_list = [], [], [], [], []
    a, h, box = None, None, None
    for p in files:
        with h5py.File(p, 'r') as f:
            hdr = f['Header'].attrs
            if a is None:
                a = float(hdr['Time'])
                h = float(hdr['HubbleParam'])
                box = float(hdr['BoxSize'])
            if int(hdr['Nsubgroups_ThisFile']) > 0:
                pos_list.append(np.array(f['Subhalo']['SubhaloPos']))
                mass_list.append(np.array(f['Subhalo']['SubhaloMass']))
                flag_list.append(np.array(f['Subhalo']['SubhaloFlag']))
                grnr_list.append(np.array(f['Subhalo']['SubhaloGrNr']))
            if int(hdr['Ngroups_ThisFile']) > 0:
                firstsub_list.append(np.array(f['Group']['GroupFirstSub']))

    pos_kpc = np.mod(np.vstack(pos_list) * a / h, box * a / h)
    box_kpc = box * a / h
    mass_msun = np.concatenate(mass_list) * 1e10 / h
    flags = np.concatenate(flag_list)
    grnrs = np.concatenate(grnr_list)
    firstsubs = np.concatenate(firstsub_list)

    # Central / Satellite
    sids = df['subhalo_id'].values.astype(int)
    host_gr = grnrs[sids]
    is_cent = (firstsubs[host_gr] == sids)
    df['is_central'] = is_cent
    df['type'] = np.where(is_cent, 'Central', 'Satellite')
    df['host_group_id'] = host_gr

    # Tidal tensor for valid galaxies (with camera basis)
    tree = cKDTree(pos_kpc, boxsize=box_kpc)
    tidal_pa = np.full(len(df), np.nan)
    n_nbrs = np.full(len(df), np.nan)

    valid_mask = df['los_x'].notna() & df['jhat_x'].notna()
    for idx_row in np.where(valid_mask)[0]:
        sid = int(df.iloc[idx_row]['subhalo_id'])
        p0 = pos_kpc[sid]
        nbr_idx = [i for i in tree.query_ball_point(p0, 500.0) if i != sid and flags[i] == 1]
        n_nbrs[idx_row] = len(nbr_idx)
        if len(nbr_idx) == 0:
            continue
        dr = pos_kpc[nbr_idx] - p0
        dr -= box_kpc * np.rint(dr / box_kpc)
        dist = np.linalg.norm(dr, axis=1)
        valid_d = dist > 0
        if not np.any(valid_d):
            continue
        dr, dist, m_sub = dr[valid_d], dist[valid_d], mass_msun[np.array(nbr_idx)[valid_d]]
        u = dr / dist[:, None]
        w = m_sub / (dist**3)
        T = np.einsum('k,ki,kj->ij', w, u, u) * 3.0 - np.sum(w) * np.eye(3)

        row = df.iloc[idx_row]
        los = np.array([row['los_x'], row['los_y'], row['los_z']])
        ey = np.array([row['jhat_x'], row['jhat_y'], row['jhat_z']])
        ex = np.cross(ey, los)
        norm_ex = np.linalg.norm(ex)
        if norm_ex == 0:
            continue
        ex /= norm_ex
        B = np.vstack([ex, ey])
        T2 = B @ T @ B.T
        _, eigvecs = np.linalg.eigh(T2)
        v_max = eigvecs[:, -1]
        tidal_pa[idx_row] = float(np.rad2deg(np.arctan2(v_max[1], v_max[0])) % 180.0)

    df['tidal_projected_pa_deg'] = tidal_pa
    df['n_neighbors_500kpc'] = n_nbrs

    m_t = df['tidal_projected_pa_deg'].notna() & df['pa_mass_deg'].notna()
    df.loc[m_t, 'tidal_to_mass_deg'] = fold_pa_diff(df.loc[m_t, 'tidal_projected_pa_deg'], df.loc[m_t, 'pa_mass_deg'])
    m_l = df['tidal_projected_pa_deg'].notna() & df['pa_light_deg'].notna()
    df.loc[m_l, 'tidal_to_stars_deg'] = fold_pa_diff(df.loc[m_l, 'tidal_projected_pa_deg'], df.loc[m_l, 'pa_light_deg'])
    return df


def main():
    df50 = pd.read_csv(CAT_DIR / 'TNG50' / 'catalog.csv').drop_duplicates('subhalo_id', keep='last').copy()
    df50['sim'] = 'TNG50'

    df100_1 = pd.read_csv(CAT_DIR / 'TNG100' / 'catalog.csv').drop_duplicates('subhalo_id', keep='last').copy()
    df100_2 = pd.read_csv(CAT_DIR / 'TNG100' / 'catalog2.csv').drop_duplicates('subhalo_id', keep='last').copy()
    df100 = pd.concat([df100_1, df100_2], ignore_index=True).drop_duplicates('subhalo_id', keep='last').copy()
    df100['sim'] = 'TNG100'

    print(f"Loaded TNG50: {len(df50)} unique, TNG100: {len(df100)} unique")

    print("Enriching TNG50 with group catalog & 500 kpc tidal tensor...")
    df50 = enrich_simulation_data(df50, BASE_DIR / 'TNG50-1' / 'output' / 'groups_039')

    print("Enriching TNG100 with group catalog & 500 kpc tidal tensor...")
    df100 = enrich_simulation_data(df100, BASE_DIR / 'TNG100-1' / 'output' / 'groups_039')

    merged = pd.concat([df50, df100], ignore_index=True)
    out_csv = CAT_DIR / 'merged_complete_full_extent_catalog.csv'
    merged.to_csv(out_csv, index=False)
    print(f"\nSaved complete merged catalog: {out_csv} ({len(merged)} rows)")

    # Print statistics
    valid = merged.dropna(subset=['delta_pa_deg']).copy()
    valid['pa_bin'] = pd.cut(valid['delta_pa_deg'], bins=[0, 30, 60, 90], labels=['<30 deg', '30-60 deg', '>60 deg'])

    print("\n" + "="*75)
    print("COMPLETE MERGED FULL-EXTENT ANALYSIS (TNG50 + TNG100, Snapshot 39)")
    print("="*75)
    for sim_name in ['TNG50', 'TNG100', 'COMBINED']:
        sub_all = merged if sim_name == 'COMBINED' else merged[merged['sim'] == sim_name]
        sub_val = valid if sim_name == 'COMBINED' else valid[valid['sim'] == sim_name]
        n_tot = len(sub_all)
        n_val = len(sub_val)
        c_all = sub_all['is_central'].sum()
        s_all = (~sub_all['is_central']).sum()
        c_val = sub_val['is_central'].sum()
        s_val = (~sub_val['is_central']).sum()
        print(f"[{sim_name}] All Disks={n_tot} (Central: {c_all} [{c_all/n_tot*100:.1f}%], Sat: {s_all} [{s_all/n_tot*100:.1f}%])")
        print(f"           Valid MGE={n_val} (Central: {c_val} [{c_val/n_val*100:.1f}%], Sat: {s_val} [{s_val/n_val*100:.1f}%])")
        for label, mask in [
            ('<30 deg  ', sub_val['delta_pa_deg'] < 30),
            ('30-60 deg', (sub_val['delta_pa_deg'] >= 30) & (sub_val['delta_pa_deg'] <= 60)),
            ('>60 deg  ', sub_val['delta_pa_deg'] > 60),
        ]:
            n_b = mask.sum()
            c_b = (mask & sub_val['is_central']).sum()
            s_b = (mask & (~sub_val['is_central'])).sum()
            print(f"   {label}: {n_b:4d} ({n_b/n_val*100:5.2f}%)  --> Central: {c_b:4d} ({c_b/max(n_b,1)*100:5.1f}%), Sat: {s_b:4d} ({s_b/max(n_b,1)*100:5.1f}%)")

    # Tidal alignment summary
    t_val = valid.dropna(subset=['tidal_to_mass_deg'])
    print(f"\n--- Tidal Stretching vs Total Mass Major Axis (N={len(t_val)}) ---")
    for label, mask in [
        ('All Valid', np.ones(len(t_val), dtype=bool)),
        ('Delta PA < 30 deg', t_val['delta_pa_deg'] < 30),
        ('Delta PA 30-60 deg', (t_val['delta_pa_deg'] >= 30) & (t_val['delta_pa_deg'] <= 60)),
        ('Delta PA > 60 deg', t_val['delta_pa_deg'] > 60),
        ('Delta PA > 60 (Central)', (t_val['delta_pa_deg'] > 60) & t_val['is_central']),
        ('Delta PA > 60 (Satellite)', (t_val['delta_pa_deg'] > 60) & (~t_val['is_central'])),
        ('Delta PA > 60 (TNG50)', (t_val['delta_pa_deg'] > 60) & (t_val['sim'] == 'TNG50')),
        ('Delta PA > 60 (TNG100)', (t_val['delta_pa_deg'] > 60) & (t_val['sim'] == 'TNG100')),
    ]:
        sub_t = t_val[mask]['tidal_to_mass_deg']
        if len(sub_t) > 0:
            aligned_30 = (sub_t < 30).sum() / len(sub_t) * 100
            perp_60 = (sub_t > 60).sum() / len(sub_t) * 100
            print(f"   {label:26s}: N={len(sub_t):4d}, median={sub_t.median():5.1f} deg, mean={sub_t.mean():5.1f} deg | <30°: {aligned_30:4.1f}%, >60°: {perp_60:4.1f}%")

    # Generate 4-panel summary plot
    plt.rcParams.update({'font.size': 11, 'axes.linewidth': 1.1})
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle('Complete TNG50 + TNG100 Full-Extent MGE & Tidal Alignment Analysis (Snapshot 39, z=1.53)', fontsize=14, fontweight='bold', y=0.98)

    # Panel 1: Delta PA distribution
    ax = axes[0, 0]
    bins_pa = np.linspace(0, 90, 19)
    ax.hist(valid[valid['sim'] == 'TNG50']['delta_pa_deg'], bins=bins_pa, density=True, histtype='step', lw=2.2, color='#1f77b4', label=f'TNG50 (N={len(valid[valid["sim"]=="TNG50"])})')
    ax.hist(valid[valid['sim'] == 'TNG100']['delta_pa_deg'], bins=bins_pa, density=True, histtype='step', lw=2.2, color='#ff7f0e', label=f'TNG100 (N={len(valid[valid["sim"]=="TNG100"])})')
    ax.hist(valid['delta_pa_deg'], bins=bins_pa, density=True, alpha=0.18, color='gray', label=f'Combined (N={len(valid)})')
    ax.axvline(30, color='gray', ls='--', lw=1.0)
    ax.axvline(60, color='crimson', ls='--', lw=1.2)
    ax.set_xlabel(r'$\Delta \mathrm{PA}$ (Light vs. Total Mass) [deg]')
    ax.set_ylabel('Probability Density')
    ax.set_title(r'(a) $\Delta\mathrm{PA}$ Distribution (Full Extent)')
    ax.legend(frameon=False, fontsize=10)
    ax.set_xlim(0, 90)

    # Panel 2: Central vs Satellite proportions
    ax = axes[0, 1]
    bins_labels = ['<30°', '30°–60°', '>60°']
    x = np.arange(len(bins_labels))
    width = 0.25
    for idx, (sim_name, col_c, col_s, offset) in enumerate([
        ('TNG50', '#1f77b4', '#aec7e8', -width/2 - 0.02),
        ('TNG100', '#ff7f0e', '#ffbb78', width/2 + 0.02),
    ]):
        sub = valid[valid['sim'] == sim_name]
        pct_c = [
            ((sub['pa_bin'] == b) & sub['is_central']).sum() / max((sub['pa_bin'] == b).sum(), 1) * 100
            for b in ['<30 deg', '30-60 deg', '>60 deg']
        ]
        pct_s = [100 - p for p in pct_c]
        ax.bar(x + offset, pct_c, width, color=col_c, label=f'{sim_name} Central')
        ax.bar(x + offset, pct_s, width, bottom=pct_c, color=col_s, label=f'{sim_name} Satellite')
    ax.set_xticks(x)
    ax.set_xticklabels(bins_labels)
    ax.set_ylabel('Percentage [%]')
    ax.set_title('(b) Central vs. Satellite Composition')
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=9, ncol=2, loc='lower left')

    # Panel 3: Stellar mass vs q_mass colored by Delta PA
    ax = axes[1, 0]
    sc = ax.scatter(
        np.log10(valid['stellar_mass_in_aperture_msun']),
        valid['q_mass'],
        c=valid['delta_pa_deg'],
        cmap='plasma', s=15, alpha=0.7, vmin=0, vmax=90
    )
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label(r'$\Delta\mathrm{PA}$ [deg]')
    ax.set_xlabel(r'$\log_{10}(M_* / M_\odot)$')
    ax.set_ylabel(r'Total Mass Axis Ratio $q_{\mathrm{mass}}$')
    ax.set_title(r'(c) Stellar Mass vs. Halo Shape $q_{\mathrm{mass}}$')
    ax.set_ylim(0.3, 1.0)

    # Panel 4: Tidal angle to Total Mass Major Axis
    ax = axes[1, 1]
    bins_t = np.linspace(0, 90, 13)
    t_lt30 = t_val[t_val['delta_pa_deg'] < 30]['tidal_to_mass_deg']
    t_gt60 = t_val[t_val['delta_pa_deg'] > 60]['tidal_to_mass_deg']
    ax.hist(t_lt30, bins=bins_t, density=True, histtype='step', lw=2.2, color='#2ca02c', label=f'$\\Delta\\mathrm{{PA}} < 30^\\circ$ (N={len(t_lt30)})')
    ax.hist(t_gt60, bins=bins_t, density=True, histtype='step', lw=2.2, color='#d62728', label=f'$\\Delta\\mathrm{{PA}} > 60^\\circ$ (N={len(t_gt60)})')
    ax.axhline(1.0/90.0, color='gray', ls=':', lw=1.2, label='Uniform (random)')
    ax.set_xlabel(r'Angle (Tidal Stretching vs. Total Mass Major Axis) [deg]')
    ax.set_ylabel('Probability Density')
    ax.set_title('(d) Tidal Alignment of Total Mass Halo')
    ax.set_xlim(0, 90)
    ax.legend(frameon=False, fontsize=10)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    png_path = CAT_DIR / 'merged_complete_analysis.png'
    pdf_path = CAT_DIR / 'merged_complete_analysis.pdf'
    plt.savefig(png_path, dpi=200)
    plt.savefig(pdf_path)
    plt.close()
    print(f"Saved plots to {png_path} and {pdf_path}")


if __name__ == '__main__':
    main()
