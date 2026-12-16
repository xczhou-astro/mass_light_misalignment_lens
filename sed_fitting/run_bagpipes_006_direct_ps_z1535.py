#!/usr/bin/env python3
"""
Run Bagpipes SED fitting on the updated 10-band photometry
(lens_photometry_10bands_006_direct_ps.csv) at fixed redshift z = 1.535.
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import corner
import bagpipes as pipes

BASE_DIR = Path("/users/xczhou/system/jwst_spring/sed_fitting")
FILTERS_DIR = BASE_DIR / "filters"
PHOT_CSV = BASE_DIR / "photometry" / "lens_photometry_10bands_006_direct_ps.csv"
OUT_CSV = BASE_DIR / "results" / "bagpipes_006_direct_ps_fixed_z1535.csv"
PLOTS_DIR = Path("/users/xczhou/system/jwst_spring/plots")

RUN_NAME = "lens_006_direct_ps_fixed_z1535_tau001"
Z_FIXED = 1.535


def main():
    os.chdir(BASE_DIR)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(PHOT_CSV)
    filters = [str(FILTERS_DIR / f"{f}.dat") for f in df["filter"]]
    fluxes = df["flux_total_ujy"].values
    errors = df["flux_err_ujy"].values

    def load_data(ID):
        return np.column_stack([fluxes, errors])

    galaxy = pipes.galaxy(
        ID=RUN_NAME,
        load_data=load_data,
        filt_list=filters,
        photometry_exists=True,
        spectrum_exists=False,
        phot_units="mujy",
    )

    fit_instructions = {
        "redshift": Z_FIXED,
        "delayed": {
            "massformed": (8.0, 13.0),
            "tau": (0.01, 10.0),
            "age": (0.1, 4.2),
            "metallicity": (0.1, 2.5),
        },
        "dust": {
            "type": "Calzetti",
            "Av": (0.0, 3.0),
        },
    }

    fit = pipes.fit(galaxy, fit_instructions, run=RUN_NAME)
    fit.fit(verbose=False)
    fit.posterior.get_advanced_quantities()

    samples = fit.posterior.samples
    summary = {"redshift": Z_FIXED}
    keys = [
        "stellar_mass",
        "formed_mass",
        "sfr",
        "ssfr",
        "delayed:age",
        "delayed:tau",
        "delayed:metallicity",
        "dust:Av",
        "chisq_phot",
    ]
    print("\n=== BAGPIPES Posterior Summary (z = 1.535, 10-band 0.06'' direct_ps) ===")
    for k in keys:
        if k in samples:
            p16, p50, p84 = np.percentile(samples[k], [16, 50, 84])
            summary[f"{k}_p16"] = float(p16)
            summary[f"{k}_p50"] = float(p50)
            summary[f"{k}_p84"] = float(p84)
            print(f"{k:22s}: {p50:.4f} (+{p84 - p50:.4f} / -{p50 - p16:.4f})  [16-84%: {p16:.4f} - {p84:.4f}]")

    if "stellar_mass" in samples:
        mstar_lin = 10.0 ** samples["stellar_mass"]
        m16, m50, m84 = np.percentile(mstar_lin, [16, 50, 84])
        print(f"{'M_star [M_sun]':22s}: {m50:.3e} (+{m84 - m50:.3e} / -{m50 - m16:.3e})")

    pd.DataFrame([summary]).to_csv(OUT_CSV, index=False)
    print(f"\nSaved summary CSV -> {OUT_CSV}")

    fig = fit.plot_spectrum_posterior(save=False)
    if isinstance(fig, tuple):
        fig = fig[0]
    spec_plot = PLOTS_DIR / "bagpipes_006_direct_ps_z1535_spectrum.png"
    fig.savefig(spec_plot, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved spectrum plot -> {spec_plot}")

    corner_cols = [
        ("delayed:age", r"$\mathrm{Age}\ [\mathrm{Gyr}]$"),
        ("formed_mass", r"$\log_{10}(M_{\rm formed}/M_\odot)$"),
        ("stellar_mass", r"$\log_{10}(M_*/M_\odot)$"),
        ("delayed:metallicity", r"$Z\ [Z_\odot]$"),
        ("delayed:tau", r"$\tau\ [\mathrm{Gyr}]$"),
        ("dust:Av", r"$A_V\ [\mathrm{mag}]$"),
    ]
    data = np.column_stack([samples[k] for k, _ in corner_cols])
    labels = [lbl for _, lbl in corner_cols]

    fig = corner.corner(
        data,
        labels=labels,
        quantiles=[0.16, 0.50, 0.84],
        show_titles=True,
        title_fmt=".2f",
        title_kwargs={"fontsize": 11},
        label_kwargs={"fontsize": 12},
        plot_datapoints=True,
        fill_contours=False,
        smooth=1.0,
    )
    corner_plot = PLOTS_DIR / "bagpipes_006_direct_ps_z1535_corner.png"
    fig.savefig(corner_plot, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved corner plot -> {corner_plot}")


if __name__ == "__main__":
    main()
