#!/usr/bin/env python3
"""
Convert BC03-2016 MILES (Chabrier & Salpeter IMF) SSP models into Bagpipes
FITS stellar grid format, run the exact same z = 1.535 SED fit as
run_bagpipes_006_direct_ps_z1535.py, and compare against the default Kroupa IMF.
"""

import os
import struct
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.io import fits
import bagpipes as pipes

BASE_DIR = Path("/users/xczhou/system/jwst_spring/sed_fitting")
FILTERS_DIR = BASE_DIR / "filters"
PHOT_CSV = BASE_DIR / "photometry" / "lens_photometry_10bands_006_direct_ps.csv"
KROUPA_CSV = BASE_DIR / "results" / "bagpipes_006_direct_ps_fixed_z1535.csv"
OUT_CSV = BASE_DIR / "results" / "bagpipes_006_direct_ps_imf_comparison.csv"
GRID_OUT_DIR = BASE_DIR / "imf_grids"
PLOTS_DIR = Path("/users/xczhou/system/jwst_spring/plots")

BC03_SCRATCH = Path(
    "/users/xczhou/.gemini/antigravity/brain/bbc00880-313a-4762-a881-00ecabebe349/scratch/bc03/Miles_Atlas"
)

Z_FIXED = 1.535
Z_CODES = ["m22", "m32", "m42", "m52", "m62", "m72", "m82"]
Z_LABELS = ["0.005ZSOL", "0.020ZSOL", "0.200ZSOL", "0.400ZSOL", "1.000ZSOL", "2.500ZSOL", "5.000ZSOL"]


def read_ised(path: Path):
    """Parse a BC03 binary .ised file into (ages_yr, waves_aa, flux_2d)."""
    with open(path, "rb") as f:
        def read_rec():
            hdr = f.read(4)
            if not hdr:
                return None
            n = struct.unpack("<i", hdr)[0]
            data = f.read(n)
            ftr = struct.unpack("<i", f.read(4))[0]
            assert n == ftr, f"Record size mismatch in {path}"
            return data

        r1 = read_rec()
        n_ages = struct.unpack("<i", r1[:4])[0]
        ages = np.frombuffer(r1[4 : 4 + 4 * n_ages], dtype="<f4").astype(np.float64)

        r2 = read_rec()
        n_wave = struct.unpack("<i", r2[:4])[0]
        waves = np.frombuffer(r2[4 : 4 + 4 * n_wave], dtype="<f4").astype(np.float64)

        flux = np.zeros((n_ages, n_wave), dtype=np.float64)
        for i in range(n_ages):
            ri = read_rec()
            nw = struct.unpack("<i", ri[:4])[0]
            assert nw == n_wave
            flux[i] = np.frombuffer(ri[4 : 4 + 4 * n_wave], dtype="<f4")

    return ages, waves, flux


def read_4color_live_frac(path: Path):
    """Read log_age_yr and M*_liv from a BC03 .4color file."""
    data = np.loadtxt(path, comments="#")
    log_age = data[:, 0]
    mstar_liv = data[:, 5]
    return log_age, mstar_liv


def build_bagpipes_stellar_grid(bc03_dir: Path, imf_tag: str, out_fits: Path) -> Path:
    """Build a Bagpipes-compatible stellar grid FITS file from BC03 .ised + .4color."""
    if out_fits.exists():
        print(f"Grid already exists: {out_fits}")
        return out_fits

    out_fits.parent.mkdir(parents=True, exist_ok=True)
    hdus = [fits.PrimaryHDU()]
    live_frac_cols = []
    ages_ref = None
    waves_ref = None
    log_age_ref = None

    for zcode, zlabel in zip(Z_CODES, Z_LABELS):
        ised_path = bc03_dir / f"bc2003_hr_xmiless_{zcode}_{imf_tag}_ssp.ised"
        color_path = bc03_dir / f"bc2003_hr_xmiless_{zcode}_{imf_tag}_ssp.4color"
        ages, waves, flux = read_ised(ised_path)
        log_age, mstar_liv = read_4color_live_frac(color_path)

        if ages_ref is None:
            ages_ref = ages
            waves_ref = waves
            log_age_ref = np.concatenate([[0.0], log_age])
            live_frac_cols.append(log_age_ref)

        # Prepend 1.0 for age = 0 yr to match 221-row Bagpipes LIV_MSTAR_FRAC
        live_frac_cols.append(np.concatenate([[1.0], mstar_liv]))
        hdus.append(fits.ImageHDU(data=flux, name=f"ZMET_{zlabel}"))

    live_frac_table = np.column_stack(live_frac_cols)
    hdus.append(fits.ImageHDU(data=live_frac_table, name="LIV_MSTAR_FRAC"))
    hdus.append(fits.ImageHDU(data=ages_ref, name="STELLAR_AGE_YR"))
    hdus.append(fits.ImageHDU(data=waves_ref, name="WAVELENGTHS_AA"))

    fits.HDUList(hdus).writeto(out_fits, overwrite=True)
    print(f"Built Bagpipes stellar grid -> {out_fits}")
    return out_fits


def run_fit_with_grid(imf_name: str, grid_fits: Path, fluxes: np.ndarray, errors: np.ndarray, filters: list[str]):
    """Swap Bagpipes stellar grid in config and run the z = 1.535 fit."""
    hdul = fits.open(grid_fits)
    pipes.config.raw_stellar_grid = hdul[1:-3]
    pipes.config.live_frac = hdul[-3].data[:, 1:]
    pipes.config.raw_stellar_ages = hdul[-2].data
    pipes.config.wavelengths = hdul[-1].data

    slug = imf_name.lower().split()[0]
    run_name = f"lens_006_direct_ps_fixed_z1535_{slug}"

    def load_data(ID):
        return np.column_stack([fluxes, errors])

    galaxy = pipes.galaxy(
        ID=run_name,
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

    fit = pipes.fit(galaxy, fit_instructions, run=run_name)
    fit.fit(verbose=False)
    fit.posterior.get_advanced_quantities()
    samples = fit.posterior.samples

    row = {"imf": imf_name, "redshift": Z_FIXED}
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
    print(f"\n=== BAGPIPES Posterior Summary ({imf_name}, z = {Z_FIXED}) ===")
    for k in keys:
        if k in samples:
            p16, p50, p84 = np.percentile(samples[k], [16, 50, 84])
            row[f"{k}_p16"] = float(p16)
            row[f"{k}_p50"] = float(p50)
            row[f"{k}_p84"] = float(p84)
            print(f"  {k:22s}: {p50:.4f} (+{p84 - p50:.4f} / -{p50 - p16:.4f})")

    hdul.close()
    return row, samples


def make_comparison_plot(df_res: pd.DataFrame, out_png: Path):
    """Plot parameter comparisons across Kroupa, Chabrier, and Salpeter IMFs."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), dpi=160)
    imfs = df_res["imf"].tolist()
    x = np.arange(len(imfs))
    colors = ["#1f77b4", "#2ca02c", "#d62728"]

    # Convert log10(M*/Msun) to linear 10^10 Msun
    df_plot = df_res.copy()
    for q in ["p16", "p50", "p84"]:
        df_plot[f"mstar_1e10_{q}"] = 10.0 ** (df_plot[f"stellar_mass_{q}"] - 10.0)

    panels = [
        ("mstar_1e10", r"$M_*\ [10^{10}\,M_\odot]$", "Living Stellar Mass", ".2f"),
        ("delayed:age", r"$\mathrm{Age}\ [\mathrm{Gyr}]$", "Stellar Age", ".2f"),
        ("dust:Av", r"$A_V\ [\mathrm{mag}]$", "Dust Attenuation", ".2f"),
        ("chisq_phot", r"$\chi^2_{\rm phot}$", "Goodness of Fit", ".2f"),
    ]

    for ax, (col, ylabel, title, fmt) in zip(axes, panels):
        med = df_plot[f"{col}_p50"].values
        err_lo = med - df_plot[f"{col}_p16"].values
        err_hi = df_plot[f"{col}_p84"].values - med
        for i in range(len(imfs)):
            ax.errorbar(
                x[i],
                med[i],
                yerr=[[err_lo[i]], [err_hi[i]]],
                fmt="o",
                ms=8,
                capsize=5,
                lw=2,
                color=colors[i % len(colors)],
            )
            ax.annotate(
                f"{med[i]:{fmt}}",
                (x[i], med[i]),
                textcoords="offset points",
                xytext=(9, 0),
                va="center",
                fontsize=9.5,
                fontweight="bold",
                color=colors[i % len(colors)],
            )
        ax.set_xticks(x)
        ax.set_xticklabels(imfs, fontsize=10, rotation=25, ha="right")
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontsize=11.5)
        ax.grid(alpha=0.3, linestyle="--")
        ax.set_xlim(-0.45, len(imfs) - 0.25)

    fig.suptitle(
        r"BAGPIPES SED Fitting IMF Comparison ($z_{\rm spec}=1.535$, 10-band 0.06'' direct\_ps)",
        fontsize=13,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight", dpi=160)
    plt.close(fig)
    print(f"Saved comparison plot -> {out_png}")


def main():
    os.chdir(BASE_DIR)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    chab_grid = build_bagpipes_stellar_grid(
        BC03_SCRATCH / "Chabrier_IMF",
        "chab",
        GRID_OUT_DIR / "bc03_miles_chabrier_stellar_grids.fits",
    )
    salp_grid = build_bagpipes_stellar_grid(
        BC03_SCRATCH / "Salpeter_IMF",
        "salp",
        GRID_OUT_DIR / "bc03_miles_salpeter_stellar_grids.fits",
    )

    df_phot = pd.read_csv(PHOT_CSV)
    filters = [str(FILTERS_DIR / f"{f}.dat") for f in df_phot["filter"]]
    fluxes = df_phot["flux_total_ujy"].values
    errors = df_phot["flux_err_ujy"].values

    # Load existing Kroupa (default Bagpipes) result
    kroupa_row = pd.read_csv(KROUPA_CSV).iloc[0].to_dict()
    kroupa_row["imf"] = "Kroupa (2002)"

    chab_row, _ = run_fit_with_grid("Chabrier (2003)", chab_grid, fluxes, errors, filters)
    salp_row, _ = run_fit_with_grid("Salpeter (1955)", salp_grid, fluxes, errors, filters)

    df_res = pd.DataFrame([kroupa_row, chab_row, salp_row])
    df_res.to_csv(OUT_CSV, index=False)
    print(f"\nSaved IMF comparison CSV -> {OUT_CSV}")

    make_comparison_plot(df_res, PLOTS_DIR / "bagpipes_006_direct_ps_z1535_imf_comparison.png")


if __name__ == "__main__":
    main()
