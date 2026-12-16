#!/usr/bin/env python3
"""
Extract updated 10-band lens-galaxy photometry:
  - HST ACS (F606W, F814W): from existing lens_photometry_10bands.csv
  - JWST SW (F090W, F115W, F150W, F200W): best stage3_joint_npix100_svi (0.03''/pix)
  - JWST LW (F277W, F356W, F410M, F444W): F277W pixelated_hmc & from_F277W pixelated_svi (0.06''/pix)

Then run EAZY photo-z fitting (tweak_fsps_QSF_12_v3 & eazy_v1.0) on both updated and
previous 10-band photometry and generate a comparison plot.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.table import Table
from eazy import photoz

BASE = "/users/xczhou/system/jwst_spring"
OLD_CSV = f"{BASE}/sed_fitting/photometry/lens_photometry_10bands.csv"
NEW_CSV = f"{BASE}/sed_fitting/photometry/lens_photometry_10bands_006_direct_ps.csv"
PHOT_CMP_CSV = f"{BASE}/sed_fitting/results/photometry_comparison_006_direct_ps_vs_old.csv"
EAZY_OUT_DIR = f"{BASE}/sed_fitting/eazy_fit_006_direct_ps"
EAZY_RES_CSV = f"{BASE}/sed_fitting/results/eazy_10bands_006_direct_ps_results.csv"
PLOT_PATH = f"{BASE}/plots/lens_photoz_006_direct_ps_vs_old.png"

ARCSEC_PER_RAD = 206264.80624709636
Z_LIT = 1.53

JWST_MODELS = [
    ("F090W", 0.902, 0.06, f"{BASE}/modelling_F090W_EPL_from_F277W/direct_ps_npix60_clean/pixelated_npix60_svi_with_ps/run_0/modeling_result.fits", "006_direct_ps/run_0"),
    ("F115W", 1.154, 0.06, f"{BASE}/modelling_F115W_EPL_from_F277W/direct_ps_npix60_clean/pixelated_npix60_svi_with_ps/run_1/modeling_result.fits", "006_direct_ps/run_1"),
    ("F150W", 1.501, 0.06, f"{BASE}/modelling_F150W_EPL_from_F277W/direct_ps_npix60_clean/pixelated_npix60_svi_with_ps/run_3/modeling_result.fits", "006_direct_ps/run_3"),
    ("F200W", 1.990, 0.06, f"{BASE}/modelling_F200W_EPL_from_F277W/direct_ps_npix60_clean/pixelated_npix60_svi_with_ps/run_3/modeling_result.fits", "006_direct_ps/run_3"),
    ("F277W", 2.786, 0.06, f"{BASE}/modelling_F277W_EPL/pixelated_hmc/modeling_result.fits", "F277W_EPL/pixelated_hmc"),
    ("F356W", 3.563, 0.06, f"{BASE}/modelling_F356W_EPL_from_F277W/pixelated_svi/run_3/modeling_result.fits", "from_F277W/pixelated_svi/run_3"),
    ("F410M", 4.082, 0.06, f"{BASE}/modelling_F410M_EPL_from_F277W/pixelated_svi/run_2/modeling_result.fits", "from_F277W/pixelated_svi/run_2"),
    ("F444W", 4.421, 0.06, f"{BASE}/modelling_F444W_EPL_from_F277W/pixelated_svi/run_2/modeling_result.fits", "from_F277W/pixelated_svi/run_2"),
]

FID_MAP = {
    "F606W": 4,
    "F814W": 6,
    "F090W": 363,
    "F115W": 364,
    "F150W": 365,
    "F200W": 366,
    "F277W": 375,
    "F356W": 376,
    "F410M": 383,
    "F444W": 377,
}

TEMPLATES = [
    ("fsps_12", "templates/fsps_full/tweak_fsps_QSF_12_v3.param", "EAZY FSPS-12 (COSMOS2020)"),
    ("v10", "templates/eazy_v1.0.spectra.param", "EAZY v1.0 (van der Wel+13)"),
]


def extract_band_photometry(fits_path: str, pix_scale: float) -> dict:
    """Extract total lens-light flux (uJy), AB mag, and uncertainty from modeling_result.fits."""
    with fits.open(fits_path) as hdul:
        ll = np.array(hdul["LENS_LIGHT"].data, dtype=float)
        noise = np.array(hdul["NOISE_MAP"].data, dtype=float)

    omega_pix = (pix_scale / ARCSEC_PER_RAD) ** 2
    ujy_per_mjysr = omega_pix * 1e12

    f_tot_mjysr = float(np.sum(ll))
    f_tot_ujy = f_tot_mjysr * ujy_per_mjysr
    mag_tot = float(23.900 - 2.5 * np.log10(f_tot_ujy))

    w = ll / np.sum(ll)
    n_eff = float(np.sum(ll > 0.01 * np.max(ll)))
    stat_noise_mjysr = float(np.sqrt(np.sum((w * noise) ** 2)) * n_eff)
    stat_err_ujy = stat_noise_mjysr * ujy_per_mjysr
    tot_err_ujy = float(np.sqrt(stat_err_ujy ** 2 + (0.03 * f_tot_ujy) ** 2))
    mag_err = float(2.5 / np.log(10.0) * (tot_err_ujy / f_tot_ujy))

    return {
        "flux_total_ujy": f_tot_ujy,
        "flux_err_ujy": tot_err_ujy,
        "mag_ab_total": mag_tot,
        "mag_err_total": mag_err,
    }


def write_eazy_catalog(df: pd.DataFrame, cat_path: str) -> None:
    """Write single-object 10-band EAZY catalog."""
    tab = Table()
    tab["id"] = [1]
    for _, row in df.iterrows():
        fid = FID_MAP[row["filter"]]
        tab[f"F{fid}"] = [float(row["flux_total_ujy"])]
        tab[f"E{fid}"] = [float(row["flux_err_ujy"])]
    tab.write(cat_path, format="ascii.commented_header", overwrite=True)


def run_eazy_single(cat_path: str, out_prefix: str, tpl_file: str) -> dict:
    """Run EAZY PhotoZ and return summary metrics plus zgrid and p(z)."""
    translate_file = os.path.join(EAZY_OUT_DIR, f"{out_prefix}.translate")
    with open(translate_file, "w") as f:
        for _, fid in FID_MAP.items():
            f.write(f"F{fid} F{fid}\n")
            f.write(f"E{fid} E{fid}\n")

    params = {
        "CATALOG_FILE": cat_path,
        "MAIN_OUTPUT_FILE": os.path.join(EAZY_OUT_DIR, out_prefix),
        "TEMPLATES_FILE": tpl_file,
        "Z_MIN": 0.2,
        "Z_MAX": 3.0,
        "Z_STEP": 0.005,
        "PRIOR_ABZP": 23.90,
        "PRIOR_FILTER": 365,
        "SYS_ERR": 0.03,
    }
    ez = photoz.PhotoZ(
        param_file=None,
        translate_file=translate_file,
        zeropoint_file=None,
        params=params,
        load_prior=False,
        load_products=False,
    )
    ez.fit_catalog(ez.idx, prior=False)

    zgrid = np.array(ez.zgrid, dtype=float)
    chi2_grid = np.array(ez.chi2_fit[0], dtype=float)
    min_chi2 = float(np.min(chi2_grid))
    z_min_chi2 = float(zgrid[np.argmin(chi2_grid)])

    lnp = -0.5 * (chi2_grid - min_chi2)
    pz = np.exp(lnp)
    pz /= np.trapezoid(pz, zgrid)
    cdf = np.cumsum(0.5 * (pz[:-1] + pz[1:]) * np.diff(zgrid))
    cdf = np.insert(cdf, 0, 0.0)
    cdf /= cdf[-1]

    z16 = float(np.interp(0.16, cdf, zgrid))
    z50 = float(np.interp(0.50, cdf, zgrid))
    z84 = float(np.interp(0.84, cdf, zgrid))

    err_lo = z50 - z16
    err_hi = z84 - z50
    sym_sig = 0.5 * (err_lo + err_hi)
    diff_lit = z50 - Z_LIT
    n_sig = abs(diff_lit) / sym_sig if sym_sig > 0 else np.nan
    in_1sig = (z16 <= Z_LIT <= z84)

    return {
        "z_min_chi2": z_min_chi2,
        "min_chi2": min_chi2,
        "z_median": z50,
        "z_err_lo": err_lo,
        "z_err_hi": err_hi,
        "z_16th": z16,
        "z_84th": z84,
        "diff_lit_1.53": diff_lit,
        "n_sigma_lit": n_sig,
        "in_1sigma_lit": in_1sig,
        "zgrid": zgrid,
        "pz": pz,
        "chi2_grid": chi2_grid,
    }


def main():
    os.makedirs(EAZY_OUT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(PLOT_PATH), exist_ok=True)

    old_df = pd.read_csv(OLD_CSV)
    hst_rows = old_df[old_df["filter"].isin(["F606W", "F814W"])].copy()

    new_rows = [hst_rows]
    jwst_records = []
    for filt, wave, pix_scale, fits_path, src_label in JWST_MODELS:
        res = extract_band_photometry(fits_path, pix_scale)
        jwst_records.append({
            "filter": filt,
            "instrument": "JWST_NIRCam",
            "pivot_wavelength_um": wave,
            "flux_total_ujy": round(res["flux_total_ujy"], 4),
            "flux_err_ujy": round(res["flux_err_ujy"], 4),
            "mag_ab_total": round(res["mag_ab_total"], 4),
            "mag_err_total": round(res["mag_err_total"], 4),
            "source": f"JWST NIRCam ({src_label}, {pix_scale:.2f}\"/pix)",
        })
    new_df = pd.concat([hst_rows, pd.DataFrame(jwst_records)], ignore_index=True)
    new_df.to_csv(NEW_CSV, index=False)

    # Compare photometry band by band
    cmp_df = old_df[["filter", "pivot_wavelength_um", "flux_total_ujy", "flux_err_ujy", "mag_ab_total", "mag_err_total"]].merge(
        new_df[["filter", "flux_total_ujy", "flux_err_ujy", "mag_ab_total", "mag_err_total", "source"]],
        on="filter",
        suffixes=("_old", "_new"),
    )
    cmp_df["flux_ratio_new_old"] = cmp_df["flux_total_ujy_new"] / cmp_df["flux_total_ujy_old"]
    cmp_df["flux_pct_change"] = 100.0 * (cmp_df["flux_ratio_new_old"] - 1.0)
    cmp_df["delta_mag_new_minus_old"] = cmp_df["mag_ab_total_new"] - cmp_df["mag_ab_total_old"]
    cmp_df.to_csv(PHOT_CMP_CSV, index=False)

    print("=== 10-Band Photometry Comparison (Old vs New) ===")
    print(cmp_df[["filter", "flux_total_ujy_old", "flux_total_ujy_new", "flux_pct_change", "mag_ab_total_old", "mag_ab_total_new", "delta_mag_new_minus_old"]].to_string(index=False))

    old_cat = os.path.join(EAZY_OUT_DIR, "lens_old_10bands.cat")
    new_cat = os.path.join(EAZY_OUT_DIR, "lens_new_10bands.cat")
    write_eazy_catalog(old_df, old_cat)
    write_eazy_catalog(new_df, new_cat)

    eazy_rows = []
    curves = {}
    for dataset_label, cat_path in [("old", old_cat), ("new", new_cat)]:
        for tpl_key, tpl_file, tpl_name in TEMPLATES:
            out = run_eazy_single(cat_path, f"lens_{dataset_label}_{tpl_key}", tpl_file)
            curves[(dataset_label, tpl_key)] = out
            eazy_rows.append({
                "dataset": dataset_label,
                "run_id": f"eazy_{tpl_key}",
                "model_name": tpl_name,
                "z_min_chi2": round(out["z_min_chi2"], 4),
                "min_chi2": round(out["min_chi2"], 2),
                "z_median": round(out["z_median"], 4),
                "z_err_lo": round(out["z_err_lo"], 4),
                "z_err_hi": round(out["z_err_hi"], 4),
                "z_16th": round(out["z_16th"], 4),
                "z_84th": round(out["z_84th"], 4),
                "diff_lit_1.53": round(out["diff_lit_1.53"], 4),
                "n_sigma_lit": round(out["n_sigma_lit"], 2),
                "in_1sigma_lit": out["in_1sigma_lit"],
            })

    eazy_df = pd.DataFrame(eazy_rows)
    eazy_df.to_csv(EAZY_RES_CSV, index=False)
    print("\n=== EAZY 10-Band Photo-z Comparison ===")
    print(eazy_df.to_string(index=False))

    # Plot comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)

    # Panel 1: Photometry SED
    w = cmp_df["pivot_wavelength_um"].values
    ax1.errorbar(
        w * 0.985, cmp_df["flux_total_ujy_old"], yerr=cmp_df["flux_err_ujy_old"],
        fmt="o--", color="#4c72b0", alpha=0.85, capsize=3, label="Old (0.06\" pixelated)"
    )
    ax1.errorbar(
        w * 1.015, cmp_df["flux_total_ujy_new"], yerr=cmp_df["flux_err_ujy_new"],
        fmt="s-", color="#dd5533", alpha=0.95, capsize=3, label="New (SW stage3 0.03\" + LW from_F277W 0.06\")"
    )
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"Observed Wavelength ($\mu$m)", fontsize=11)
    ax1.set_ylabel(r"Lens Galaxy Total Flux ($\mu$Jy)", fontsize=11)
    ax1.set_title("10-Band Lens Photometry (HST + JWST)", fontsize=12)
    ax1.grid(True, which="both", ls=":", alpha=0.4)
    ax1.legend(fontsize=9, loc="lower right")
    for _, r in cmp_df.iterrows():
        if r["filter"] in ["F090W", "F115W", "F150W", "F200W", "F277W", "F356W", "F410M", "F444W"]:
            ax1.annotate(
                f"{r['filter']}\n({r['flux_pct_change']:+.1f}%)",
                (r["pivot_wavelength_um"], max(r["flux_total_ujy_new"], r["flux_total_ujy_old"]) * 1.18),
                ha="center", va="bottom", fontsize=7.5, color="#333333"
            )
    ax1.set_ylim(0.04, 40.0)

    # Panel 2: P(z) posteriors
    styles = [
        ("old", "fsps_12", "#4c72b0", "--", "Old FSPS-12"),
        ("new", "fsps_12", "#dd5533", "-",  "New FSPS-12"),
        ("old", "v10",     "#55a868", ":",  "Old EAZY v1.0"),
        ("new", "v10",     "#8172b3", "-.", "New EAZY v1.0"),
    ]
    for ds, tk, col, ls, lbl in styles:
        c = curves[(ds, tk)]
        ax2.plot(
            c["zgrid"], c["pz"], color=col, ls=ls, lw=2.0,
            label=f"{lbl}: $z_{{50}}={c['z_median']:.3f}^{{+{c['z_err_hi']:.3f}}}_{{-{c['z_err_lo']:.3f}}}$ ($\\chi^2={c['min_chi2']:.1f}$)"
        )
    ax2.axvline(Z_LIT, color="black", ls="--", lw=1.4, label=f"Literature $z_{{\\rm lit}} = {Z_LIT:.2f}$")
    ax2.set_xlim(1.2, 2.0)
    ax2.set_xlabel("Redshift $z$", fontsize=11)
    ax2.set_ylabel(r"Normalized $P(z)$", fontsize=11)
    ax2.set_title("EAZY 10-Band Photo-z Posterior (Old vs New)", fontsize=12)
    ax2.grid(True, ls=":", alpha=0.4)
    ax2.legend(fontsize=8.5, loc="upper left")

    plt.tight_layout()
    plt.savefig(PLOT_PATH, bbox_inches="tight")
    print(f"\nSaved plot to {PLOT_PATH}")


if __name__ == "__main__":
    main()
