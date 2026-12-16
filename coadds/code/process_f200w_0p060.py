#!/usr/bin/env python3
"""Reprocess F200W at pixel_scale=0.06 arcsec/pixel aligned with COWLS (PA=19.978 deg).

Outputs:
1. coadds/F200W_COWLS_pa19p978_scale0p060/
     - F200W_coadd.fits (1001x1001, scale=0.06, y_pa=19.978031604406112)
     - F200W_alignment_check.csv
     - F200W_inputs.csv
     - F200W_summary.json
     - F200W_preview.png
     - psf_modelled.fits (31x31, scale=0.06, normalized to sum=1.0)
     - star_residuals.fits
     - quality.json, quality.png, radial_profiles.csv, selection.json
     - F200W_coadd/
         - Data_cutout.fits (41x41, scale=0.06, MJy/sr)
         - noise.fits (41x41, scale=0.06, MJy/sr)
         - mask_1.fits (41x41, from F277W_coadd/mask_1.fits)
         - mask_2.fits (41x41, zeros)
         - mask_out.fits (41x41, zeros)
         - psf_modelled.fits (31x31)
2. F200W_coadd_resampled/ (modeling inputs requested by user)
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.stats import sigma_clipped_stats
from astropy.wcs import WCS

os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")
import jax
jax.config.update("jax_enable_x64", True)

ROOT = Path("/Users/xczhou/Desktop/modelling/jwst_spring")
sys.path.insert(0, str(ROOT))

from check_coadd_alignment import check_alignment
from coadd_cutouts import coadd

from starred.psf.psf import PSF
from starred.psf.loss import Loss
from starred.optim.optimization import Optimizer
from starred.psf.parameters import ParametersPSF
from starred.utils.noise_utils import propagate_noise

SRC_DIR = ROOT / "source_cutouts"
# Exclude jw02321002006 NRCB4 exposures that carry a ~+0.025 MJy/sr bottom-half artifact
DEFAULT_EXCLUDES = {
    "F200W": ("jw02321002006",),
}

SCALE = 0.06
Y_PA = 19.978031604406112
TARG_RA = 150.076969
TARG_DEC = 2.360764
SIZE_ARCSEC = 60.0

# Reference Star 1 at RA=150.083025, Dec=2.354977
STAR_RA = 150.083025
STAR_DEC = 2.354977
STAMP_SIZE = 51
OUTPUT_PSF_SIZE = 31
CUTOUT_NPIX = 41  # 41 * 0.06 = 2.46", matching F277W/F356W/F444W


def process_band(band, exclude_patterns=None):
    t_start = time.time()
    out_dir = ROOT / "coadds" / f"{band}_COWLS_pa19p978_scale0p060"
    out_dir.mkdir(parents=True, exist_ok=True)
    coadd_fits = out_dir / f"{band}_coadd.fits"
    align_csv = out_dir / f"{band}_alignment_check.csv"

    print(f"\n{'='*60}")
    print(f"[{band}] 1. Sub-pixel alignment check at 0.06''/pixel...")
    print(f"{'='*60}")
    shifts = check_alignment(
        SRC_DIR, band, out_dir, ra=TARG_RA, dec=TARG_DEC, pixel_scale=SCALE,
        exclude_patterns=exclude_patterns,
    )
    print(f"  {band} alignment check complete ({len(shifts)} inputs)")

    print(f"\n[{band}] 2. Drizzle coaddition (scale=0.06'', PA=19.978 deg, excluding {exclude_patterns})...")
    coadd(
        SRC_DIR,
        band,
        out_dir,
        ra=TARG_RA,
        dec=TARG_DEC,
        size_arcsec=SIZE_ARCSEC,
        pixel_scale=SCALE,
        pixfrac=0.8,
        dq_exclude=513,
        overwrite=True,
        preview=True,
        y_pa_deg=Y_PA,
        subtract_background=True,
        bg_annulus=(3.0, 8.0),
        align=True,
        alignment_file=align_csv,
        exclude_patterns=exclude_patterns,
    )
    print(f"  {band} coadd complete: {coadd_fits}")

    print(f"\n[{band}] 3. Empirical PSF reconstruction with starred-astro at 0.06''/pixel...")
    with fits.open(coadd_fits, memmap=False) as h:
        sci = h["SCI"].data.astype(np.float64)
        err = h["ERR"].data.astype(np.float64)
        var_p = h["VAR_POISSON"].data.astype(np.float64)
        nexp = h["NEXP"].data
        wcs_full = WCS(h["SCI"].header)

    star_x, star_y = wcs_full.world_to_pixel_values(STAR_RA, STAR_DEC)
    star_x, star_y = float(star_x), float(star_y)
    print(f"  Star 1 position: x={star_x:.2f}, y={star_y:.2f}")

    star_cutout = Cutout2D(sci, (star_x, star_y), STAMP_SIZE, mode="partial", fill_value=np.nan)
    err_cutout = Cutout2D(err, (star_x, star_y), STAMP_SIZE, mode="partial", fill_value=np.nan)

    raw_data = star_cutout.data.copy()
    raw_err = err_cutout.data.copy()

    data = raw_data[np.newaxis, :, :].copy()
    sigma_2 = (raw_err**2)[np.newaxis, :, :].copy()

    masks = np.ones_like(data, dtype=bool)
    bad = np.isnan(data) | np.isinf(data) | np.isnan(sigma_2) | np.isinf(sigma_2) | (sigma_2 <= 0)
    masks[bad] = False
    data[bad] = 0.0
    sigma_2[bad] = 1e6

    norm = data[0].max() / 100.0
    data /= norm
    sigma_2 /= norm**2

    subsampling = 4
    N = 1
    model = PSF(
        image_size=STAMP_SIZE,
        number_of_sources=N,
        upsampling_factor=subsampling,
        convolution_method="scipy",
        include_moffat=True,
        elliptical_moffat=True,
    )

    kwargs_init, kwargs_fixed, kwargs_up, kwargs_down = model.smart_guess(data, fixed_background=True)
    kwargs_init["kwargs_gaussian"]["x0"] = np.array([0.0])
    kwargs_init["kwargs_gaussian"]["y0"] = np.array([0.0])

    parameters = ParametersPSF(kwargs_init, kwargs_fixed, kwargs_up=kwargs_up, kwargs_down=kwargs_down)
    loss = Loss(
        data,
        model,
        parameters,
        sigma_2,
        N,
        regularization_terms="l1_starlet",
        regularization_strength_scales=0,
        regularization_strength_hf=0,
        masks=masks,
    )
    optim = Optimizer(loss, parameters, method="Newton-CG")
    best_fit, _, _, _ = optim.minimize(maxiter=1000, restart_from_init=True)
    kwargs_partial = parameters.args2kwargs(best_fit)

    print("  Propagating noise in starlet space...")
    W = propagate_noise(
        model,
        np.sqrt(sigma_2),
        kwargs_partial,
        masks=masks,
        wavelet_type_list=["starlet"],
        method="MC",
        num_samples=500,
        seed=1,
        likelihood_type="chi2",
        verbose=False,
        upsampling_factor=subsampling,
    )[0]

    kwargs_moffat_fixed = {"C": kwargs_partial["kwargs_moffat"]["C"]}
    kwargs_fixed = {
        "kwargs_moffat": kwargs_moffat_fixed,
        "kwargs_gaussian": {},
        "kwargs_background": {},
        "kwargs_distortion": kwargs_partial["kwargs_distortion"],
    }
    parameters = ParametersPSF(kwargs_partial, kwargs_fixed, kwargs_up, kwargs_down)
    loss = Loss(
        data,
        model,
        parameters,
        sigma_2,
        N,
        regularization_terms="l1_starlet",
        regularization_strength_scales=3.0,
        regularization_strength_hf=3.0,
        regularization_strength_positivity=1000.0,
        W=W,
        regularize_full_psf=False,
        masks=masks,
    )

    optim = Optimizer(loss, parameters, method="adabelief")
    best_fit, _, _, _ = optim.minimize(
        max_iterations=3000,
        init_learning_rate=1e-2,
        schedule_learning_rate=True,
        restart_from_init=False,
        stop_at_loss_increase=False,
        progress_bar=False,
    )
    kwargs_final = parameters.args2kwargs(best_fit)

    final_psf_low = np.asarray(model.get_full_psf(**kwargs_final, norm=True, high_res=False))
    cy_psf, cx_psf = final_psf_low.shape[0] // 2, final_psf_low.shape[1] // 2
    half_out = OUTPUT_PSF_SIZE // 2
    psf_31 = final_psf_low[
        cy_psf - half_out : cy_psf + half_out + 1,
        cx_psf - half_out : cx_psf + half_out + 1,
    ].copy()
    psf_31 = np.maximum(psf_31, 0.0)
    psf_31 /= np.sum(psf_31)

    out_psf_path = out_dir / "psf_modelled.fits"
    hdr_psf = fits.Header()
    hdr_psf["METHOD"] = "STARRED"
    hdr_psf["NSTARS"] = 1
    hdr_psf["FITSIZE"] = STAMP_SIZE
    hdr_psf["PSFSIZE"] = OUTPUT_PSF_SIZE
    hdr_psf["OUTSAMP"] = 1
    hdr_psf["SCALE"] = SCALE
    hdr_psf["FILTER"] = band
    hdr_psf["STAR_RA"] = STAR_RA
    hdr_psf["STAR_DEC"] = STAR_DEC
    hdr_psf["NORM"] = True
    fits.writeto(out_psf_path, psf_31.astype(np.float32), header=hdr_psf, overwrite=True)
    print(f"  Saved PSF: shape={psf_31.shape}, peak={psf_31.max():.4f}, sum={psf_31.sum():.6f}")

    # Residuals & diagnostics
    model_stamp_norm = np.asarray(model.model(**kwargs_final))[0]
    model_stamp = model_stamp_norm * norm
    res_norm = (raw_data - model_stamp) / raw_err
    fits.writeto(out_dir / "star_residuals.fits", res_norm[np.newaxis, :, :].astype(np.float32), overwrite=True)

    selection_data = {
        "input_fits": str(coadd_fits.resolve()),
        "science_hdu": 1,
        "noise_hdu": 2,
        "stars": [{"x": float(star_x), "y": float(star_y)}],
        "stamp_size": STAMP_SIZE,
        "output_size": OUTPUT_PSF_SIZE,
    }
    with open(out_dir / "selection.json", "w") as f:
        json.dump(selection_data, f, indent=2)

    yy, xx = np.indices((STAMP_SIZE, STAMP_SIZE))
    r_star = np.hypot(xx - (STAMP_SIZE - 1) / 2.0, yy - (STAMP_SIZE - 1) / 2.0)
    valid_mask = np.isfinite(res_norm) & masks[0]
    core_mask = valid_mask & (r_star <= 8.0)
    wing_mask = valid_mask & (r_star > 8.0) & (r_star <= 25.0)
    bg_level = float(kwargs_final.get("kwargs_background", {}).get("background", np.array([0.0]))[0] * norm)

    quality_data = {
        "fit_stars": [
            {
                "id": 1,
                "x": float(star_x),
                "y": float(star_y),
                "local_background": round(bg_level, 7),
                "valid_pixels": int(np.sum(valid_mask)),
                "rms_residual_sigma": round(float(np.sqrt(np.mean(res_norm[valid_mask] ** 2))), 4),
                "core_rms_sigma": round(float(np.sqrt(np.mean(res_norm[core_mask] ** 2))), 4),
                "wing_rms_sigma": round(float(np.sqrt(np.mean(res_norm[wing_mask] ** 2))), 4),
                "p95_abs_residual_sigma": round(float(np.percentile(np.abs(res_norm[valid_mask]), 95)), 4),
            }
        ],
        "independent_validation": None,
    }
    with open(out_dir / "quality.json", "w") as f:
        json.dump(quality_data, f, indent=2)
    print(f"  PSF quality: {quality_data['fit_stars'][0]}")

    radii = np.arange(0.5, 26.0, 1.0)
    rad_rows = ["id,radius_pix,data_mean,model_mean"]
    for r in radii:
        ann = (r_star >= r - 0.5) & (r_star < r + 0.5) & valid_mask
        d_m = float(np.mean(raw_data[ann])) if np.any(ann) else 0.0
        m_m = float(np.mean(model_stamp[ann])) if np.any(ann) else 0.0
        rad_rows.append(f"1,{r:.1f},{d_m},{m_m}")
    with open(out_dir / "radial_profiles.csv", "w") as f:
        f.write("\n".join(rad_rows) + "\n")

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    vmax_plot = float(np.nanmax(raw_data))
    vmin_plot = max(vmax_plot * 1e-4, 1e-3)
    im0 = axes[0].imshow(raw_data, origin="lower", cmap="inferno", norm=LogNorm(vmin=vmin_plot, vmax=vmax_plot))
    axes[0].set_title(f"Star data (peak={vmax_plot:.1f} MJy/sr)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(model_stamp, origin="lower", cmap="inferno", norm=LogNorm(vmin=vmin_plot, vmax=vmax_plot))
    axes[1].set_title(f"STARRED model (peak={model_stamp.max():.1f})")
    fig.colorbar(im1, ax=axes[1], fraction=0.046)

    im2 = axes[2].imshow(res_norm, origin="lower", cmap="RdBu_r", vmin=-5, vmax=5)
    axes[2].set_title(f"Norm. Residual (RMS={quality_data['fit_stars'][0]['rms_residual_sigma']:.3f}σ)")
    fig.colorbar(im2, ax=axes[2], fraction=0.046)

    d_means = [float(row.split(",")[2]) for row in rad_rows[1:]]
    m_means = [float(row.split(",")[3]) for row in rad_rows[1:]]
    axes[3].semilogy(radii, d_means, "o-", label="Data", ms=4)
    axes[3].semilogy(radii, m_means, "s-", label="Model", ms=4)
    axes[3].set_xlabel("Radius [pixels]")
    axes[3].set_ylabel("Mean Flux [MJy/sr]")
    axes[3].set_title("Radial Profile")
    axes[3].legend()
    axes[3].grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / "quality.png", dpi=150)
    plt.close(fig)

    print(f"\n[{band}] 4. Extracting 41x41 cutouts for lens modelling...")
    cy_cut, cx_cut = sci.shape[0] // 2, sci.shape[1] // 2
    r_cut = CUTOUT_NPIX // 2  # 20
    slc = (slice(cy_cut - r_cut, cy_cut + r_cut + 1), slice(cx_cut - r_cut, cx_cut + r_cut + 1))

    cutout_sci = sci[slc].astype(np.float32)
    cutout_err = err[slc].astype(np.float32)

    cutout_wcs = wcs_full.slice(slc)
    # Verify exact WCS alignment with F277W 41x41 cutout
    with fits.open(ROOT / "F277W_coadd/Data_cutout.fits") as h_ref:
        wcs_ref = WCS(h_ref[0].header)
    ref_ra, ref_dec = wcs_ref.pixel_to_world_values([0, 20, 40], [0, 20, 40])
    new_ra, new_dec = cutout_wcs.pixel_to_world_values([0, 20, 40], [0, 20, 40])
    max_wcs_diff_arcsec = float(np.max(np.hypot(np.array(ref_ra) - np.array(new_ra), np.array(ref_dec) - np.array(new_dec))) * 3600.0)
    print(f"  Max WCS coordinate diff vs F277W 41x41 grid: {max_wcs_diff_arcsec:.3e} arcsec")

    hdr_cutout = cutout_wcs.to_header(relax=True)
    hdr_cutout["BUNIT"] = "MJy/sr"
    hdr_cutout["PIXSCALE"] = SCALE
    hdr_cutout["CUTRA"] = TARG_RA
    hdr_cutout["CUTDEC"] = TARG_DEC
    hdr_cutout["CUTNPIX"] = CUTOUT_NPIX
    hdr_cutout["CUTSIDE"] = (CUTOUT_NPIX * SCALE, "Cutout side length [arcsec]")
    hdr_cutout["SRCFILE"] = f"{band}_coadd.fits"
    hdr_cutout["FILTER"] = band
    hdr_cutout["TELESCOP"] = "JWST"
    hdr_cutout["INSTRUME"] = "NIRCAM"
    hdr_cutout["YPA"] = Y_PA

    mask_1_ref = fits.getdata(ROOT / "F277W_coadd/mask_1.fits").astype(np.uint8)
    mask_2_ref = np.zeros((CUTOUT_NPIX, CUTOUT_NPIX), dtype=np.uint8)
    mask_out_ref = np.zeros((CUTOUT_NPIX, CUTOUT_NPIX), dtype=np.uint8)

    hdr_mask = hdr_cutout.copy()
    hdr_mask["BUNIT"] = "1"

    coadd_sub_dir = out_dir / f"{band}_coadd"
    resampled_dir = ROOT / f"{band}_coadd_resampled"
    for d in [coadd_sub_dir, resampled_dir]:
        d.mkdir(parents=True, exist_ok=True)
        fits.writeto(d / "Data_cutout.fits", cutout_sci, header=hdr_cutout, overwrite=True)
        fits.writeto(d / "noise.fits", cutout_err, header=hdr_cutout, overwrite=True)
        fits.writeto(d / "mask_1.fits", mask_1_ref, header=hdr_mask, overwrite=True)
        fits.writeto(d / "mask_2.fits", mask_2_ref, header=hdr_mask, overwrite=True)
        fits.writeto(d / "mask_out.fits", mask_out_ref, header=hdr_mask, overwrite=True)
        fits.writeto(d / "psf_modelled.fits", psf_31.astype(np.float32), header=hdr_psf, overwrite=True)

    # Measure noise stats on the 0.06" coadd
    corners_sci = np.concatenate([
        cutout_sci[:6, :6].ravel(),
        cutout_sci[-6:, :6].ravel(),
        cutout_sci[:6, -6:].ravel(),
        cutout_sci[-6:, -6:].ravel(),
    ])
    corners_err = np.concatenate([
        cutout_err[:6, :6].ravel(),
        cutout_err[-6:, :6].ravel(),
        cutout_err[:6, -6:].ravel(),
        cutout_err[-6:, -6:].ravel(),
    ])
    sky_sci = sci[200:400, 200:400]
    sky_err = err[200:400, 200:400]
    _, _, sky_std = sigma_clipped_stats(sky_sci, sigma=3.0)

    # Empirical Poisson slope in central max-coverage region
    c_sci_full = sci[cy_cut - 20 : cy_cut + 21, cx_cut - 20 : cx_cut + 21]
    c_vp_full = var_p[cy_cut - 20 : cy_cut + 21, cx_cut - 20 : cx_cut + 21]
    c_nexp = nexp[cy_cut - 20 : cy_cut + 21, cx_cut - 20 : cx_cut + 21]
    max_nexp = int(np.max(c_nexp))
    m_fit = (c_nexp == max_nexp) & np.isfinite(c_sci_full) & np.isfinite(c_vp_full)
    slope, intercept = np.polyfit(c_sci_full[m_fit], c_vp_full[m_fit], 1)

    print(f"\n[{band}] 5. Noise & Poisson summary at 0.06''/pixel:")
    print(f"  Cutout corners ERR median: {np.nanmedian(corners_err):.6f} MJy/sr")
    print(f"  Cutout corners SCI std:    {np.nanstd(corners_sci):.6f} MJy/sr")
    print(f"  Wide sky ERR median:       {np.nanmedian(sky_err):.6f} MJy/sr")
    print(f"  Wide sky SCI std:          {sky_std:.6f} MJy/sr")
    print(f"  Empirical 1/slope (K_obs): {1.0/slope:.2f} (intercept={intercept:.7f})")

    dt = time.time() - t_start
    print(f"\n[DONE {band} in {dt:.1f}s] Products saved to {resampled_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bands", nargs="+", default=["F200W"], help="Short bands to resample to 0.06''/pixel")
    args = parser.parse_args()
    for band in args.bands:
        process_band(band, exclude_patterns=DEFAULT_EXCLUDES.get(band))


if __name__ == "__main__":
    main()

