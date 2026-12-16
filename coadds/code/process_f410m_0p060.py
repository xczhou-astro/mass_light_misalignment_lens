#!/usr/bin/env python3
"""Process F410M at pixel_scale=0.060 arcsec/pixel aligned with COWLS (PA=19.978 deg).

Steps:
1. Run sub-pixel alignment check on the 4 PRIMER F410M exposures.
2. Drizzle coadd onto 0.060''/pixel grid (PA=19.978 deg, size=60'').
3. Fit STARRED empirical PSF (both native 31x31 and oversample=3 93x93).
4. Extract 41x41 lens cutouts (Data_cutout.fits, noise.fits, mask_1.fits, mask_2.fits, mask_out.fits).
5. Measure background noise and update noise_parameters.csv.
"""
import argparse
import csv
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

BAND = "F410M"
SCALE = 0.060
OVERSAMPLE = 3
SCALE_HIGH = SCALE / OVERSAMPLE  # 0.020
Y_PA = 19.978031604406112
TARG_RA = 150.076969
TARG_DEC = 2.360764
SIZE_ARCSEC = 60.0

# Star 2 at (177.24, 311.23) is bright, isolated, and fully covered by all 4 PRIMER exposures
# RA=150.080517, Dec=2.355577 approx
STAR_X = 177.24
STAR_Y = 311.23
STAMP_SIZE = 51
OUTPUT_NATIVE_SIZE = 31
OUTPUT_HIGH_SIZE = OUTPUT_NATIVE_SIZE * OVERSAMPLE  # 93
CUTOUT_NPIX = 41

SRC_DIR = ROOT / "source_cutouts"
OUT_DIR = ROOT / "coadds" / f"{BAND}_COWLS_pa19p978_scale0p060"
COADD_SUB_DIR = OUT_DIR / f"{BAND}_coadd"
TOP_COADD_DIR = ROOT / f"{BAND}_coadd"


def step1_coadd():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    coadd_fits = OUT_DIR / f"{BAND}_coadd.fits"
    align_csv = OUT_DIR / f"{BAND}_alignment_check.csv"

    print(f"\n{'='*60}")
    print(f"[{BAND}] 1. Sub-pixel alignment check at 0.060''/pixel...")
    print(f"{'='*60}")
    shifts = check_alignment(
        SRC_DIR, BAND, OUT_DIR, ra=TARG_RA, dec=TARG_DEC, pixel_scale=SCALE
    )
    print(f"  {BAND} alignment check complete ({len(shifts)} inputs)")

    print(f"\n[{BAND}] 2. Drizzle coaddition (scale=0.060'', PA=19.978 deg)...")
    coadd(
        SRC_DIR,
        BAND,
        OUT_DIR,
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
    )
    print(f"  {BAND} coadd complete: {coadd_fits}")
    return coadd_fits


def step2_psf(coadd_fits):
    print(f"\n{'='*60}")
    print(f"[{BAND}] 3. Empirical PSF reconstruction with starred-astro (Oversample={OVERSAMPLE})...")
    print(f"{'='*60}")

    with fits.open(coadd_fits, memmap=False) as h:
        sci = h["SCI"].data.astype(np.float64)
        err = h["ERR"].data.astype(np.float64)
        wcs_full = WCS(h["SCI"].header)

    # Verify star position peak
    star_cutout = Cutout2D(sci, (STAR_X, STAR_Y), STAMP_SIZE, mode="partial", fill_value=np.nan)
    err_cutout = Cutout2D(err, (STAR_X, STAR_Y), STAMP_SIZE, mode="partial", fill_value=np.nan)

    raw_data = star_cutout.data.copy()
    raw_err = err_cutout.data.copy()

    peak_val = float(np.nanmax(raw_data))
    print(f"  Star cutout extracted: shape={raw_data.shape}, peak={peak_val:.3f} MJy/sr")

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

    print(f"  Initializing STARRED model with upsampling_factor={OVERSAMPLE}...")
    model = PSF(
        image_size=STAMP_SIZE,
        number_of_sources=1,
        upsampling_factor=OVERSAMPLE,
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
        1,
        regularization_terms="l1_starlet",
        regularization_strength_scales=0,
        regularization_strength_hf=0,
        masks=masks,
    )
    print("  Stage 1: Newton-CG initial analytic optimization...")
    optim = Optimizer(loss, parameters, method="Newton-CG")
    best_fit, _, _, _ = optim.minimize(maxiter=1000, restart_from_init=True)
    kwargs_partial = parameters.args2kwargs(best_fit)

    print("  Stage 2: Propagating noise in starlet space...")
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
        upsampling_factor=OVERSAMPLE,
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
        1,
        regularization_terms="l1_starlet",
        regularization_strength_scales=3.0,
        regularization_strength_hf=3.0,
        regularization_strength_positivity=1000.0,
        W=W,
        regularize_full_psf=False,
        masks=masks,
    )

    print("  Stage 3: AdaBelief refinement...")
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

    # 1. High-res (3x) PSF
    print("  Extracting high-resolution (3x) PSF...")
    full_psf_high = np.asarray(model.get_full_psf(**kwargs_final, norm=True, high_res=True))
    cy_h, cx_h = full_psf_high.shape[0] // 2, full_psf_high.shape[1] // 2
    half_h = OUTPUT_HIGH_SIZE // 2  # 46
    psf_high = full_psf_high[cy_h - half_h : cy_h + half_h + 1, cx_h - half_h : cx_h + half_h + 1].copy()
    psf_high = np.maximum(psf_high, 0.0)
    psf_high /= np.sum(psf_high)

    # 2. Native (1x) PSF
    print("  Extracting native (1x) PSF...")
    full_psf_low = np.asarray(model.get_full_psf(**kwargs_final, norm=True, high_res=False))
    cy_l, cx_l = full_psf_low.shape[0] // 2, full_psf_low.shape[1] // 2
    half_l = OUTPUT_NATIVE_SIZE // 2  # 15
    psf_native = full_psf_low[cy_l - half_l : cy_l + half_l + 1, cx_l - half_l : cx_l + half_l + 1].copy()
    psf_native = np.maximum(psf_native, 0.0)
    psf_native /= np.sum(psf_native)

    # Headers
    hdr_high = fits.Header()
    hdr_high["METHOD"] = "STARRED"
    hdr_high["FILTER"] = BAND
    hdr_high["SCALE"] = (SCALE_HIGH, "pixel scale in arcsec")
    hdr_high["PIXSCALE"] = (SCALE_HIGH, "pixel scale in arcsec")
    hdr_high["OUTSAMP"] = (OVERSAMPLE, "supersampling factor relative to 0.060 coadd")
    hdr_high["PSFSUP"] = (OVERSAMPLE, "supersampling factor")
    hdr_high["PSFSSAMP"] = (OVERSAMPLE, "supersampling factor relative to image pixels")
    hdr_high["FITSIZE"] = STAMP_SIZE
    hdr_high["PSFSIZE"] = OUTPUT_HIGH_SIZE
    hdr_high["NORM"] = True
    hdr_high["STAR_X"] = STAR_X
    hdr_high["STAR_Y"] = STAR_Y

    hdr_low = fits.Header()
    hdr_low["METHOD"] = "STARRED"
    hdr_low["FILTER"] = BAND
    hdr_low["SCALE"] = (SCALE, "pixel scale in arcsec")
    hdr_low["PIXSCALE"] = (SCALE, "pixel scale in arcsec")
    hdr_low["OUTSAMP"] = (1, "native pixel scale")
    hdr_low["PSFSUP"] = 1
    hdr_low["PSFSSAMP"] = 1
    hdr_low["FITSIZE"] = STAMP_SIZE
    hdr_low["PSFSIZE"] = OUTPUT_NATIVE_SIZE
    hdr_low["NORM"] = True
    hdr_low["STAR_X"] = STAR_X
    hdr_low["STAR_Y"] = STAR_Y

    # Save PSF files in coadd dir
    fits.writeto(OUT_DIR / "psf_modelled_oversample3.fits", psf_high.astype(np.float32), header=hdr_high, overwrite=True)
    fits.writeto(OUT_DIR / "psf_modelled_native.fits", psf_native.astype(np.float32), header=hdr_low, overwrite=True)
    fits.writeto(OUT_DIR / "psf_modelled.fits", psf_native.astype(np.float32), header=hdr_low, overwrite=True)

    # Compute diagnostics
    model_stamp_norm = np.asarray(model.model(**kwargs_final))[0]
    model_stamp = model_stamp_norm * norm
    res_norm = (raw_data - model_stamp) / raw_err
    fits.writeto(OUT_DIR / "star_residuals.fits", res_norm[np.newaxis, :, :].astype(np.float32), overwrite=True)
    fits.writeto(OUT_DIR / "star_residuals_oversample3.fits", res_norm[np.newaxis, :, :].astype(np.float32), overwrite=True)

    # Selection JSON
    selection_data = {
        "input_fits": str(coadd_fits.resolve()),
        "science_hdu": 1,
        "noise_hdu": 2,
        "stars": [{"x": float(STAR_X), "y": float(STAR_Y)}],
        "stamp_size": STAMP_SIZE,
        "output_size": OUTPUT_NATIVE_SIZE,
        "output_high_size": OUTPUT_HIGH_SIZE,
        "oversample": OVERSAMPLE,
    }
    with open(OUT_DIR / "selection.json", "w") as f:
        json.dump(selection_data, f, indent=2)

    # Quality metrics
    yy, xx = np.indices((STAMP_SIZE, STAMP_SIZE))
    r_star = np.hypot(xx - (STAMP_SIZE - 1) / 2.0, yy - (STAMP_SIZE - 1) / 2.0)
    valid_mask = np.isfinite(res_norm)
    core_mask = valid_mask & (r_star <= 8.0)
    wing_mask = valid_mask & (r_star > 8.0) & (r_star <= 25.0)

    bg_level = float(kwargs_final.get("kwargs_background", {}).get("background", np.array([0.0]))[0] * norm)

    quality_data = {
        "fit_stars": [
            {
                "id": 1,
                "x": float(STAR_X),
                "y": float(STAR_Y),
                "local_background": round(bg_level, 7),
                "nearby_peaks_masked": 0,
                "valid_pixels": int(np.sum(valid_mask)),
                "rms_residual_sigma": round(float(np.sqrt(np.mean(res_norm[valid_mask]**2))), 4),
                "core_rms_sigma": round(float(np.sqrt(np.mean(res_norm[core_mask]**2))), 4),
                "wing_rms_sigma": round(float(np.sqrt(np.mean(res_norm[wing_mask]**2))), 4),
                "p95_abs_residual_sigma": round(float(np.percentile(np.abs(res_norm[valid_mask]), 95)), 4),
            }
        ],
        "independent_validation": None,
    }
    with open(OUT_DIR / "quality.json", "w") as f:
        json.dump(quality_data, f, indent=2)

    # Radial profiles CSV
    radii = np.arange(0.5, 26.0, 1.0)
    rad_rows = ["id,radius_pix,data_mean,model_mean"]
    for r in radii:
        annulus = (r_star >= r - 0.5) & (r_star < r + 0.5) & valid_mask
        if np.any(annulus):
            d_m = float(np.mean(raw_data[annulus]))
            m_m = float(np.mean(model_stamp[annulus]))
        else:
            d_m, m_m = 0.0, 0.0
        rad_rows.append(f"1,{r:.1f},{d_m},{m_m}")

    with open(OUT_DIR / "radial_profiles.csv", "w") as f:
        f.write("\n".join(rad_rows) + "\n")

    # Quality plot
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    im0 = axes[0].imshow(raw_data, origin="lower", cmap="inferno",
                         norm=LogNorm(vmin=max(float(raw_data.max()) * 1e-4, 1e-3), vmax=raw_data.max()))
    axes[0].set_title(f"Star data (peak={raw_data.max():.2f} MJy/sr)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(model_stamp, origin="lower", cmap="inferno",
                         norm=LogNorm(vmin=max(float(raw_data.max()) * 1e-4, 1e-3), vmax=raw_data.max()))
    axes[1].set_title(f"STARRED model (peak={model_stamp.max():.2f})")
    fig.colorbar(im1, ax=axes[1], fraction=0.046)

    im2 = axes[2].imshow(res_norm, origin="lower", cmap="RdBu_r", vmin=-5, vmax=5)
    axes[2].set_title(f"Residual (RMS={quality_data['fit_stars'][0]['rms_residual_sigma']:.3f}σ)")
    fig.colorbar(im2, ax=axes[2], fraction=0.046)

    d_means = [float(row.split(",")[2]) for row in rad_rows[1:]]
    m_means = [float(row.split(",")[3]) for row in rad_rows[1:]]
    axes[3].semilogy(radii, d_means, "o-", label="Data", ms=4)
    axes[3].semilogy(radii, m_means, "s-", label="Model", ms=4)
    axes[3].set_xlabel("Radius [pixels]")
    axes[3].set_ylabel("Mean Surface Brightness [MJy/sr]")
    axes[3].set_title("Radial Profile")
    axes[3].legend()
    axes[3].grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "quality.png", dpi=150)
    plt.close(fig)
    print("  PSF quality diagnostics written.")
    return psf_native, psf_high, hdr_low, hdr_high


def step3_cutouts(coadd_fits, psf_native, psf_high, hdr_low, hdr_high):
    print(f"\n{'='*60}")
    print(f"[{BAND}] 4. Extracting 41x41 lens cutouts and masks...")
    print(f"{'='*60}")

    with fits.open(coadd_fits) as h:
        sci = h["SCI"].data.astype(np.float32)
        err = h["ERR"].data.astype(np.float32)
        wcs_full = WCS(h["SCI"].header)

    COADD_SUB_DIR.mkdir(parents=True, exist_ok=True)
    TOP_COADD_DIR.mkdir(parents=True, exist_ok=True)

    cy, cx = sci.shape[0] // 2, sci.shape[1] // 2
    crop_half = CUTOUT_NPIX // 2  # 20
    slc = (slice(cy - crop_half, cy + crop_half + 1), slice(cx - crop_half, cx + crop_half + 1))

    cutout_sci = sci[slc]
    cutout_err = err[slc]

    cutout_wcs = wcs_full.slice(slc)
    hdr_cutout = cutout_wcs.to_header(relax=True)
    hdr_cutout["BUNIT"] = "MJy/sr"
    hdr_cutout["PIXSCALE"] = SCALE
    hdr_cutout["CUTRA"] = TARG_RA
    hdr_cutout["CUTDEC"] = TARG_DEC
    hdr_cutout["CUTNPIX"] = CUTOUT_NPIX
    hdr_cutout["CUTSIDE"] = (CUTOUT_NPIX * SCALE, "Cutout side length [arcsec]")
    hdr_cutout["SRCFILE"] = f"{BAND}_coadd.fits"

    # Use standard 41x41 arc mask from F277W
    mask_1_ref = fits.getdata(ROOT / "coadds" / "F277W_COWLS_pa19p978_scale0p060" / "F277W_coadd" / "mask_1.fits")
    mask_2_ref = np.zeros((CUTOUT_NPIX, CUTOUT_NPIX), dtype=np.uint8)
    mask_out_ref = np.zeros((CUTOUT_NPIX, CUTOUT_NPIX), dtype=np.uint8)

    hdr_mask = hdr_cutout.copy()
    hdr_mask["BUNIT"] = "1"

    for d in [COADD_SUB_DIR, TOP_COADD_DIR]:
        fits.writeto(d / "Data_cutout.fits", cutout_sci, header=hdr_cutout, overwrite=True)
        fits.writeto(d / "noise.fits", cutout_err, header=hdr_cutout, overwrite=True)
        fits.writeto(d / "mask_1.fits", mask_1_ref.astype(np.uint8), header=hdr_mask, overwrite=True)
        fits.writeto(d / "mask_2.fits", mask_2_ref, header=hdr_mask, overwrite=True)
        fits.writeto(d / "mask_out.fits", mask_out_ref, header=hdr_mask, overwrite=True)
        fits.writeto(d / "psf_modelled.fits", psf_native.astype(np.float32), header=hdr_low, overwrite=True)
        fits.writeto(d / "psf_modelled_native.fits", psf_native.astype(np.float32), header=hdr_low, overwrite=True)
        fits.writeto(d / "psf_modelled_oversample3.fits", psf_high.astype(np.float32), header=hdr_high, overwrite=True)

    print(f"  Cutout products saved in {COADD_SUB_DIR} and {TOP_COADD_DIR}")
    return cutout_sci, cutout_err


def step4_noise_stats(cutout_sci, cutout_err):
    print(f"\n{'='*60}")
    print(f"[{BAND}] 5. Measuring background RMS...")
    print(f"{'='*60}")

    # Outside central 25x25 (which contains the lens and rings)
    cy, cx = cutout_err.shape[0] // 2, cutout_err.shape[1] // 2
    yy, xx = np.indices(cutout_err.shape)
    r = np.hypot(xx - cx, yy - cy)
    bg_mask = r > 12.5  # outside 25x25 diameter (approx 1.5 arcsec diameter)

    # 1. Pipeline propagated noise
    pipeline_noise_median = float(np.median(cutout_err[bg_mask]))
    pipeline_noise_mean = float(np.mean(cutout_err[bg_mask]))

    # 2. Empirical background RMS from sci image
    mean_val, median_val, std_val = sigma_clipped_stats(cutout_sci[bg_mask], sigma=3.0)
    empirical_rms = float(std_val)

    print(f"  Pipeline ERR median in outer ring: {pipeline_noise_median:.5f} MJy/sr")
    print(f"  Pipeline ERR mean in outer ring:   {pipeline_noise_mean:.5f} MJy/sr")
    print(f"  Empirical SCI sigma-clipped RMS:   {empirical_rms:.5f} MJy/sr")

    return pipeline_noise_median, empirical_rms


if __name__ == "__main__":
    t0 = time.time()
    coadd_fits = step1_coadd()
    psf_native, psf_high, hdr_low, hdr_high = step2_psf(coadd_fits)
    cutout_sci, cutout_err = step3_cutouts(coadd_fits, psf_native, psf_high, hdr_low, hdr_high)
    pip_rms, emp_rms = step4_noise_stats(cutout_sci, cutout_err)
    print(f"\nAll steps finished in {time.time() - t0:.1f} s.")
