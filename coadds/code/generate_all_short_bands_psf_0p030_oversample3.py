#!/usr/bin/env python3
"""Generate oversample = 3 empirical PSFs for all JWST NIRCam short bands:
F090W, F115W, F150W, F200W (scale 0.030''/pixel coadds).

Outputs for each band:
1. jwst_spring/coadds/{band}_COWLS_pa19p978_scale0p030/
   - psf_modelled_oversample3.fits (93x93, scale=0.010'', oversample=3, sum=1.0)
   - psf_modelled_native.fits (31x31, scale=0.030'', oversample=1, sum=1.0)
   - psf_modelled.fits (31x31, scale=0.030'', oversample=1, sum=1.0)
   - star_residuals_oversample3.fits (51x51 normalized residual stamp)
   - quality.json (updated quality statistics for oversample=3 fit)
   - quality.png (diagnostic figure)
   - selection.json
   - radial_profiles.csv
2. jwst_spring/coadds/{band}_COWLS_pa19p978_scale0p030/{band}_coadd/
   - psf_modelled_oversample3.fits
   - psf_modelled_native.fits
   - psf_modelled.fits
3. jwst_spring/{band}_coadd/
   - psf_modelled_oversample3.fits
   - psf_modelled_native.fits
   - psf_modelled.fits
4. jwst_spring/F090_coadd -> symlink to F090W_coadd
"""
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
from astropy.wcs import WCS

os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")
import jax
jax.config.update("jax_enable_x64", True)

from starred.psf.psf import PSF
from starred.psf.loss import Loss
from starred.optim.optimization import Optimizer
from starred.psf.parameters import ParametersPSF
from starred.utils.noise_utils import propagate_noise

ROOT = Path("/Users/xczhou/Desktop/modelling/jwst_spring")
BANDS = ["F090W", "F115W", "F150W", "F200W"]

SCALE_NATIVE = 0.030
OVERSAMPLE = 3
SCALE_HIGH = SCALE_NATIVE / OVERSAMPLE  # 0.010

STAR_RA = 150.083025
STAR_DEC = 2.354977
STAMP_SIZE = 51
OUTPUT_NATIVE_SIZE = 31
OUTPUT_HIGH_SIZE = OUTPUT_NATIVE_SIZE * OVERSAMPLE  # 93

def process_band(band: str):
    t_start = time.time()
    coadd_dir = ROOT / "coadds" / f"{band}_COWLS_pa19p978_scale0p030"
    coadd_fits = coadd_dir / f"{band}_coadd.fits"
    sub_coadd_dir = coadd_dir / f"{band}_coadd"
    top_coadd_dir = ROOT / f"{band}_coadd"

    assert coadd_fits.exists(), f"Missing coadd file: {coadd_fits}"

    print(f"\n{'='*70}")
    print(f"[{band}] STARRED empirical PSF reconstruction (oversample={OVERSAMPLE}, scale={SCALE_HIGH:.3f}'')...")
    print(f"{'='*70}")

    with fits.open(coadd_fits, memmap=False) as h:
        sci = h["SCI"].data.astype(np.float64)
        err = h["ERR"].data.astype(np.float64)
        wcs_full = WCS(h["SCI"].header)

    star_x, star_y = (float(v) for v in wcs_full.world_to_pixel_values(STAR_RA, STAR_DEC))
    print(f"  Target Star 1 position: x={star_x:.2f}, y={star_y:.2f} (RA={STAR_RA:.6f}, Dec={STAR_DEC:.6f})")

    # Local peak refinement within +/- 5 pixels
    ix, iy = int(round(star_x)), int(round(star_y))
    local_sub = sci[iy-5:iy+6, ix-5:ix+6]
    py, px = np.unravel_index(np.nanargmax(local_sub), local_sub.shape)
    peak_x = ix - 5 + px
    peak_y = iy - 5 + py
    print(f"  Found local peak at ({peak_x}, {peak_y}), flux = {sci[peak_y, peak_x]:.2f} MJy/sr")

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

    # Initialize STARRED PSF model
    print(f"  Setting up STARRED PSF model (STAMP_SIZE={STAMP_SIZE}, upsampling={OVERSAMPLE})...")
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

    # Stage 1: Newton-CG optimization
    print("  Stage 1: Minimizing initial parameters with Newton-CG...")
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
    optim = Optimizer(loss, parameters, method="Newton-CG")
    best_fit, _, _, _ = optim.minimize(maxiter=1000, restart_from_init=True)
    kwargs_partial = parameters.args2kwargs(best_fit)

    # Stage 2: Wavelet noise propagation
    print("  Stage 2: Propagating noise to starlet domain (MC 300 samples)...")
    W = propagate_noise(
        model,
        np.sqrt(sigma_2),
        kwargs_partial,
        masks=masks,
        wavelet_type_list=["starlet"],
        method="MC",
        num_samples=300,
        seed=1,
        likelihood_type="chi2",
        verbose=False,
        upsampling_factor=OVERSAMPLE,
    )[0]

    # Stage 3: AdaBelief optimization
    print("  Stage 3: Fine optimization with AdaBelief (2500 iterations)...")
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
    optim = Optimizer(loss, parameters, method="adabelief")
    best_fit, _, _, _ = optim.minimize(
        max_iterations=2500,
        init_learning_rate=1e-2,
        schedule_learning_rate=True,
        restart_from_init=False,
        stop_at_loss_increase=False,
        progress_bar=False,
    )
    kwargs_final = parameters.args2kwargs(best_fit)

    # 1. High-resolution (3x) PSF (93x93, scale=0.010'')
    full_psf_high = np.asarray(model.get_full_psf(**kwargs_final, norm=True, high_res=True))
    cy_h, cx_h = full_psf_high.shape[0] // 2, full_psf_high.shape[1] // 2
    half_h = OUTPUT_HIGH_SIZE // 2  # 46
    psf_high = full_psf_high[cy_h - half_h : cy_h + half_h + 1, cx_h - half_h : cx_h + half_h + 1].copy()
    psf_high = np.maximum(psf_high, 0.0)
    psf_high /= np.sum(psf_high)

    # 2. Native (1x) PSF (31x31, scale=0.030'')
    full_psf_low = np.asarray(model.get_full_psf(**kwargs_final, norm=True, high_res=False))
    cy_l, cx_l = full_psf_low.shape[0] // 2, full_psf_low.shape[1] // 2
    half_l = OUTPUT_NATIVE_SIZE // 2  # 15
    psf_native = full_psf_low[cy_l - half_l : cy_l + half_l + 1, cx_l - half_l : cx_l + half_l + 1].copy()
    psf_native = np.maximum(psf_native, 0.0)
    psf_native /= np.sum(psf_native)

    # Headers
    hdr_high = fits.Header()
    hdr_high["METHOD"] = "STARRED"
    hdr_high["FILTER"] = band
    hdr_high["TELESCOP"] = "JWST"
    hdr_high["INSTRUME"] = "NIRCAM"
    hdr_high["SCALE"] = (SCALE_HIGH, "pixel scale in arcsec")
    hdr_high["PIXSCALE"] = (SCALE_HIGH, "pixel scale in arcsec")
    hdr_high["OUTSAMP"] = (OVERSAMPLE, f"supersampling factor relative to {SCALE_NATIVE:.3f} coadd")
    hdr_high["PSFSUP"] = (OVERSAMPLE, "supersampling factor")
    hdr_high["PSFSSAMP"] = (OVERSAMPLE, "supersampling factor relative to image pixels")
    hdr_high["FITSIZE"] = STAMP_SIZE
    hdr_high["PSFSIZE"] = OUTPUT_HIGH_SIZE
    hdr_high["NORM"] = True
    hdr_high["STAR_RA"] = STAR_RA
    hdr_high["STAR_DEC"] = STAR_DEC
    hdr_high["STAR_X"] = star_x
    hdr_high["STAR_Y"] = star_y

    hdr_low = fits.Header()
    hdr_low["METHOD"] = "STARRED"
    hdr_low["FILTER"] = band
    hdr_low["TELESCOP"] = "JWST"
    hdr_low["INSTRUME"] = "NIRCAM"
    hdr_low["SCALE"] = (SCALE_NATIVE, "pixel scale in arcsec")
    hdr_low["PIXSCALE"] = (SCALE_NATIVE, "pixel scale in arcsec")
    hdr_low["OUTSAMP"] = (1, "native pixel scale")
    hdr_low["PSFSUP"] = 1
    hdr_low["PSFSSAMP"] = 1
    hdr_low["FITSIZE"] = STAMP_SIZE
    hdr_low["PSFSIZE"] = OUTPUT_NATIVE_SIZE
    hdr_low["NORM"] = True
    hdr_low["STAR_RA"] = STAR_RA
    hdr_low["STAR_DEC"] = STAR_DEC
    hdr_low["STAR_X"] = star_x
    hdr_low["STAR_Y"] = star_y

    # Residuals & quality assessment
    model_stamp = np.asarray(model.model(**kwargs_final))[0] * norm
    res_norm = (raw_data - model_stamp) / raw_err

    yy, xx = np.indices((STAMP_SIZE, STAMP_SIZE))
    r_star = np.hypot(xx - (STAMP_SIZE - 1) / 2.0, yy - (STAMP_SIZE - 1) / 2.0)
    valid_mask = np.isfinite(res_norm)
    core_mask = valid_mask & (r_star <= 8.0)
    wing_mask = valid_mask & (r_star > 8.0) & (r_star <= 25.0)
    bg_level = float(kwargs_final.get("kwargs_background", {}).get("background", np.array([0.0]))[0] * norm)

    rms_total = float(np.sqrt(np.mean(res_norm[valid_mask]**2)))
    rms_core = float(np.sqrt(np.mean(res_norm[core_mask]**2)))
    rms_wing = float(np.sqrt(np.mean(res_norm[wing_mask]**2)))
    p95_res = float(np.percentile(np.abs(res_norm[valid_mask]), 95))

    quality_data = {
        "band": band,
        "pixel_scale_native": SCALE_NATIVE,
        "pixel_scale_high": SCALE_HIGH,
        "oversample": OVERSAMPLE,
        "fit_stars": [{
            "id": 1,
            "ra": STAR_RA,
            "dec": STAR_DEC,
            "x": float(star_x),
            "y": float(star_y),
            "local_background": round(bg_level, 7),
            "valid_pixels": int(np.sum(valid_mask)),
            "rms_residual_sigma": round(rms_total, 4),
            "core_rms_sigma": round(rms_core, 4),
            "wing_rms_sigma": round(rms_wing, 4),
            "p95_abs_residual_sigma": round(p95_res, 4)
        }],
        "independent_validation": None
    }

    selection_data = {
        "input_fits": str(coadd_fits.resolve()),
        "science_hdu": 1,
        "noise_hdu": 2,
        "stars": [{"x": float(star_x), "y": float(star_y), "ra": STAR_RA, "dec": STAR_DEC}],
        "stamp_size": STAMP_SIZE,
        "output_native_size": OUTPUT_NATIVE_SIZE,
        "output_high_size": OUTPUT_HIGH_SIZE,
        "oversample": OVERSAMPLE
    }

    # Save to all target locations
    target_dirs = [coadd_dir, sub_coadd_dir, top_coadd_dir]
    for d in target_dirs:
        d.mkdir(parents=True, exist_ok=True)
        fits.writeto(d / "psf_modelled_oversample3.fits", psf_high.astype(np.float32), header=hdr_high, overwrite=True)
        fits.writeto(d / "psf_modelled_native.fits", psf_native.astype(np.float32), header=hdr_low, overwrite=True)
        fits.writeto(d / "psf_modelled.fits", psf_native.astype(np.float32), header=hdr_low, overwrite=True)

    # Save diagnostics in coadd_dir
    fits.writeto(coadd_dir / "star_residuals_oversample3.fits", res_norm[np.newaxis, :, :].astype(np.float32), overwrite=True)
    fits.writeto(coadd_dir / "star_residuals.fits", res_norm[np.newaxis, :, :].astype(np.float32), overwrite=True)

    with open(coadd_dir / "quality.json", "w") as f:
        json.dump(quality_data, f, indent=2)
    with open(coadd_dir / "selection.json", "w") as f:
        json.dump(selection_data, f, indent=2)

    # Radial profile
    radii = np.arange(0.5, 25.0, 1.0)
    rad_rows = ["id,radius_pix,data_mean,model_mean"]
    for r in radii:
        ann = (r_star >= r - 0.5) & (r_star < r + 0.5) & valid_mask
        d_m = float(np.mean(raw_data[ann])) if np.any(ann) else 0.0
        m_m = float(np.mean(model_stamp[ann])) if np.any(ann) else 0.0
        rad_rows.append(f"1,{r:.1f},{d_m},{m_m}")
    with open(coadd_dir / "radial_profiles.csv", "w") as f:
        f.write("\n".join(rad_rows) + "\n")

    # Diagnostic plot
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    im0 = axes[0].imshow(raw_data, origin="lower", cmap="inferno",
                         norm=LogNorm(vmin=max(float(raw_data.max()) * 1e-4, 1e-3), vmax=raw_data.max()))
    axes[0].set_title(f"Star data (peak={raw_data.max():.1f} MJy/sr)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(model_stamp, origin="lower", cmap="inferno",
                         norm=LogNorm(vmin=max(float(raw_data.max()) * 1e-4, 1e-3), vmax=raw_data.max()))
    axes[1].set_title(f"STARRED model (peak={model_stamp.max():.1f})")
    fig.colorbar(im1, ax=axes[1], fraction=0.046)

    im2 = axes[2].imshow(res_norm, origin="lower", cmap="RdBu_r", vmin=-5, vmax=5)
    axes[2].set_title(f"Norm. Residual (RMS={rms_total:.3f}σ)")
    fig.colorbar(im2, ax=axes[2], fraction=0.046)

    d_means = [float(row.split(",")[2]) for row in rad_rows[1:]]
    m_means = [float(row.split(",")[3]) for row in rad_rows[1:]]
    axes[3].semilogy(radii, d_means, "o-", label="Data", ms=4)
    axes[3].semilogy(radii, m_means, "s-", label="STARRED Model", ms=4)
    axes[3].set_xlabel("Radius [pixels (0.030'')]")
    axes[3].set_ylabel("Mean Flux [MJy/sr]")
    axes[3].set_title(f"{band} Radial Profile (oversample=3)")
    axes[3].legend()
    axes[3].grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(coadd_dir / "quality.png", dpi=150)
    plt.close(fig)

    dt = time.time() - t_start
    print(f"[{band} DONE in {dt:.1f}s]")
    print(f"  High-res PSF shape: {psf_high.shape}, scale: {SCALE_HIGH:.3f}'', sum: {psf_high.sum():.6f}, peak: {psf_high.max():.6f}")
    print(f"  Native PSF shape:   {psf_native.shape}, scale: {SCALE_NATIVE:.3f}'', sum: {psf_native.sum():.6f}, peak: {psf_native.max():.6f}")
    print(f"  Residual RMS: {rms_total:.4f} sigma (core: {rms_core:.4f} sigma, wing: {rms_wing:.4f} sigma)")
    return quality_data

def main():
    print("="*70)
    print("RECONSTRUCTING OVERSAMPLE=3 PSFS FOR NIRCam SW BANDS (0.030'' NATIVE)")
    print(f"Bands: {', '.join(BANDS)}")
    print(f"Native scale: {SCALE_NATIVE:.3f}''/pix -> Oversampled scale (3x): {SCALE_HIGH:.3f}''/pix")
    print(f"Output shapes: high={OUTPUT_HIGH_SIZE}x{OUTPUT_HIGH_SIZE}, native={OUTPUT_NATIVE_SIZE}x{OUTPUT_NATIVE_SIZE}")
    print("="*70)

    summary = {}
    for band in BANDS:
        q = process_band(band)
        summary[band] = q

    # Ensure F090_coadd symlink exists
    f090_symlink = ROOT / "F090_coadd"
    f090w_dir = ROOT / "F090W_coadd"
    if f090_symlink.is_symlink() or f090_symlink.exists():
        f090_symlink.unlink()
    f090_symlink.symlink_to(f090w_dir)
    print(f"\nSymlink refreshed: {f090_symlink} -> {f090w_dir.name}")

    print("\n" + "="*70)
    print("ALL 4 SHORT BANDS (F090W, F115W, F150W, F200W) SUCCESSFULLY PROCESSED!")
    print("="*70)

if __name__ == "__main__":
    main()
