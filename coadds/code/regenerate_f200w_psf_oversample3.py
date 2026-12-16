#!/usr/bin/env python3
"""Reconstruct empirical F200W PSF with oversample = 3 using STARRED-astro.

Saves:
- F200W_coadd_resampled/psf_modelled.fits (93x93, scale=0.020, oversample=3)
- F200W_coadd_resampled/psf_modelled_native.fits (31x31, scale=0.060, oversample=1)
- coadds/F200W_COWLS_pa19p978_scale0p060/psf_modelled_oversample3.fits
- coadds/F200W_COWLS_pa19p978_scale0p060/psf_modelled.fits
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
COADD_DIR = ROOT / "coadds" / "F200W_COWLS_pa19p978_scale0p060"
RESAMPLED_DIR = ROOT / "F200W_coadd_resampled"

SCALE_NATIVE = 0.060
OVERSAMPLE = 3
SCALE_HIGH = SCALE_NATIVE / OVERSAMPLE  # 0.020

STAR_RA = 150.083025
STAR_DEC = 2.354977
STAMP_SIZE = 51
OUTPUT_NATIVE_SIZE = 31
OUTPUT_HIGH_SIZE = OUTPUT_NATIVE_SIZE * OVERSAMPLE  # 93

def run():
    t0 = time.time()
    coadd_fits = COADD_DIR / "F200W_coadd.fits"
    print(f"Reading coadd from {coadd_fits}...")
    with fits.open(coadd_fits, memmap=False) as h:
        sci = h["SCI"].data.astype(np.float64)
        err = h["ERR"].data.astype(np.float64)
        wcs_full = WCS(h["SCI"].header)

    star_x, star_y = (float(v) for v in wcs_full.world_to_pixel_values(STAR_RA, STAR_DEC))
    print(f"Star 1 position: x={star_x:.2f}, y={star_y:.2f}")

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

    print(f"Initializing STARRED with upsampling_factor={OVERSAMPLE}...")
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
    print("Step 1: Newton-CG initial analytic optimization...")
    optim = Optimizer(loss, parameters, method="Newton-CG")
    best_fit, _, _, _ = optim.minimize(maxiter=1000, restart_from_init=True)
    kwargs_partial = parameters.args2kwargs(best_fit)

    print("Step 2: Propagating noise in starlet space...")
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

    print("Step 3: AdaBelief refinement...")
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

    # 1. High-resolution (3x) PSF
    print("Extracting high-resolution (3x) PSF...")
    full_psf_high = np.asarray(model.get_full_psf(**kwargs_final, norm=True, high_res=True))
    cy_h, cx_h = full_psf_high.shape[0] // 2, full_psf_high.shape[1] // 2
    half_h = OUTPUT_HIGH_SIZE // 2  # 46
    psf_high = full_psf_high[cy_h - half_h : cy_h + half_h + 1, cx_h - half_h : cx_h + half_h + 1].copy()
    psf_high = np.maximum(psf_high, 0.0)
    psf_high /= np.sum(psf_high)

    # 2. Native (1x) PSF
    print("Extracting native (1x) PSF...")
    full_psf_low = np.asarray(model.get_full_psf(**kwargs_final, norm=True, high_res=False))
    cy_l, cx_l = full_psf_low.shape[0] // 2, full_psf_low.shape[1] // 2
    half_l = OUTPUT_NATIVE_SIZE // 2  # 15
    psf_native = full_psf_low[cy_l - half_l : cy_l + half_l + 1, cx_l - half_l : cx_l + half_l + 1].copy()
    psf_native = np.maximum(psf_native, 0.0)
    psf_native /= np.sum(psf_native)

    # Verify binning consistency
    # (31, 3, 31, 3) -> sum over axes 1, 3
    psf_binned = psf_high.reshape(OUTPUT_NATIVE_SIZE, OVERSAMPLE, OUTPUT_NATIVE_SIZE, OVERSAMPLE).sum(axis=(1, 3))
    binned_diff = np.max(np.abs(psf_binned - psf_native))
    print(f"Max difference between 3x binned PSF and native 1x PSF: {binned_diff:.4e}")

    # Build Header for 3x PSF
    hdr_high = fits.Header()
    hdr_high["METHOD"] = "STARRED"
    hdr_high["FILTER"] = "F200W"
    hdr_high["SCALE"] = (SCALE_HIGH, "pixel scale in arcsec")
    hdr_high["PIXSCALE"] = (SCALE_HIGH, "pixel scale in arcsec")
    hdr_high["OUTSAMP"] = (OVERSAMPLE, "supersampling factor relative to 0.060 coadd")
    hdr_high["PSFSUP"] = (OVERSAMPLE, "supersampling factor")
    hdr_high["PSFSSAMP"] = (OVERSAMPLE, "supersampling factor relative to image pixels")
    hdr_high["FITSIZE"] = STAMP_SIZE
    hdr_high["PSFSIZE"] = OUTPUT_HIGH_SIZE
    hdr_high["NORM"] = True
    hdr_high["STAR_RA"] = STAR_RA
    hdr_high["STAR_DEC"] = STAR_DEC

    # Build Header for 1x PSF
    hdr_low = fits.Header()
    hdr_low["METHOD"] = "STARRED"
    hdr_low["FILTER"] = "F200W"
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

    # Write files
    # In F200W_coadd_resampled:
    RESAMPLED_DIR.mkdir(parents=True, exist_ok=True)
    # Main psf_modelled.fits as the requested oversample=3 PSF
    out_resampled_psf = RESAMPLED_DIR / "psf_modelled.fits"
    fits.writeto(out_resampled_psf, psf_high.astype(np.float32), header=hdr_high, overwrite=True)
    print(f"Saved: {out_resampled_psf} shape={psf_high.shape}, peak={psf_high.max():.4f}, sum={psf_high.sum():.6f}")

    # Also save native version for reference
    out_resampled_native = RESAMPLED_DIR / "psf_modelled_native.fits"
    fits.writeto(out_resampled_native, psf_native.astype(np.float32), header=hdr_low, overwrite=True)
    print(f"Saved: {out_resampled_native} shape={psf_native.shape}")

    # Also save in COADD_DIR
    fits.writeto(COADD_DIR / "psf_modelled.fits", psf_high.astype(np.float32), header=hdr_high, overwrite=True)
    fits.writeto(COADD_DIR / "psf_modelled_oversample3.fits", psf_high.astype(np.float32), header=hdr_high, overwrite=True)
    fits.writeto(COADD_DIR / "psf_modelled_native.fits", psf_native.astype(np.float32), header=hdr_low, overwrite=True)
    (COADD_DIR / "F200W_coadd").mkdir(parents=True, exist_ok=True)
    fits.writeto(COADD_DIR / "F200W_coadd" / "psf_modelled.fits", psf_high.astype(np.float32), header=hdr_high, overwrite=True)

    # Star residual diagnostics
    model_stamp_norm = np.asarray(model.model(**kwargs_final))[0]
    model_stamp = model_stamp_norm * norm
    res_norm = (raw_data - model_stamp) / raw_err
    fits.writeto(COADD_DIR / "star_residuals_oversample3.fits", res_norm[np.newaxis, :, :].astype(np.float32), overwrite=True)

    dt = time.time() - t0
    print(f"PSF reconstruction completed in {dt:.1f}s.")

if __name__ == "__main__":
    run()

